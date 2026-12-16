"""Frozen verifier adapters (Stage 4 verification_architecture.md §2).

V1  NLIAdapter        : DeBERTa-v3-large NLI -> (P_E, P_N, P_X) mapped BY LABEL NAME (never by index).
V2  MiniCheckAdapter  : official MiniCheck-FT5 inference -> P_support only (2-way; NOT converted to 3-way).
     input  = "predict: " + premise + eos_token + hypothesis    (official: eos_token.join([doc, claim]))
     score  = softmax(logits[:, 0, [3, 209]])[:, 1] after one decoder step from id 0.
fp16 is never used. Parameters are frozen (requires_grad=False) and models are in eval mode.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import torch

ADAPTER_VERSION = {"v1": "nli_adapter_v1", "v2": "minicheck_adapter_v1"}
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _freeze(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class _Base:
    name = "base"

    def _batches(self, n_items: int, lengths: Sequence[int], batch_size: int):
        order = np.argsort(np.asarray(lengths), kind="stable")[::-1]
        for s in range(0, n_items, batch_size):
            yield order[s:s + batch_size]

    def score(self, premises: Sequence[str], hypotheses: Sequence[str], batch_size: int) -> np.ndarray:
        assert len(premises) == len(hypotheses)
        n = len(premises)
        lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
        out = np.zeros((n, self.n_out), dtype=np.float32)
        bs = batch_size
        idx_batches = list(self._batches(n, lengths, bs))
        i = 0
        while i < len(idx_batches):
            idx = idx_batches[i]
            try:
                out[idx] = self._score_batch([premises[j] for j in idx], [hypotheses[j] for j in idx])
                i += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idx) == 1:
                    raise
                half = len(idx) // 2  # OOM backoff: split this batch in two
                idx_batches[i:i + 1] = [idx[:half], idx[half:]]
        return out


class NLIAdapter(_Base):
    name = "v1"
    n_out = 3

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bf16", max_length: int = 512,
                 use_fast: bool = True):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if dtype not in _DTYPES:
            raise ValueError("fp16 is not permitted; use bf16 or fp32")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_path, use_fast=use_fast)
        self.model = _freeze(AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=_DTYPES[dtype]).to(device))
        self.load_seconds = time.time() - t0
        self.device, self.dtype, self.max_length = device, dtype, max_length
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        name_to_idx = {v: k for k, v in id2label.items()}
        missing = {"entailment", "neutral", "contradiction"} - set(name_to_idx)
        if missing:
            raise AssertionError(f"unexpected id2label {id2label}")
        self.order = [name_to_idx["entailment"], name_to_idx["neutral"], name_to_idx["contradiction"]]
        self.unk_tokens = 0
        self.total_tokens = 0
        self.truncated_pairs = 0

    def _score_batch(self, prem, hyp) -> np.ndarray:
        enc = self.tok(list(prem), list(hyp), truncation="only_first", max_length=self.max_length,
                       padding=True, return_tensors="pt")
        full = self.tok(list(prem), list(hyp), truncation=False, padding=False)
        self.truncated_pairs += sum(len(x) > self.max_length for x in full["input_ids"])
        ids = enc["input_ids"]
        mask = enc["attention_mask"].bool()
        self.unk_tokens += int(((ids == self.tok.unk_token_id) & mask).sum())
        self.total_tokens += int(mask.sum())
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = self.model(**enc).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, self.order]
        return probs.cpu().numpy()


class MiniCheckAdapter(_Base):
    name = "v2"
    n_out = 1
    NO_SUPPORT_ID, SUPPORT_ID = 3, 209  # official code: "3 for no support and 209 for support"

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bf16", max_length: int = 2048):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if dtype not in _DTYPES:
            raise ValueError("fp16 is not permitted for T5 (overflow); use bf16 or fp32")
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = _freeze(AutoModelForSeq2SeqLM.from_pretrained(model_path, torch_dtype=_DTYPES[dtype]).to(device))
        self.load_seconds = time.time() - t0
        self.device, self.dtype, self.max_length = device, dtype, max_length
        self.truncated_pairs = 0

    def format(self, premise: str, hypothesis: str) -> str:
        return "predict: " + self.tok.eos_token.join([premise, hypothesis])

    def _score_batch(self, prem, hyp) -> np.ndarray:
        texts = [self.format(p, h) for p, h in zip(prem, hyp)]
        full = self.tok(texts, truncation=False, padding=False)
        self.truncated_pairs += sum(len(x) > self.max_length for x in full["input_ids"])
        enc = self.tok(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
        dec = torch.zeros((enc["input_ids"].shape[0], 1), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.model(**enc, decoder_input_ids=dec).logits[:, 0, :].float()
        probs = torch.softmax(logits[:, [self.NO_SUPPORT_ID, self.SUPPORT_ID]], dim=-1)[:, 1]
        return probs.cpu().numpy()[:, None]


def peak_mem_mib() -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
