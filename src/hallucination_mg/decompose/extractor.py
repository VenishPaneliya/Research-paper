"""Atomic claim extraction (Alg. 3) with a resumable, content-keyed, append-only cache.

Cache record (one per sentence) in <cache_dir>/claims.jsonl:
  key, response_id, sent_idx, sentence, window_sha, prompt_version, prompt_sha, model_id,
  model_file_sha256, runtime, decode, sentence_status, attempts, raw_output, claims[{idx,text,status,flags}],
  n_tokens_prompt, n_tokens_out, seconds, created_utc
Records are keyed by sha256(response ‖ sent_idx ‖ window ‖ prompt_sha ‖ model ‖ decode ‖ segmenter_version),
so any change of prompt/model/decoding/segmentation invalidates the cache (new keys).
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Iterable, Sequence

import requests

from ..utils.io import append_jsonl, read_jsonl, sha256_text
from . import prompt as P
from .validate import parse_output, validate_claims


class ClaimCache:
    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.path = self.dir / "claims.jsonl"
        self.records: dict[str, dict] = {}
        if self.path.exists():
            for r in read_jsonl(self.path):
                self.records[r["key"]] = r  # last write wins (resume after crash)

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def put(self, rec: dict) -> None:
        append_jsonl(self.path, [rec])
        self.records[rec["key"]] = rec


class ClaimExtractor:
    def __init__(self, server, cache: ClaimCache, cfg: dict, model_id: str, model_file_sha256: str,
                 runtime: str, segmenter_version: str):
        self.server, self.cache, self.cfg = server, cache, cfg
        self.model_id, self.model_sha, self.runtime, self.seg_ver = model_id, model_file_sha256, runtime, segmenter_version
        self.decode = {k: cfg[k] for k in ("temperature", "repeat_penalty", "max_tokens", "seed")}
        self.decode["grammar"] = P.GRAMMAR_VERSION  # part of the cache key: grammar changes invalidate claims
        self.win = dict(before=cfg["window_before"], after=cfg["window_after"], lead_if_more_than=cfg["lead_if_more_than"])

    def key(self, response: str, i: int, snippet: str, qa: bool) -> str:
        # runtime (engine build + platform/GPU tag) is part of the key so that local and Colab outputs can never
        # silently mix in one cache (single-implementation rule)
        return sha256_text(response, i, snippet, P.template_sha(qa), self.model_id, self.model_sha, self.decode,
                           self.seg_ver, self.runtime)

    def _generate(self, prompt: str) -> dict:
        return self.server.complete(prompt, grammar=P.GRAMMAR_BULLETS, n_predict=self.cfg["max_tokens"],
                                    temperature=self.cfg["temperature"], repeat_penalty=self.cfg["repeat_penalty"],
                                    seed=self.cfg["seed"], timeout=self.cfg["timeout_s"])

    def cached(self, response: str, sentences: Sequence[str], i: int, question: str | None) -> dict | None:
        """EXACT-KEY lookup (no generation). Only a record produced under the current prompt, model file,
        decoding (incl. grammar version), segmenter and runtime can match -- records from any other
        configuration (e.g. grammar v1) are invisible."""
        snippet = P.build_snippet(sentences, i, **self.win)
        return self.cache.get(self.key(response, i, snippet, question is not None))

    def extract_sentence(self, response_id: str, response: str, sentences: Sequence[str], i: int,
                         question: str | None) -> dict:
        snippet = P.build_snippet(sentences, i, **self.win)
        qa = question is not None
        key = self.key(response, i, snippet, qa)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        t0 = time.time()
        attempts, raw, kind, lines, n_in, n_out, truncated, err = 0, "", "unparseable", [], None, None, False, None
        for strict in (False, True)[: 1 + self.cfg["max_retries"]]:
            attempts += 1
            try:
                out = self._generate(P.chatml(P.render_user(sentences, i, question, strict=strict, **self.win)))
            except requests.Timeout:
                err = "timeout"
                continue
            except requests.RequestException as e:
                err = f"request_error:{type(e).__name__}"
                continue
            raw = out.get("content", "")
            n_in, n_out = out.get("tokens_evaluated"), out.get("tokens_predicted")
            # llama.cpp b13346 reports stop_type in {"eos","word","limit"}; older builds used stopped_limit
            truncated = bool(out.get("stop_type") == "limit" or out.get("stopped_limit") or out.get("truncated"))
            kind, lines = parse_output(raw)
            if kind != "unparseable":
                err = None
                break
        window_text = snippet.replace("<SOS>", " ").replace("<EOS>", " ")
        if kind == "no_claim":
            sent_status, claims = "no_claim", []
        elif kind == "lines":
            claims = [c.__dict__ for c in validate_claims(lines, sentences[i], window_text, self.cfg["max_claim_words"])]
            sent_status = "truncated" if truncated else "ok"
        else:
            sent_status, claims = ("timeout" if err == "timeout" else "extraction_failed"), []
        rec = {
            "key": key, "response_id": response_id, "sent_idx": i, "sentence": sentences[i],
            "window_sha": sha256_text(snippet), "prompt_version": P.PROMPT_VERSION, "prompt_sha": P.template_sha(qa),
            "model_id": self.model_id, "model_file_sha256": self.model_sha, "runtime": self.runtime,
            "decode": self.decode, "segmenter_version": self.seg_ver, "sentence_status": sent_status,
            "attempts": attempts, "error": err, "raw_output": raw, "claims": claims,
            "n_tokens_prompt": n_in, "n_tokens_out": n_out, "seconds": round(time.time() - t0, 3),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        self.cache.put(rec)
        return rec

    def extract_response(self, response_id: str, response: str, sentences: Sequence[str],
                         question: str | None) -> list[dict]:
        return [self.extract_sentence(response_id, response, sentences, i, question) for i in range(len(sentences))]


USABLE_STATUSES = {"valid", "too_long", "copy_of_sentence", "novel_content"}


def usable_claims(rec: dict) -> list[str]:
    return [c["text"] for c in rec["claims"] if c["status"] in USABLE_STATUSES]
