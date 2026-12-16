"""G10 verifier reliability (stage5_validation_gates.md):
 (a) bf16 vs fp32 agreement on <=500 DEV-pilot pairs per verifier: |Δp|<=0.02 for >=99% of pairs and label flips
     at 0.5 <= 1%. V1 fp32 runs on GPU; V2 fp32 tries GPU at batch 1, else falls back to CPU.
 (b) V1 sanity: accuracy on 500 MNLI validation-matched pairs within 3 points of the card value (0.912).
     V2 sanity on LLM-AggreFact (gated dataset) -> attempted; BLOCKED if no access token.
 (c) V2 shared chunks vs official-style chunking (<=500 words, no overlap): agreement of sentence-level scores.
Usage: python scripts/gate_g10_verifier.py --part a --verifier v1 | --part a --verifier v2 | --part b | --part c
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pilot import hf_path, load_units  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "gates"


def pilot_pairs(cfg, name="devpilot", roles=("R", "S", "C"), n=500, seed=0):
    from hallucination_mg.pipeline import verification_pairs

    units, seg, tok = load_units(name, cfg)
    pairs = []
    for u in units:
        pp = verification_pairs(u, tok, cfg["evidence"], include_quality=False)
        for r in roles:
            pairs += pp[r]
    pairs = list(dict.fromkeys(pairs))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pairs), size=min(n, len(pairs)), replace=False)
    return [pairs[i] for i in sorted(idx)], units, tok


def part_a(cfg, verifier):
    import torch

    from hallucination_mg.verify.adapters import MiniCheckAdapter, NLIAdapter

    assets = load_assets()
    pairs, _, _ = pilot_pairs(cfg)
    P, H = [p for p, _ in pairs], [h for _, h in pairs]
    key = "v1" if verifier == "v1" else "v2"
    path = hf_path(cfg, assets, key)
    res = {"gate": "G10a", "verifier": verifier, "n_pairs": len(pairs)}
    if verifier == "v1":
        a = NLIAdapter(path, "cuda", "bf16")
        t0 = time.time(); pb = a.score(P, H, 16); res["bf16_seconds"] = round(time.time() - t0, 1)
        del a; torch.cuda.empty_cache()
        a = NLIAdapter(path, "cuda", "fp32")
        t0 = time.time(); pf = a.score(P, H, 8); res["fp32_seconds"] = round(time.time() - t0, 1); res["fp32_device"] = "cuda"
        del a; torch.cuda.empty_cache()
        diff = np.abs(pb - pf).max(axis=1)
        flips = np.mean(pb.argmax(1) != pf.argmax(1))
        res["label_flip_definition"] = "argmax over (E,N,X) differs"
    else:
        a = MiniCheckAdapter(path, "cuda", "bf16")
        t0 = time.time(); pb = a.score(P, H, 8)[:, 0]; res["bf16_seconds"] = round(time.time() - t0, 1)
        del a; torch.cuda.empty_cache()
        # fp32 reference: try the GPU at batch 1 (weights ~3.13 GB vs ~3.3 GB free); on OOM fall back to the CPU.
        torch.cuda.reset_peak_memory_stats()
        try:
            a = MiniCheckAdapter(path, "cuda", "fp32")
            t0 = time.time(); pf = a.score(P, H, 1)[:, 0]; res["fp32_device"] = "cuda"
            res["fp32_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except torch.cuda.OutOfMemoryError:
            a = None; torch.cuda.empty_cache()
            a = MiniCheckAdapter(path, "cpu", "fp32")
            t0 = time.time(); pf = a.score(P, H, 4)[:, 0]; res["fp32_device"] = "cpu (GPU fp32 out of memory)"
        res["fp32_seconds"] = round(time.time() - t0, 1)
        diff = np.abs(pb - pf)
        flips = np.mean((pb >= 0.5) != (pf >= 0.5))
        res["label_flip_definition"] = "support at threshold 0.5 differs"
    res.update({"max_abs_diff": float(diff.max()), "share_abs_diff_le_0.02": float(np.mean(diff <= 0.02)),
                "p99_abs_diff": float(np.quantile(diff, .99)), "label_flip_rate": float(flips),
                "pass": bool(np.mean(diff <= 0.02) >= 0.99 and flips <= 0.01)})
    atomic_write_json(OUT / f"G10a_{verifier}.json", res)
    print(json.dumps(res, indent=1))


def part_b(cfg):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    from hallucination_mg.verify.adapters import NLIAdapter

    assets = load_assets()
    res = {"gate": "G10b"}
    f = hf_hub_download("nyu-mll/glue", "mnli/validation_matched-00000-of-00001.parquet", repo_type="dataset",
                        cache_dir=str(store_path(cfg, "data", "hf_datasets")))
    df = pd.read_parquet(f).sample(500, random_state=0)
    a = NLIAdapter(hf_path(cfg, assets, "v1"), "cuda", "bf16")
    p = a.score(df.premise.tolist(), df.hypothesis.tolist(), 16)
    acc = float(np.mean(p.argmax(1) == df.label.to_numpy()))  # GLUE MNLI: 0=entailment,1=neutral,2=contradiction
    res["v1_mnli_matched_500"] = {"accuracy": acc, "card_value": 0.912, "pass": abs(acc - 0.912) <= 0.03,
                                  "label_mapping": "GLUE 0=entailment,1=neutral,2=contradiction == adapter (E,N,X)"}
    try:
        # test access to the DATA file (the README is public even for gated repos)
        hf_hub_download("lytang/LLM-AggreFact", "data/dev-00000-of-00001.parquet", repo_type="dataset",
                        cache_dir=str(store_path(cfg, "data", "hf_datasets")))
        res["v2_llm_aggrefact"] = {"status": "ACCESSIBLE - sanity evaluation not yet implemented; gate incomplete"}
    except Exception as e:  # noqa: BLE001
        res["v2_llm_aggrefact"] = {"status": "BLOCKED", "reason": f"{type(e).__name__}: gated dataset requires an "
                                   "accepted licence + HF token", "detail": str(e)[:200]}
    atomic_write_json(OUT / "G10b_sanity.json", res)
    print(json.dumps(res, indent=1))


def part_c(cfg):
    import torch  # noqa: F401

    from hallucination_mg.verify.adapters import MiniCheckAdapter

    assets = load_assets()
    units, _, tok = load_units("devpilot", cfg)
    from hallucination_mg.segment.segmenter import Segmenter

    seg = Segmenter(cfg["segment"]["spacy_model"], cfg["segment"]["abbreviations"], cfg["segment"]["min_alpha_tokens"])
    a = MiniCheckAdapter(hf_path(cfg, assets, "v2"), "cuda", "bf16")
    ours, official = [], []
    for u in units:
        # official-style: pack context sentences up to 500 whitespace words, no overlap (MiniCheck default for FT5)
        sents = [u.context[s.start:s.end] for s in seg.split(u.context)]
        chunks, cur = [], []
        for s in sents:
            if cur and len(" ".join(cur + [s]).split()) > 500:
                chunks.append(" ".join(cur)); cur = [s]
            else:
                cur.append(s)
        if cur:
            chunks.append(" ".join(cur))
        for s in u.sentences:
            ours.append(float(a.score([c.text for c in u.chunks], [s.text] * len(u.chunks), 8).max()))
            official.append(float(a.score(chunks, [s.text] * len(chunks), 8).max()))
    ours, official = np.array(ours), np.array(official)
    from scipy.stats import pearsonr, spearmanr

    res = {"gate": "G10c", "n_sentences": len(ours), "pearson": float(pearsonr(ours, official)[0]),
           "spearman": float(spearmanr(ours, official)[0]), "mean_abs_diff": float(np.abs(ours - official).mean()),
           "label_agreement_at_0.5": float(np.mean((ours >= .5) == (official >= .5))),
           "note": "Descriptive only (no pass threshold defined in G10c). Official-style chunking uses our spaCy "
                   "sentences instead of NLTK sent_tokenize (NLTK not installed)."}
    atomic_write_json(OUT / "G10c_v2_chunking.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "c"], required=True)
    ap.add_argument("--verifier", choices=["v1", "v2"])
    x = ap.parse_args()
    cfg = load_config()
    {"a": lambda: part_a(cfg, x.verifier), "b": lambda: part_b(cfg), "c": lambda: part_c(cfg)}[x.part]()
