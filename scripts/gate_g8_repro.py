"""G8 cache reproducibility (same machine):
  --part cpu        : segmentation, chunking and feature construction recomputed -> must be bit-identical
  --part verifier   : re-score a 1% (>=100) sample of cached V1 pairs in a fresh run -> max|Δp| <= 1e-3
  --part extractor  : re-generate N cached sentences with a fresh server and NO cache -> identical claim text
                      for >= 99% of sentences
Writes outputs/gates/G8_<part>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402
from run_pilot import hf_path, load_units, runtime_id  # noqa: E402

OUT = PROJECT_ROOT / "outputs" / "gates"


def part_cpu(cfg, name):
    import spacy

    from hallucination_mg.pipeline import unit_features
    from hallucination_mg.verify.adapters import ADAPTER_VERSION
    from hallucination_mg.verify.runner import ScoreCache

    assets = load_assets()
    u1, _, _ = load_units(name, cfg)
    u2, _, tok = load_units(name, cfg)
    seg_equal = all([(s.start, s.end, s.text) for s in a.sentences] == [(s.start, s.end, s.text) for s in b.sentences]
                    for a, b in zip(u1, u2))
    chunk_equal = all([(c.start, c.end, c.text) for c in a.chunks] == [(c.start, c.end, c.text) for c in b.chunks]
                      for a, b in zip(u1, u2))
    meta1 = {"model": assets["models"]["v1"]["repo_id"], "revision": assets["models"]["v1"]["revision"], "dtype": "bf16",
             "tokenizer_mode": "fast", "adapter_version": ADAPTER_VERSION["v1"], "n_out": 3}
    c1 = ScoreCache(store_path(cfg, "cache", "scores_v1_bf16_cuda"), meta1)
    nlp = spacy.load(cfg["segment"]["spacy_model"], exclude=["ner"])
    f_new = pd.DataFrame([{"response_id": u.response_id, **unit_features(u, tok, cfg["evidence"], nlp, c1.lookup)[0]} for u in u2])
    f_old = pd.read_parquet(store_path(cfg, "cache", "features", "pilot_" + name, "pooled_v1.parquet"))
    cols = [c for c in f_new.columns if c != "response_id"]
    a = f_old.set_index("response_id").loc[f_new.response_id, cols].to_numpy(float)
    b = f_new[cols].to_numpy(float)
    same = np.array_equal(np.nan_to_num(a, nan=-999.0), np.nan_to_num(b, nan=-999.0))
    res = {"gate": "G8-cpu", "segmentation_identical": seg_equal, "chunking_identical": chunk_equal,
           "features_bit_identical": bool(same), "max_abs_diff": float(np.nanmax(np.abs(a - b))) if not same else 0.0,
           "pass": bool(seg_equal and chunk_equal and same)}
    atomic_write_json(OUT / "G8_cpu.json", res)
    print(res)


def part_verifier(cfg, name, verifier="v1", dtype="bf16"):
    from hallucination_mg.pipeline import verification_pairs
    from hallucination_mg.verify.adapters import ADAPTER_VERSION, MiniCheckAdapter, NLIAdapter
    from hallucination_mg.verify.runner import ScoreCache

    assets = load_assets()
    units, _, tok = load_units(name, cfg)
    pairs = []
    roles = ("R", "S", "C", "FAITH", "COV") if verifier == "v1" else ("R", "S", "C")
    for u in units:
        pp = verification_pairs(u, tok, cfg["evidence"], include_quality=verifier == "v1")
        for r in roles:
            pairs += pp[r]
    pairs = list(dict.fromkeys(pairs))
    rng = np.random.default_rng(1)
    k = max(100, len(pairs) // 100)
    sample = [pairs[i] for i in sorted(rng.choice(len(pairs), size=min(k, len(pairs)), replace=False))]
    meta = {"model": assets["models"][verifier]["repo_id"], "revision": assets["models"][verifier]["revision"],
            "dtype": dtype, "tokenizer_mode": "fast", "adapter_version": ADAPTER_VERSION[verifier],
            "n_out": 3 if verifier == "v1" else 1}
    c = ScoreCache(store_path(cfg, "cache", f"scores_{verifier}_{dtype}_cuda"), meta)
    cached = np.stack([c.lookup(p, h) for p, h in sample])
    if verifier == "v1":
        ad = NLIAdapter(hf_path(cfg, assets, "v1"), "cuda", dtype)
    else:
        ad = MiniCheckAdapter(hf_path(cfg, assets, "v2"), "cuda", dtype)
    bs = 4 if dtype == "fp32" else 16  # deliberately different from the cached run's batch composition
    fresh = ad.score([p for p, _ in sample], [h for _, h in sample], bs)
    d = float(np.abs(cached - fresh).max())
    res = {"gate": "G8-verifier", "verifier": verifier, "dtype": dtype, "n_pairs": len(sample), "max_abs_diff": d,
           "threshold": 1e-3, "pass": d <= 1e-3,
           "note": "fresh run uses a different batch size/composition than the original cached run"}
    atomic_write_json(OUT / f"G8_verifier_{verifier}_{dtype}.json", res)
    print(res)


def part_extractor(cfg, name, n):
    import tempfile

    from hallucination_mg.decompose.extractor import ClaimCache, ClaimExtractor
    from hallucination_mg.decompose.llama_server import LlamaServer

    assets = load_assets()
    units, _, _ = load_units(name, cfg)
    rt = json.loads((PROJECT_ROOT / "outputs" / "logs" / "download_llama_cpp.json").read_text())["record"]
    gg = json.loads((PROJECT_ROOT / "outputs" / "logs" / "download_extractor_gguf.json").read_text())["record"]
    fname = assets["models"]["extractor_gguf"]["files"][0]
    dc = cfg["decompose"]
    srv = LlamaServer(rt["llama_server"], gg["files"][fname]["path"], dc["server_host"], dc["server_port"], dc["n_ctx"],
                      dc["n_gpu_layers"], dc["cache_type_k"], dc["cache_type_v"], log_path=OUT / "G8_llama_server.log")
    tmp = ClaimCache(tempfile.mkdtemp(prefix="g8_"))
    ex = ClaimExtractor(srv, tmp, dc, assets["models"]["extractor_gguf"]["repo_id"] + "/" + fname,
                        assets["models"]["extractor_gguf"]["verify"][fname], runtime_id(), "seg_v1")
    jobs = [(u, i) for u in units for i in range(len(u.sentences))][:n]
    srv.start()
    same = 0
    diffs = []
    try:
        for u, i in jobs:
            r = ex.extract_sentence(u.response_id, u.response, [s.text for s in u.sentences], i, u.question)
            orig = u.claim_recs[i]
            if r["raw_output"] == orig["raw_output"]:
                same += 1
            elif len(diffs) < 5:
                diffs.append({"response_id": u.response_id, "sent_idx": i, "orig": orig["raw_output"][:300], "new": r["raw_output"][:300]})
    finally:
        srv.stop()
    rate = same / max(1, len(jobs))
    res = {"gate": "G8-extractor", "n_sentences": len(jobs), "identical_raw_output": same, "rate": rate, "threshold": 0.99,
           "pass": rate >= 0.99, "examples_of_differences": diffs}
    atomic_write_json(OUT / "G8_extractor.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["cpu", "verifier", "extractor"], required=True)
    ap.add_argument("--name", default="devpilot")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--verifier", default="v1", choices=["v1", "v2"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    x = ap.parse_args()
    c = load_config()
    {"cpu": lambda: part_cpu(c, x.name), "verifier": lambda: part_verifier(c, x.name, x.verifier, x.dtype),
     "extractor": lambda: part_extractor(c, x.name, x.n)}[x.part]()
