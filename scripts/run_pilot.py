"""Stage 5 feasibility pilots on PERMITTED data only (official-train-derived fit/dev/cal splits).

  python scripts/run_pilot.py sample   --name devpilot --split dev --per-task 10 --seed 20261217
  python scripts/run_pilot.py extract  --name devpilot            # llama.cpp server + Qwen3-4B (cached, resumable)
  python scripts/run_pilot.py verify   --name devpilot --verifier v1 [--dtype bf16]
  python scripts/run_pilot.py verify   --name devpilot --verifier v2 --dtype bf16
  python scripts/run_pilot.py features --name devpilot

Never touches the official test split. Every step writes measurements to outputs/pilots/<name>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json, atomic_write_parquet, code_version, sha256_text  # noqa: E402
from hallucination_mg.config import config_hash  # noqa: E402

ALLOWED = {"fit", "dev", "cal"}


def save_metrics(path, m: dict) -> None:
    m["code_version"] = code_version()
    m["config_hash"] = config_hash(load_config())
    atomic_write_json(path, m)


def out_dir(name):
    d = PROJECT_ROOT / "outputs" / "pilots" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


class GpuPoller:
    """Polls nvidia-smi (device-level memory.used, MiB) -- used for non-PyTorch processes (llama.cpp)."""

    def __init__(self, interval=0.5):
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=5)
                self.samples.append(int(o.stdout.strip().splitlines()[0]))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join(timeout=5)

    @property
    def peak(self):
        return max(self.samples) if self.samples else None


def hf_path(cfg, assets, key):
    from huggingface_hub import snapshot_download

    m = assets["models"][key]
    direct = store_path(cfg, "models", "direct", m["repo_id"].replace("/", "--"), m["revision"])
    weights = list(m.get("verify", {}))
    if direct.exists() and all((direct / w).exists() for w in weights):
        return str(direct)  # same pinned revision, fetched by --direct (hash-verified)
    return snapshot_download(m["repo_id"], revision=m["revision"], cache_dir=str(store_path(cfg, "models", "hf")),
                             allow_patterns=m["files"], local_files_only=True)


def runtime_id() -> str:
    """Runtime identity of the claim extractor (engine build + platform). Colab writes its own download record."""
    rt = json.loads((PROJECT_ROOT / "outputs" / "logs" / "download_llama_cpp.json").read_text())["record"]
    return rt.get("runtime_id", f"llama.cpp-{rt['tag']}-win-cuda13.5")


def load_units(name, cfg, need_claims=True):
    from transformers import AutoTokenizer

    from hallucination_mg.pipeline import Tok, build_unit
    from hallucination_mg.segment.segmenter import Segmenter

    assets = load_assets()
    sample = pd.read_parquet(out_dir(name) / "sample.parquet")
    if not set(sample.split) <= ALLOWED:
        raise PermissionError("pilot sample contains non-permitted split")
    sources = pd.read_parquet(store_path(cfg, "data", "processed", "sources.parquet")).set_index("source_id")
    seg = Segmenter(cfg["segment"]["spacy_model"], cfg["segment"]["abbreviations"], cfg["segment"]["min_alpha_tokens"])
    tok = Tok(AutoTokenizer.from_pretrained(hf_path(cfg, assets, "v1")))
    ctx_cache: dict = {}
    units = []
    for _, row in sample.iterrows():
        src = sources.loc[row.source_id]
        question = src.question if isinstance(src.question, str) and src.question.strip() else None  # NaN -> None
        units.append(build_unit(row, {"context": src.context, "task": src.task, "question": question}, seg, tok,
                                cfg["evidence"], ctx_cache))
    if need_claims:
        from hallucination_mg.decompose.extractor import usable_claims

        ex = make_extractor(cfg, server=None)  # exact-key lookup: only the CURRENT configuration can match
        for u in units:
            texts = [s.text for s in u.sentences]
            u.claim_recs = [ex.cached(u.response, texts, i, u.question) for i in range(len(texts))]
            if any(r is None for r in u.claim_recs):
                raise RuntimeError(f"claims missing for {u.response_id} under the current configuration; run extract first")
            u.claims = [usable_claims(r) for r in u.claim_recs]
    return units, seg, tok


def make_extractor(cfg, server=None):
    """Single factory for the claim extractor (used by extraction, loading and G8) -> one configuration."""
    from hallucination_mg.decompose.extractor import ClaimCache, ClaimExtractor

    assets = load_assets()
    fname = assets["models"]["extractor_gguf"]["files"][0]
    dc = cfg["decompose"]
    # llama.cpp context size / KV precision are not in the key; non-default settings get their OWN cache directory
    sub = "v1" if (dc["n_ctx"], dc["cache_type_k"], dc["cache_type_v"]) == (4096, "f16", "f16") else \
        f"v1_ctx{dc['n_ctx']}_k{dc['cache_type_k']}_v{dc['cache_type_v']}"
    return ClaimExtractor(server, ClaimCache(store_path(cfg, "cache", "claims", sub)), dc,
                          assets["models"]["extractor_gguf"]["repo_id"] + "/" + fname,
                          assets["models"]["extractor_gguf"]["verify"][fname], runtime_id(), "seg_v1")


# --------------------------------------------------------------------------------------------
def cmd_sample(a, cfg):
    if a.split not in ALLOWED:
        raise PermissionError("only fit/dev/cal may be sampled in Stage 5")
    df = pd.read_parquet(store_path(cfg, "data", "processed", f"responses_{a.split}.parquet"))
    src = pd.read_parquet(store_path(cfg, "data", "processed", "sources.parquet"))[["source_id", "task"]]
    df = df.merge(src, on="source_id")
    df = df[df.quality.fillna("good") == "good"] if a.good_only else df
    rng = np.random.default_rng(a.seed)
    picks = []
    exclude = set()
    for other in a.exclude or []:
        exclude |= set(pd.read_parquet(out_dir(other) / "sample.parquet").response_id)
    if a.all:  # every response of the split (Stage 6 bulk runs; not used in Stage 5)
        sample = df[~df.response_id.isin(exclude)].reset_index(drop=True)
        sample["split"] = a.split
        atomic_write_parquet(out_dir(a.name) / "sample.parquet", sample)
        print(a.name, len(sample))
        return
    for task, g in sorted(df.groupby("task")):
        g = g[~g.response_id.isin(exclude)]
        one_per_source = g.iloc[rng.permutation(len(g))].drop_duplicates("source_id")  # <=1 response per source
        picks.append(one_per_source.head(a.per_task))
    sample = pd.concat(picks).reset_index(drop=True)
    sample["split"] = a.split
    atomic_write_parquet(out_dir(a.name) / "sample.parquet", sample)
    print(a.name, len(sample), sample.groupby("task").size().to_dict())


def cmd_extract(a, cfg):
    from hallucination_mg.decompose.extractor import ClaimCache, ClaimExtractor
    from hallucination_mg.decompose.llama_server import LlamaServer

    assets = load_assets()
    units, seg, tok = load_units(a.name, cfg, need_claims=False)
    rt = json.loads((PROJECT_ROOT / "outputs" / "logs" / "download_llama_cpp.json").read_text())["record"]
    gg = json.loads((PROJECT_ROOT / "outputs" / "logs" / "download_extractor_gguf.json").read_text())["record"]
    fname = assets["models"]["extractor_gguf"]["files"][0]
    model_file = gg["files"][fname]["path"]
    dc = cfg["decompose"]
    if a.n_ctx:
        dc["n_ctx"] = a.n_ctx
    if a.kv:
        dc["cache_type_k"] = dc["cache_type_v"] = a.kv
    od = out_dir(a.name)
    srv = LlamaServer(rt["llama_server"], model_file, dc["server_host"], dc["server_port"], dc["n_ctx"], dc["n_gpu_layers"],
                      dc["cache_type_k"], dc["cache_type_v"], log_path=od / "llama_server.log")
    ex = make_extractor(cfg, server=srv)
    with GpuPoller() as gp:
        t_load = srv.start()
        try:
            t0 = time.time()
            recs = []
            for k, u in enumerate(units):
                recs += ex.extract_response(u.response_id, u.response, [s.text for s in u.sentences], u.question)
                print(f"[{k+1}/{len(units)}] {u.response_id} n_sent={len(u.sentences)} elapsed={time.time()-t0:.0f}s", flush=True)
            wall = time.time() - t0
        finally:
            props = {}
            try:
                props = srv.props()
            except Exception:  # noqa: BLE001
                pass
            srv.stop()
    fresh = [r for r in recs if r.get("seconds", 0) > 0]
    toks_out = sum((r.get("n_tokens_out") or 0) for r in fresh)
    gen_s = sum(r["seconds"] for r in fresh)
    status = pd.Series([r["sentence_status"] for r in recs]).value_counts().to_dict()
    cstat = pd.Series([c["status"] for r in recs for c in r["claims"]]).value_counts().to_dict()
    n_claims = sum(len([c for c in r["claims"] if c["status"] in ("valid", "too_long", "copy_of_sentence", "novel_content")]) for r in recs)
    m = {"responses": len(units), "sentences": len(recs), "usable_claims": n_claims,
         "claims_per_sentence": n_claims / max(1, len(recs)), "sentence_status": status, "claim_status": cstat,
         "server_load_seconds": round(t_load, 1), "wall_seconds": round(wall, 1),
         "seconds_per_sentence_mean": float(np.mean([r["seconds"] for r in fresh])) if fresh else None,
         "seconds_per_sentence_p90": float(np.quantile([r["seconds"] for r in fresh], .9)) if fresh else None,
         "output_tokens_per_second": toks_out / gen_s if gen_s else None,
         "prompt_tokens_mean": float(np.mean([r["n_tokens_prompt"] or 0 for r in fresh])) if fresh else None,
         "gpu_mem_used_peak_mib(device-level, nvidia-smi)": gp.peak, "n_ctx": dc["n_ctx"], "kv_cache": dc["cache_type_k"],
         "server_props_excerpt": {k: props.get(k) for k in ("build_info", "total_slots", "model_path") if k in props},
         "fresh_sentences": len(fresh), "cached_sentences": len(recs) - len(fresh)}
    save_metrics(od / f"extract_metrics_ctx{dc['n_ctx']}_{dc['cache_type_k']}.json", m)
    print(json.dumps(m, indent=1))


def cmd_verify(a, cfg):
    import torch

    from hallucination_mg.pipeline import verification_pairs
    from hallucination_mg.verify.adapters import ADAPTER_VERSION, MiniCheckAdapter, NLIAdapter
    from hallucination_mg.verify.runner import ScoreCache, run_pairs

    assets = load_assets()
    units, seg, tok = load_units(a.name, cfg)
    vc = cfg["verify"][a.verifier]
    dtype = a.dtype or vc["dtype"]
    key = {"v1": "v1", "v2": "v2", "v1base": "v1_base_fallback"}[a.verifier]
    mpath = hf_path(cfg, assets, key)
    torch.cuda.reset_peak_memory_stats()
    free0, total = torch.cuda.mem_get_info()
    dev = a.device
    if a.verifier in ("v1", "v1base"):
        ad = NLIAdapter(mpath, dev, dtype, vc["max_length"])
        roles = ["R", "S", "C", "FAITH", "COV"]
    else:
        ad = MiniCheckAdapter(mpath, dev, dtype, vc["max_length"])
        roles = ["R", "S", "C"]
    load_alloc = torch.cuda.memory_allocated() / 2**20 if dev == "cuda" else 0
    meta = {"model": assets["models"][key]["repo_id"], "revision": assets["models"][key]["revision"], "dtype": dtype,
            "tokenizer_mode": "fast", "adapter_version": ADAPTER_VERSION["v1" if key != "v2" else "v2"],
            "n_out": 3 if key != "v2" else 1}
    cache = ScoreCache(store_path(cfg, "cache", f"scores_{a.verifier}_{dtype}_{dev}"), meta)
    pairs = []
    by_role = {r: 0 for r in roles}
    for u in units:
        pp = verification_pairs(u, tok, cfg["evidence"], include_quality=a.verifier != "v2")
        for r in roles:
            pairs += pp[r]
            by_role[r] += len(pp[r])
    long_bs = a.batch or (vc.get("batch_long") or vc.get("batch"))
    t0 = time.time()
    n_new = run_pairs(ad, cache, pairs, long_bs)
    if dev == "cuda":
        torch.cuda.synchronize()
    sec = time.time() - t0
    m = {"verifier": a.verifier, "dtype": dtype, "device": dev, "load_seconds": round(ad.load_seconds, 1),
         "cuda_free_before_mib": free0 // 2**20, "cuda_total_mib": total // 2**20,
         "weights_allocated_mib": round(load_alloc, 1),
         "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev == "cuda" else None,
         "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1) if dev == "cuda" else None,
         "pairs_total": len(pairs), "pairs_by_role": by_role, "pairs_scored_now": n_new, "seconds": round(sec, 1),
         "pairs_per_second": round(n_new / sec, 2) if n_new else None, "batch_size": long_bs,
         "truncated_pairs": getattr(ad, "truncated_pairs", None),
         "unk_rate": (ad.unk_tokens / ad.total_tokens) if getattr(ad, "total_tokens", 0) else None,
         "frozen_params_requiring_grad": sum(p.requires_grad for p in ad.model.parameters()),
         "process_peak_working_set_mib": round(getattr(__import__("psutil").Process().memory_info(), "peak_wset", 0) / 2**20, 1),
         "process_rss_mib_end": round(__import__("psutil").Process().memory_info().rss / 2**20, 1),
         "seconds_per_pair": round(sec / n_new, 4) if n_new else None}
    save_metrics(out_dir(a.name) / f"verify_{a.verifier}_{dtype}_{dev}.json", m)
    print(json.dumps(m, indent=1))


def cmd_features(a, cfg):
    import spacy

    from hallucination_mg.features.disagreement import SENT_D, SENT_Q, SENT_QD, SENT_RAW, model_feature_names
    from hallucination_mg.pipeline import unit_features
    from hallucination_mg.verify.adapters import ADAPTER_VERSION
    from hallucination_mg.verify.runner import ScoreCache

    assets = load_assets()
    units, seg, tok = load_units(a.name, cfg)
    sample = pd.read_parquet(out_dir(a.name) / "sample.parquet").set_index("response_id")
    meta1 = {"model": assets["models"]["v1"]["repo_id"], "revision": assets["models"]["v1"]["revision"], "dtype": a.v1_dtype,
             "tokenizer_mode": "fast", "adapter_version": ADAPTER_VERSION["v1"], "n_out": 3}
    c1 = ScoreCache(store_path(cfg, "cache", f"scores_v1_{a.v1_dtype}_cuda"), meta1)
    nlp = spacy.load(cfg["segment"]["spacy_model"], exclude=["ner"])
    rows, sent_rows = [], []
    t0 = time.time()
    for u in units:
        f, S, g = unit_features(u, tok, cfg["evidence"], nlp, c1.lookup, has_x=True)
        shuffle_seed = int(sha256_text("B-shuf", u.response_id)[:8], 16)  # stable per response (not Python hash())
        fs, _, _ = unit_features(u, tok, cfg["evidence"], nlp, c1.lookup, has_x=True, shuffle_seed=shuffle_seed)
        row = {"response_id": u.response_id, "source_id": u.source_id, "task": u.task,
               "split": sample.loc[u.response_id, "split"], "y": int(sample.loc[u.response_id, "y_response"]),
               "n_sentences": len(u.sentences), "n_claims": int(sum(len(c) for c in u.claims))}
        row.update(f)
        row.update({f"shuf__{k}": fs[k] for k in model_feature_names("B") if k in fs})
        rows.append(row)
        for i in range(len(S)):
            sent_rows.append({"response_id": u.response_id, "sent_idx": i,
                              **dict(zip(SENT_RAW + SENT_D + SENT_Q + SENT_QD, S[i].tolist())),
                              **{f"g_{j}": float(v) for j, v in enumerate(g)}})
    df, sdf = pd.DataFrame(rows), pd.DataFrame(sent_rows)
    sec = time.time() - t0
    feat_dir = store_path(cfg, "cache", "features", "pilot_" + a.name + ("" if a.v1_dtype == "bf16" else f"_v1{a.v1_dtype}"))
    atomic_write_parquet(feat_dir / "pooled_v1.parquet", df)
    atomic_write_parquet(feat_dir / "per_sentence_v1.parquet", sdf)
    names = model_feature_names("C")
    X = df[names].to_numpy(float)
    m = {"responses": len(df), "seconds": round(sec, 2), "features_C": len(names),
         "nan_share_by_feature": {k: float(v) for k, v in df[names].isna().mean().items() if v > 0},
         "inf_count": int(np.isinf(X).sum()),
         "prob_feature_range_ok": bool(((df[[c for c in names if c.startswith(("r_", "s_", "c_")) and c != "r_trunc"]]
                                         .stack().between(0, 1)).all())),
         "cache_bytes": sum(p.stat().st_size for p in feat_dir.glob("*.parquet"))}
    m["v1_dtype"] = a.v1_dtype
    save_metrics(out_dir(a.name) / f"features_metrics_v1{a.v1_dtype}.json", m)
    print(json.dumps(m, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--name", required=True)
    s.add_argument("--split", required=True)
    s.add_argument("--per-task", type=int, default=10)
    s.add_argument("--seed", type=int, default=20261217)
    s.add_argument("--good-only", action="store_true")
    s.add_argument("--exclude", nargs="*")
    s.add_argument("--all", action="store_true", help="take ALL responses of the split (Stage 6 only)")
    e = sub.add_parser("extract")
    e.add_argument("--name", required=True)
    e.add_argument("--n-ctx", type=int)
    e.add_argument("--kv")
    v = sub.add_parser("verify")
    v.add_argument("--name", required=True)
    v.add_argument("--verifier", choices=["v1", "v2", "v1base"], required=True)
    v.add_argument("--dtype", choices=["bf16", "fp32"])
    v.add_argument("--device", default="cuda")
    v.add_argument("--batch", type=int)
    f = sub.add_parser("features")
    f.add_argument("--name", required=True)
    f.add_argument("--v1-dtype", choices=["bf16", "fp32"], default="fp32")  # G10a fallback
    a = ap.parse_args()
    cfg = load_config()
    {"sample": cmd_sample, "extract": cmd_extract, "verify": cmd_verify, "features": cmd_features}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
