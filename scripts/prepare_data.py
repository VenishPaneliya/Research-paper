"""Alg. 1: verify raw files, linearize contexts, build the grouped 70/15/15 split of official TRAIN sources,
check near-duplicates (train<->test uses CONTEXT TEXT ONLY, never test labels), and write processed tables.

Outputs
  <store>/data/processed/sources.parquet
  <store>/data/processed/responses_{fit,dev,cal}.parquet   (labels included; derived labels flagged)
  <store>/data/processed/responses_test.parquet             (NO labels: sealed)
  data/splits/ragtruth_splits_v1.csv (+ .sha256)            (in repo; small)
  outputs/gates/G7_data_integrity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.data.labels import parse_spans, response_label  # noqa: E402
from hallucination_mg.data.ragtruth import assert_no_test_labels, load_responses, load_sources  # noqa: E402
from hallucination_mg.data.splits import assert_no_leakage, build_splits, cross_near_duplicates  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json, atomic_write_parquet, git_blob_sha1, sha256_file  # noqa: E402


def main():
    cfg, assets = load_config(), load_assets()
    raw = store_path(cfg, "data", "raw", "ragtruth")
    integrity = {}
    for name, meta in assets["dataset"]["ragtruth"]["files"].items():
        blob = git_blob_sha1(raw / name)
        integrity[name] = {"git_blob_sha1": blob, "expected": meta["git_blob_sha1"], "ok": blob == meta["git_blob_sha1"],
                           "sha256": sha256_file(raw / name)}
        if not integrity[name]["ok"]:
            raise SystemExit(f"raw file integrity failure: {name}")
    sources = load_sources(raw)
    resp = load_responses(raw)  # test labels sealed here
    assert_no_test_labels(resp)
    train_ids = set(resp.loc[resp.official_split == "train", "source_id"])
    test_ids = set(resp.loc[resp.official_split == "test", "source_id"])
    dc = cfg["data"]
    manifest = build_splits(sources, train_ids, dc["split_seed"], dc["ratios"], dc["minhash"])
    assert_no_leakage(manifest)
    nd_pairs = manifest.attrs.get("near_duplicate_pairs", [])
    src_ctx = dict(zip(sources.source_id, sources.context))
    cross = cross_near_duplicates({i: src_ctx[i] for i in train_ids}, {j: src_ctx[j] for j in test_ids},
                                  dc["minhash"]["shingle"], dc["minhash"]["num_perm"], dc["minhash"]["threshold"])
    # write manifest (repo) + hash
    mpath = PROJECT_ROOT / "data" / "splits" / "ragtruth_splits_v1.csv"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(mpath, index=False, lineterminator="\n")
    msha = sha256_file(mpath)
    (mpath.with_suffix(".csv.sha256")).write_text(msha + "\n", encoding="utf-8")
    # processed tables
    proc = store_path(cfg, "data", "processed")
    atomic_write_parquet(proc / "sources.parquet", sources)
    split_of = dict(zip(manifest.source_id, manifest.split))
    tr = resp[resp.official_split == "train"].copy()
    tr["split"] = tr.source_id.map(split_of)
    conv = dc["label_convention"]
    tr["y_response"] = [response_label(parse_spans(l, conv)) for l in tr.labels]
    tr["y_response_alt"] = [response_label(parse_spans(l, "exclude_implicit_true")) for l in tr.labels]
    tr["label_provenance"] = "human_spans(RAGTruth); response label = any span (rule-derived)"
    counts = {}
    for s in ("fit", "dev", "cal"):
        part = tr[tr.split == s].reset_index(drop=True)
        atomic_write_parquet(proc / f"responses_{s}.parquet", part)
        counts[s] = {"sources": int(part.source_id.nunique()), "responses": int(len(part)),
                     "hallucinated": int(part.y_response.sum()), "prevalence": round(float(part.y_response.mean()), 4),
                     "by_task": part.merge(sources[["source_id", "task"]], on="source_id").groupby("task").size().to_dict()}
    te = resp[resp.official_split == "test"].drop(columns=["labels"]).reset_index(drop=True)
    atomic_write_parquet(proc / "responses_test.parquet", te)
    report = {
        "gate": "G7", "raw_integrity": integrity, "split_manifest": str(mpath), "split_manifest_sha256": msha,
        "split_seed": dc["split_seed"], "official_train_sources": len(train_ids), "official_test_sources": len(test_ids),
        "official_train_responses": int((resp.official_split == "train").sum()),
        "official_test_responses_rowcount_only": int(len(te)),
        "near_duplicate_pairs_within_train": len(nd_pairs), "near_duplicate_groups_multi": int((manifest.groupby("group_id").size() > 1).sum()),
        "near_duplicate_pairs_train_test": len(cross), "train_test_pairs_sample": cross[:10],
        "split_counts": counts, "test_labels_present_in_processed": False,
        "note": "Test label counts were NOT recomputed in Stage 5 (labels sealed); the test file identity is verified by git blob sha1.",
    }
    atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / "G7_data_integrity.json", report)
    print(json.dumps({k: report[k] for k in ("split_counts", "near_duplicate_pairs_within_train",
                                             "near_duplicate_pairs_train_test", "split_manifest_sha256")}, indent=1))


if __name__ == "__main__":
    main()
