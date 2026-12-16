"""G6 (part): span->sentence projection invariant on a PERMITTED split (default: dev).

Checks Y_R == max_i Y_s for >= 99.5% of responses, segmentation offset invariants, sentence-boundary-crossing
spans, unmatched spans, sentence-count statistics. Writes outputs/gates/G6_projection_<split>.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_config, store_path  # noqa: E402
from hallucination_mg.data.labels import parse_spans, project_spans, response_label, unmatched_spans  # noqa: E402
from hallucination_mg.segment.segmenter import Segmenter, check_invariants  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["fit", "dev", "cal"])
    a = ap.parse_args()
    cfg = load_config()
    df = pd.read_parquet(store_path(cfg, "data", "processed", f"responses_{a.split}.parquet"))
    seg = Segmenter(cfg["segment"]["spacy_model"], cfg["segment"]["abbreviations"], cfg["segment"]["min_alpha_tokens"])
    t0 = time.time()
    ok = viol = crossing = unmatched = total_spans = inv_fail = 0
    n_sent, examples = [], []
    for _, r in df.iterrows():
        sents = seg.split(r.response)
        try:
            check_invariants(r.response, sents)
        except AssertionError:
            inv_fail += 1
        spans = parse_spans(r.labels, cfg["data"]["label_convention"])
        b = [(s.start, s.end) for s in sents]
        ys = project_spans(spans, b)
        yr = response_label(spans)
        n_sent.append(len(sents))
        total_spans += len(spans)
        unmatched += unmatched_spans(spans, b)
        crossing += sum(1 for sp in spans if sum(sp["start"] < e and sp["end"] > s for s, e in b) > 1)
        if (max(ys) if ys else 0) == yr:
            ok += 1
        else:
            viol += 1
            if len(examples) < 5:
                examples.append({"response_id": r.response_id, "y_r": yr, "n_sent": len(sents)})
    res = {"gate": "G6-projection", "split": a.split, "responses": len(df), "consistent": ok, "violations": viol,
           "consistency_rate": ok / len(df), "pass_threshold": 0.995, "pass": ok / len(df) >= 0.995,
           "segmentation_invariant_failures": inv_fail, "spans_total": total_spans,
           "spans_crossing_sentence_boundary": crossing, "spans_unmatched": unmatched,
           "sentences_per_response": {"mean": float(np.mean(n_sent)), "median": float(np.median(n_sent)),
                                      "p90": float(np.quantile(n_sent, .9)), "max": int(max(n_sent)),
                                      "share_over_64": float(np.mean(np.array(n_sent) > 64))},
           "violation_examples": examples, "seconds": round(time.time() - t0, 1)}
    atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / f"G6_projection_{a.split}.json", res)
    print(res)


if __name__ == "__main__":
    main()
