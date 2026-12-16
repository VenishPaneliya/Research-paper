"""Audit the real claim cache: versions present, and proof that loaded pilot claims come only from the current
configuration (exact-key lookup). Writes outputs/gates/cache_audit.json."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hallucination_mg.config import PROJECT_ROOT, load_config, store_path  # noqa: E402
from hallucination_mg.decompose import prompt as P  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json, read_jsonl  # noqa: E402
from run_pilot import load_units, runtime_id  # noqa: E402


def main(names):
    cfg = load_config()
    recs = read_jsonl(store_path(cfg, "cache", "claims", "v1", "claims.jsonl"))
    by_cfg = collections.Counter((r["decode"].get("grammar"), r["runtime"], r["prompt_version"]) for r in recs)
    v1_keys = {r["key"] for r in recs if r["decode"].get("grammar") != P.GRAMMAR_VERSION}
    out = {"total_records": len(recs), "records_by_(grammar,runtime,prompt)": {" | ".join(map(str, k)): v for k, v in by_cfg.items()},
           "current_grammar": P.GRAMMAR_VERSION, "current_runtime": runtime_id(), "pilots": {}}
    for n in names:
        units, _, _ = load_units(n, cfg)
        loaded = [r for u in units for r in u.claim_recs]
        out["pilots"][n] = {"sentences_loaded": len(loaded),
                            "all_grammar_current": all(r["decode"]["grammar"] == P.GRAMMAR_VERSION for r in loaded),
                            "all_runtime_current": all(r["runtime"] == runtime_id() for r in loaded),
                            "any_stale_key_loaded": any(r["key"] in v1_keys for r in loaded),
                            "statuses": dict(collections.Counter(r["sentence_status"] for r in loaded))}
    out["pass"] = all(p["all_grammar_current"] and p["all_runtime_current"] and not p["any_stale_key_loaded"]
                      for p in out["pilots"].values())
    atomic_write_json(PROJECT_ROOT / "outputs" / "gates" / "cache_audit.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["devpilot", "fitpilot"])
