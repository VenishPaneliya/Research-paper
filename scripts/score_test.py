"""Official TEST scoring entry point -- LOCKED until Stage 6 pre-registration (see
src/hallucination_mg/evaluation/test_lock.py). In Stage 5 this script must refuse to run.

  python scripts/score_test.py --predictions <file>     (Stage 6 only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hallucination_mg.config import load_config, store_path  # noqa: E402
from hallucination_mg.evaluation.test_lock import TestLockError, check_lock  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=False)
    ap.add_argument("--allow-post-hoc", action="store_true")
    a = ap.parse_args()
    try:
        check_lock(a.allow_post_hoc)
    except TestLockError as e:
        print(f"REFUSED: {e}")
        sys.exit(3)
    raise SystemExit("Lock open, but Stage 6 scoring is not implemented in Stage 5 by design.")


if __name__ == "__main__":
    load_config()
    _ = store_path
    main()
