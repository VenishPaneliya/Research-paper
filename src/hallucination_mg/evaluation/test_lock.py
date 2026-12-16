"""Official-test evaluation LOCK (Stage 3 SAP §1/§10; Stage 4 reproducibility plan §4).

The official RAGTruth test labels can only be read through ``load_test_labels``. It refuses unless:
  1. PREREGISTRATION.md exists at the project root,
  2. it declares `sap_sha256:` equal to the current sha256 of docs/statistical_analysis_plan.md,
  3. it declares `configs_sha256:` equal to the current combined hash of configs/*.yaml,
  4. it contains the line `STAGE6_TEST_SCORING_AUTHORIZED: yes`,
  5. no previous scoring record exists in outputs/test_scoring/ (otherwise a run is labelled post-hoc
     and requires allow_post_hoc=True).
Stage 5 never creates PREREGISTRATION.md; the lock therefore stays closed.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..config import CONFIG_DIR, PROJECT_ROOT
from ..utils.io import sha256_file, sha256_text

PREREG = PROJECT_ROOT / "PREREGISTRATION.md"
SAP = PROJECT_ROOT / "docs" / "statistical_analysis_plan.md"
SCORING_DIR = PROJECT_ROOT / "outputs" / "test_scoring"


class TestLockError(PermissionError):
    pass


def configs_sha() -> str:
    files = sorted(CONFIG_DIR.glob("*.yaml"))
    return sha256_text(*[f.name + sha256_file(f) for f in files])


def check_lock(allow_post_hoc: bool = False) -> None:
    if not PREREG.exists():
        raise TestLockError("PREREGISTRATION.md not found: official test evaluation is locked.")
    txt = PREREG.read_text(encoding="utf-8")

    def field(name):
        m = re.search(rf"^{name}:\s*([0-9a-f]{{64}})\s*$", txt, re.M)
        return m.group(1) if m else None

    if field("sap_sha256") != sha256_file(SAP):
        raise TestLockError("SAP changed since pre-registration (sap_sha256 mismatch).")
    if field("configs_sha256") != configs_sha():
        raise TestLockError("configs changed since pre-registration (configs_sha256 mismatch).")
    if not re.search(r"^STAGE6_TEST_SCORING_AUTHORIZED:\s*yes\s*$", txt, re.M):
        raise TestLockError("Test scoring not authorized in PREREGISTRATION.md.")
    if SCORING_DIR.exists() and any(SCORING_DIR.iterdir()) and not allow_post_hoc:
        raise TestLockError("A test scoring record already exists; re-runs must be labelled post-hoc.")


def load_test_labels(raw_dir, allow_post_hoc: bool = False):
    check_lock(allow_post_hoc)
    from ..data.ragtruth import load_responses

    df = load_responses(raw_dir, _allow_test_labels=True)
    return df[df.official_split == "test"].reset_index(drop=True)
