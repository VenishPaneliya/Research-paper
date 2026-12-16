"""RAGTruth loader with a TEST-LABEL GUARD.

Official test labels are removed at load time. They can only be read through
``hallucination_mg.evaluation.test_lock.load_test_labels`` which refuses to run until the
pre-registration freeze conditions hold (Stage 3 SAP; Stage 4 reproducibility plan).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .linearize import linearize


class TestLabelAccessError(RuntimeError):
    """Raised when code tries to read official test labels outside the locked scorer."""


def load_sources(raw_dir: str | Path) -> pd.DataFrame:
    rows = []
    with open(Path(raw_dir) / "source_info.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            ctx, q = linearize(o["source_info"], o["task_type"])
            rows.append({
                "source_id": str(o["source_id"]), "task": o["task_type"], "source": o.get("source"),
                "prompt": o.get("prompt"), "question": q, "context": ctx,
                "source_info_json": json.dumps(o["source_info"], ensure_ascii=False, sort_keys=True),
            })
    return pd.DataFrame(rows)


def load_responses(raw_dir: str | Path, *, _allow_test_labels: bool = False) -> pd.DataFrame:
    """Load responses. Test rows get ``labels=None`` and ``labels_sealed=True``."""
    rows = []
    with open(Path(raw_dir) / "response.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            is_test = o["split"] == "test"
            sealed = is_test and not _allow_test_labels
            rows.append({
                "response_id": str(o["id"]), "source_id": str(o["source_id"]), "model": o["model"],
                "temperature": o.get("temperature"), "official_split": o["split"], "quality": o.get("quality"),
                "response": o["response"],
                "labels": None if sealed else json.dumps(o.get("labels", []), ensure_ascii=False),
                "labels_sealed": sealed,
            })
    df = pd.DataFrame(rows)
    return df


def assert_no_test_labels(df: pd.DataFrame) -> None:
    if "official_split" in df and (df.loc[df.official_split == "test", "labels"].notna()).any():
        raise TestLabelAccessError("Official test labels present in a non-locked data frame.")
