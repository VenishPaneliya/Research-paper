"""INTEGRATION tests on small samples of PERMITTED real data (official RAGTruth TRAIN only).
Skipped automatically if the processed store is not present."""
import json
from pathlib import Path

import pandas as pd
import pytest

from hallucination_mg.config import load_config, store_path

cfg = load_config()
PROC = store_path(cfg, "data", "processed")
pytestmark = [pytest.mark.realdata,
              pytest.mark.skipif(not (PROC / "responses_fit.parquet").exists(), reason="processed data not prepared")]


def test_d2t_linearization_preserves_every_value_on_train_sources():
    from hallucination_mg.data.linearize import linearize_d2t, scalar_values
    src = pd.read_parquet(PROC / "sources.parquet")
    fit_ids = set(pd.read_parquet(PROC / "responses_fit.parquet").source_id)
    d2t = src[(src.task == "Data2txt") & src.source_id.isin(fit_ids)].head(100)
    assert len(d2t) == 100
    for js in d2t.source_info_json:
        info = json.loads(js)
        text = linearize_d2t(info)
        for v in scalar_values(info):
            assert v in text, v
        for k, v in (info.get("attributes") or {}).items():
            if v is None:
                assert f"{k}: not provided" in text      # missing value never becomes a negative assertion
            elif v is False:
                assert f"{k}: no" in text


def test_segmentation_invariants_on_fit_sample():
    from hallucination_mg.segment.segmenter import Segmenter, check_invariants
    seg = Segmenter(cfg["segment"]["spacy_model"], cfg["segment"]["abbreviations"], cfg["segment"]["min_alpha_tokens"])
    fit = pd.read_parquet(PROC / "responses_fit.parquet").sample(200, random_state=0)
    for t in fit.response:
        check_invariants(t, seg.split(t))


def test_processed_test_split_has_no_labels():
    te = pd.read_parquet(PROC / "responses_test.parquet")
    assert "labels" not in te.columns and "y_response" not in te.columns
    assert te.labels_sealed.all()


def test_split_manifest_matches_hash():
    from hallucination_mg.config import PROJECT_ROOT
    from hallucination_mg.utils.io import sha256_file
    m = PROJECT_ROOT / "data" / "splits" / "ragtruth_splits_v1.csv"
    assert sha256_file(m) == (m.with_suffix(".csv.sha256")).read_text().strip()
    df = pd.read_csv(m)
    assert df.groupby("group_id").split.nunique().max() == 1


def test_annotation_validator(tmp_path):
    from hallucination_mg.annotation.export import krippendorff_alpha_nominal, validate_annotations
    p = tmp_path / "a.csv"
    pd.DataFrame([{"item_id": "x", "claim_idx": 0, "sentence_label": "SUPPORTED", "claim_label": "WRONG",
                   "claim_action": "keep", "decomp_codes": "D1_omission;D9_bad"}]).to_csv(p, index=False)
    probs = validate_annotations(p)
    assert any("claim_label" in s for s in probs) and any("D9_bad" in s for s in probs)
    assert krippendorff_alpha_nominal(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert krippendorff_alpha_nominal(list("abab"), list("baba")) < 0
