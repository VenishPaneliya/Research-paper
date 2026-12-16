"""Synthetic tests: fusion parameter counts, forward/backward, training smoke, calibration, metrics,
bootstrap, Holm, rules, quality lexicon, test-lock, caches."""
import json

import numpy as np
import pytest
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from hallucination_mg.calibration.calibrate import (IsotonicCalibrator, PlattCalibrator, TemperatureCalibrator,
                                                    choose_threshold, load, save)
from hallucination_mg.evaluation.bootstrap import cluster_bootstrap_indices, holm, outcome_category, paired_diff
from hallucination_mg.evaluation.metrics import all_metrics, brier, ece, nll
from hallucination_mg.fusion.models import (GatedFusion, MLPFusion, SetFusion, matched_set_width, matched_width,
                                            param_count)
from hallucination_mg.fusion.rules import RULES

APPROVED_MLP = {30: (73, 2337), 34: (65, 2341), 49: (46, 2347), 44: (51, 2347), 71: (32, 2337)}
APPROVED_X4 = {30: 9345, 34: 9361, 49: 9334, 44: 9339, 71: 9345}
APPROVED_SET = {(9, 5): (41, 541), (16, 10): (26, 533), (18, 5): (24, 536), (29, 10): (16, 541)}


@pytest.mark.parametrize("F", sorted(APPROVED_MLP))
def test_mlp_param_counts(F):
    H, P = APPROVED_MLP[F]
    assert matched_width(F) == H
    assert param_count(MLPFusion(F, H)) == P
    assert param_count(MLPFusion(F, matched_width(F, 4 * 2337))) == APPROVED_X4[F]


@pytest.mark.parametrize("ds,dg", sorted(APPROVED_SET))
def test_set_param_counts(ds, dg):
    H, P = APPROVED_SET[(ds, dg)]
    assert matched_set_width(ds, dg) == H
    assert param_count(SetFusion(ds, dg, H)) == P


def test_gated_and_max_param_counts():
    assert param_count(GatedFusion()) == 16
    assert max(APPROVED_X4.values()) == 9361  # largest approved control < 10k


def test_forward_backward_and_update():
    torch.manual_seed(0)
    m = MLPFusion(71, 32, 0.1)
    x, y = torch.randn(16, 71), torch.randint(0, 2, (16,)).float()
    before = [p.clone() for p in m.parameters()]
    loss = torch.nn.BCEWithLogitsLoss()(m(x), y)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    torch.optim.AdamW(m.parameters(), lr=1e-2).step()
    assert any(not torch.equal(a, b) for a, b in zip(before, m.parameters()))
    s = SetFusion(29, 10, 16)
    U, M, G = torch.randn(4, 6, 29), torch.ones(4, 6, dtype=torch.bool), torch.randn(4, 10)
    M[0, 3:] = False
    z, t = s(U, M, G)
    assert z.shape == (4,) and t.shape == (4, 6) and torch.isfinite(z).all()
    z.sum().backward()


def test_training_smoke_and_checkpoint(tmp_path):
    from hallucination_mg.training.train import Standardizer, load_mlp_checkpoint, save_checkpoint, train_lr, train_mlp
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 30))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = (np.nan_to_num(X[:, 0]) + rng.normal(scale=1, size=400) > 0).astype(np.float32)
    st = Standardizer.fit(X[:300])
    Xf, Xd = st.transform(X[:300]), st.transform(X[300:])
    m, info = train_mlp(Xf, y[:300], Xd, y[300:], H=73, lr=3e-3, wd=1e-4, dropout=0.0, seed=0, max_epochs=40, patience=5)
    assert info["params"] == 2337 and np.isfinite(info["best_dev_nll"])
    save_checkpoint(m, {"F": 30, "H": 73}, tmp_path / "m")
    m2 = load_mlp_checkpoint(tmp_path / "m")
    xt = torch.tensor(Xd)
    assert torch.allclose(m(xt), m2(xt))
    m3, _ = train_mlp(Xf, y[:300], Xd, y[300:], H=73, lr=3e-3, wd=1e-4, dropout=0.0, seed=0, max_epochs=40, patience=5)
    assert torch.equal(m(xt), m3(xt))  # deterministic
    lr = train_lr(Xf, y[:300], C=1.0)
    assert lr.coef_.shape == (1, 30)


def test_calibration():
    rng = np.random.default_rng(1)
    z = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(2.0 * z - 0.5)))).astype(float)
    c = PlattCalibrator().fit(z, y, split="cal")
    assert c.a == pytest.approx(2.0, abs=0.15) and c.b == pytest.approx(-0.5, abs=0.15)
    p = c.transform(z)
    assert np.all((p >= 0) & (p <= 1))
    with pytest.raises(PermissionError):
        PlattCalibrator().fit(z, y, split="dev")
    t = TemperatureCalibrator().fit(z, y)
    assert 0.05 <= t.T <= 20
    iso = IsotonicCalibrator().fit(z, y)
    assert np.all(np.diff(iso.transform(np.sort(z))) >= -1e-12)
    assert brier(c.transform(z), y) <= brier(1 / (1 + np.exp(-z)), y)


def test_calibration_save_load(tmp_path):
    c = PlattCalibrator()
    c.a, c.b = 1.7, -0.3
    save(c, tmp_path / "c.json")
    c2 = load(tmp_path / "c.json")
    assert (c2.a, c2.b) == (1.7, -0.3)
    assert choose_threshold([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) <= 0.8


def test_metrics_against_sklearn():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    m = all_metrics(p, y)
    assert m["auprc"] == pytest.approx(average_precision_score(y, p))
    assert m["auroc"] == pytest.approx(roc_auc_score(y, p))
    assert ece(np.full(100, 0.3), np.r_[np.ones(30), np.zeros(70)]) == pytest.approx(0.0, abs=1e-12)
    assert ece(np.full(100, 0.9), np.zeros(100), scheme="width") == pytest.approx(0.9)
    assert nll([0.5, 0.5], [0, 1]) == pytest.approx(np.log(2))


def test_bootstrap_and_holm():
    ids = np.repeat(np.arange(50), 6)
    idx1 = cluster_bootstrap_indices(ids, 50, seed=3)
    idx2 = cluster_bootstrap_indices(ids, 50, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(idx1, idx2))
    assert all(len(i) == 300 for i in idx1)
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    pa = y * 0.6 + rng.random(300) * 0.4
    pb = rng.random(300)
    res = paired_diff(lambda p, yy: average_precision_score(yy, p), pa, pb, y, idx1)
    assert res["delta"] > 0 and res["p_one_sided"] < 0.05
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert outcome_category(np.full(1000, 0.05), 0.02, 0.0125) == "Supported"
    assert outcome_category(np.random.default_rng(0).normal(0, 0.001, 1000), 0.02, 0.0125) == "Practically equivalent"


def test_rules_ranges():
    r = (0.7, 0.2, 0.1, 0.4, 0)
    P = np.array([[0.9, 0.05, 0.05, 0.3], [0.4, 0.5, 0.1, 0.8]])
    Q = [np.array([[0.95, 0.02, 0.03, 0.2]]), np.array([[0.1, 0.8, 0.1, 0.5], [0.9, 0.05, 0.05, 0.3]])]
    for name, f in RULES.items():
        v = f(r, P, Q)
        assert 0.0 <= v <= 1.0, name
    assert RULES["halldetect_fed"](r, P, Q) == 1.0  # a contradicted claim forces 1


def test_quality_lexicon():
    import spacy
    from hallucination_mg.features.quality import lexical, numbers, qualifiers, unresolved_reference
    nlp = spacy.load("en_core_web_sm", exclude=["ner"])
    assert numbers("It has 1,400 stores since 2011 and three cafes in March") >= {"1400", "2011", "3", "march"}
    assert numbers("runs 41 stores") != numbers("runs 14 stores")              # changed number
    assert qualifiers(nlp("The firm may not open in Lisbon")) == {"may", "not"}
    assert qualifiers(nlp("The firm will open in Lisbon")) == {"will"}          # lost modality / negation
    assert unresolved_reference(nlp("He resigned in 2019.")) == 1
    assert unresolved_reference(nlp("Maria Costa resigned in 2019.")) == 0
    assert "NEG" in lexical(nlp("The store did not close."))
    assert "banker" not in lexical(nlp("Maria Costa founded the bakery."))      # omitted fact detectable
    assert "costa" in lexical(nlp("Maria Costa founded the bakery."))


def test_test_label_seal_and_lock(tmp_path):
    from hallucination_mg.data.ragtruth import TestLabelAccessError, assert_no_test_labels, load_responses
    from hallucination_mg.evaluation import test_lock
    raw = tmp_path
    (raw / "response.jsonl").write_text("\n".join(json.dumps(o) for o in [
        {"id": "1", "source_id": "a", "model": "m", "split": "train", "response": "x", "labels": [{"start": 0, "end": 1}]},
        {"id": "2", "source_id": "b", "model": "m", "split": "test", "response": "y", "labels": [{"start": 0, "end": 1}]}]),
        encoding="utf-8")
    df = load_responses(raw)
    assert df.loc[df.official_split == "test", "labels"].isna().all() and df.labels_sealed.sum() == 1
    assert_no_test_labels(df)
    leaked = load_responses(raw, _allow_test_labels=True)
    with pytest.raises(TestLabelAccessError):
        assert_no_test_labels(leaked)
    assert not test_lock.PREREG.exists(), "Stage 5 must not create PREREGISTRATION.md"
    with pytest.raises(test_lock.TestLockError):
        test_lock.load_test_labels(raw)


def test_score_cache_resume(tmp_path):
    from hallucination_mg.verify.runner import ScoreCache, run_pairs
    meta = {"model": "m", "revision": "r", "dtype": "bf16", "tokenizer_mode": "fast", "adapter_version": "v", "n_out": 3}

    class Fake:
        calls = 0

        def score(self, prem, hyp, bs):
            Fake.calls += len(prem)
            return np.tile([0.5, 0.3, 0.2], (len(prem), 1)).astype(np.float32)

    c = ScoreCache(tmp_path, meta)
    pairs = [("p1", "h1"), ("p2", "h2"), ("p1", "h1")]
    assert run_pairs(Fake(), c, pairs, 2) == 2
    c2 = ScoreCache(tmp_path, meta)  # resume from disk
    assert run_pairs(Fake(), c2, pairs + [("p3", "h3")], 2) == 1 and Fake.calls == 3
    assert np.allclose(c2.lookup("p2", "h2"), [0.5, 0.3, 0.2])
    with pytest.raises(RuntimeError):
        ScoreCache(tmp_path, {**meta, "dtype": "fp32"})


def test_claim_extractor_with_fake_server(tmp_path):
    import requests
    from hallucination_mg.decompose.extractor import ClaimCache, ClaimExtractor, usable_claims
    cfg = {"temperature": 0.0, "repeat_penalty": 1.05, "max_tokens": 64, "seed": 0, "timeout_s": 5, "max_retries": 1,
           "window_before": 3, "window_after": 1, "lead_if_more_than": 5, "max_claim_words": 60}

    class FakeServer:
        def __init__(self, outputs):
            self.outputs, self.n = list(outputs), 0

        def complete(self, prompt, **kw):
            self.n += 1
            o = self.outputs.pop(0)
            if o == "TIMEOUT":
                raise requests.Timeout()
            return {"content": o, "tokens_evaluated": 10, "tokens_predicted": 5, "stopped_limit": False}

    sents = ["Greenfield Bakery runs 14 stores.", "It is great."]
    srv = FakeServer(["- Greenfield Bakery runs 14 stores.\n", "No verifiable claim."])
    ex = ClaimExtractor(srv, ClaimCache(tmp_path), cfg, "m", "sha", "fake", "seg_v1")
    recs = ex.extract_response("r1", " ".join(sents), sents, None)
    assert [r["sentence_status"] for r in recs] == ["ok", "no_claim"]
    assert usable_claims(recs[0]) == ["Greenfield Bakery runs 14 stores."]
    ex2 = ClaimExtractor(FakeServer([]), ClaimCache(tmp_path), cfg, "m", "sha", "fake", "seg_v1")
    assert ex2.extract_response("r1", " ".join(sents), sents, None)[0]["claims"] == recs[0]["claims"]  # cache hit
    srv3 = FakeServer(["garbage", "still garbage"])
    r3 = ClaimExtractor(srv3, ClaimCache(tmp_path / "b"), cfg, "m", "sha", "fake", "seg_v1").extract_sentence("r2", "x", ["Zed is a city."], 0, None)
    assert r3["sentence_status"] == "extraction_failed" and r3["attempts"] == 2 and srv3.n == 2
    srv4 = FakeServer(["TIMEOUT", "TIMEOUT"])
    r4 = ClaimExtractor(srv4, ClaimCache(tmp_path / "c"), cfg, "m", "sha", "fake", "seg_v1").extract_sentence("r3", "x", ["Zed is a city."], 0, None)
    assert r4["sentence_status"] == "timeout"
    ex5 = ClaimExtractor(FakeServer([]), ClaimCache(tmp_path), cfg, "m", "OTHER_MODEL", "fake", "seg_v1")
    with pytest.raises(IndexError):  # different model hash -> cache miss -> would call server
        ex5.extract_sentence("r1", " ".join(sents), sents, 0, None)
    ex6 = ClaimExtractor(FakeServer([]), ClaimCache(tmp_path), cfg, "m", "sha", "colab-T4", "seg_v1")
    with pytest.raises(IndexError):  # different runtime -> cache miss (local/Colab never mix)
        ex6.extract_sentence("r1", " ".join(sents), sents, 0, None)
