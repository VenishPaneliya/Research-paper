"""Synthetic fixture test: reproduce the Stage 4 worked examples (docs/worked_examples.md).

The verifier scores are HYPOTHETICAL inputs from docs/notes/stage4_worked_examples_calc.py; the expected
values were printed by that independent script. This checks the implementation of Eqs. 11, 17-24.
Score order in the docs is (E,N,X); our tensors use (e,x,n,u), u is irrelevant here (set 0).
"""
import numpy as np
import pytest

from hallucination_mg.features.disagreement import response_features


def to_exnu(t):  # (E,N,X) -> (e,x,n,u)
    return [t[0], t[2], t[1], 0.0]


def q(sent):  # quality dict with the hypothetical phi/kappa values
    return {"phi_min": min(sent["phi"]), "phix_max": max(sent["phix"]), "kappa": sent["kap"], "kappax": sent["kapx"],
            "clex": 1.0, "cnum": 1.0, "mu": 0.0, "omega": 0.0, "rholen": 1.0}


EX_A = dict(r=(0.62, 0.18, 0.20), S=[
    dict(p=(0.95, 0.04, 0.01), claims=[(0.96, 0.03, 0.01), (0.94, 0.04, 0.02)], phi=[0.97, 0.96], phix=[0.01, 0.01], kap=0.93, kapx=0.01),
    dict(p=(0.71, 0.11, 0.18), claims=[(0.03, 0.06, 0.91), (0.90, 0.08, 0.02)], phi=[0.95, 0.94], phix=[0.02, 0.01], kap=0.91, kapx=0.02)])
EX_B = dict(r=(0.88, 0.09, 0.03), S=[
    dict(p=(0.90, 0.08, 0.02), claims=[(0.15, 0.30, 0.55)], phi=[0.10], phix=[0.30], kap=0.62, kapx=0.05),
    dict(p=(0.93, 0.05, 0.02), claims=[(0.94, 0.04, 0.02)], phi=[0.96], phix=[0.01], kap=0.92, kapx=0.01)])
EX_C = dict(r=(0.35, 0.25, 0.40), S=[
    dict(p=(0.30, 0.25, 0.45), claims=[(0.95, 0.03, 0.02), (0.94, 0.04, 0.02), (0.93, 0.05, 0.02), (0.92, 0.06, 0.02)],
         phi=[0.95, 0.96, 0.94, 0.97], phix=[0.01] * 4, kap=0.18, kapx=0.04)])


def run(ex):
    r = tuple(to_exnu(ex["r"])) + (0,)
    P = np.array([to_exnu(s["p"]) for s in ex["S"]])
    Q = [np.array([to_exnu(c) for c in s["claims"]]) for s in ex["S"]]
    return response_features(r, P, Q, [q(s) for s in ex["S"]])


TOL = 1e-3


def test_example_A():
    f, S, _ = run(EX_A)
    # per-sentence (s2): d_e=4.371 d_x=3.830 Dp=0.689 Dm=0.009 J=0.477 W=0.870 Dp_phi=0.647
    from hallucination_mg.features.disagreement import SENT_RAW, SENT_D, SENT_Q, SENT_QD
    col = {c: j for j, c in enumerate(SENT_RAW + SENT_D + SENT_Q + SENT_QD)}
    s1, s2 = S[0], S[1]
    assert s1[col["d_e"]] == pytest.approx(0.193, abs=TOL)
    assert s1[col["d_x"]] == pytest.approx(0.703, abs=TOL)
    assert s2[col["d_e"]] == pytest.approx(4.371, abs=TOL)
    assert s2[col["d_x"]] == pytest.approx(3.830, abs=TOL)
    assert s2[col["Dp"]] == pytest.approx(0.689, abs=TOL)
    assert s2[col["Dm"]] == pytest.approx(0.009, abs=TOL)
    assert s2[col["J"]] == pytest.approx(0.477, abs=TOL)
    assert s2[col["W"]] == pytest.approx(0.870, abs=TOL)
    assert s2[col["Dp_phi"]] == pytest.approx(0.647, abs=TOL)
    assert f["DRS_e"] == pytest.approx(-0.406, abs=TOL)
    assert f["DRC_e"] == pytest.approx(3.966, abs=TOL)
    assert f["DRS_x"] == pytest.approx(-0.130, abs=TOL)
    assert f["DRC_x"] == pytest.approx(3.700, abs=TOL)
    assert f["sigma_L"] == pytest.approx(0.086, abs=TOL)
    assert f["Dp_phi_max"] == pytest.approx(0.647, abs=TOL)
    assert f["Dp_nphi_max"] == pytest.approx(0.041, abs=TOL)


def test_example_B():
    f, S, _ = run(EX_B)
    assert f["d_e_max"] == pytest.approx(3.932, abs=TOL)
    assert f["d_e_min"] == pytest.approx(-0.165, abs=TOL)
    assert f["Dp_max"] == pytest.approx(0.765, abs=TOL)
    assert f["Dp_nphi_max"] == pytest.approx(0.689, abs=TOL)
    assert f["Dp_phi_max"] == pytest.approx(0.077, abs=TOL)
    assert f["J_max"] == pytest.approx(0.485, abs=TOL)
    assert f["DRC_e"] == pytest.approx(3.727, abs=TOL)
    assert f["sigma_L"] == pytest.approx(0.167, abs=TOL)


def test_example_C():
    f, S, _ = run(EX_C)
    assert f["d_e_max"] == pytest.approx(-3.290, abs=TOL)
    assert f["d_x_max"] == pytest.approx(-3.691, abs=TOL)
    assert f["Dm_max"] == pytest.approx(0.644, abs=TOL)
    assert f["J_max"] == pytest.approx(0.339, abs=TOL)
    assert f["Dm_nkap_max"] == pytest.approx(0.528, abs=TOL)
    assert f["DRC_e"] == pytest.approx(-3.061, abs=TOL)
    assert f["sigma_L"] == pytest.approx(0.288, abs=TOL)


def test_group_sizes_and_shapes():
    from hallucination_mg.features.disagreement import group_names, model_feature_names
    assert [len(group_names(g)) for g in ("R", "S", "C", "AL", "D", "Q", "QD")] == [5, 12, 13, 4, 19, 14, 8]
    assert [len(model_feature_names(m)) for m in ("A", "A-al", "B", "C-noD", "C")] == [30, 34, 49, 44, 71]
    assert [len(model_feature_names(m, has_x=False)) for m in ("A", "B", "C-noD", "C")] == [18, 33, 32, 55]
    f, S, g = run(EX_A)
    assert S.shape == (2, 29) and g.shape == (10,)
    assert set(model_feature_names("C")) <= set(f)


def test_missing_claims_rules():
    # sentence 2 has no claims: phat <- p, D <- 0, quality NaN, indicator 1; all-claims-missing -> NaN pools
    r = (0.8, 0.1, 0.1, 0.5, 0)
    P = np.array([[0.9, 0.05, 0.05, 0.3], [0.6, 0.2, 0.2, 0.6]])
    Q = [np.array([[0.2, 0.7, 0.1, 0.4]]), np.zeros((0, 4))]
    qual = [{"phi_min": 0.9, "phix_max": 0.0, "kappa": 0.8, "kappax": 0.0, "clex": 1, "cnum": 1, "mu": 0, "omega": 0, "rholen": 1},
            {k: float("nan") for k in ("phi_min", "phix_max", "kappa", "kappax", "clex", "cnum", "mu", "omega", "rholen")}]
    f, S, _ = response_features(r, P, Q, qual)
    assert f["z0"] == 0.5
    assert S[1, 4] == pytest.approx(0.6) and S[1, 8] == 1.0 and S[1, 9] == 0.0
    f2, S2, _ = response_features(r, P, [np.zeros((0, 4)), np.zeros((0, 4))], [qual[1], qual[1]])
    assert f2["z0"] == 1.0 and np.isnan(f2["c_e_min"]) and np.isnan(f2["d_e_max"]) and np.isnan(f2["DRC_e"])
    assert np.isfinite(f2["DRS_e"]) and np.isfinite(f2["sigma_L"])


def test_shuffle_changes_only_pairing():
    f, _, _ = run(EX_A)
    r = tuple(to_exnu(EX_A["r"])) + (0,)
    P = np.array([to_exnu(s["p"]) for s in EX_A["S"]])
    Q = [np.array([to_exnu(c) for c in s["claims"]]) for s in EX_A["S"]]
    qual = [q(s) for s in EX_A["S"]]
    seed = next(s for s in range(100) if list(np.random.default_rng(s).permutation(2)) == [1, 0])
    fs, _, _ = response_features(r, P, Q, qual, shuffle_seed=seed)
    for k in ("r_e", "s_e_min", "c_e_min", "c_x_max", "z0"):
        assert fs[k] == pytest.approx(f[k])
    assert fs["d_e_max"] != pytest.approx(f["d_e_max"])
