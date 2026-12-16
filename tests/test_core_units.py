"""Synthetic unit tests: linearization, labels, splits, chunking, levels, quality lexicon, parsing, prompt."""
import numpy as np
import pandas as pd
import pytest

from hallucination_mg.data.labels import project_spans, response_label, sentence_label_types, unmatched_spans
from hallucination_mg.data.linearize import linearize, linearize_d2t, scalar_values
from hallucination_mg.data.splits import assert_no_leakage, build_splits, cross_near_duplicates
from hallucination_mg.decompose import prompt as P
from hallucination_mg.decompose.validate import parse_output, validate_claims
from hallucination_mg.evidence.chunker import chunk_context, coverage_ok, make_windows, select_chunks
from hallucination_mg.features.levels import EPS, aggregate_v1, aggregate_v2, clipped_logit, response_from_windows


# ---------- linearization ----------
def test_d2t_none_never_becomes_no():
    info = {"name": "X", "address": "1 A St", "city": "C", "state": "S", "categories": "Bakery", "hours": {"Monday": "8:0-17:0"},
            "attributes": {"WiFi": None, "OutdoorSeating": True, "Takeout": False, "Parking": "None", "Alcohol": "u'none'",
                           "BusinessParking": "{'garage': False, 'lot': None}"},
            "business_stars": 4.5, "review_info": [{"review_stars": 5.0, "review_date": "2022-01-01", "review_text": "Great."}]}
    t = linearize_d2t(info)
    assert "WiFi: not provided" in t and "Parking: not provided" in t
    assert "OutdoorSeating: yes" in t and "Takeout: no" in t
    assert "BusinessParking (garage): no" in t and "BusinessParking (lot): not provided" in t
    assert "Alcohol: none" in t  # a real Yelp value 'none' is kept verbatim, not reinterpreted
    assert "8:0-17:0" in t  # hours verbatim
    for v in scalar_values(info):
        assert v in t, v
    assert linearize_d2t(info) == t  # deterministic


def test_linearize_tasks():
    assert linearize("article", "Summary") == ("article", None)
    assert linearize({"question": "q?", "passages": "passage 1: x"}, "QA") == ("passage 1: x", "q?")
    with pytest.raises(ValueError):
        linearize("x", "Other")


# ---------- labels ----------
def test_span_projection():
    spans = [{"start": 5, "end": 12, "label_type": "Evident Conflict"}, {"start": 30, "end": 35, "label_type": "Subtle Baseless Info"}]
    sents = [(0, 10), (11, 20), (21, 40)]
    assert project_spans(spans, sents) == [1, 1, 1]
    assert project_spans(spans[:1], sents) == [1, 1, 0]
    assert sentence_label_types(spans, sents) == ["X", "X", "N"]
    assert response_label([]) == 0 and response_label(spans) == 1
    assert unmatched_spans([{"start": 50, "end": 55}], sents) == 1


# ---------- splits ----------
def _sources(n=60):
    rows = []
    for i in range(n):
        task = ["QA", "Summary", "Data2txt"][i % 3]
        ctx = f"unique context number {i} " + " ".join(f"w{i}_{j}" for j in range(40))
        rows.append({"source_id": f"s{i}", "task": task, "context": ctx})
    rows.append({"source_id": "dup", "task": "QA", "context": rows[0]["context"] + " extra"})  # near-duplicate of s0
    return pd.DataFrame(rows)


def test_grouped_split_no_leakage_and_deterministic():
    src = _sources()
    ids = set(src.source_id)
    mf = build_splits(src, ids, 123, {"fit": .7, "dev": .15, "cal": .15}, {"shingle": 5, "num_perm": 128, "threshold": .8})
    assert_no_leakage(mf)
    assert mf.loc[mf.source_id == "dup", "group_id"].item() == mf.loc[mf.source_id == "s0", "group_id"].item()
    mf2 = build_splits(src, ids, 123, {"fit": .7, "dev": .15, "cal": .15}, {"shingle": 5, "num_perm": 128, "threshold": .8})
    assert mf.equals(mf2)
    assert set(mf.split) == {"fit", "dev", "cal"}
    bad = mf.copy()
    bad.loc[bad.source_id == "dup", "split"] = "cal" if bad.loc[bad.source_id == "s0", "split"].item() != "cal" else "fit"
    with pytest.raises(AssertionError):
        assert_no_leakage(bad)
    assert cross_near_duplicates({"a": src.context[0]}, {"b": src.context[0] + " extra"}) == [("a", "b")]


# ---------- chunking ----------
def wcount(s):
    return len(s.split())


def woffsets(s):
    import re
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", s)]


def test_chunking_budget_overlap_coverage():
    text = " ".join(f"Sentence {i} " + "word " * 7 + "end." for i in range(20))
    import re
    sents = [(m.start(), m.end()) for m in re.finditer(r"Sentence \d+ (?:word )+end\.", text)]
    ch = chunk_context(text, sents, wcount, woffsets, budget=30, overlap_sentences=1)
    assert all(c.n_tok <= 30 for c in ch)
    assert coverage_ok(text, ch)
    for a, b in zip(ch, ch[1:]):
        assert b.start < a.end  # one-sentence overlap
    long_text = "x " * 100
    ch2 = chunk_context(long_text, [(0, len(long_text.rstrip()))], wcount, woffsets, budget=30, stride=25)
    assert all(c.n_tok <= 30 for c in ch2) and coverage_ok(long_text, ch2)
    assert all(c.flags.get("split_long_sentence") for c in ch2)


def test_windows_and_selection():
    resp = "a b c. d e f. g h i."
    sents = [(0, 6), (7, 13), (14, 20)]
    w = make_windows(resp, sents, wcount, budget=6)
    assert [x[2] for x in w] == [[0, 1], [2]]
    from hallucination_mg.evidence.chunker import Chunk
    chunks = [Chunk(i, 0, 1, f"text {i}", 2) for i in range(20)]
    sel, capped = select_chunks(chunks, "text 3", k_max=16)
    assert capped and len(sel) == 16
    sel2, capped2 = select_chunks(chunks[:5], "x", k_max=16)
    assert not capped2 and sel2 == [0, 1, 2, 3, 4]


# ---------- levels ----------
def test_levels():
    Pm = np.array([[0.1, 0.8, 0.1], [0.7, 0.1, 0.2], [0.05, 0.05, 0.9]])
    e, x, n, u = aggregate_v1(Pm)
    assert (e, x) == (0.7, 0.9) and n == 0.05  # decisive chunk = 3rd (max(E,X)=0.9)
    assert 0 <= u <= 1
    e2, u2 = aggregate_v2(np.array([0.2, 0.9]))
    assert e2 == 0.9 and 0 < u2 < 1
    assert clipped_logit(0.0) == pytest.approx(-np.log((1 - EPS) / EPS))
    assert np.isfinite(clipped_logit(1.0))
    r = response_from_windows(np.array([[0.9, 0.1, 0.1, 0.2], [0.4, 0.3, 0.2, 0.5]]))
    assert r == (0.4, 0.3, pytest.approx(0.15), 0.5, 1)


# ---------- claim parsing ----------
def test_parse_output_variants():
    assert parse_output("No verifiable claim.") == ("no_claim", [])
    assert parse_output("- A is B.\n- C is D.\n") == ("lines", ["A is B.", "C is D."])
    assert parse_output("Here are facts: A")[0] == "unparseable"
    assert parse_output("")[0] == "unparseable"
    assert parse_output("- The so-called - thing exists.")[1] == ["The so-called - thing exists."]  # only leading bullet removed


def test_validate_statuses():
    s = "Greenfield Bakery opened in Leeds in 2011, and it now runs 14 stores."
    lines = ["Greenfield Bakery opened in Leeds.", "greenfield bakery opened in leeds", "ok",
             "Greenfield Bakery is family-owned.", " ".join(["word"] * 61), s]
    st = [c.status for c in validate_claims(lines, s, s)]
    assert st == ["valid", "duplicate", "empty_or_trivial", "novel_content", "too_long", "copy_of_sentence"]


# ---------- prompt ----------
def test_prompt_rendering():
    sents = ["S0 a.", "S1 b.", "S2 c.", "S3 d.", "S4 e.", "S5 f.", "S6 g."]
    snip = P.build_snippet(sents, 5)
    assert snip.startswith("S0 a.") and "<SOS>S5 f.<EOS>" in snip and snip.endswith("S6 g.")
    assert "S1 b." not in snip  # only 3 before (2,3,4) plus lead sentence
    u = P.render_user(sents, 1, None)
    assert "Additional rules" in u and u.rstrip().endswith("Facts:") and "<SOS>S1 b.<EOS>" in u
    uq = P.render_user(sents, 1, "What?")
    assert "Question: What?\nResponse:" in uq
    assert P.chatml("x").startswith("<|im_start|>user\nx<|im_end|>")
    assert P.template_sha(False) != P.template_sha(True)
