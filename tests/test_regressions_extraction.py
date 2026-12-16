"""Regression tests for the Stage 5 dev-pilot defects (synthetic; no GPU):
  1. grammar termination (v1 forbade EOS after the last bullet),
  2. truncation detection (llama.cpp b13346 reports stop_type == "limit"),
  3. cache-version isolation (grammar-v1 / other-runtime / other-context records can never be loaded).
"""
import re

import pytest

from hallucination_mg.decompose import prompt as P
from hallucination_mg.decompose.extractor import ClaimCache, ClaimExtractor

CFG = {"temperature": 0.0, "repeat_penalty": 1.05, "max_tokens": 384, "seed": 0, "timeout_s": 5, "max_retries": 1,
       "window_before": 3, "window_after": 1, "lead_if_more_than": 5, "max_claim_words": 60}

# Python-regex transcription of GRAMMAR_BULLETS (v2): root ::= nvc | bullet (nl bullet){0,19} nl?
V2_LANGUAGE = re.compile(r"(No verifiable claim\.|- [^\n]{3,400}(\n- [^\n]{3,400}){0,19}\n?)\Z")
V1_LANGUAGE = re.compile(r"(No verifiable claim\.|(- [^\n]{3,400}\n){1,20})\Z")


def test_grammar_v2_allows_termination_after_last_bullet():
    natural = "- Greenfield Bakery runs 14 stores.  \n- Greenfield Bakery opened in 2011."  # no final newline
    assert V2_LANGUAGE.match(natural) and not V1_LANGUAGE.match(natural)  # v1 forced run-on generation
    assert V2_LANGUAGE.match(natural + "\n")
    assert V2_LANGUAGE.match("No verifiable claim.")
    assert not V2_LANGUAGE.match("Here are the facts: x")
    assert not V2_LANGUAGE.match("\n".join(["- abc def"] * 21))  # at most 20 bullets
    # the shipped grammar text must encode an optional final newline and the version tag must be v2
    assert "nl?" in P.GRAMMAR_BULLETS and "{0,19}" in P.GRAMMAR_BULLETS
    assert P.GRAMMAR_VERSION == "GRAMMAR_BULLETS_v2"


class _Srv:
    def __init__(self, out):
        self.out = out

    def complete(self, prompt, **kw):
        return self.out


def test_truncation_detected_from_stop_type(tmp_path):
    srv = _Srv({"content": "- A claim that is long enough.", "tokens_evaluated": 10, "tokens_predicted": 384,
                "stop_type": "limit"})
    ex = ClaimExtractor(srv, ClaimCache(tmp_path), CFG, "m", "sha", "rt", "seg_v1")
    r = ex.extract_sentence("r", "x", ["A claim that is long enough."], 0, None)
    assert r["sentence_status"] == "truncated"
    srv2 = _Srv({"content": "- A claim that is long enough.", "tokens_evaluated": 10, "tokens_predicted": 9,
                 "stop_type": "eos"})
    r2 = ClaimExtractor(srv2, ClaimCache(tmp_path / "b"), CFG, "m", "sha", "rt", "seg_v1").extract_sentence(
        "r", "x", ["A claim that is long enough."], 0, None)
    assert r2["sentence_status"] == "ok"


def test_grammar_v1_records_are_invisible_to_current_configuration(tmp_path, monkeypatch):
    sents = ["Greenfield Bakery runs 14 stores."]
    # write a record under grammar v1 (the faulty configuration)
    monkeypatch.setattr(P, "GRAMMAR_VERSION", "GRAMMAR_BULLETS_v1")
    old = ClaimExtractor(_Srv({"content": "- junk junk junk", "stop_type": "limit", "tokens_predicted": 384}),
                         ClaimCache(tmp_path), CFG, "m", "sha", "rt", "seg_v1")
    old.extract_sentence("r1", sents[0], sents, 0, None)
    monkeypatch.setattr(P, "GRAMMAR_VERSION", "GRAMMAR_BULLETS_v2")
    cur = ClaimExtractor(None, ClaimCache(tmp_path), CFG, "m", "sha", "rt", "seg_v1")
    assert len(cur.cache.records) == 1                      # the v1 record is still on disk (never deleted)
    assert cur.cached(sents[0], sents, 0, None) is None     # ...but cannot be loaded by the current config
    # same for a different runtime and a different decoding parameter
    assert ClaimExtractor(None, ClaimCache(tmp_path), CFG, "m", "sha", "other-rt", "seg_v1").cached(sents[0], sents, 0, None) is None
    cfg2 = dict(CFG, repeat_penalty=1.15)
    assert ClaimExtractor(None, ClaimCache(tmp_path), cfg2, "m", "sha", "rt", "seg_v1").cached(sents[0], sents, 0, None) is None


def test_current_configuration_record_is_found(tmp_path):
    sents = ["Greenfield Bakery runs 14 stores."]
    ex = ClaimExtractor(_Srv({"content": "- Greenfield Bakery runs 14 stores.", "stop_type": "eos",
                              "tokens_predicted": 9}), ClaimCache(tmp_path), CFG, "m", "sha", "rt", "seg_v1")
    ex.extract_sentence("r1", sents[0], sents, 0, None)
    again = ClaimExtractor(None, ClaimCache(tmp_path), CFG, "m", "sha", "rt", "seg_v1")
    rec = again.cached(sents[0], sents, 0, None)
    assert rec is not None and rec["decode"]["grammar"] == "GRAMMAR_BULLETS_v2"
