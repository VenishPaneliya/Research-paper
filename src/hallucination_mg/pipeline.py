"""End-to-end orchestration for a list of responses (used by pilots now and full runs in Stage 6).

unit = one response with: sentences, response windows, context chunks, question, task.
All expensive outputs go through the content-keyed caches (claims: ClaimCache; scores: ScoreCache).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .decompose.extractor import usable_claims
from .evidence.chunker import chunk_context, make_windows, select_chunks
from .features.disagreement import response_features
from .features.levels import aggregate_v1, aggregate_v2, response_from_windows
from .features.quality import coverage_premise, permitted_context, sentence_quality

MAX_PAIR_TOKENS = 509  # 512 - 3 special tokens (V1)


@dataclass
class Unit:
    response_id: str
    source_id: str
    task: str
    response: str
    question: str | None
    context: str
    sentences: list            # Sentence objects
    windows: list              # (start, end, [sent idx])
    chunks: list               # Chunk objects
    flags: dict = field(default_factory=dict)
    claims: list = field(default_factory=list)   # per sentence: list[str] (usable)
    claim_recs: list = field(default_factory=list)


class Tok:
    """V1 tokenizer helpers (no special tokens)."""

    def __init__(self, tokenizer):
        self.t = tokenizer

    def count(self, s: str) -> int:
        return len(self.t(s, add_special_tokens=False)["input_ids"])

    def offsets(self, s: str):
        return self.t(s, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    def split(self, s: str, budget: int) -> list[str]:
        off = self.offsets(s)
        return [s[off[i][0]:off[min(i + budget, len(off)) - 1][1]] for i in range(0, len(off), budget)]


def build_unit(row, source, seg, tok: Tok, ev: dict, ctx_cache: dict) -> Unit:
    sents = seg.split(row["response"])
    sid = row["source_id"]
    if sid not in ctx_cache:
        ctx = source["context"]
        cs = [(s.start, s.end) for s in seg.split(ctx)]
        ctx_cache[sid] = chunk_context(ctx, cs, tok.count, tok.offsets, ev["chunk_tokens"], ev["long_sentence_stride"],
                                       ev["overlap_sentences"])
    win = make_windows(row["response"], [(s.start, s.end) for s in sents], tok.count, ev["window_tokens"]) if sents else []
    u = Unit(row["response_id"], sid, source["task"], row["response"], source["question"], source["context"], sents, win,
             ctx_cache[sid])
    u.flags["n_sentences"] = len(sents)
    u.flags["capped"] = int(len(sents) > 64)
    return u


def _hyp_pieces(text: str, tok: Tok, budget: int) -> list[str]:
    return [text] if tok.count(text) <= budget else tok.split(text, budget)


def verification_pairs(u: Unit, tok: Tok, ev: dict, include_quality: bool = True) -> dict:
    """Return dict of pair lists keyed by role. Premise always first."""
    sel_all = [c.idx for c in u.chunks]
    chunks = {c.idx: c.text for c in u.chunks}
    out = {"R": [], "S": [], "C": [], "FAITH": [], "COV": []}
    for (a, b, _) in u.windows:
        h = u.response[a:b]
        for piece in _hyp_pieces(h, tok, ev["window_tokens"]):
            sel, _ = select_chunks(u.chunks, piece, ev["k_max"]) if len(u.chunks) > ev["k_max"] else (sel_all, False)
            out["R"] += [(chunks[k], piece) for k in sel]
    texts = [s.text for s in u.sentences]
    for i, s in enumerate(u.sentences):
        for piece in _hyp_pieces(s.text, tok, ev["window_tokens"]):
            out["S"] += [(chunks[k], piece) for k in sel_all]
        for c in u.claims[i]:
            out["C"] += [(chunks[k], c) for k in sel_all]
            if include_quality:
                out["FAITH"].append((permitted_context(texts, i, u.question), c))
        if include_quality and u.claims[i]:
            prem = coverage_premise(u.claims[i])
            if tok.count(prem) + tok.count(s.text) <= MAX_PAIR_TOKENS:
                out["COV"].append((prem, s.text))
    return out


def level_tensors(u: Unit, tok: Tok, ev: dict, lookup, has_x: bool = True):
    """Aggregate cached scores into r, P [n,4], Q list[[k,4]] (e,x,n,u)."""
    chunks = [c.text for c in u.chunks]

    def agg(h: str):
        if has_x:
            Pm = np.stack([lookup(c, h) for c in chunks])
            e, x, n, uu = aggregate_v1(Pm)
            return [e, x, n, uu]
        S = np.array([float(lookup(c, h)[0]) for c in chunks])
        e, uu = aggregate_v2(S)
        return [e, np.nan, np.nan, uu]

    def agg_pieces(text: str):
        rows = np.array([agg(p) for p in _hyp_pieces(text, tok, ev["window_tokens"])])
        if len(rows) == 1:
            return list(rows[0])
        return [rows[:, 0].min(), np.nanmax(rows[:, 1]) if has_x else np.nan, np.nanmean(rows[:, 2]) if has_x else np.nan,
                rows[:, 3].max()]

    win_rows = np.array([agg_pieces(u.response[a:b]) for (a, b, _) in u.windows])
    r = response_from_windows(np.nan_to_num(win_rows, nan=0.0)) if has_x else \
        (float(win_rows[:, 0].min()), np.nan, np.nan, float(win_rows[:, 3].max()), int(len(win_rows) > 1))
    P = np.array([agg_pieces(s.text) for s in u.sentences])
    Q = [np.array([agg(c) for c in u.claims[i]]).reshape(-1, 4) for i in range(len(u.sentences))]
    return r, P, Q


def quality_inputs(u: Unit, nlp, tok: Tok, lookup_v1):
    texts = [s.text for s in u.sentences]
    out = []
    for i, s in enumerate(u.sentences):
        cl = u.claims[i]
        if not cl:
            out.append(sentence_quality(nlp, s.text, [], None, None, tok.count))
            continue
        faith = [lookup_v1(permitted_context(texts, i, u.question), c) for c in cl]
        prem = coverage_premise(cl)
        cov = lookup_v1(prem, s.text) if tok.count(prem) + tok.count(s.text) <= MAX_PAIR_TOKENS else None
        q = sentence_quality(nlp, s.text, cl, faith, cov if cov is not None else [np.nan, np.nan, np.nan], tok.count)
        out.append(q)
    return out


def unit_features(u: Unit, tok: Tok, ev: dict, nlp, lookup_v1, lookup_main=None, has_x: bool = True,
                  shuffle_seed=None):
    lookup_main = lookup_main or lookup_v1
    r, P, Q = level_tensors(u, tok, ev, lookup_main, has_x)
    qual = quality_inputs(u, nlp, tok, lookup_v1)
    return response_features(r, P, Q, qual, has_x=has_x, shuffle_seed=shuffle_seed)
