"""Gold labels (Eq. 34). Response label = any span; sentence label = any-overlap projection.

These sentence labels are DERIVED (rule-based) from human span annotations.
"""
from __future__ import annotations

import json
from typing import Sequence

CONFLICT = {"Evident Conflict", "Subtle Conflict"}
BASELESS = {"Evident Baseless Info", "Subtle Baseless Info"}


def parse_spans(labels_json: str | None, convention: str = "all_spans") -> list[dict]:
    if labels_json is None:
        raise ValueError("labels are sealed (official test split)")
    spans = json.loads(labels_json)
    if convention == "exclude_implicit_true":
        spans = [s for s in spans if not s.get("implicit_true")]
    elif convention != "all_spans":
        raise ValueError(convention)
    return spans


def response_label(spans: Sequence[dict]) -> int:
    return int(len(spans) > 0)


def project_spans(spans: Sequence[dict], sentences: Sequence[tuple[int, int]]) -> list[int]:
    """Y_s = 1 iff some span [a,b) overlaps sentence [start,end)."""
    out = []
    for (s0, s1) in sentences:
        out.append(int(any(sp["start"] < s1 and sp["end"] > s0 for sp in spans)))
    return out


def sentence_label_types(spans: Sequence[dict], sentences: Sequence[tuple[int, int]]) -> list[str]:
    """Secondary 3-way sentence label: none / X (any conflict) / N (baseless only); plus ambiguity tag."""
    out = []
    for (s0, s1) in sentences:
        hit = [sp for sp in spans if sp["start"] < s1 and sp["end"] > s0]
        if not hit:
            out.append("none")
        elif any(sp["label_type"] in CONFLICT for sp in hit):
            out.append("X")
        else:
            out.append("N")
    return out


def unmatched_spans(spans: Sequence[dict], sentences: Sequence[tuple[int, int]]) -> int:
    return sum(1 for sp in spans if not any(sp["start"] < s1 and sp["end"] > s0 for (s0, s1) in sentences))
