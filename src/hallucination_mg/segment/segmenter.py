"""Sentence segmentation σ (Stage 4 claim_extraction_architecture.md §2).

Rules: split on hard line breaks first; spaCy parser sentence boundaries inside each block;
re-merge boundaries after pinned abbreviations; merge verbless fragments with < min_alpha
alphabetic tokens forward (backward if last); flag sentences without terminal punctuation.
Offsets always refer to the ORIGINAL text, and text[start:end] == sentence text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import spacy

VERSION = "seg_v1"
_BLOCK = re.compile(r"[^\r\n]+")
_TERMINAL = re.compile(r"[.!?…][\"'”’)\]]*\s*$")


@dataclass
class Sentence:
    idx: int
    start: int
    end: int
    text: str
    flags: dict = field(default_factory=dict)


class Segmenter:
    def __init__(self, model: str = "en_core_web_sm", abbreviations=(), min_alpha_tokens: int = 3):
        self.nlp = spacy.load(model, exclude=["ner"])
        self.abbrev = tuple(abbreviations)
        self.min_alpha = min_alpha_tokens

    # spans are (start, end, has_verb, n_alpha) in original-text offsets
    def _block_spans(self, text: str, b0: int, b1: int):
        block = text[b0:b1]
        lead = len(block) - len(block.lstrip())
        block_s = block.strip()
        if not block_s:
            return []
        doc = self.nlp(block_s)
        spans = []
        for s in doc.sents:
            st = b0 + lead + s.start_char
            en = b0 + lead + s.end_char
            has_verb = any(t.pos_ in ("VERB", "AUX") for t in s)
            n_alpha = sum(1 for t in s if t.is_alpha)
            spans.append([st, en, has_verb, n_alpha])
        return spans

    def _merge(self, spans, text):
        # 1) abbreviation re-merge
        i = 0
        while i < len(spans) - 1:
            seg = text[spans[i][0]:spans[i][1]].rstrip()
            if any(seg.endswith(a) for a in self.abbrev):
                spans[i] = [spans[i][0], spans[i + 1][1], spans[i][2] or spans[i + 1][2], spans[i][3] + spans[i + 1][3]]
                del spans[i + 1]
            else:
                i += 1
        # 2) fragment merge
        i = 0
        while len(spans) > 1 and i < len(spans):
            st, en, hv, na = spans[i]
            if na < self.min_alpha and not hv:
                if i < len(spans) - 1:
                    nxt = spans[i + 1]
                    spans[i + 1] = [st, nxt[1], nxt[2], na + nxt[3]]
                else:
                    prv = spans[i - 1]
                    spans[i - 1] = [prv[0], en, prv[2], prv[3] + na]
                del spans[i]
                continue
            i += 1
        return spans

    def split(self, text: str) -> list[Sentence]:
        out: list[Sentence] = []
        for m in _BLOCK.finditer(text):
            spans = self._merge(self._block_spans(text, m.start(), m.end()), text)
            for st, en, _, _ in spans:
                t = text[st:en]
                flags = {}
                if not _TERMINAL.search(t):
                    flags["incomplete"] = 1
                out.append(Sentence(len(out), st, en, t, flags))
        return out


def check_invariants(text: str, sents: list[Sentence]) -> None:
    prev_end = 0
    for s in sents:
        assert text[s.start:s.end] == s.text, "offset mismatch"
        assert s.start >= prev_end, "overlap/order"
        assert text[prev_end:s.start].strip() == "", f"uncovered text: {text[prev_end:s.start]!r}"
        prev_end = s.end
    assert text[prev_end:].strip() == "", "uncovered trailing text"
