"""Shared context chunking and response windowing (Stage 4 evidence_processing_architecture.md §3-4).

* Chunks are packed greedily from whole context sentences up to T_c V1 tokens, with a
  one-sentence overlap. Sentences longer than T_c are split into token windows (stride) and flagged.
* Response windows pack whole response sentences up to T_h tokens (no overlap; conjunction semantics).
* Evidence selection is exhaustive; BM25 top-k only if K > k_max (external data).
Token counts use the V1 tokenizer WITHOUT special tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

VERSION = "ev_v1"


@dataclass
class Chunk:
    idx: int
    start: int
    end: int
    text: str
    n_tok: int
    flags: dict = field(default_factory=dict)


def _split_long(text: str, s0: int, s1: int, count: Callable[[str], int], offsets: Callable, budget: int, stride: int):
    """Split one over-long sentence into ≤budget-token windows using tokenizer char offsets."""
    span = text[s0:s1]
    offs = offsets(span)  # list of (char_start, char_end) per token
    pieces = []
    i = 0
    while i < len(offs):
        j = min(i + budget, len(offs))
        a, b = offs[i][0], offs[j - 1][1]
        pieces.append((s0 + a, s0 + b))
        if j == len(offs):
            break
        i += stride
    return pieces


def chunk_context(text: str, sentences: Sequence[tuple[int, int]], count: Callable[[str], int],
                  offsets: Callable | None = None, budget: int = 256, stride: int = 224,
                  overlap_sentences: int = 1) -> list[Chunk]:
    units: list[tuple[int, int, bool]] = []
    for (a, b) in sentences:
        if count(text[a:b]) > budget:
            if offsets is None:
                raise ValueError("over-long sentence requires an offsets function")
            units.extend((x, y, True) for x, y in _split_long(text, a, b, count, offsets, budget, stride))
        else:
            units.append((a, b, False))
    chunks: list[Chunk] = []
    cur: list[tuple[int, int, bool]] = []

    def emit(cur_units):
        a, b = cur_units[0][0], cur_units[-1][1]
        t = text[a:b]
        flags = {"split_long_sentence": 1} if any(u[2] for u in cur_units) else {}
        chunks.append(Chunk(len(chunks), a, b, t, count(t), flags))

    for u in units:
        cand = cur + [u]
        if cur and count(text[cand[0][0]:cand[-1][1]]) > budget:
            emit(cur)
            keep = cur[-overlap_sentences:] if overlap_sentences else []
            cur = keep + [u]
            if count(text[cur[0][0]:cur[-1][1]]) > budget:
                cur = [u]
        else:
            cur = cand
    if cur:
        emit(cur)
    return chunks


def make_windows(response: str, sentences: Sequence[tuple[int, int]], count: Callable[[str], int],
                 budget: int = 240) -> list[tuple[int, int, list[int]]]:
    """Return windows as (start, end, sentence_indices). A single sentence > budget forms its own window
    (flagged by the caller via token count)."""
    wins: list[tuple[int, int, list[int]]] = []
    cur: list[int] = []
    for i, (a, b) in enumerate(sentences):
        cand = cur + [i]
        if cur and count(response[sentences[cand[0]][0]:sentences[cand[-1]][1]]) > budget:
            wins.append((sentences[cur[0]][0], sentences[cur[-1]][1], cur))
            cur = [i]
        else:
            cur = cand
    if cur:
        wins.append((sentences[cur[0]][0], sentences[cur[-1]][1], cur))
    return wins


def coverage_ok(text: str, chunks: Sequence[Chunk]) -> bool:
    """Every non-whitespace character of the context is inside at least one chunk."""
    covered = bytearray(len(text))
    for c in chunks:
        covered[c.start:c.end] = b"\x01" * (c.end - c.start)
    return all(covered[i] or text[i].isspace() for i in range(len(text)))


def select_chunks(chunks: Sequence[Chunk], hypothesis: str, k_max: int = 16) -> tuple[list[int], bool]:
    """Exhaustive if K <= k_max; else BM25 top-k (flag=True)."""
    if len(chunks) <= k_max:
        return [c.idx for c in chunks], False
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([c.text.lower().split() for c in chunks])
    scores = bm.get_scores(hypothesis.lower().split())
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:k_max]
    return sorted(chunks[i].idx for i in order), True
