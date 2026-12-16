"""Grouped, task-stratified 70/15/15 split of the official RAGTruth TRAIN sources.

Near-duplicate contexts (MinHash Jaccard >= threshold on word 5-gram shingles) are merged into
one group so related items never cross splits. The official test split is untouched.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

import pandas as pd
from datasketch import MinHash, MinHashLSH

_TOK = re.compile(r"\w+", re.UNICODE)


def _shingles(text: str, k: int) -> set[str]:
    toks = _TOK.findall(text.lower())
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def _minhash(text: str, k: int, num_perm: int) -> MinHash:
    m = MinHash(num_perm=num_perm, seed=1)
    for s in _shingles(text, k):
        m.update(s.encode("utf-8"))
    return m


class _UF:
    def __init__(self):
        self.p: dict[str, str] = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(texts: dict[str, str], k: int = 5, num_perm: int = 128, threshold: float = 0.8):
    """Return (group_of: id->group_id, pairs: list of near-duplicate id pairs)."""
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    mh = {}
    for i, t in texts.items():
        mh[i] = _minhash(t, k, num_perm)
        lsh.insert(i, mh[i])
    uf, pairs = _UF(), []
    for i in texts:
        uf.find(i)
        for j in lsh.query(mh[i]):
            if j != i and i < j:
                uf.union(i, j)
                pairs.append((i, j))
    return {i: uf.find(i) for i in texts}, pairs


def cross_near_duplicates(a: dict[str, str], b: dict[str, str], k=5, num_perm=128, threshold=0.8) -> list[tuple[str, str]]:
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, t in a.items():
        lsh.insert(i, _minhash(t, k, num_perm))
    return [(i, j) for j, t in b.items() for i in lsh.query(_minhash(t, k, num_perm))]


def build_splits(sources: pd.DataFrame, train_source_ids: set[str], seed: int, ratios: dict, minhash: dict) -> pd.DataFrame:
    tr = sources[sources.source_id.isin(train_source_ids)]
    groups, pairs = near_duplicate_groups(dict(zip(tr.source_id, tr.context)), minhash["shingle"],
                                          minhash["num_perm"], minhash["threshold"])
    tr = tr.assign(group_id=tr.source_id.map(groups))
    rng = random.Random(seed)
    assign: dict[str, str] = {}
    for task, sub in sorted(tr.groupby("task"), key=lambda x: x[0]):
        gids = sorted(sub.group_id.unique())
        rng.shuffle(gids)
        n = len(gids)
        n_fit = round(ratios["fit"] * n)
        n_dev = round(ratios["dev"] * n)
        for idx, g in enumerate(gids):
            assign[g] = "fit" if idx < n_fit else ("dev" if idx < n_fit + n_dev else "cal")
    out = tr[["source_id", "task", "group_id"]].copy()
    out["split"] = out.group_id.map(assign)
    out.attrs["near_duplicate_pairs"] = pairs
    return out.sort_values("source_id").reset_index(drop=True)


def assert_no_leakage(manifest: pd.DataFrame) -> None:
    g = manifest.groupby("group_id").split.nunique()
    if (g > 1).any():
        raise AssertionError(f"groups crossing splits: {list(g[g > 1].index)[:5]}")
    s = manifest.groupby("source_id").split.nunique()
    if (s > 1).any():
        raise AssertionError("source crossing splits")
