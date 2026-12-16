"""Verification runner with a content-keyed, resumable score cache (Alg. 6).

Cache: <dir>/scores.parquet  (key, pE,pN,pX | psup)  + <dir>/MANIFEST.json (model, revision, dtype, adapter).
Keys = sha256(premise ‖ hypothesis ‖ model_revision ‖ dtype ‖ tokenizer_mode ‖ adapter_version).
New pairs are scored in shards and appended atomically; already-cached keys are skipped (resume).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..utils.io import atomic_write_json, atomic_write_parquet, sha256_text


class ScoreCache:
    def __init__(self, cache_dir: str | Path, meta: dict):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        mf = self.dir / "MANIFEST.json"
        if mf.exists():
            import json

            old = json.loads(mf.read_text(encoding="utf-8"))
            if {k: old.get(k) for k in meta} != meta:
                raise RuntimeError(f"cache {self.dir} was built with different settings: {old} vs {meta}")
        else:
            atomic_write_json(mf, meta)
        self.cols = ["pE", "pN", "pX"] if meta["n_out"] == 3 else ["psup"]
        shards = sorted(self.dir.glob("shard_*.parquet"))
        self.df = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True) if shards else \
            pd.DataFrame(columns=["key", *self.cols])
        dup = self.df.key.duplicated()
        if dup.any():
            self.df = self.df[~dup]
        self._map = dict(zip(self.df.key, self.df[self.cols].to_numpy(dtype=np.float32)))

    def key(self, premise: str, hypothesis: str) -> str:
        return sha256_text(premise, hypothesis, self.meta["revision"], self.meta["dtype"], self.meta["tokenizer_mode"],
                           self.meta["adapter_version"])

    def missing(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str, str]]:
        seen, out = set(), []
        for p, h in pairs:
            k = self.key(p, h)
            if k not in self._map and k not in seen:
                seen.add(k)
                out.append((k, p, h))
        return out

    def add(self, keys: Sequence[str], scores: np.ndarray) -> None:
        if not len(keys):
            return
        if not np.all(np.isfinite(scores)):
            raise ValueError("non-finite scores")
        df = pd.DataFrame(scores, columns=self.cols)
        df.insert(0, "key", list(keys))
        n = len(list(self.dir.glob("shard_*.parquet")))
        atomic_write_parquet(self.dir / f"shard_{n:05d}.parquet", df)
        for k, row in zip(keys, scores):
            self._map[k] = row.astype(np.float32)

    def lookup(self, premise: str, hypothesis: str) -> np.ndarray:
        return self._map[self.key(premise, hypothesis)]


def run_pairs(adapter, cache: ScoreCache, pairs: Sequence[tuple[str, str]], batch_size: int, shard_size: int = 2000) -> int:
    todo = cache.missing(pairs)
    for s in range(0, len(todo), shard_size):
        part = todo[s:s + shard_size]
        scores = adapter.score([p for _, p, _ in part], [h for _, _, h in part], batch_size)
        if cache.meta["n_out"] == 3 and not np.allclose(scores.sum(1), 1.0, atol=1e-3):
            raise ValueError("V1 probabilities do not sum to 1")
        cache.add([k for k, _, _ in part], scores)
    return len(todo)
