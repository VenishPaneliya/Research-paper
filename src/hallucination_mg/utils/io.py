"""I/O helpers: hashing, atomic writes, JSON/Parquet persistence, provenance."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(*parts: Any) -> str:
    """Stable hash of a sequence of parts (joined with an unambiguous separator)."""
    h = hashlib.sha256()
    for p in parts:
        if not isinstance(p, (str, bytes)):
            p = json.dumps(p, sort_keys=True, ensure_ascii=False, default=str)
        if isinstance(p, str):
            p = p.encode("utf-8")
        h.update(len(p).to_bytes(8, "little"))
        h.update(p)
    return h.hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    """Git blob SHA-1 (matches GitHub's per-file 'sha') for integrity checks."""
    data = Path(path).read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def _atomic_replace(tmp: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    _atomic_replace(tmp, path)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, default=str))


def atomic_write_parquet(path: str | Path, df: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".parquet")
    os.close(fd)
    df.to_parquet(tmp, index=False)
    _atomic_replace(tmp, path)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    """Append-only log (used for resumable caches). Each line is flushed and fsync'ed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def git_commit(repo_root: str | Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, timeout=10)
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        pass
    return "no-git"


def code_version(root: str | Path | None = None) -> str:
    """Content hash of src/, scripts/, configs/ and prompts/ (used as the code version: the project is not a git repo)."""
    root = Path(root) if root else Path(__file__).resolve().parents[3]
    files = sorted(p for d in ("src", "scripts", "configs", "prompts") for p in (root / d).rglob("*")
                   if p.is_file() and p.suffix in {".py", ".yaml", ".txt"} and "__pycache__" not in p.parts)
    return sha256_text(*[str(p.relative_to(root)).replace("\\", "/") + ":" + sha256_file(p) for p in files])[:16]


def env_snapshot() -> dict:
    snap: dict[str, Any] = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable}
    try:
        import torch

        snap.update(torch=torch.__version__, torch_cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            snap.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                        bf16=torch.cuda.is_bf16_supported())
    except Exception as e:  # noqa: BLE001
        snap["torch_error"] = repr(e)
    for mod in ("transformers", "spacy", "sklearn", "numpy", "pandas", "pyarrow", "scipy"):
        try:
            snap[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            snap[mod] = None
    return snap
