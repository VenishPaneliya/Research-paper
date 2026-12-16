"""Download pinned assets (dataset, models, llama.cpp runtime, prompt sources) and verify hashes.

Usage:
    python scripts/download_assets.py --what dataset prompts            # small
    python scripts/download_assets.py --what v1 v2 extractor_gguf llama_cpp
    python scripts/download_assets.py --what v1_base_fallback            # only if needed

Writes a JSON verification record to outputs/logs/download_<what>.json.
Idempotent: files already present with the correct hash are not re-downloaded.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config, store_path  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json, git_blob_sha1, sha256_file  # noqa: E402


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "hmg-research"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def get_dataset(cfg, assets) -> dict:
    ds = assets["dataset"]["ragtruth"]
    out = {}
    for name, meta in ds["files"].items():
        dest = store_path(cfg, "data", "raw", "ragtruth", name)
        if not dest.exists() or git_blob_sha1(dest) != meta["git_blob_sha1"]:
            _download(meta["url"], dest)
        blob = git_blob_sha1(dest)
        ok = blob == meta["git_blob_sha1"] and dest.stat().st_size == meta["bytes"]
        out[name] = {"path": str(dest), "bytes": dest.stat().st_size, "git_blob_sha1": blob,
                     "sha256": sha256_file(dest), "verified": ok}
        if not ok:
            raise SystemExit(f"Integrity check FAILED for {name}")
    return out


def get_prompts(cfg, assets) -> dict:
    p = assets["prompts"]["veriscore"]
    out = {}
    for name, url in p["files"].items():
        dest = PROJECT_ROOT / "prompts" / "veriscore" / name
        if not dest.exists():
            _download(url, dest)
        out[name] = {"path": str(dest), "sha256": sha256_file(dest), "commit": p["commit"], "license": p["license"]}
    return out


def _download_resumable(url: str, dest: Path) -> None:
    """Plain HTTP download with Range-resume into <dest>.part (visible progress, survives interruption)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "hmg-research"}
    if done:
        headers["Range"] = f"bytes={done}-"
    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
        if r.status_code == 200 and done:  # server ignored Range -> restart
            done = 0
            part.unlink()
        r.raise_for_status()
        with open(part, "ab") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    part.replace(dest)


def get_model_direct(cfg, assets, key: str) -> dict:
    """Same pinned revision + sha256 checks as get_model, but via direct resolve URLs (no hub client)."""
    m = assets["models"][key]
    root = store_path(cfg, "models", "direct", m["repo_id"].replace("/", "--"), m["revision"])
    out = {"repo_id": m["repo_id"], "revision": m["revision"], "files": {}, "method": "direct-http"}
    for fname in m["files"]:
        dest = root / fname
        url = f"https://huggingface.co/{m['repo_id']}/resolve/{m['revision']}/{fname}"
        if not dest.exists():
            try:
                _download_resumable(url, dest)
            except requests.HTTPError as e:
                out["files"][fname] = {"error": repr(e)[:300]}
                continue
        rec = {"path": str(dest), "bytes": dest.stat().st_size}
        if fname in m.get("verify", {}):
            digest = sha256_file(dest)
            rec.update(sha256=digest, verified=digest == m["verify"][fname])
            if not rec["verified"]:
                dest.rename(dest.with_suffix(dest.suffix + ".BADHASH"))
                raise SystemExit(f"Hash mismatch for {m['repo_id']}/{fname}")
        out["files"][fname] = rec
    return out


def get_model(cfg, assets, key: str) -> dict:
    from huggingface_hub import hf_hub_download

    m = assets["models"][key]
    cache_dir = store_path(cfg, "models", "hf")
    out = {"repo_id": m["repo_id"], "revision": m["revision"], "files": {}}
    for fname in m["files"]:
        try:
            path = hf_hub_download(m["repo_id"], fname, revision=m["revision"], cache_dir=str(cache_dir))
        except Exception as e:  # noqa: BLE001
            out["files"][fname] = {"error": repr(e)[:300]}
            continue
        rec = {"path": path, "bytes": Path(path).stat().st_size}
        if fname in m.get("verify", {}):
            digest = sha256_file(path)
            rec.update(sha256=digest, verified=digest == m["verify"][fname])
            if not rec["verified"]:
                raise SystemExit(f"Hash mismatch for {m['repo_id']}/{fname}")
        out["files"][fname] = rec
    return out


def get_llama_cpp(cfg, assets) -> dict:
    rt = assets["runtime"]["llama_cpp"]
    root = store_path(cfg, "runtime", "llama.cpp", rt["tag"])
    out = {"tag": rt["tag"], "dir": str(root), "assets": {}}
    for name, meta in rt["assets"].items():
        z = store_path(cfg, "runtime", "downloads", name)
        if not z.exists() or sha256_file(z) != meta["sha256"]:
            _download(meta["url"], z)
        digest = sha256_file(z)
        if digest != meta["sha256"]:
            raise SystemExit(f"Hash mismatch for {name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        out["assets"][name] = {"sha256": digest, "verified": True}
    exe = next(root.rglob("llama-server.exe"), None)
    out["llama_server"] = str(exe) if exe else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", required=True,
                    choices=["dataset", "prompts", "v1", "v1_base_fallback", "v2", "extractor_gguf",
                             "extractor_fallback_gguf", "llama_cpp"])
    ap.add_argument("--direct", action="store_true", help="plain HTTP resolve URLs with resume (no hub client)")
    args = ap.parse_args()
    cfg, assets = load_config(), load_assets()
    for what in args.what:
        t0 = time.time()
        if what == "dataset":
            rec = get_dataset(cfg, assets)
        elif what == "prompts":
            rec = get_prompts(cfg, assets)
        elif what == "llama_cpp":
            rec = get_llama_cpp(cfg, assets)
        else:
            rec = get_model_direct(cfg, assets, what) if args.direct else get_model(cfg, assets, what)
        rec = {"what": what, "seconds": round(time.time() - t0, 1), "record": rec}
        atomic_write_json(PROJECT_ROOT / "outputs" / "logs" / f"download_{what}.json", rec)
        print(what, "OK", f"{rec['seconds']}s")


if __name__ == "__main__":
    main()
