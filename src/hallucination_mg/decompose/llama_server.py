"""Backend: official llama.cpp server binary (build pinned in configs/assets.yaml).

Implementation change vs Stage 4 (documented in docs/implementation_changes.md): llama-cpp-python
0.3.38 has no prebuilt CUDA wheel for Windows/py3.11 and building it needs the CUDA toolkit + MSVC,
which are not installed. The official llama.cpp release binary is the same inference engine.
Determinism settings: temperature 0 (greedy), cache_prompt=false, a single slot (-np 1), fixed seed.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import requests


class LlamaServer:
    def __init__(self, exe: str | Path, model: str | Path, host: str = "127.0.0.1", port: int = 8089,
                 n_ctx: int = 4096, n_gpu_layers: int = 99, cache_type_k: str = "f16", cache_type_v: str = "f16",
                 log_path: str | Path | None = None):
        self.exe, self.model = str(exe), str(model)
        self.host, self.port = host, port
        self.args = ["-m", self.model, "--host", host, "--port", str(port), "-c", str(n_ctx), "-ngl", str(n_gpu_layers),
                     "-np", "1", "--cache-type-k", cache_type_k, "--cache-type-v", cache_type_v, "--no-webui"]
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout: float = 300) -> float:
        t0 = time.time()
        log = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen([self.exe, *self.args], stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self.proc.returncode}); see {self.log_path}")
            try:
                r = requests.get(self.url + "/health", timeout=2)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    return time.time() - t0
            except requests.RequestException:
                pass
            time.sleep(1.0)
        self.stop()
        raise TimeoutError("llama-server did not become healthy")

    def props(self) -> dict:
        return requests.get(self.url + "/props", timeout=10).json()

    def complete(self, prompt: str, *, grammar: str | None, n_predict: int, temperature: float = 0.0,
                 repeat_penalty: float = 1.05, seed: int = 0, timeout: float = 180) -> dict:
        payload = {"prompt": prompt, "n_predict": n_predict, "temperature": temperature, "top_k": 1,
                   "repeat_penalty": repeat_penalty, "seed": seed, "cache_prompt": False, "stream": False}
        if grammar:
            payload["grammar"] = grammar
        r = requests.post(self.url + "/completion", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
