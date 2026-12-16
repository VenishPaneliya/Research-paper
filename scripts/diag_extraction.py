"""DIAGNOSTIC (dev data only, nothing cached): why does greedy extraction hit max_tokens?
Compares decoding variants on a few dev-pilot sentences and stores raw outputs + server stop fields."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hallucination_mg.config import PROJECT_ROOT, load_assets, load_config  # noqa: E402
from hallucination_mg.decompose import prompt as P  # noqa: E402
from hallucination_mg.decompose.llama_server import LlamaServer  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json  # noqa: E402
from run_pilot import load_units  # noqa: E402

VARIANTS = {
    "A_grammar_v2_rp1.05": dict(grammar=True, repeat_penalty=1.05),
    "B_nogrammar_rp1.05": dict(grammar=False, repeat_penalty=1.05),
    "C_grammar_rp1.15": dict(grammar=True, repeat_penalty=1.15),
    "D_nogrammar_rp1.0": dict(grammar=False, repeat_penalty=1.0),
}


def main():
    cfg, assets = load_config(), load_assets()
    units, _, _ = load_units("devpilot", cfg, need_claims=False)
    picks = [(units[0], 1), (units[12], 0), (units[25], 2)]  # one per task (sample is task-ordered)
    rt = json.loads((PROJECT_ROOT / "outputs/logs/download_llama_cpp.json").read_text())["record"]
    gg = json.loads((PROJECT_ROOT / "outputs/logs/download_extractor_gguf.json").read_text())["record"]
    model = gg["files"][assets["models"]["extractor_gguf"]["files"][0]]["path"]
    dc = cfg["decompose"]
    srv = LlamaServer(rt["llama_server"], model, dc["server_host"], dc["server_port"], 4096, 99,
                      log_path=PROJECT_ROOT / "outputs/pilots/devpilot/diag_server.log")
    srv.start()
    res = []
    try:
        for u, i in picks:
            i = min(i, len(u.sentences) - 1)
            prompt = P.chatml(P.render_user([s.text for s in u.sentences], i, u.question))
            for name, v in VARIANTS.items():
                out = srv.complete(prompt, grammar=P.GRAMMAR_BULLETS if v["grammar"] else None, n_predict=384,
                                   temperature=0.0, repeat_penalty=v["repeat_penalty"])
                res.append({"task": u.task, "sentence": u.sentences[i].text, "variant": name,
                            "tokens_out": out.get("tokens_predicted"), "stop_type": out.get("stop_type"),
                            "stopped_limit": out.get("stopped_limit"), "stopped_eos": out.get("stopped_eos"),
                            "stopping_word": out.get("stopping_word"), "keys": sorted(out.keys())[:40],
                            "raw": out.get("content", "")})
                print(u.task, name, out.get("tokens_predicted"), out.get("stop_type"), repr(out.get("content", "")[:200]))
    finally:
        srv.stop()
    atomic_write_json(PROJECT_ROOT / "outputs/pilots/devpilot/diag_extraction.json", res)


if __name__ == "__main__":
    main()
