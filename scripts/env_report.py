"""Record the actual environment (hardware + software) to outputs/logs/env_report.json (gate G1 context)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import psutil  # noqa: E402

from hallucination_mg.config import PROJECT_ROOT, load_config  # noqa: E402
from hallucination_mg.utils.io import atomic_write_json, env_snapshot  # noqa: E402


def main():
    cfg = load_config()
    snap = env_snapshot()
    vm = psutil.virtual_memory()
    snap["ram_total_gb"] = round(vm.total / 2**30, 2)
    snap["ram_available_gb"] = round(vm.available / 2**30, 2)
    snap["cpu_logical"] = psutil.cpu_count()
    snap["cpu_physical"] = psutil.cpu_count(logical=False)
    du = shutil.disk_usage(cfg["paths"]["store_root"][:3])
    snap["disk_free_gb"] = round(du.free / 2**30, 1)
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,memory.used,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        snap["nvidia_smi"] = q.stdout.strip()
    except Exception as e:  # noqa: BLE001
        snap["nvidia_smi"] = repr(e)
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            snap["cuda_free_mib"], snap["cuda_total_mib"] = free // 2**20, total // 2**20
    except Exception:  # noqa: BLE001
        pass
    atomic_write_json(PROJECT_ROOT / "outputs" / "logs" / "env_report.json", snap)
    print(json.dumps(snap, indent=1))


if __name__ == "__main__":
    main()
