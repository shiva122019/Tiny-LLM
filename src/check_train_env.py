"""Verify isolated CUDA training environment (.train-venv) without downloading weights.

Usage:
    .\\.train-venv\\Scripts\\python.exe -m src.check_train_env
"""

from __future__ import annotations

import json
import sys

import accelerate
import datasets
import peft
import psutil
import safetensors
import torch
import transformers
import trl


def collect_training_env_status(min_recommended_ram_gib: float = 3.0) -> dict[str, object]:
    """Inspect PyTorch CUDA availability, VRAM, BF16 support, and system RAM."""
    cuda_ok = torch.cuda.is_available()
    vram_free_mib = 0.0
    vram_total_mib = 0.0
    device_name = None
    bf16_ok = False
    cuda_matmul_ok = False

    if cuda_ok:
        device_name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        vram_free_mib = round(free_b / (1024**2), 1)
        vram_total_mib = round(total_b / (1024**2), 1)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if bf16_ok else torch.float16
        t = torch.randn(64, 64, device="cuda", dtype=dtype)
        out = t @ t
        cuda_matmul_ok = out.shape == (64, 64) and out.dtype == dtype
        del t, out
        torch.cuda.empty_cache()

    vm = psutil.virtual_memory()
    ram_avail_gib = round(vm.available / (1024**3), 2)
    ram_total_gib = round(vm.total / (1024**3), 2)

    return {
        "python_version": sys.version.split()[0],
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "accelerate": accelerate.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
            "safetensors": safetensors.__version__,
        },
        "cuda_available": cuda_ok,
        "device_name": device_name,
        "vram_free_mib": vram_free_mib,
        "vram_total_mib": vram_total_mib,
        "bf16_supported": bf16_ok,
        "selected_precision": "bfloat16" if bf16_ok else "float16",
        "cuda_matmul_test_passed": cuda_matmul_ok,
        "ram_total_gib": ram_total_gib,
        "ram_avail_gib": ram_avail_gib,
        "ram_used_pct": vm.percent,
        "ram_sufficient_for_model_load": ram_avail_gib >= min_recommended_ram_gib,
        "min_recommended_ram_gib": min_recommended_ram_gib,
    }


def main() -> None:
    report = collect_training_env_status()
    print(json.dumps(report, indent=2))
    if not report["ram_sufficient_for_model_load"]:
        print(
            f"\nWARNING: Available system RAM ({report['ram_avail_gib']} GiB) is below the "
            f"recommended {report['min_recommended_ram_gib']} GiB safety threshold for model loading. "
            "Close heavy background apps before loading model weights.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
