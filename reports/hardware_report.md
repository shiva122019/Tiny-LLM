# Neutron Star — Stage A: Hardware & Environment Readiness Report

**Measured (UTC):** `2026-12-17` (Stage A live check)  
**Host OS:** Windows 11 (`AMD64`)  
**Existing CPU Data Environment:** `.venv` (`Python 3.12.10` — kept untouched for Week 1 preprocessing)  
**Training Environment (`.train-venv`):** Not yet created (blocked pending organizer checkpoint approval)

---

## 1. Live Hardware Measurements

| Component | Measured Value | Notes & Operational Impact |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` | `nvidia-smi` driver `595.71`, CUDA Driver `13.2` |
| **GPU VRAM Total / Free / Used** | `6141 MiB` total / `5920 MiB` free / `0 MiB` used | ~221 MiB used by Windows desktop compositor; `~5.78 GiB` available for PyTorch CUDA |
| **GPU Temperature (Idle)** | `64 °C` | Monitor thermals during multi-minute training runs |
| **CPU** | `12` logical cores | Sufficient for tokenization, data loading, and future CPU-only inference |
| **System RAM Total / Available** | `15.61 GiB` total / **`1.43 GiB` free (`90%` load)** | **WARNING — CRITICAL BOTTLENECK** (see Section 2) |
| **Disk (`C:\`)** | `200.48 GiB` free / `475.37 GiB` total | Ample space for `.train-venv`, PyTorch CUDA wheels, and HF cache |

---

## 2. Critical Memory Warning & Pre-Stage-B Action Required

> [!WARNING]
> **Low Free System RAM (`1.43 GiB` available / `90%` load):**
> Although the GPU has `5,920 MiB` of free VRAM, loading PyTorch + Transformers + safetensors weights on Windows first allocates CPU host RAM (~1.0–2.0 GiB transiently even for a 360M model) before moving tensors to CUDA. Running Stage B/C/E at `1.43 GiB` free RAM risks heavy Windows pagefile thrashing or process termination (`MemoryError`).
>
> **Action required before Stage B:** Close memory-heavy background applications (browser tabs, extra IDEs, Electron apps) so that at least **`4.0+ GiB`** of physical RAM is free before installing PyTorch or loading any checkpoint.

---

## 3. Planned Training Stack (For Stage B After Approval)

To avoid breaking the existing CPU-only `.venv` data pipeline, Stage B will create a separate isolated virtual environment `.train-venv`:

- **Precision strategy (RTX 4050 Ada Lovelace, Compute Capability 8.9):**
  - Check `torch.cuda.is_available()` and `torch.cuda.is_bf16_supported()` dynamically in Stage B.
  - Ada Lovelace (`RTX 4050`) natively supports `BF16` in hardware, which avoids FP16 gradient scaling instability; fall back to `FP16` only if `is_bf16_supported()` returns `False`.
- **Adapter strategy:**
  - Use **standard LoRA** (`peft` + `trl.SFTTrainer`) in `BF16` base precision—**do not use QLoRA or `bitsandbytes`** unless a VRAM bottleneck is actually observed (`SmolLM2-360M-Instruct` in `BF16` is only `~0.67 GiB`).
- **Planned pinned dependencies (`requirements-train.txt`, created in Stage B):**
  - `torch` (CUDA build matching driver support, e.g. `cu124`/`cu126` stable wheel)
  - `transformers`, `datasets`, `accelerate`, `trl`, `peft`, `safetensors`
