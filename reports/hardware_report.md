# Neutron Star — Stage A & B: Hardware & Training Environment Report

**Updated (UTC):** `2026-12-17` (Stage B `.train-venv` verified)  
**Host OS:** Windows 11 (`AMD64`)  
**CPU Data Environment (`.venv`):** `Python 3.12.10` (kept isolated and unmodified)  
**CUDA Training Environment (`.train-venv`):** Created and verified (`torch==2.14.1+cu126`, `transformers==5.27.1`, `datasets==5.2.0`, `accelerate==1.16.0`, `trl==1.20.0`, `peft==0.22.0`, `safetensors==0.8.0`)

---

## 1. Live Hardware & CUDA Verification (Stage B)

| Component | Measured Value | Notes & Operational Impact |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` | `torch.cuda.is_available() == True`, `device_count == 1` |
| **GPU VRAM Total / Free** | `6140.5 MiB` total / `5080.0 MiB` free | `~4.96 GiB` free at PyTorch check (Windows reserves ~1.0 GiB dynamically) |
| **BF16 Support** | `True` (`torch.cuda.is_bf16_supported()`) | Verified with `64x64` `torch.bfloat16` CUDA matmul test; no FP16 fallback needed |
| **CPU** | `12` logical cores | Sufficient for tokenization and future CPU-only offline evaluation |
| **System RAM Total / Available** | `15.61 GiB` total / **`1.92 GiB` free (`87.7%` load)** | Below `3.0 GiB` recommended safety margin (`ram_sufficient_for_model_load: false`) |
| **Disk (`C:\`)** | `200.48 GiB` free (Stage A) | Ample space for `.train-venv` and HF model cache |

---

## 2. Training Stack & Precision Decisions

- **Separate Virtual Environment:** Created `.train-venv` (pinned in [requirements-train.txt](file:///c:/Users/shiva/projects/TINY%20LLM/requirements-train.txt)) so `.venv` remains clean and CPU-only for data processing.
- **Ordinary LoRA without QLoRA/bitsandbytes:** Confirmed `torch.bfloat16` is natively supported (`bf16_supported: True`). Since `HuggingFaceTB/SmolLM2-360M-Instruct` in `BF16` is `~0.67 GiB` (`690.15 MiB`) against `5,080 MiB` free VRAM, standard LoRA (`peft` + `trl.SFTTrainer`) is used without `bitsandbytes`.
- **Reusable Health Check:** Run `.\.train-venv\Scripts\python.exe -m src.check_train_env` anytime to re-check CUDA, VRAM, BF16, and free host RAM before loading weights.

---

## 3. Remaining Blocker Before Model Loading (`Test GPU model loading`)

1. **Organizer / Mentor Checkpoint Approval:** Model weights have **not** been downloaded yet. Confirm approval for `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`) (or specify another approved repo + revision).
2. **System RAM Caution (`1.92 GiB` free):** While `1.92 GiB` may barely load a `360M` BF16 checkpoint (~`0.67 GiB` weights + PyTorch/HF overhead), freeing background apps to reach **`3.0+ GiB` free RAM** before loading weights and running Stage C/E is strongly recommended to prevent Windows pagefile thrashing.
