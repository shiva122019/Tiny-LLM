# Neutron Star — Stage A: Candidate Model Comparison & Selection Report

**Date (UTC):** `2026-12-17`  
**Status:** `AWAITING ORGANIZER / MENTOR APPROVAL` (No model weights downloaded; no training started)  
**Recommended Pilot Candidate:** `HuggingFaceTB/SmolLM2-360M-Instruct` (revision `a10cc1512eabd3dde888204e902eca88bddb4951`)

---

## 1. Hard Project Constraints

| Constraint | Requirement | Why It Matters for Model Selection |
| :--- | :--- | :--- |
| **Parameter Cap** | $\le 500{,}000{,}000$ learned parameters (including LoRA/adapters) | Models near 500M can breach the cap once LoRA layers are added. |
| **Quantized Model Size** | $\le 600\text{ MB}$ per quantized GGUF or ONNX student | Base model size + quantization overhead must comfortably stay under 600 MB. |
| **Inference Environment** | CPU-only, offline, no RAG/retrieval, $\le 1.75\text{ GiB}$ peak RAM | Smaller architectures and compact vocabularies leave safer KV-cache and runtime headroom. |
| **Student Token Budget** | Dataset A: `10M`, Dataset B: `15M`, Dataset C: `35M` (whole-event) | Includes prompts, targets, repeated epochs, and failed runs. |
| **Teacher Token Budget** | Up to `2M` total input + output tokens per team | Zero teacher tokens needed for Stage A or the initial `fict_qa` SFT pilot. |

---

## 2. Candidate Comparison (Verified via HF Hub Metadata, Zero Weights Downloaded)

All metadata below was collected directly from Hugging Face Hub `model_info`, `config.json`, `tokenizer_config.json`, and `generation_config.json` without downloading `.safetensors` or `.bin` weights.

| Metric | `SmolLM2-135M` | `SmolLM2-135M-Instruct` | `SmolLM2-360M` | `SmolLM2-360M-Instruct` *(Recommended)* | `Qwen2.5-0.5B` | `Qwen2.5-0.5B-Instruct` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HF Repo ID** | `HuggingFaceTB/SmolLM2-135M` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `HuggingFaceTB/SmolLM2-360M` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `Qwen/Qwen2.5-0.5B` | `Qwen/Qwen2.5-0.5B-Instruct` |
| **Revision (SHA)** | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | `a10cc1512eabd3dde888204e902eca88bddb4951` | `060db6499f32faf8b98477b0a26969ef7d8b9987` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| **License** | `apache-2.0` | `apache-2.0` | `apache-2.0` | `apache-2.0` | `apache-2.0` | `apache-2.0` |
| **Architecture** | `LlamaForCausalLM` (`llama`) | `LlamaForCausalLM` (`llama`) | `LlamaForCausalLM` (`llama`) | `LlamaForCausalLM` (`llama`) | `Qwen2ForCausalLM` (`qwen2`) | `Qwen2ForCausalLM` (`qwen2`) |
| **Base / Instruct** | Base | Instruction-tuned | Base | Instruction-tuned | Base | Instruction-tuned |
| **Exact Base Params** | `134,515,008` | `134,515,008` | `361,821,120` | `361,821,120` | `494,032,768` | `494,032,768` |
| **Layers / Hidden / MLP** | 30 / 576 / 1536 | 30 / 576 / 1536 | 32 / 960 / 2560 | 32 / 960 / 2560 | 24 / 896 / 4864 | 24 / 896 / 4864 |
| **Attention Heads (Q / KV)** | 9 / 3 (GQA) | 9 / 3 (GQA) | 15 / 5 (GQA) | 15 / 5 (GQA) | 14 / 2 (GQA) | 14 / 2 (GQA) |
| **Vocab Size** | `49,152` | `49,152` | `49,152` | `49,152` | `151,936` | `151,936` |
| **Tied Word Embeddings** | `true` | `true` | `true` | `true` | `true` | `true` |
| **Context Length** | `8,192` | `8,192` | `8,192` | `8,192` | `32,768` | `32,768` |
| **Native Dtype / Safetensors** | `bfloat16` (`256.60 MiB`) | `bfloat16` (`256.60 MiB`) | `bfloat16` (`690.15 MiB`) | `bfloat16` (`690.15 MiB`) | `bfloat16` (`942.32 MiB`) | `bfloat16` (`942.32 MiB`) |
| **Tokenizer Class** | `GPT2Tokenizer` | `GPT2Tokenizer` | `GPT2Tokenizer` | `GPT2Tokenizer` | `Qwen2Tokenizer` | `Qwen2Tokenizer` |
| **Chat Template** | No (`pad_token=null`) | Yes (`<\|im_start\|>` / `<\|im_end\|>`) | No (`pad_token=null`) | Yes (`<\|im_start\|>` / `<\|im_end\|>`) | Yes (tool/chat) | Yes (`<\|im_start\|>` / `<\|im_end\|>`) |
| **Published ONNX Sizes** | Not published | `int8`: 137.1 MB, `q4`: 182.1 MB | Not published | `int8`: 364.6 MB, `q4`: 387.9 MB | Not published | Not published |

---

## 3. Exact Parameter Budget Analysis (Base + LoRA Adapters vs. 500M Limit)

For Llama/Qwen2 architectures, each transformer layer has 7 linear projections eligible for LoRA:
- Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- MLP (SwiGLU): `gate_proj`, `up_proj`, `down_proj`

For a linear layer $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, adding LoRA of rank $r$ adds $r \cdot (d_{\text{in}} + d_{\text{out}})$ trainable parameters.

| Candidate Family | Base Params | LoRA Attn-Only ($r=8$) | Total (Attn $r=8$) | LoRA All-Linear ($r=8$) | Total (All $r=8$) | Remaining Budget ($r=8$ All) | LoRA All-Linear ($r=16$) | Total (All $r=16$) | Fits 500M? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **SmolLM2-135M (-Instruct)** | `134,515,008` | `921,600` | `135,436,608` | `2,442,240` | `136,957,248` | `+363,042,752` | `4,884,480` | `139,399,488` | **Yes (huge margin)** |
| **SmolLM2-360M (-Instruct)** | `361,821,120` | `1,638,400` | `363,459,520` | `4,341,760` | `366,162,880` | **`+133,837,120`** | `8,683,520` | `370,504,640` | **Yes (~134M margin)** |
| **Qwen2.5-0.5B (-Instruct)** | `494,032,768` | `1,081,344` | `495,114,112` | `4,399,104` | `498,431,872` | `+1,568,128` | `8,798,208` | **`502,830,976`** | **Risky (`r=16` EXCEEDS 500M)** |

### Key Takeaways on Parameter Budget
1. **Why not `Qwen2.5-0.5B` / `Qwen2.5-0.5B-Instruct` by default:** Its `494,032,768` base parameter count leaves only `5.97M` parameters of headroom. With all-linear LoRA at `r=8`, it sits at `498.43M` (`99.69%` of the cap), and increasing LoRA rank to `r=16` (`502.83M`) **violates the 500M limit**. Its `151,936`-token vocabulary also consumes `136.1M` parameters just in `embed_tokens`, and its `942 MiB` BF16 size requires aggressive 4-bit quantization to stay comfortably under 600 MB.
2. **Why `SmolLM2-360M-Instruct` over `SmolLM2-360M` (base):** Both share identical weights count (`361.82M`) and `LlamaForCausalLM` architecture (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). However, `SmolLM2-360M-Instruct` already has a verified ChatML template (`<|im_start|>`/`<|im_end|>`, `pad_token_id=2`) and instruction-following alignment—critical for Stage C zero-shot baseline evaluation (`UNKNOWN` abstention and false-premise correction) and Stage D/E SFT without inventing custom chat tokens.
3. **Why `SmolLM2-360M-Instruct` over `SmolLM2-135M-Instruct`:** At `361.8M` parameters, it provides ~2.7× the parametric capacity of 135M to store new fictional facts while still leaving `133.8M` parameter headroom under `500M`, fitting easily on the RTX 4050 (`~0.67 GiB` BF16 weights + `~66 MiB` LoRA/optimizer states), and offering official `INT8` (`364.6 MB`) / `Q4` (`387.9 MB`) ONNX artifacts well under `600 MB`. (`SmolLM2-135M-Instruct` remains an ideal fallback if speed/memory becomes constrained.)

---

## 4. Compatibility Summary (Transformers, PEFT, GPU & CPU Inference)

- **Transformers & PEFT:** Uses standard `LlamaForCausalLM` (`transformers` native) and `GPT2Tokenizer` (no `trust_remote_code=True` needed). Standard LoRA target modules: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` (or attention-only `["q_proj", "k_proj", "v_proj", "o_proj"]` for ultra-light runs).
- **6 GB VRAM Training Feasibility:** Base BF16 weights occupy `~0.67 GiB` (`690.15 MiB` on disk). With `r=8` LoRA (`~16.6 MiB` FP32 weights + `~16.6 MiB` grads + `~33.1 MiB` AdamW states = `~66 MiB`), `per_device_train_batch_size=1`, gradient checkpointing if needed, and `max_seq_length` around `512`, estimated peak training VRAM is well within the RTX 4050's `5,920 MiB` free VRAM.
- **CPU Offline Inference:** Official `onnx/model_int8.onnx` (`364.56 MB`) and `onnx/model_q4.onnx` (`387.94 MB`) verify that quantized `SmolLM2-360M-Instruct` sits well under both the `600 MB` storage cap and `1.75 GiB` peak CPU inference RAM cap.

---

## 5. Mentor / Organizer Approval Checklist (Blocking Gate)

Before downloading checkpoint weights, creating `.train-venv`, or starting baseline/SFT runs, please confirm approval on:

1. **Approved Student Checkpoint & Exact Revision:**
   - Recommended: `HuggingFaceTB/SmolLM2-360M-Instruct` at commit `a10cc1512eabd3dde888204e902eca88bddb4951` (Apache-2.0).
   - Confirm whether `Instruct` variants are permitted as the starting student checkpoint for the event, or if a base checkpoint (`HuggingFaceTB/SmolLM2-360M` at `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`) is required.
2. **GPU Training Permission:** Confirm that GPU-assisted LoRA training on the local NVIDIA RTX 4050 Laptop GPU is permitted by event rules (even though final evaluation inference is CPU-only offline).
3. **Evaluation Scoring Rule Clarification (Negation / Unknown / False-Premise):** Confirm the formal Week 1 scoring criteria for:
   - `UNKNOWN` responses (exact `"UNKNOWN"` string vs equivalent abstention phrasing such as `"The information is not provided"`).
   - `FALSE-PREMISE CORRECTION` (whether stating `"UNKNOWN"` when a premise is false is accepted or only an explicit factual correction receives full credit).
   - Negation handling in short factual answers.
4. **FictionalQA `fict_qa` Pilot Usage:** Confirm using a small verified subset (`128–256` examples) of existing `fict_qa` pairs for the Week 1 pilot while keeping all practice evaluation questions strictly disjoint (by `event_id` or held-out unseen questions—confirming organizer preference).
