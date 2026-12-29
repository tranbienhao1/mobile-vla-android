# Changelog & Engineering Evolution (V1 → V10)

This document records the iterative engineering progression of **Mobile VLA Android** from early single-action prototypes to a quantized, rootless multi-touch on-device Vision-Language Agent.

---

## Summary of Verified Quantitative Progression (`V5 → V8.1`)

Evaluated on the fixed benchmark (`n = 30`, 3-action schema `tap / swipe / wait`) and unseen zero-shot benchmark (`n = 97` held-out games):

| Version | Fixed Eval (`n=30`) JSON Valid | Fixed Action Acc | Fixed Tap Median Err (0–1000) | Fixed `Hit ≤ 100` | Zero-Shot (`n=97`) Action Acc | Zero-Shot Tap Median Err | Zero-Shot `Hit ≤ 100` | Zero-Shot Swipe Mean Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V5** | `100.0%` | `96.7%` | — | — | — | — | — | — |
| **V6** | `96.7%` | `90.0%` | — | — | — | — | — | — |
| **V7** | `100.0%` | `96.7%` | `55.0` | `77.3%` | `79.4%` | `431.9` | `11.8%` | `333.8` |
| **V8.1** | **`100.0%`** | `86.7%` | **`49.0`** | **`86.4%`** | **`87.6%`** | **`176.9`** | **`35.0%`** | **`152.3%`** |

Key takeaway (`V7 → V8.1` on unseen games):
- **Zero-shot tap median error cut by `59%`** (`431.9 → 176.9`).
- **Zero-shot `Hit ≤ 100` nearly tripled** (`11.8% → 35.0%`).
- **Zero-shot swipe mean error cut by `54%`** (`333.8 → 152.3`).
- **Zero-shot action accuracy jumped `+8.2 pts`** (`79.4% → 87.6%`).

---

## Version-by-Version Engineering Log

### V1 – V4 — Early Exploratory Prototypes
- Built initial ADB screenshot capture + normalized `[0..1000]` JSON coordinate pipeline (`tap`, `swipe`, `wait`).
- Verified basic `llama.cpp` VLM inference on ARM Android (Termux) and established coordinate affine mapping across device orientations.

### V5 — Baseline Fine-Tune & Fixed Eval Harness
- Introduced standardized 30-sample fixed evaluation suite (`eval_set.jsonl`) and tap geometry diagnostics.
- Achieved **`100.0%` valid JSON** and **`96.7%` action accuracy** (`22/22` tap, `5/5` swipe, `2/3` wait).

### V6 — Swipe Diversity & Augmentation Experiments
- Tested expanded swipe diversity and horizontal mirror augmentation (`aug_mirror.py`).
- Observed slight JSON/action regression (`96.7%` JSON valid, `90.0%` action accuracy) without grammar constraints, motivating strict GBNF decoding in V7.

### V7 — GBNF Grammar-Constrained Decoding & Modal Pipeline
- Introduced **`actions_v7.gbnf`** to enforce valid normalized JSON at decode time (`100.0%` JSON valid on both fixed `30/30` and zero-shot `97/97` evals).
- Established reproducible Modal GPU fine-tuning + GGUF (`Q4_K_M`) export workflow.
- Fixed eval: `96.7%` action acc, `55.0` median tap error, `77.3%` `Hit ≤ 100`.
- Zero-shot eval exposed generalization gap on unseen games (`431.9` median tap error, `11.8%` `Hit ≤ 100`).

### V8 / V8.1 — Multi-Game Generalization & Dual-Agent Recovery
- Scaled multi-game training data and added dual-agent recovery architecture (`play_dual.py`: local VLM policy + secondary `Qwen3.5-2B` supervisor triggered on stuck/idle loops, automatically logging recovery samples to a flywheel dataset).
- Fixed eval: median tap error improved to **`49.0`**, `Hit ≤ 50` reached **`50.0%`**, and `Hit ≤ 100` reached **`86.4%`**.
- Zero-shot eval: major generalization jump — **`87.6%` action accuracy**, **`176.9` median tap error**, **`35.0%` `Hit ≤ 100`**, and **`152.3` swipe error**.

### V9 — 5-Action Multi-Touch (`PinchTool`), Full 414-Layer LoRA & `3.6×` ARM Speedup
- **Action Space Expansion (`actions_v9.gbnf`):** upgraded from 3 actions to **5 actions** — adding `move_jump` (concurrent thumbstick + Jump), `zoom` (2-finger pinch/spread `in`/`out`, levels `1–3`), and `tap` with optional `duration_ms` (Jump-Hold `150–1500ms`).
- **Rootless Multi-Touch Injection (`android/PinchTool.java`):** built a standalone Java `InputManager.injectInputEvent` DEX tool launched via `app_process` without requiring Android root.
- **Data Curation (`PACK_V9`):** scored `13,759` samples via automated visual critic (`12,681` kept, `92.2%`), packed **`10,509` rows** (`8,866` unique images, `1,248` 20:9 phone-aspect crops across **26 games**, `7/7` verification gates passed).
- **Training Architecture (`training/modal_train_v9.py`):** fine-tuned `Qwen2.5-VL-3B-Instruct` on Modal **H100 (BF16)** targeting all **`414` Linear layers** across Vision Encoder (`64`), Vision Merger (`2`), and LLM (`348`) with `r=64, alpha=128`, `sdpa`, and `LengthBucketSampler`.
- **On-Device ARM Optimization (Huawei MatePad `MRDI-W09`):**
  - Quantized vision projector (`mmproj-v9-q8_0.gguf`, `848 MB`) + `512×288` canvas + `t=8` cut end-to-end step latency **`3.6×`** from **`108.0s` → `29.6s`** (`9.9 tok/s` decode) while preserving identical tap coordinates (`(853, 818)`).

### V10 (In Progress) — 7-Action Human Multi-Touch Policy & Colab QLoRA
- **Action Space Expansion (`actions_v10.gbnf` + `PinchTool.java`):** upgraded to **7 actions**, adding:
  - **`move_tap`**: simultaneous left thumbstick + arbitrary right-side skill/interaction tap (`>= 40ms`).
  - **`move_swipe`**: simultaneous left thumbstick + right-side camera pan/drag.
  - Reduced `PinchTool` `jumpStartMs` from `120ms → 50ms` and minimum movement floor from `250ms → 150ms` for tight-platform short hops.
- **Protocol-B Human Multi-Touch Recorder (`recorder/record_human_v10.py`):**
  - Direct Linux `getevent -lt` capture over USB or Wireless ADB (`getevent -pl` + hex `0035`/`0036` fallback + touchscreen device priority).
  - Dynamic thumbstick anchor tracking (`x < 420, y > 380`), `1.4s` continuous-hold auto-chunking, `>= 45°` fast steering angle-split, symmetric zoom guard, and `17/17` passing unit tests.
- **Human Demonstration Dataset (`data/prepare_v10.py`):**
  - Recorded `4,419` raw multi-touch human samples across 3D platformer, RPG/UI, and combat genres + `5` Huawei recovery samples → cleaned to **`3,948` verified rows** (`112.01 MB`, dual-format recent-action-history prompts, visually verified via coordinate overlays).
- **Training (`training/train_v10_colab.ipynb`):** auto-preset Colab trainer supporting T4 (4-bit NF4 QLoRA, `414` LoRA layers, `82.7M` trainable params), L4, and A100/H100 with Drive checkpoint auto-resume and GGUF export.
