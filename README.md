# Mobile VLA Android (V9 / V10)

An end-to-end research pipeline for **on-device Vision-Language Agents (VLA)** controlling mobile GUIs and 3D interactive Android environments **100% locally without root access**.

We fine-tune **Qwen2.5-VL-3B-Instruct** across the vision encoder, vision merger, and LLM (414 LoRA target layers) on curated multi-touch human demonstration data, quantize to GGUF (`Q4_K_M` + `Q8_0` vision projector), and execute grammar-constrained JSON actions directly on ARM Android devices via `llama.cpp` and a custom rootless multi-touch injector (`PinchTool`).

---

## Architecture Pipeline

```text
Android Device (getevent -lt Protocol B)
   │  captures 1- and 2-finger gestures + pre-action frames
   ▼
recorder/record_human_v10.py
   │  anchor tracking, >=45° steering split, 1.4s chunking, 7 actions
   ▼
data/prepare_v10.py
   │  dHash deduplication, dual-format action-history prompts, QA gates
   ▼
training/modal_train_v9.py (Modal H100 BF16) | training/train_v10_colab.ipynb (Colab T4/L4/A100)
   │  LoRA across Vision Encoder + Merger + LLM -> CPU GGUF export
   ▼
llama.cpp + grammars/actions_v{9,10}.gbnf
   │  strict grammar-constrained JSON decoding on ARM Android
   ▼
android/PinchTool.java (rootless app_process MotionEvent injector)
   └─ executes tap/hold, swipe, move_jump, move_tap, move_swipe, zoom, wait
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `recorder/record_human_v10.py` | Rootless ADB multi-touch demonstration recorder (Protocol B `getevent -lt`, `17/17` built-in unit tests). |
| `data/prepare_v10.py` | Dataset curation, `dhash_delta == 0` spam deduplication, dual-format action-history prompting, and preview renderer. |
| `training/modal_train_v9.py` | Modal H100 BF16 LoRA trainer (`r=64, alpha=128`, 414 layers) + CPU-only GGUF (`Q4_K_M`, `mmproj F16/Q8_0`) exporter. |
| `training/train_v10_colab.ipynb` | Auto-preset Google Colab notebook supporting T4 (4-bit QLoRA), L4 (BF16), and A100/H100 (BF16). |
| `android/PinchTool.java` | Rootless Java `InputManager.injectInputEvent` tool for concurrent 2-finger `move_jump`, `move_tap`, `move_swipe`, and `pinch/spread`. |
| `grammars/actions_v9.gbnf` | GBNF grammar enforcing the 5-action V9 JSON schema. |
| `grammars/actions_v10.gbnf` | GBNF grammar enforcing the 7-action V10 JSON schema. |

---

## Dataset Summary

- **V9 Curated Multi-Game Dataset (`PACK_V9`):** `10,509` rows (`8,866` unique images, `1,248` 20:9 phone-augmented crops, `26` games, `7/7` verification gates passed).
- **V10 Multi-Touch Human Demonstrations (`human_v10_clean.zip`):** `3,948` cleaned rows (filtered from `4,424` raw samples including Huawei on-device recovery logs):
  - Games: `tower_of_hell` (`2,432`), `anime_pixel_legends` (`884`), `bedwars` (`627`), recovery (`5`).
  - Actions: `move_jump` (`1,347`), `tap` (`1,176`), `swipe` (`723`), `move_swipe` (`545`), `zoom` (`82`), `move_tap` (`75`).

---

## Action Space Evolution (V9 → V10)

| Version | Actions Supported | Highlights |
| :--- | :--- | :--- |
| **V9** | `tap` (+`duration_ms`), `swipe`, `move_jump`, `zoom`, `wait` | Trained 800 steps on Modal H100 (`414` LoRA layers, BF16). Deployed on Huawei MatePad (`MRDI-W09`). |
| **V10** | Adds **`move_tap`** & **`move_swipe`** (7 total) | Dynamic thumbstick anchor tracking, `>=45°` fast steering split, `50ms` jump-start latency, dual-format action-history prompts. |

---

## Version Evolution (`V1 → V10`)

See the full iterative engineering log and evaluation tables in **[CHANGELOG.md](CHANGELOG.md)**:

- **V1–V6:** Initial ADB normalized `[0..1000]` pipeline, 30-sample fixed eval harness (`100%` JSON valid, `96.7%` fixed action acc on V5), and swipe augmentation ablations.
- **V7 → V8.1:** Added GBNF grammar decoding (`100%` JSON valid) and expanded multi-game data + dual-agent recovery — cutting **unseen zero-shot tap median error by `59%`** (`431.9 → 176.9`), nearly **tripling `Hit ≤ 100`** (`11.8% → 35.0%`), and lifting zero-shot action accuracy from **`79.4% → 87.6%`** (`n = 97`).
- **V9:** Expanded to **5 actions** (`+move_jump`, `+zoom`, `+tap duration_ms`), built rootless `PinchTool.java`, trained **414 LoRA layers** (Vision+Merger+LLM) on Modal H100 over `10,509` curated samples (`26` games), and achieved a **`3.6×` ARM inference speedup** (`108.0s → 29.6s`).
- **V10 (In Progress):** Expanded to **7 actions** (`+move_tap`, `+move_swipe`), built Protocol-B multi-touch human recorder (`17/17` tests, anchor tracking, `>=45°` fast steering split), curated `3,948` human multi-touch samples, and added auto-preset Colab T4/L4/A100 training.

---

## On-Device ARM Benchmark (V9, Huawei MatePad `MRDI-W09`)

Tested with `roblox-vlm-v9.gguf` (`Q4_K_M`, `1.93 GB`), `t=8`, `--poll 100`, `--ctx 1024`:

| Vision Projector (`mmproj`) | Canvas Resolution | Step Latency | Notes |
| :--- | :---: | :---: | :--- |
| `F16` (`1.34 GB`) | `640×360` | `108.0 s` | Baseline (`pp=105.4s`). |
| `Q8_0` (`0.85 GB`) | `640×360` | `48.0 – 51.6 s` | `2.1×` faster, same action. |
| `Q8_0` (`0.85 GB`) | `560×315` | `39.6 s` | Identical tap coordinates. |
| **`Q8_0` (`0.85 GB`)** | **`512×288`** | **`29.6 s`** | **`3.6×` speedup**, identical tap `(853, 818)`, `9.9 tok/s` decode (default). |
| `Q8_0` (`0.85 GB`) | `448×252` | `26.0 s` | Action drifted (`swipe` instead of `tap`); rejected. |

---

## Quick Start

### 1. Run Recorder Self-Tests (17/17 Assertions)
```bash
python recorder/record_human_v10.py --self-test
```

### 2. Record Human Demonstrations on Android (USB or Wireless ADB)
```bash
python recorder/record_human_v10.py --adb-target <serial_or_ip:port> --game tower_of_hell
```

### 3. Clean & Package Dataset
```bash
python data/prepare_v10.py
```

### 4. Build `PinchTool` (`pinch.dex`) for Android
```bash
javac -source 11 -target 11 -cp "$ANDROID_HOME/platforms/android-35/android.jar" android/PinchTool.java -d out
"$ANDROID_HOME/build-tools/35.0.0/d8" --output . out/PinchTool.class
mv classes.dex pinch.dex
adb push pinch.dex /data/local/tmp/pinch.dex
```

### 5. Train & Export GGUF
- **Modal H100 (BF16):** `modal run training/modal_train_v9.py`
- **Google Colab (T4 / L4 / A100):** open `training/train_v10_colab.ipynb` and upload `human_v10_clean.zip` to `MyDrive/RobloxV10/`.

---

## Roadmap

- **V10 (In Progress):** 7-action multi-touch human policy & quantized ARM deployment.
- **V11–V12:** Full multi-game H100 merge (`PACK_V9` + `human_v10_clean` + on-device recovery flywheel) and stuck-loop history conditioning.
- **V13–V18:** Multi-frame temporal awareness (`t-1, t`) and DPO preference tuning from success/failure rollouts.
- **V19–V20:** Zero-shot generalization benchmark suite across unseen mobile environments.

---

## Acknowledgments

- Compute for V9 LoRA fine-tuning (H100) and CPU GGUF quantization was powered by **[Modal](https://modal.com)**.
- Built on top of [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

MIT License — see [LICENSE](LICENSE).
