"""v9 = 26 games (Huawei 3:2 + MuMu VM1 20:9 + _p20_ phone aug) + 5 actions
(tap[+duration_ms], swipe, move_jump, zoom, wait) + Vision Encoder + Merger + LLM LoRA (r=64, alpha=128).

Split execution for Modal $4.23 budget discipline:
  1. train_lora_h100 : NVIDIA H100 (80 GB), pure BF16, no grad checkpointing, adamw_torch_fused, 2 epochs
  2. export_gguf_cpu : CPU-only (8 vCPU, 32 GB RAM) -> /vol/output_v9/{roblox-vlm-v9.gguf, mmproj-v9.gguf, mmproj-v9-q8_0.gguf}
"""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import modal

# === CONFIG ===
APP_NAME = "roblox-vlm-lora-v9"
VOLUME_NAME = "roblox-ai-vol"
BASE_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
QUANT_TYPE = "Q4_K_M"
DEFAULT_EPOCHS = 1.5
DEFAULT_LR = 1.5e-4
WARMUP_RATIO = 0.05
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
TRAIN_BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4

MAX_W, MAX_H = 640, 360
MAX_PIXELS = MAX_W * MAX_H
MIN_PIXELS = 64 * 28 * 28
# ==============

VOL_MOUNT = "/vol"
DATASET_ZIP = f"{VOL_MOUNT}/dataset/roblox_dataset_v9.zip"
CHECKPOINT_DIR = f"{VOL_MOUNT}/checkpoints_v9"
OUTPUT_DIR = f"{VOL_MOUNT}/output_v9"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.49.0,<5.0.0",
        "peft>=0.14.0",
        "accelerate>=1.2.0",
        "bitsandbytes>=0.45.0",
        "pillow>=10.0.0",
        "qwen-vl-utils>=0.0.10",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "gguf>=0.10.0",
        "torchvision",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_CUDA=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-quantize -j4",
    )
)

SYSTEM_PROMPT = (
    "You are an autonomous Roblox game player. "
    "Given the current game screen (and optional UI_TEXT / Recent action history / Goal), "
    "output exactly one compact JSON action using normalized [0..1000] coordinates: "
    '{"action":"tap","x":500,"y":500} (optional "duration_ms" for hold/jump-hold), '
    '{"action":"swipe","x1":200,"y1":700,"x2":300,"y2":550,"duration_ms":350}, '
    '{"action":"move_jump","x1":140,"y1":760,"x2":140,"y2":520,"duration_ms":750,"jump_ms":180}, '
    '{"action":"zoom","dir":"out","amount":2}, or '
    '{"action":"wait"}.'
)


def _format_target_json(rec: dict) -> str:
    action = str(rec["action"]).strip().lower()
    if action == "tap":
        obj: dict = {"action": "tap", "x": int(rec["x"]), "y": int(rec["y"])}
        if rec.get("duration_ms") is not None:
            obj["duration_ms"] = int(rec["duration_ms"])
    elif action == "swipe":
        obj = {
            "action": "swipe",
            "x1": int(rec["x1"]),
            "y1": int(rec["y1"]),
            "x2": int(rec["x2"]),
            "y2": int(rec["y2"]),
            "duration_ms": int(rec.get("duration_ms", 350)),
        }
    elif action == "move_jump":
        obj = {
            "action": "move_jump",
            "x1": int(rec["x1"]),
            "y1": int(rec["y1"]),
            "x2": int(rec["x2"]),
            "y2": int(rec["y2"]),
            "duration_ms": int(rec.get("duration_ms", 750)),
            "jump_ms": int(rec.get("jump_ms", 180)),
        }
    elif action == "zoom":
        obj = {
            "action": "zoom",
            "dir": str(rec.get("dir", "out")),
            "amount": int(rec.get("amount", 2)),
        }
    else:
        obj = {"action": "wait"}
    return json.dumps(obj, separators=(",", ":"))


@app.function(
    image=train_image,
    gpu="H100",
    timeout=7200,
    volumes={VOL_MOUNT: volume},
)
def train_lora_h100(
    model_id: str = BASE_MODEL_ID,
    epochs: float = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    smoke_steps: int = 0,
) -> dict[str, str]:
    import gc
    import os
    import time

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from torch.utils.data import Dataset
    from transformers import (
        AutoProcessor,
        Qwen2_5_VLForConditionalGeneration,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    torch.backends.cuda.matmul.allow_tf32 = True

    class VolumeCommitCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            volume.commit()
            return control

    volume.reload()
    print(f"transformers={transformers.__version__} torch={torch.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU={torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

    zip_file = Path(DATASET_ZIP)
    if not zip_file.is_file():
        raise FileNotFoundError(f"Missing {DATASET_ZIP} on Volume '{VOLUME_NAME}'.")

    work_ds = Path("/tmp/roblox_dataset_v9")
    work_ds.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_file, "r") as zf:
        zf.extractall(work_ds)

    jsonl_path = work_ds / "dataset.jsonl"
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("dataset.jsonl empty.")

    print(f"Loaded {len(records)} v9 samples for {model_id} on H100 (BF16 LoRA r={LORA_R}/a={LORA_ALPHA})", flush=True)
    seen_acts: set[str] = set()
    for r in records:
        a = str(r.get("action", ""))
        if a not in seen_acts:
            seen_acts.add(a)
            print(f"  [SAMPLE {a}] target={_format_target_json(r)} img={r.get('image')}", flush=True)
        if len(seen_acts) >= 5:
            break

    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )
    tok = processor.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.config.use_cache = False

    # Dynamically target LLM projections + Vision Encoder (qkv, proj) + Vision Merger Linear layers
    llm_leaf = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    vis_leaf = {"qkv", "proj"}
    target_names: list[str] = []
    cnt_llm = cnt_vis = cnt_merger = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "lm_head" in name:
            continue
        leaf = name.split(".")[-1]
        if "visual.merger" in name:
            target_names.append(name)
            cnt_merger += 1
        elif "visual." in name and leaf in vis_leaf:
            target_names.append(name)
            cnt_vis += 1
        elif leaf in llm_leaf:
            target_names.append(name)
            cnt_llm += 1
    if not target_names:
        raise RuntimeError("No target linear layers discovered for LoRA!")
    print(f"[LORA TARGETS] llm={cnt_llm} vision={cnt_vis} merger={cnt_merger} total={len(target_names)}", flush=True)

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_names,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    image_token_ids: set[int] = set()
    for tname in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|image|>"):
        tid = tok.convert_tokens_to_ids(tname)
        if tid is not None and tid != tok.unk_token_id:
            image_token_ids.add(int(tid))

    assistant_header = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]

    def _find_last_subseq(seq: list[int], sub: list[int]) -> int:
        for i in range(len(seq) - len(sub), -1, -1):
            if seq[i : i + len(sub)] == sub:
                return i
        return -1

    def _letterbox(img: "Image.Image") -> "Image.Image":
        if img.size == (MAX_W, MAX_H):
            return img
        w, h = img.size
        scale = min(MAX_W / w, MAX_H / h)
        cw = min(MAX_W, max(28, int(w * scale)))
        ch = min(MAX_H, max(28, int(h * scale)))
        img = img.resize((cw, ch), Image.BILINEAR)
        canvas = Image.new("RGB", (MAX_W, MAX_H), (0, 0, 0))
        canvas.paste(img, ((MAX_W - cw) // 2, (MAX_H - ch) // 2))
        return canvas

    class ActionDataset(Dataset):
        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, idx: int) -> dict:
            rec = records[idx]
            with Image.open(work_ds / rec["image"]) as im:
                img = _letterbox(im.convert("RGB"))
            user_text = str(rec.get("user_prompt") or "Next action JSON:")
            target = _format_target_json(rec)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": user_text},
                    ],
                },
                {"role": "assistant", "content": target},
            ]
            text = processor.apply_chat_template(messages, tokenize=False)
            return {"text": text, "image": img}

    debug_state = {"printed": False}

    def collate_fn(batch: list[dict]) -> dict:
        texts = [b["text"] for b in batch]
        images = [b["image"] for b in batch]
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
        input_ids = inputs["input_ids"]
        attn = inputs.get("attention_mask")
        labels = input_ids.clone()

        for row in range(input_ids.size(0)):
            if attn is not None:
                valid = attn[row].bool()
                seq = input_ids[row][valid].tolist()
            else:
                seq = input_ids[row].tolist()
            pos = _find_last_subseq(seq, assistant_header)
            if pos < 0:
                raise RuntimeError("Missing '<|im_start|>assistant' header in sequence.")
            answer_start = pos + len(assistant_header)
            if attn is not None:
                valid_idx = valid.nonzero(as_tuple=True)[0]
                labels[row, valid_idx[:answer_start]] = -100
            else:
                labels[row, :answer_start] = -100

        if pad_id is not None:
            labels[labels == pad_id] = -100
        for tid in image_token_ids:
            labels[input_ids == tid] = -100

        inputs["labels"] = labels
        if not debug_state["printed"]:
            debug_state["printed"] = True
            sup_ids = labels[0][labels[0] != -100].tolist()
            print(f"[DEBUG MASK] sample 0: total={input_ids.size(1)} sup={len(sup_ids)} text={tok.decode(sup_ids)!r}", flush=True)
        return inputs

    ckpt_dir = Path(CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lora_final = ckpt_dir / "lora_final"
    smoke = smoke_steps > 0

    existing_ckpts = sorted(
        [p for p in ckpt_dir.glob("checkpoint-*") if p.is_dir() and (p / "trainer_state.json").is_file()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    resume_ckpt = str(existing_ckpts[-1]) if (existing_ckpts and not smoke) else None
    if resume_ckpt:
        print(f"Resuming training from checkpoint: {resume_ckpt}", flush=True)

    ds = ActionDataset()
    sample_lengths = [
        len(str(r.get("user_prompt") or "Next action JSON:")) + len(_format_target_json(r))
        for r in records
    ]

    from torch.utils.data import Sampler

    class LengthBucketSampler(Sampler):
        def __init__(self, lengths: list[int], batch_size: int, bucket_mult: int = 32, seed: int = 42):
            self.lengths = lengths
            self.batch_size = max(1, batch_size)
            self.bucket_size = self.batch_size * bucket_mult
            self.seed = seed
            self.epoch = 0

        def __len__(self) -> int:
            return len(self.lengths)

        def __iter__(self):
            import random as _rnd

            rng = _rnd.Random(self.seed + self.epoch)
            self.epoch += 1
            indices = list(range(len(self.lengths)))
            rng.shuffle(indices)
            batches: list[list[int]] = []
            for start in range(0, len(indices), self.bucket_size):
                chunk = indices[start : start + self.bucket_size]
                chunk.sort(key=lambda idx: self.lengths[idx])
                for b in range(0, len(chunk), self.batch_size):
                    batches.append(chunk[b : b + self.batch_size])
            rng.shuffle(batches)
            flat: list[int] = []
            for b in batches:
                flat.extend(b)
            return iter(flat)

    def _run_train(bs: int, ga: int, use_gc: bool):
        if use_gc:
            model.enable_input_require_grads()

        class BucketTrainer(Trainer):
            def _get_train_sampler(self, train_dataset=None):
                return LengthBucketSampler(sample_lengths, batch_size=bs, bucket_mult=32, seed=42)

        gc_kwargs = {"use_reentrant": False} if use_gc else None
        args = TrainingArguments(
            output_dir=str(ckpt_dir),
            num_train_epochs=epochs,
            max_steps=smoke_steps if smoke else -1,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            warmup_ratio=WARMUP_RATIO,
            bf16=True,
            gradient_checkpointing=use_gc,
            gradient_checkpointing_kwargs=gc_kwargs,
            optim="adamw_torch_fused",
            logging_steps=1 if smoke else 10,
            save_strategy="no" if smoke else "steps",
            save_steps=200,
            save_total_limit=2,
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=True,
            dataloader_prefetch_factor=4,
            remove_unused_columns=False,
            report_to="none",
            max_grad_norm=1.0,
        )
        trainer = BucketTrainer(
            model=model,
            args=args,
            train_dataset=ds,
            data_collator=collate_fn,
            callbacks=[VolumeCommitCallback()],
        )
        return trainer, trainer.train(resume_from_checkpoint=resume_ckpt)

    t0 = time.time()
    used_bs, used_ga, used_gc = TRAIN_BATCH_SIZE, GRAD_ACCUM_STEPS, False
    try:
        trainer, result = _run_train(used_bs, used_ga, used_gc)
    except torch.cuda.OutOfMemoryError:
        print("[OOM] bs=4 grad_ckpt=False hit CUDA OOM — falling back to bs=16 ga=1 grad_ckpt=True", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        used_bs, used_ga, used_gc = 16, 1, True
        trainer, result = _run_train(used_bs, used_ga, used_gc)

    train_secs = time.time() - t0
    print(f"train wall time: {train_secs / 60:.2f} min, final loss: {result.training_loss:.4f} (bs={used_bs}, ga={used_ga}, gc={used_gc})", flush=True)
    if smoke:
        return {
            "mode": "smoke",
            "steps": str(smoke_steps),
            "final_loss": f"{result.training_loss:.4f}",
            "train_minutes": f"{train_secs / 60:.2f}",
        }

    model.save_pretrained(str(lora_final))
    processor.save_pretrained(str(lora_final))
    volume.commit()
    print(f"[SAVED] {lora_final}", flush=True)

    return {
        "mode": "full",
        "lora_checkpoint": str(lora_final),
        "final_loss": f"{result.training_loss:.4f}",
        "train_minutes": f"{train_secs / 60:.2f}",
        "batch": f"{used_bs}x{used_ga}",
        "targets": f"llm={cnt_llm},vis={cnt_vis},merger={cnt_merger}",
    }


@app.function(
    image=train_image,
    gpu=None,
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={VOL_MOUNT: volume},
)
def export_gguf_cpu(
    model_id: str = BASE_MODEL_ID,
    quant_type: str = QUANT_TYPE,
) -> dict[str, str]:
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    volume.reload()
    ckpt_root = Path(CHECKPOINT_DIR)
    lora_final = ckpt_root / "lora_final"
    if not lora_final.is_dir():
        cands = sorted(
            [p for p in ckpt_root.glob("checkpoint-*") if p.is_dir() and (p / "adapter_model.safetensors").is_file()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        if not cands:
            raise FileNotFoundError(f"Missing LoRA checkpoint in {ckpt_root}")
        lora_final = cands[-1]
        print(f"[EXPORT] Using latest saved checkpoint: {lora_final}", flush=True)

    print("Merging LoRA adapter into base model on CPU...", flush=True)
    if (lora_final / "preprocessor_config.json").is_file():
        processor = AutoProcessor.from_pretrained(str(lora_final))
    else:
        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
        )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    merged_model = PeftModel.from_pretrained(base_model, str(lora_final))
    merged_model = merged_model.merge_and_unload()

    merged_hf = Path("/tmp/merged_hf_v9")
    merged_hf.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_hf), safe_serialization=True)
    processor.save_pretrained(str(merged_hf))
    del merged_model, base_model
    gc.collect()

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    f16_gguf = Path("/tmp/roblox-vlm-v9-f16.gguf")
    quant_gguf = out_dir / "roblox-vlm-v9.gguf"
    mmproj_f16 = out_dir / "mmproj-v9.gguf"
    mmproj_q8 = out_dir / "mmproj-v9-q8_0.gguf"

    print("Converting merged model to GGUF F16...", flush=True)
    subprocess.run(
        [
            "python",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(merged_hf),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print(f"Quantizing GGUF -> {quant_type}...", flush=True)
    subprocess.run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            str(f16_gguf),
            str(quant_gguf),
            quant_type,
        ],
        check=True,
    )

    print("Exporting vision mmproj GGUF (F16)...", flush=True)
    subprocess.run(
        [
            "python",
            "/opt/llama.cpp/convert_hf_to_gguf.py",
            str(merged_hf),
            "--mmproj",
            "--outfile",
            str(mmproj_f16),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    mmproj_q8_info = "skipped"
    try:
        print("Exporting vision mmproj GGUF (Q8_0)...", flush=True)
        subprocess.run(
            [
                "python",
                "/opt/llama.cpp/convert_hf_to_gguf.py",
                str(merged_hf),
                "--mmproj",
                "--outfile",
                str(mmproj_q8),
                "--outtype",
                "q8_0",
            ],
            check=True,
        )
        if mmproj_q8.is_file():
            mmproj_q8_info = f"/output_v9/mmproj-v9-q8_0.gguf ({mmproj_q8.stat().st_size} bytes)"
    except Exception as exc:
        print(f"[WARN] mmproj q8_0 export failed (F16 preserved): {exc}", flush=True)
        mmproj_q8_info = f"failed: {exc}"

    volume.commit()
    return {
        "gguf_model": f"/output_v9/roblox-vlm-v9.gguf ({quant_gguf.stat().st_size} bytes)",
        "gguf_mmproj_f16": f"/output_v9/mmproj-v9.gguf ({mmproj_f16.stat().st_size} bytes)",
        "gguf_mmproj_q8": mmproj_q8_info,
    }


@app.local_entrypoint()
def main(
    model_id: str = BASE_MODEL_ID,
    epochs: float = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LR,
    quant_type: str = QUANT_TYPE,
    smoke_steps: int = 0,
    export_only: bool = False,
) -> None:
    if not export_only:
        train_res = train_lora_h100.remote(
            model_id=model_id,
            epochs=epochs,
            lr=lr,
            smoke_steps=smoke_steps,
        )
        print("\n=== V9 H100 LORA TRAINING DONE ===")
        for k, v in train_res.items():
            print(f"  {k:16s}: {v}")
        if train_res.get("mode") == "smoke":
            return

    exp_res = export_gguf_cpu.remote(model_id=model_id, quant_type=quant_type)
    print("\n=== V9 CPU GGUF EXPORT DONE ===")
    for k, v in exp_res.items():
        print(f"  {k:16s}: {v}")
    print("\nDownload commands:")
    print(f"  modal volume get {VOLUME_NAME} /output_v9/roblox-vlm-v9.gguf .")
    print(f"  modal volume get {VOLUME_NAME} /output_v9/mmproj-v9.gguf .")
    print(f"  modal volume get {VOLUME_NAME} /output_v9/mmproj-v9-q8_0.gguf .")
