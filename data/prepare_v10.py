#!/usr/bin/env python3
"""Clean and pack human_v10_dataset + Huawei recovery_dataset into human_v10_clean.zip.

Outputs:
  - human_v10_clean.zip (max 640x360 JPEG + V10 dual-format dataset.jsonl)
  - 3 annotated visual preview JPEGs in artifact directory
"""

from __future__ import annotations

import collections
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
HUMAN_DIR = ROOT / "human_v10_dataset"
RECOVERY_DIR = ROOT / "recovery_v10_huawei"
WORK_DIR = ROOT / "pack_v10_work"
OUT_ZIP = ROOT / "human_v10_clean.zip"
PREVIEW_DIR = ROOT / "previews"

MAX_W, MAX_H = 640, 360
JPEG_QUALITY = 85
ALLOWED_ACTIONS = {"tap", "swipe", "move_jump", "move_tap", "move_swipe", "zoom", "wait"}
COORD_KEYS = ("x", "y", "x1", "y1", "x2", "y2", "tx", "ty", "sx1", "sy1", "sx2", "sy2")


def _in_range_coord(val: Any) -> bool:
    try:
        iv = int(val)
        return 0 <= iv <= 1000
    except Exception:
        return False


def _format_brief(rec: dict[str, Any]) -> str:
    act = str(rec["action"]).lower()
    if act == "tap":
        if rec.get("duration_ms") is not None:
            return f"tap({rec['x']},{rec['y']},{rec['duration_ms']}ms)"
        return f"tap({rec['x']},{rec['y']})"
    if act == "swipe":
        return f"swipe({rec['x1']},{rec['y1']}->{rec['x2']},{rec['y2']})"
    if act == "move_jump":
        return f"move_jump({rec['x1']},{rec['y1']}->{rec['x2']},{rec['y2']},j={rec.get('jump_ms', 180)}ms)"
    if act == "move_tap":
        return f"move_tap({rec['x1']},{rec['y1']}->{rec['x2']},{rec['y2']},t={rec['tx']},{rec['ty']})"
    if act == "move_swipe":
        return f"move_swipe({rec['x1']},{rec['y1']}->{rec['x2']},{rec['y2']},cam={rec['sx1']},{rec['sy1']}->{rec['sx2']},{rec['sy2']})"
    if act == "zoom":
        return f"zoom({rec.get('dir', 'out')},{rec.get('amount', 2)})"
    return "wait"


def _clean_action_dict(rec: dict[str, Any]) -> dict[str, Any] | None:
    act = str(rec.get("action", "")).strip().lower()
    if act not in ALLOWED_ACTIONS:
        return None
    out: dict[str, Any] = {"action": act}
    if act == "tap":
        if not (_in_range_coord(rec.get("x")) and _in_range_coord(rec.get("y"))):
            return None
        out["x"] = int(rec["x"])
        out["y"] = int(rec["y"])
        if rec.get("duration_ms") is not None:
            out["duration_ms"] = int(max(40, min(2000, int(rec["duration_ms"]))))
    elif act == "swipe":
        req = ("x1", "y1", "x2", "y2")
        if not all(_in_range_coord(rec.get(k)) for k in req):
            return None
        for k in req:
            out[k] = int(rec[k])
        out["duration_ms"] = int(max(80, min(2500, int(rec.get("duration_ms", 350)))))
    elif act == "move_jump":
        req = ("x1", "y1", "x2", "y2")
        if not all(_in_range_coord(rec.get(k)) for k in req):
            return None
        for k in req:
            out[k] = int(rec[k])
        out["duration_ms"] = int(max(150, min(1800, int(rec.get("duration_ms", 750)))))
        out["jump_ms"] = int(max(60, min(1400, int(rec.get("jump_ms", 180)))))
    elif act == "move_tap":
        req = ("x1", "y1", "x2", "y2", "tx", "ty")
        if not all(_in_range_coord(rec.get(k)) for k in req):
            return None
        for k in req:
            out[k] = int(rec[k])
        out["duration_ms"] = int(max(150, min(1800, int(rec.get("duration_ms", 600)))))
        out["tap_ms"] = int(max(40, min(1400, int(rec.get("tap_ms", 80)))))
    elif act == "move_swipe":
        req = ("x1", "y1", "x2", "y2", "sx1", "sy1", "sx2", "sy2")
        if not all(_in_range_coord(rec.get(k)) for k in req):
            return None
        for k in req:
            out[k] = int(rec[k])
        out["duration_ms"] = int(max(150, min(2000, int(rec.get("duration_ms", 600)))))
    elif act == "zoom":
        d = str(rec.get("dir", "out")).strip().lower()
        if d not in ("in", "out"):
            return None
        amt = int(max(1, min(3, int(rec.get("amount", 2)))))
        out["dir"] = d
        out["amount"] = amt
    return out


def _draw_preview(img_path: Path, rec: dict[str, Any], out_path: Path) -> None:
    with Image.open(img_path) as im:
        vis = im.convert("RGB").copy()
    w, h = vis.size
    draw = ImageDraw.Draw(vis)

    def px(nx: int, ny: int) -> tuple[int, int]:
        return int(round(nx / 1000.0 * (w - 1))), int(round(ny / 1000.0 * (h - 1)))

    def dot(x: int, y: int, color: tuple[int, int, int], r: int = 8) -> None:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(255, 255, 255), width=2)

    act = rec["action"]
    if act in ("swipe", "move_jump", "move_tap", "move_swipe"):
        p1 = px(rec["x1"], rec["y1"])
        p2 = px(rec["x2"], rec["y2"])
        draw.line([p1, p2], fill=(0, 255, 100), width=4)
        dot(p1[0], p1[1], (0, 220, 80), 8)
        dot(p2[0], p2[1], (255, 60, 60), 7)
    if act == "move_tap":
        pt = px(rec["tx"], rec["ty"])
        dot(pt[0], pt[1], (0, 220, 255), 10)
    elif act == "move_swipe":
        s1 = px(rec["sx1"], rec["sy1"])
        s2 = px(rec["sx2"], rec["sy2"])
        draw.line([s1, s2], fill=(255, 220, 0), width=4)
        dot(s1[0], s1[1], (255, 220, 0), 8)
        dot(s2[0], s2[1], (0, 220, 255), 7)
    elif act == "tap":
        pt = px(rec["x"], rec["y"])
        dot(pt[0], pt[1], (255, 50, 50), 10)

    label = f"{rec.get('game_name')} | {_format_brief(rec)}"
    draw.rectangle((4, 4, min(w - 4, 12 + len(label) * 7), 24), fill=(0, 0, 0))
    draw.text((8, 7), label, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path, format="JPEG", quality=92)


def _load_source(src_dir: Path, source_label: str) -> list[tuple[Path, dict[str, Any]]]:
    jsonl = src_dir / "dataset.jsonl"
    if not jsonl.is_file():
        return []
    items: list[tuple[Path, dict[str, Any]]] = []
    for ln in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        img_rel = str(rec.get("image", ""))
        if not img_rel:
            continue
        img_path = src_dir / img_rel
        if not img_path.is_file():
            continue
        rec.setdefault("source", source_label)
        items.append((img_path, rec))
    return items


def main() -> int:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    out_img_dir = WORK_DIR / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    raw_items: list[tuple[Path, dict[str, Any]]] = []
    raw_items.extend(_load_source(HUMAN_DIR, "human_demo"))
    raw_items.extend(_load_source(RECOVERY_DIR, "huawei_recovery"))
    print(f"[pack-v10] Loaded raw items: {len(raw_items)}", flush=True)

    dropped_bad = 0
    dropped_dh0_spam = 0
    last_kept_dh0_game = ""
    last_kept_dh0_tap: tuple[int, int] | None = None
    consecutive_dh0 = 0
    recent_by_game: dict[str, collections.deque[str]] = collections.defaultdict(
        lambda: collections.deque(maxlen=2)
    )

    cleaned: list[dict[str, Any]] = []
    prev_candidates: dict[str, tuple[Path, dict[str, Any]]] = {}
    counts_act: collections.Counter[str] = collections.Counter()
    counts_game: collections.Counter[str] = collections.Counter()

    for idx, (img_path, rec) in enumerate(raw_items, start=1):
        act_obj = _clean_action_dict(rec)
        if act_obj is None:
            dropped_bad += 1
            continue

        game = str(rec.get("game_name") or "unknown").strip()
        source = str(rec.get("source") or "human_demo")
        dh = int(rec.get("dhash_delta", 99) if rec.get("dhash_delta") is not None else 99)

        # Deduplicate dh == 0 spam while keeping ALL dh > 0 rows (including real micro-nudges)
        if source == "human_demo" and dh == 0:
            consecutive_dh0 += 1
            is_dup_tap = False
            if act_obj["action"] == "tap" and game == last_kept_dh0_game and last_kept_dh0_tap is not None:
                if abs(act_obj["x"] - last_kept_dh0_tap[0]) <= 25 and abs(act_obj["y"] - last_kept_dh0_tap[1]) <= 25:
                    is_dup_tap = True
            if consecutive_dh0 > 1 or is_dup_tap:
                dropped_dh0_spam += 1
                continue
            last_kept_dh0_game = game
            last_kept_dh0_tap = (act_obj["x"], act_obj["y"]) if act_obj["action"] == "tap" else None
        else:
            consecutive_dh0 = 0
            last_kept_dh0_tap = None

        # Open & resize image to max 640x360
        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((MAX_W, MAX_H), Image.LANCZOS)
                new_id = len(cleaned) + 1
                out_name = f"v10h_{new_id:06d}.jpg"
                out_img_path = out_img_dir / out_name
                rgb.save(out_img_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                nw, nh = rgb.size
        except Exception:
            dropped_bad += 1
            continue

        # Dual-format prompt (50% bare, 50% with recent action history)
        h_int = int(hashlib.md5(f"{new_id}:{game}".encode("utf-8")).hexdigest()[:8], 16)
        hist = list(recent_by_game[game])
        if (h_int % 2 == 1) and hist:
            user_prompt = f"Game: {game}\nRecent actions: {' -> '.join(hist)}\nNext action JSON:"
        else:
            user_prompt = "Next action JSON:"

        row = {
            "id": new_id,
            "image": f"images/{out_name}",
            "width": nw,
            "height": nh,
            "source": source,
            "source_device": str(rec.get("source_device") or "oppo_find_x9_pro"),
            "game_name": game,
            "dhash_delta": dh,
            "user_prompt": user_prompt,
            **act_obj,
        }
        cleaned.append(row)
        counts_act[act_obj["action"]] += 1
        counts_game[game] += 1
        recent_by_game[game].append(_format_brief(act_obj))

        # Capture visual preview candidates
        if game == "tower_of_hell" and act_obj["action"] == "move_jump" and dh > 10 and "toh_mj" not in prev_candidates:
            prev_candidates["toh_mj"] = (out_img_path, row)
        elif game == "tower_of_hell" and act_obj["action"] == "move_swipe" and dh > 10 and "toh_ms" not in prev_candidates:
            prev_candidates["toh_ms"] = (out_img_path, row)
        elif game == "bedwars" and act_obj["action"] == "move_tap" and dh > 5 and "bw_mt" not in prev_candidates:
            prev_candidates["bw_mt"] = (out_img_path, row)

    out_jsonl = WORK_DIR / "dataset.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in cleaned:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Generate 3 annotated visual preview images
    preview_order = [
        ("toh_mj", PREVIEW_DIR / "v10_preview_1.jpg"),
        ("toh_ms", PREVIEW_DIR / "v10_preview_2.jpg"),
        ("bw_mt", PREVIEW_DIR / "v10_preview_3.jpg"),
    ]
    previews_written: list[str] = []
    for key, dst in preview_order:
        if key in prev_candidates:
            _draw_preview(prev_candidates[key][0], prev_candidates[key][1], dst)
            previews_written.append(str(dst))

    # Zip into human_v10_clean.zip
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out_jsonl, arcname="dataset.jsonl")
        for r in cleaned:
            fp = WORK_DIR / r["image"]
            zf.write(fp, arcname=r["image"])

    # Quality gates against the produced ZIP
    with zipfile.ZipFile(OUT_ZIP, "r") as zf:
        names = set(zf.namelist())
        assert "dataset.jsonl" in names, "Missing dataset.jsonl in zip"
        jlines = [json.loads(l) for l in zf.read("dataset.jsonl").decode("utf-8").splitlines() if l.strip()]
        assert len(jlines) == len(cleaned), f"Count mismatch: {len(jlines)} vs {len(cleaned)}"
        for r in jlines:
            assert r["image"] in names, f"Missing image {r['image']}"
            assert r["action"] in ALLOWED_ACTIONS, f"Bad action {r['action']}"
            for k in COORD_KEYS:
                if k in r:
                    assert 0 <= int(r[k]) <= 1000, f"Coord OOB {k}={r[k]}"

    zip_mb = OUT_ZIP.stat().st_size / 1048576.0
    shutil.rmtree(WORK_DIR, ignore_errors=True)

    print(f"[pack-v10] DONE! zip={OUT_ZIP.name} ({zip_mb:.2f} MB)")
    print(f"[pack-v10] raw={len(raw_items)} kept={len(cleaned)} dropped_dh0={dropped_dh0_spam} dropped_bad={dropped_bad}")
    print(f"[pack-v10] games={dict(counts_game)}")
    print(f"[pack-v10] actions={dict(counts_act)}")
    print(f"[pack-v10] previews={previews_written}")
    print("[pack-v10] GATES: PASS (zip integrity, 100% image match, 7-action schema, coords [0..1000])")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
