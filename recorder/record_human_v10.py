#!/usr/bin/env python3
"""V10 Multi-Touch Human Demo Recorder for Android (OPPO Find X9 Pro / Huawei / any ADB device).

Captures real finger gestures directly from `getevent -lt <touch_dev>` (Protocol B multi-touch),
pairs each gesture with the latest pre-action screenshot captured BEFORE touch-down, and saves
V9/V10-compatible JSONL samples for all 5 actions:
  - tap (optional duration_ms for Jump-Hold 150..1500ms)
  - swipe (x1, y1, x2, y2, duration_ms)
  - move_jump (2 overlapping fingers: left thumbstick + right Jump button)
  - zoom (2-finger pinch/spread -> dir: "out"|"in", amount: 1|2|3)
  - wait (manual [F2] hotkey)

Usage:
  python record_human_v10.py --self-test
  python record_human_v10.py --adb-target <serial_or_ip:port> --game anime_pixel_legends
  python record_human_v10.py --adb-target <serial_or_ip:port> --game anime_pixel_legends --scrcpy-title "OPPO"
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

EVENT_LINE_RE = re.compile(
    r"^\[\s*([\d.]+)\]\s+(?:/dev/input/event\d+:\s+)?(\S+)\s+(\S+)\s+([0-9a-fA-F]+)"
)
ABS_RANGE_RE = re.compile(
    r"(?:ABS_MT_POSITION_([XY])|(0035|0036))\s*:.*?\bmin\s+(-?\d+),\s*max\s+(\d+)"
)
DEV_HEADER_RE = re.compile(r"add device \d+:\s*(/dev/input/event\d+)")
DEV_NAME_RE = re.compile(r'name:\s*"([^"]*)"')
WM_SIZE_RE = re.compile(r"(\d+)\s*x\s*(\d+)")
ROT_RE = re.compile(
    r"(?:SurfaceOrientation|mCurrentRotation|mCurrentOrientation|orientation|rotation)[:=\s]+(?:ROTATION_)?(\d+)"
)

MAX_SAVE_SIDE = 960
JPEG_QUALITY = 82
RING_SIZE = 12
TAP_TRAVEL_THRESH = 35.0
MOVE_JUMP_TRAVEL_THRESH = 30.0
ZOOM_DELTA_THRESH = 55.0
CHUNK_SEC = 1.4
STEER_ANGLE_DEG = 45.0
STEER_MIN_SEC = 0.35
STEER_MIN_RADIUS = 35.0


def clamp_norm(val: float) -> int:
    return max(0, min(1000, int(round(val))))


def dhash_64(im: Image.Image) -> int:
    gray = im.convert("L").resize((9, 8), Image.BILINEAR)
    px = list(gray.tobytes())
    bits = 0
    for y in range(8):
        row = y * 9
        for x in range(8):
            bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    if a < 0 or b < 0:
        return 64
    return (a ^ b).bit_count()


def map_sensor_to_norm(
    raw_x: float,
    raw_y: float,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    rot: int,
    invert_rot: bool = False,
) -> tuple[int, int]:
    """Map raw portrait touch-sensor coordinates into current screen normalized [0..1000]."""
    u = (raw_x - min_x) / max(1.0, max_x - min_x)
    v = (raw_y - min_y) / max(1.0, max_y - min_y)
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    r = rot % 4
    if invert_rot and r in (1, 3):
        r = 4 - r
    if r == 0:
        nx, ny = u, v
    elif r == 1:
        nx, ny = v, 1.0 - u
    elif r == 2:
        nx, ny = 1.0 - u, 1.0 - v
    else:  # r == 3
        nx, ny = 1.0 - v, u
    return clamp_norm(nx * 1000.0), clamp_norm(ny * 1000.0)


def parse_getevent_p(text: str) -> tuple[str, int, int, int, int] | None:
    """Find best touchscreen /dev/input/eventX and its ABS_MT_POSITION_X/Y min/max."""
    cur_dev = ""
    devices: dict[str, dict[str, tuple[int, int]]] = {}
    dev_names: dict[str, str] = {}
    for line in text.splitlines():
        md = DEV_HEADER_RE.search(line)
        if md:
            cur_dev = md.group(1)
            devices.setdefault(cur_dev, {})
            continue
        if not cur_dev:
            continue
        mn = DEV_NAME_RE.search(line)
        if mn:
            dev_names[cur_dev] = mn.group(1)
            continue
        mr = ABS_RANGE_RE.search(line)
        if mr:
            axis = mr.group(1) or ("X" if mr.group(2) == "0035" else "Y")
            devices[cur_dev][axis] = (int(mr.group(3)), int(mr.group(4)))

    best: tuple[tuple[int, int], str, int, int, int, int] | None = None
    for dev, axes in devices.items():
        if "X" in axes and "Y" in axes:
            min_x, max_x = axes["X"]
            min_y, max_y = axes["Y"]
            area = max(0, max_x - min_x) * max(0, max_y - min_y)
            name_l = dev_names.get(dev, "").lower()
            is_touch = 1 if any(k in name_l for k in ("touchpanel", "touchscreen", "touch")) else 0
            score = (is_touch, area)
            if best is None or score > best[0]:
                best = (score, dev, min_x, max_x, min_y, max_y)
    if best is None:
        return None
    _, dev, min_x, max_x, min_y, max_y = best
    return dev, min_x, max_x, min_y, max_y


def _stroke_stats(pts: list[tuple[float, int, int]]) -> dict[str, Any]:
    t0, x1, y1 = pts[0]
    t1, x2, y2 = pts[-1]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    travel = max(max(xs) - min(xs), max(ys) - min(ys))
    return {
        "t0": t0,
        "t1": t1,
        "dur_ms": max(40, int(round((t1 - t0) * 1000.0))),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "travel": float(travel),
        "pts": pts,
    }


def classify_episode(strokes: list[list[tuple[float, int, int]]]) -> dict[str, Any] | None:
    """Classify 1 or 2+ overlapping finger strokes into a V9/V10 JSON action."""
    valid = [_stroke_stats(s) for s in strokes if s]
    if not valid:
        return None

    # 1-finger gesture
    if len(valid) == 1:
        st = valid[0]
        if st["travel"] < TAP_TRAVEL_THRESH:
            rec: dict[str, Any] = {
                "action": "tap",
                "x": st["x1"],
                "y": st["y1"],
            }
            if 150 <= st["dur_ms"] <= 1500:
                rec["duration_ms"] = int(st["dur_ms"])
            return rec
        return {
            "action": "swipe",
            "x1": st["x1"],
            "y1": st["y1"],
            "x2": st["x2"],
            "y2": st["y2"],
            "duration_ms": int(max(80, min(2500, st["dur_ms"]))),
        }

    # 2+ overlapping fingers: pick the two longest-lived strokes
    valid.sort(key=lambda s: (s["t1"] - s["t0"], s["travel"]), reverse=True)
    a, b = valid[0], valid[1]

    def _is_joystick(s: dict[str, Any]) -> bool:
        return s["x1"] < 420 and s["y1"] > 380 and s["travel"] >= MOVE_JUMP_TRAVEL_THRESH

    def _is_jump_tap(s: dict[str, Any]) -> bool:
        return s["x1"] > 720 and s["y1"] > 580 and s["travel"] < TAP_TRAVEL_THRESH

    def _is_symmetric_zoom() -> bool:
        dax, day = float(a["x2"] - a["x1"]), float(a["y2"] - a["y1"])
        dbx, dby = float(b["x2"] - b["x1"]), float(b["y2"] - b["y1"])
        la, lb = math.hypot(dax, day), math.hypot(dbx, dby)
        if la < 1.0 or lb < 1.0:
            return False
        dot_norm = (dax * dbx + day * dby) / (la * lb)
        d_start = math.hypot(a["x1"] - b["x1"], a["y1"] - b["y1"])
        d_end = math.hypot(a["x2"] - b["x2"], a["y2"] - b["y2"])
        return (
            dot_norm < -0.5
            and abs(d_end - d_start) >= ZOOM_DELTA_THRESH
            and a["y1"] <= 550
            and b["y1"] <= 550
        )

    # 2a. move_jump: left thumbstick + right Jump button
    if _is_joystick(a) and _is_jump_tap(b):
        mv, jp = a, b
    elif _is_joystick(b) and _is_jump_tap(a):
        mv, jp = b, a
    else:
        mv = jp = None

    if mv is not None and jp is not None:
        return {
            "action": "move_jump",
            "x1": mv["x1"],
            "y1": mv["y1"],
            "x2": mv["x2"],
            "y2": mv["y2"],
            "duration_ms": int(max(150, min(1600, mv["dur_ms"]))),
            "jump_ms": int(max(60, min(1200, jp["dur_ms"]))),
        }

    # 2b. move_tap: left thumbstick + tap skill/button anywhere else (x1 >= 350)
    if _is_joystick(a) and b["x1"] >= 350 and b["travel"] < TAP_TRAVEL_THRESH:
        mv, tp = a, b
    elif _is_joystick(b) and a["x1"] >= 350 and a["travel"] < TAP_TRAVEL_THRESH:
        mv, tp = b, a
    else:
        mv = tp = None

    if mv is not None and tp is not None:
        return {
            "action": "move_tap",
            "x1": mv["x1"],
            "y1": mv["y1"],
            "x2": mv["x2"],
            "y2": mv["y2"],
            "tx": tp["x1"],
            "ty": tp["y1"],
            "duration_ms": int(max(150, min(1600, mv["dur_ms"]))),
            "tap_ms": int(max(40, min(1200, tp["dur_ms"]))),
        }

    # 2c. symmetric 2-finger pinch/spread zoom (outside bottom-left thumbstick y<=550)
    if _is_symmetric_zoom():
        d_start = math.hypot(a["x1"] - b["x1"], a["y1"] - b["y1"])
        d_end = math.hypot(a["x2"] - b["x2"], a["y2"] - b["y2"])
        delta = d_end - d_start
        ad = abs(delta)
        amt = 1 if ad < 120.0 else (2 if ad < 220.0 else 3)
        return {
            "action": "zoom",
            "dir": "out" if delta < 0 else "in",
            "amount": amt,
        }

    # 2d. move_swipe: left thumbstick + camera/drag swipe on right side (x1 >= 400)
    if _is_joystick(a) and b["x1"] >= 400 and b["travel"] >= TAP_TRAVEL_THRESH:
        mv, sw = a, b
    elif _is_joystick(b) and a["x1"] >= 400 and a["travel"] >= TAP_TRAVEL_THRESH:
        mv, sw = b, a
    else:
        mv = sw = None

    if mv is not None and sw is not None:
        return {
            "action": "move_swipe",
            "x1": mv["x1"],
            "y1": mv["y1"],
            "x2": mv["x2"],
            "y2": mv["y2"],
            "sx1": sw["x1"],
            "sy1": sw["y1"],
            "sx2": sw["x2"],
            "sy2": sw["y2"],
            "duration_ms": int(max(150, min(1600, max(mv["dur_ms"], sw["dur_ms"])))),
        }

    # Check 2-finger pinch/spread zoom
    d_start = math.hypot(a["x1"] - b["x1"], a["y1"] - b["y1"])
    d_end = math.hypot(a["x2"] - b["x2"], a["y2"] - b["y2"])
    delta = d_end - d_start
    if abs(delta) >= ZOOM_DELTA_THRESH:
        ad = abs(delta)
        amt = 1 if ad < 120.0 else (2 if ad < 220.0 else 3)
        return {
            "action": "zoom",
            "dir": "out" if delta < 0 else "in",
            "amount": amt,
        }

    # Fallback: primary finger by travel
    primary = a if a["travel"] >= b["travel"] else b
    if primary["travel"] < TAP_TRAVEL_THRESH:
        rec = {"action": "tap", "x": primary["x1"], "y": primary["y1"]}
        if 150 <= primary["dur_ms"] <= 1500:
            rec["duration_ms"] = int(primary["dur_ms"])
        return rec
    return {
        "action": "swipe",
        "x1": primary["x1"],
        "y1": primary["y1"],
        "x2": primary["x2"],
        "y2": primary["y2"],
        "duration_ms": int(max(80, min(2500, primary["dur_ms"]))),
    }


class MultiTouchParser:
    """Incremental Linux input Protocol-B multi-touch state machine."""

    def __init__(
        self,
        min_x: int,
        max_x: int,
        min_y: int,
        max_y: int,
        get_rotation,
        invert_rot: bool = False,
        chunk_sec: float = CHUNK_SEC,
    ) -> None:
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.min_y = float(min_y)
        self.max_y = float(max_y)
        self.get_rotation = get_rotation
        self.invert_rot = invert_rot
        self.chunk_sec = float(chunk_sec)
        self.cur_slot = 0
        self.slots: dict[int, dict[str, Any]] = {}
        self.episode_strokes: list[list[tuple[float, int, int]]] = []
        self.episode_t_down: float | None = None
        self.episode_host_t_down: float | None = None
        self.last_emitted_host_t: float | None = None
        self.last_ts = 0.0

    def _slot(self, s: int) -> dict[str, Any]:
        return self.slots.setdefault(
            s,
            {"tid": -1, "x": None, "y": None, "stroke": None, "dirty": False, "anchor": None, "steer_vec": None},
        )

    def _close_slot(self, s: int) -> None:
        st = self.slots.get(s)
        if not st:
            return
        if st["stroke"]:
            if st["stroke"][-1][0] < self.last_ts:
                st["stroke"].append((self.last_ts, st["stroke"][-1][1], st["stroke"][-1][2]))
            self.episode_strokes.append(st["stroke"])
        st["stroke"] = None
        st["tid"] = -1
        st["dirty"] = False
        st["anchor"] = None
        st["steer_vec"] = None

    def feed_line(self, line: str) -> tuple[float, list[list[tuple[float, int, int]]]] | None:
        m = EVENT_LINE_RE.match(line.strip())
        if not m:
            return None
        ts = float(m.group(1))
        typ = m.group(2)
        name = m.group(3)
        raw_val = int(m.group(4), 16)
        if raw_val > 0x7FFFFFFF:
            raw_val -= 0x100000000
        self.last_ts = ts

        if typ == "EV_ABS":
            if name == "ABS_MT_SLOT":
                self.cur_slot = raw_val
            elif name == "ABS_MT_TRACKING_ID":
                st = self._slot(self.cur_slot)
                if raw_val < 0:
                    self._close_slot(self.cur_slot)
                else:
                    if st["stroke"]:
                        self.episode_strokes.append(st["stroke"])
                    st["tid"] = raw_val
                    st["stroke"] = []
                    st["dirty"] = True
                    st["anchor"] = None
                    st["steer_vec"] = None
                    if self.episode_t_down is None:
                        self.episode_t_down = ts
                        self.episode_host_t_down = time.monotonic()
            elif name == "ABS_MT_POSITION_X":
                st = self._slot(self.cur_slot)
                st["x"] = raw_val
                st["dirty"] = True
            elif name == "ABS_MT_POSITION_Y":
                st = self._slot(self.cur_slot)
                st["y"] = raw_val
                st["dirty"] = True
        elif typ == "EV_SYN" and name == "SYN_REPORT":
            rot = self.get_rotation()
            for st in self.slots.values():
                if st["tid"] >= 0 and st["x"] is not None and st["y"] is not None:
                    if st["stroke"] is None:
                        st["stroke"] = []
                    nx, ny = map_sensor_to_norm(
                        st["x"], st["y"],
                        self.min_x, self.max_x, self.min_y, self.max_y,
                        rot, invert_rot=self.invert_rot,
                    )
                    if st["dirty"] or not st["stroke"]:
                        st["stroke"].append((ts, nx, ny))
                        if st["anchor"] is None:
                            st["anchor"] = (nx, ny)
                        st["dirty"] = False
            any_active = any(st["tid"] >= 0 for st in self.slots.values())
            steer_split = False
            steer_slot_ids: set[int] = set()
            if any_active and self.episode_t_down is not None:
                for sid, st in self.slots.items():
                    if st["tid"] >= 0 and st["stroke"] and st.get("anchor") is not None:
                        ax, ay = st["anchor"]
                        if ax < 420 and ay > 380:
                            _, cur_x, cur_y = st["stroke"][-1]
                            dx, dy = float(cur_x - ax), float(cur_y - ay)
                            rad = math.hypot(dx, dy)
                            if rad >= STEER_MIN_RADIUS:
                                if st["steer_vec"] is None:
                                    st["steer_vec"] = (dx, dy)
                                elif (ts - self.episode_t_down) >= STEER_MIN_SEC:
                                    vx, vy = st["steer_vec"]
                                    denom = max(1e-6, math.hypot(vx, vy) * rad)
                                    cos_a = max(-1.0, min(1.0, (vx * dx + vy * dy) / denom))
                                    if math.degrees(math.acos(cos_a)) >= STEER_ANGLE_DEG:
                                        steer_split = True
                                        steer_slot_ids.add(sid)

            time_split = (
                any_active
                and self.chunk_sec > 0
                and self.episode_t_down is not None
                and (ts - self.episode_t_down) >= self.chunk_sec
            )
            if time_split or steer_split:
                out = list(self.episode_strokes)
                for sid, st in self.slots.items():
                    if st["tid"] >= 0 and st["stroke"]:
                        _, cur_x, cur_y = st["stroke"][-1]
                        if sid in steer_slot_ids and len(st["stroke"]) >= 2:
                            prev = list(st["stroke"][:-1])
                            if prev[-1][0] < ts:
                                prev.append((ts, prev[-1][1], prev[-1][2]))
                            out.append(prev)
                        else:
                            if st["stroke"][-1][0] < ts:
                                st["stroke"].append((ts, cur_x, cur_y))
                            out.append(list(st["stroke"]))
                if out:
                    t_down = self.episode_t_down
                    self.last_emitted_host_t = self.episode_host_t_down or time.monotonic()
                    self.episode_strokes = []
                    self.episode_t_down = ts
                    self.episode_host_t_down = time.monotonic()
                    for st in self.slots.values():
                        if st["tid"] >= 0 and st["stroke"]:
                            _, cur_x, cur_y = st["stroke"][-1]
                            anchor = st.get("anchor")
                            if (
                                anchor is not None
                                and anchor[0] < 420
                                and anchor[1] > 380
                                and max(abs(cur_x - anchor[0]), abs(cur_y - anchor[1])) >= MOVE_JUMP_TRAVEL_THRESH
                            ):
                                st["stroke"] = [(ts, anchor[0], anchor[1]), (ts, cur_x, cur_y)]
                                dx, dy = float(cur_x - anchor[0]), float(cur_y - anchor[1])
                                st["steer_vec"] = (dx, dy) if math.hypot(dx, dy) >= STEER_MIN_RADIUS else None
                            else:
                                st["stroke"] = [(ts, cur_x, cur_y)]
                                st["steer_vec"] = None
                    return t_down, out
            if not any_active and self.episode_strokes:
                t_down = self.episode_t_down if self.episode_t_down is not None else ts
                self.last_emitted_host_t = self.episode_host_t_down or time.monotonic()
                out = self.episode_strokes
                self.episode_strokes = []
                self.episode_t_down = None
                self.episode_host_t_down = None
                return t_down, out
        return None


def _adb_text(target: str, *args: str, timeout: float = 10.0) -> str:
    p = subprocess.run(
        ["adb", "-s", target, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    return p.stdout or ""


def query_display_info(target: str) -> tuple[int, int, int]:
    """Return (phys_w, phys_h, rotation 0..3)."""
    ws = _adb_text(target, "shell", "wm", "size")
    matches = WM_SIZE_RE.findall(ws)
    w, h = (int(matches[-1][0]), int(matches[-1][1])) if matches else (2772, 1272)
    rot = 1
    disp = _adb_text(target, "shell", "dumpsys", "display")
    mr = ROT_RE.search(disp)
    if not mr:
        inp = _adb_text(target, "shell", "dumpsys", "input")
        mr = ROT_RE.search(inp)
    if mr:
        val = int(mr.group(1))
        rot = (val // 90) % 4 if val in (90, 180, 270) else val % 4
    return w, h, rot


class FrameRingBuffer:
    """Background frame capture ring buffer storing (host_monotonic_ts, PIL.Image)."""

    def __init__(self, target: str, scrcpy_title: str = "", max_frames: int = RING_SIZE) -> None:
        self.target = target
        self.scrcpy_title = scrcpy_title
        self.buf: collections.deque[tuple[float, Image.Image]] = collections.deque(maxlen=max_frames)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def latest_before(self, ts: float) -> Image.Image | None:
        with self.lock:
            if not self.buf:
                return None
            chosen = None
            for f_ts, im in self.buf:
                if f_ts <= ts:
                    chosen = im
                else:
                    break
            return (chosen or self.buf[-1][1]).copy()

    def _capture_adb(self) -> Image.Image | None:
        p = subprocess.run(
            ["adb", "-s", self.target, "exec-out", "screencap", "-p"],
            capture_output=True,
            timeout=6.0,
            check=False,
        )
        if p.returncode != 0 or len(p.stdout) < 1000:
            return None
        with Image.open(io.BytesIO(p.stdout)) as im:
            return im.convert("RGB")

    def _capture_scrcpy(self, mss_sct: Any, win32gui_mod: Any) -> Image.Image | None:
        matched: list[int] = []

        def _cb(hwnd: int, _: Any) -> None:
            if win32gui_mod.IsWindowVisible(hwnd):
                t = win32gui_mod.GetWindowText(hwnd)
                if self.scrcpy_title.lower() in t.lower():
                    matched.append(hwnd)

        win32gui_mod.EnumWindows(_cb, None)
        if not matched:
            return None
        hwnd = matched[0]
        if win32gui_mod.IsIconic(hwnd):
            return None
        l, t, r, b = win32gui_mod.GetClientRect(hwnd)
        if r - l <= 0 or b - t <= 0:
            return None
        sx, sy = win32gui_mod.ClientToScreen(hwnd, (0, 0))
        shot = mss_sct.grab({"left": sx, "top": sy, "width": r - l, "height": b - t})
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def _loop(self) -> None:
        if self.scrcpy_title:
            import mss
            import win32gui

            with mss.mss() as sct:
                while not self.stop_event.is_set():
                    try:
                        im = self._capture_scrcpy(sct, win32gui)
                        if im is not None:
                            with self.lock:
                                self.buf.append((time.monotonic(), im))
                    except Exception:
                        pass
                    time.sleep(0.12)
        else:
            while not self.stop_event.is_set():
                try:
                    im = self._capture_adb()
                    if im is not None:
                        with self.lock:
                            self.buf.append((time.monotonic(), im))
                except Exception:
                    pass
                time.sleep(0.08)


def _save_image_compact(im: Image.Image, dst: Path) -> tuple[int, int]:
    orig_w, orig_h = im.size
    save_im = im.copy()
    save_im.thumbnail((MAX_SAVE_SIDE, MAX_SAVE_SIDE), Image.LANCZOS)
    save_im.save(dst, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return orig_w, orig_h


def _next_id(jsonl_path: Path) -> int:
    if not jsonl_path.is_file():
        return 1
    last_id = 0
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            try:
                last_id = max(last_id, int(json.loads(ln).get("id", 0)))
            except Exception:
                last_id += 1
    return last_id + 1


def run_self_test() -> int:
    # 1. Rotation mapping tests (portrait sensor 0..1000 -> landscape screen)
    # rot=1: top-left sensor (0, 1000) -> top-left screen (1000, 1000)? Check corner mapping:
    # (u=0.2, v=0.8) under rot=1 -> (v=0.8, 1-u=0.8) => (800, 800)
    assert map_sensor_to_norm(200, 800, 0, 1000, 0, 1000, rot=1) == (800, 800)
    # (u=0.2, v=0.8) under rot=3 -> (1-v=0.2, u=0.2) => (200, 200)
    assert map_sensor_to_norm(200, 800, 0, 1000, 0, 1000, rot=3) == (200, 200)

    # 2. Tap (quick)
    r_tap = classify_episode([[(1.0, 500, 500), (1.06, 504, 502)]])
    assert r_tap == {"action": "tap", "x": 500, "y": 500}, f"tap failed: {r_tap}"

    # 3. Tap Jump-Hold (with duration_ms)
    r_hold = classify_episode([[(2.0, 936, 864), (2.42, 938, 862)]])
    assert r_hold == {"action": "tap", "x": 936, "y": 864, "duration_ms": 420}, f"hold failed: {r_hold}"

    # 4. Swipe
    r_sw = classify_episode([[(3.0, 70, 859), (3.45, 70, 610)]])
    assert r_sw == {"action": "swipe", "x1": 70, "y1": 859, "x2": 70, "y2": 610, "duration_ms": 450}, f"swipe failed: {r_sw}"

    # 5. move_jump (overlapping left thumbstick + right Jump)
    r_mj = classify_episode([
        [(4.0, 70, 859), (4.4, 70, 620), (4.85, 70, 620)],
        [(4.2, 936, 864), (4.42, 936, 864)],
    ])
    assert r_mj == {
        "action": "move_jump",
        "x1": 70, "y1": 859, "x2": 70, "y2": 620,
        "duration_ms": 850, "jump_ms": 220,
    }, f"move_jump failed: {r_mj}"

    # 6. zoom out (pinch closer)
    r_zo = classify_episode([
        [(5.0, 350, 480), (5.3, 470, 480)],
        [(5.0, 750, 480), (5.3, 630, 480)],
    ])
    assert r_zo == {"action": "zoom", "dir": "out", "amount": 3}, f"zoom out failed: {r_zo}"

    # 7. zoom in (spread apart)
    r_zi = classify_episode([
        [(6.0, 450, 480), (6.3, 390, 480)],
        [(6.0, 550, 480), (6.3, 610, 480)],
    ])
    assert r_zi == {"action": "zoom", "dir": "in", "amount": 2}, f"zoom in failed: {r_zi}"

    # 8. Protocol-B parser test for move_jump
    parser = MultiTouchParser(0, 1000, 0, 1000, get_rotation=lambda: 0)
    lines = [
        "[  10.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  10.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000064",
        "[  10.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000046",
        "[  10.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000035b",
        "[  10.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  10.200000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000001",
        "[  10.200000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000065",
        "[  10.200000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    000003a8",
        "[  10.200000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000360",
        "[  10.200000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  10.400000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  10.400000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000026c",
        "[  10.400000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  10.420000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000001",
        "[  10.420000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  10.420000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  10.800000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  10.800000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  10.800000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
    ]
    ep = None
    for ln in lines:
        res = parser.feed_line(ln)
        if res is not None:
            ep = res
    assert ep is not None
    cls = classify_episode(ep[1])
    assert cls is not None and cls["action"] == "move_jump", f"parser move_jump failed: {cls}"

    # 9. getevent -p parsing test
    sample_p = (
        "add device 1: /dev/input/event2\n"
        "  ABS_MT_POSITION_X : value 0, min 0, max 2771, fuzz 0, flat 0, resolution 0\n"
        "  ABS_MT_POSITION_Y : value 0, min 0, max 1271, fuzz 0, flat 0, resolution 0\n"
    )
    parsed = parse_getevent_p(sample_p)
    assert parsed == ("/dev/input/event2", 0, 2771, 0, 1271), f"getevent -p failed: {parsed}"

    # 10. hex 0035/0036 fallback + prefer touchpanel over non-touch device
    sample_hex = (
        "add device 1: /dev/input/event9\n"
        '  name: "HUAWEI WATCH GT 6-7F8"\n'
        "  0035 : value 0, min 0, max 30000, fuzz 0, flat 0, resolution 0\n"
        "  0036 : value 0, min 0, max 50000, fuzz 0, flat 0, resolution 0\n"
        "add device 2: /dev/input/event2\n"
        '  name: "touchpanel"\n'
        "  0035 : value 0, min 0, max 20351, fuzz 0, flat 0, resolution 0\n"
        "  0036 : value 0, min 0, max 44351, fuzz 0, flat 0, resolution 0\n"
    )
    parsed_hex = parse_getevent_p(sample_hex)
    assert parsed_hex == ("/dev/input/event2", 0, 20351, 0, 44351), f"getevent hex failed: {parsed_hex}"

    # 11. move_tap (left thumbstick + skill tap outside Jump zone)
    r_mt = classify_episode([
        [(7.0, 120, 820), (7.5, 180, 650)],
        [(7.2, 650, 720), (7.28, 652, 721)],
    ])
    assert r_mt == {
        "action": "move_tap",
        "x1": 120, "y1": 820, "x2": 180, "y2": 650,
        "tx": 650, "ty": 720,
        "duration_ms": 500, "tap_ms": 80,
    }, f"move_tap failed: {r_mt}"

    # 12. move_swipe (left thumbstick + right-side camera drag)
    r_ms = classify_episode([
        [(8.0, 120, 820), (8.6, 120, 620)],
        [(8.1, 700, 500), (8.5, 860, 480)],
    ])
    assert r_ms == {
        "action": "move_swipe",
        "x1": 120, "y1": 820, "x2": 120, "y2": 620,
        "sx1": 700, "sy1": 500, "sx2": 860, "sy2": 480,
        "duration_ms": 600,
    }, f"move_swipe failed: {r_ms}"

    # 13. continuous joystick auto-chunking (3.0s hold splits into 2+ chunks)
    chunk_parser = MultiTouchParser(0, 1000, 0, 1000, get_rotation=lambda: 0, chunk_sec=1.4)
    chunk_lines = [
        "[  20.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  20.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000070",
        "[  20.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000078",
        "[  20.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000334",
        "[  20.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  21.500000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000026c",
        "[  21.500000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  23.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    000000dc",
        "[  23.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  23.200000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  23.200000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
    ]
    chunks = []
    for ln in chunk_lines:
        res = chunk_parser.feed_line(ln)
        if res is not None:
            chunks.append(classify_episode(res[1]))
    assert (
        len(chunks) >= 2
        and chunks[0] is not None and chunks[0]["action"] == "swipe"
        and chunks[1] is not None and chunks[1]["action"] == "swipe"
        and chunks[1]["x1"] == 120 and chunks[1]["y1"] == 820
        and chunks[1]["x2"] == 220 and chunks[1]["y2"] == 620
    ), f"chunking anchor failed: {chunks}"

    # 14. motionless held joystick in Chunk 2 + Jump tap -> move_jump (not tap)
    mj_parser = MultiTouchParser(0, 1000, 0, 1000, get_rotation=lambda: 0, chunk_sec=1.4)
    mj_lines = [
        "[  30.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  30.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000080",
        "[  30.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000078",  # 120
        "[  30.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000334",  # 820
        "[  30.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  30.100000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000026c",  # 620
        "[  30.100000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  31.500000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",  # emit chunk 1
        "[  32.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000001",
        "[  32.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000081",
        "[  32.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    000003a8",  # 936
        "[  32.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000360",  # 864
        "[  32.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  32.200000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  32.200000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  33.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  33.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  33.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",  # emit chunk 2
    ]
    mj_chunks = []
    for ln in mj_lines:
        res = mj_parser.feed_line(ln)
        if res is not None:
            mj_chunks.append(classify_episode(res[1]))
    assert len(mj_chunks) == 2 and mj_chunks[1] is not None and mj_chunks[1]["action"] == "move_jump", f"chunk2 move_jump failed: {mj_chunks}"

    # 15. motionless held joystick in Chunk 2 + right camera swipe -> move_swipe (not zoom)
    ms_parser = MultiTouchParser(0, 1000, 0, 1000, get_rotation=lambda: 0, chunk_sec=1.4)
    ms_lines = [
        "[  40.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  40.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000090",
        "[  40.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000078",  # 120
        "[  40.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000334",  # 820
        "[  40.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  40.100000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000026c",  # 620
        "[  40.100000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  41.500000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",  # emit chunk 1
        "[  42.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000001",
        "[  42.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000091",
        "[  42.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    000002bc",  # 700
        "[  42.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    000001f4",  # 500
        "[  42.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  42.400000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    0000035c",  # 860
        "[  42.400000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  42.450000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  42.450000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  43.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  43.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  43.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",  # emit chunk 2
    ]
    ms_chunks = []
    for ln in ms_lines:
        res = ms_parser.feed_line(ln)
        if res is not None:
            ms_chunks.append(classify_episode(res[1]))
    assert len(ms_chunks) == 2 and ms_chunks[1] is not None and ms_chunks[1]["action"] == "move_swipe", f"chunk2 move_swipe failed: {ms_chunks}"

    # 16. fast joystick steering angle-split (>=45 deg within 1.0s hold)
    st_parser = MultiTouchParser(0, 1000, 0, 1000, get_rotation=lambda: 0, chunk_sec=1.4)
    st_lines = [
        "[  50.000000] /dev/input/event3: EV_ABS       ABS_MT_SLOT          00000000",
        "[  50.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   00000095",
        "[  50.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000078",  # 120
        "[  50.000000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000334",  # 820
        "[  50.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  50.100000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    0000026c",  # 620 (UP)
        "[  50.100000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  50.500000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_X    00000104",  # 260
        "[  50.500000] /dev/input/event3: EV_ABS       ABS_MT_POSITION_Y    00000334",  # 820 (RIGHT, 90 deg turn)
        "[  50.500000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
        "[  51.000000] /dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff",
        "[  51.000000] /dev/input/event3: EV_SYN       SYN_REPORT           00000000",
    ]
    st_chunks = []
    for ln in st_lines:
        res = st_parser.feed_line(ln)
        if res is not None:
            st_chunks.append(classify_episode(res[1]))
    assert (
        len(st_chunks) == 2
        and st_chunks[0] is not None and st_chunks[0]["action"] == "swipe"
        and st_chunks[0]["x1"] == 120 and st_chunks[0]["y1"] == 820
        and st_chunks[0]["x2"] == 120 and st_chunks[0]["y2"] == 620
        and st_chunks[1] is not None and st_chunks[1]["action"] == "swipe"
        and st_chunks[1]["x1"] == 120 and st_chunks[1]["y1"] == 820
        and st_chunks[1]["x2"] == 260 and st_chunks[1]["y2"] == 820
    ), f"steer split failed: {st_chunks}"

    # 17. high-placed Dynamic Thumbstick + short-hop Jump
    r_sh = classify_episode([
        [(60.0, 180, 440), (60.18, 180, 320)],
        [(60.05, 890, 860), (60.12, 892, 860)],
    ])
    assert r_sh == {
        "action": "move_jump",
        "x1": 180, "y1": 440, "x2": 180, "y2": 320,
        "duration_ms": 180, "jump_ms": 70,
    }, f"short-hop high-thumbstick failed: {r_sh}"

    print("SELF_TEST_ALL_PASS (17/17 assertions: rot1/rot3, tap, hold, swipe, move_jump, zoom_out, zoom_in, protoB, getevent_p, getevent_hex_touchpanel, move_tap, move_swipe, auto_chunk_anchor, chunk2_move_jump, chunk2_move_swipe, steer_angle_split, short_hop_high_thumbstick)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="V10 Multi-Touch Human Demo Recorder")
    ap.add_argument("--adb-target", default="", help="Android serial or IP:port (OPPO Find X9 Pro)")
    ap.add_argument("--game", default="anime_pixel_legends", help="game_name label for dataset rows")
    ap.add_argument("--device-tag", default="oppo_find_x9_pro", help="source_device tag")
    ap.add_argument("--out-dir", default="human_v10_dataset", help="output directory")
    ap.add_argument("--scrcpy-title", default="", help="optional scrcpy window title for faster capture")
    ap.add_argument("--invert-rot", action="store_true", help="swap rot=1 and rot=3 mapping if inverted")
    ap.add_argument("--self-test", action="store_true", help="run unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.adb_target:
        print("[ERROR] Missing --adb-target (run `adb devices` to see OPPO serial/IP:port).", file=sys.stderr)
        return 1

    base = Path(__file__).resolve().parent
    out_dir = (base / args.out_dir).resolve()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "dataset.jsonl"

    print(f"[v10-rec] Connecting to {args.adb_target}...", flush=True)
    if ":" in args.adb_target:
        subprocess.run(["adb", "connect", args.adb_target], capture_output=True, timeout=8, check=False)

    gp = _adb_text(args.adb_target, "shell", "getevent", "-pl")
    touch_info = parse_getevent_p(gp)
    if touch_info is None:
        print("[ERROR] Could not detect touchscreen ABS_MT_POSITION_X/Y via `getevent -pl`.", file=sys.stderr)
        return 1
    ev_dev, min_x, max_x, min_y, max_y = touch_info
    disp_w, disp_h, cur_rot = query_display_info(args.adb_target)
    print(
        f"[v10-rec] Touch={ev_dev} range=({min_x}..{max_x}, {min_y}..{max_y}) "
        f"display={disp_w}x{disp_h} rot={cur_rot}",
        flush=True,
    )

    state_lock = threading.Lock()
    state = {"rot": cur_rot, "paused": False, "stop": False, "last_hash": -1, "next_id": _next_id(jsonl_path)}
    counts: collections.Counter[str] = collections.Counter()

    def _rot_refresher() -> None:
        while not state["stop"]:
            time.sleep(2.0)
            try:
                _w, _h, r = query_display_info(args.adb_target)
                state["rot"] = r
            except Exception:
                pass

    rot_thread = threading.Thread(target=_rot_refresher, daemon=True)
    rot_thread.start()

    ring = FrameRingBuffer(args.adb_target, scrcpy_title=args.scrcpy_title)
    ring.start()

    def _save_action(im: Image.Image, rec: dict[str, Any]) -> None:
        with state_lock:
            sid = state["next_id"]
            state["next_id"] += 1
            h = dhash_64(im)
            dh = hamming(h, state["last_hash"])
            state["last_hash"] = h
            fname = f"h10_{sid:06d}.jpg"
            w, h_px = _save_image_compact(im, img_dir / fname)
            payload = {
                "id": sid,
                "image": f"images/{fname}",
                "width": w,
                "height": h_px,
                "source": "human_demo",
                "source_device": args.device_tag,
                "game_name": args.game,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "dhash_delta": dh,
                **rec,
            }
            with jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            counts[rec["action"]] += 1
            print(f"[#{sid:05d}] {args.game} | {rec} | dh={dh} | totals={dict(counts)}", flush=True)

    # Optional hotkeys via pynput
    try:
        from pynput import keyboard

        def _on_key(key: Any) -> bool | None:
            if key == keyboard.Key.esc:
                print("\n[v10-rec] ESC pressed — stopping...", flush=True)
                state["stop"] = True
                return False
            if key == keyboard.Key.f9:
                state["paused"] = not state["paused"]
                print(f"[v10-rec] PAUSED={state['paused']}", flush=True)
            elif key == keyboard.Key.f2 and not state["paused"]:
                im = ring.latest_before(time.monotonic())
                if im is not None:
                    _save_action(im, {"action": "wait"})
            return None

        k_listener = keyboard.Listener(on_press=_on_key)
        k_listener.start()
    except Exception:
        k_listener = None

    print(
        f"[v10-rec] READY! Recording game='{args.game}' -> {out_dir}\n"
        "          Play normally on phone! [F2]=wait | [F9]=pause/resume | [ESC/Ctrl+C]=stop\n",
        flush=True,
    )

    parser = MultiTouchParser(
        min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y,
        get_rotation=lambda: state["rot"],
        invert_rot=args.invert_rot,
    )
    proc = subprocess.Popen(
        ["adb", "-s", args.adb_target, "shell", "getevent", "-lt", ev_dev],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    try:
        assert proc.stdout is not None
        for ln in proc.stdout:
            if state["stop"]:
                break
            res = parser.feed_line(ln)
            if res is None or state["paused"]:
                continue
            _t_down, strokes = res
            action = classify_episode(strokes)
            if action is None:
                continue
            im = ring.latest_before(parser.last_emitted_host_t or (time.monotonic() - 0.15))
            if im is None:
                print("[v10-rec] skip (waiting for first screenshot frame...)", flush=True)
                continue
            _save_action(im, action)
    except KeyboardInterrupt:
        print("\n[v10-rec] Ctrl+C — stopping...", flush=True)
    finally:
        state["stop"] = True
        try:
            proc.terminate()
        except Exception:
            pass
        ring.stop()
        if k_listener is not None:
            try:
                k_listener.stop()
            except Exception:
                pass
        print(f"[v10-rec] DONE. Total saved this session: {sum(counts.values())} {dict(counts)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
