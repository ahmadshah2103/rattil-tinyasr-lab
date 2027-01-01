"""Shared paths, audio, speaker split, and the CTC aligner used by the TinyASR experiment."""
from __future__ import annotations

import csv
import ctypes
import json
import os
import re
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[3]
WORK = Path(os.environ.get("TINYASR_WORK", "/home/ubuntu/tinyasr-work"))
IKH = WORK / "data/ikhlas/unzipped/data"
TINYASR = WORK / "models/TinyASR"
QURAN_TINY = WORK / "models/quran-asr-tiny"
OUT = WORK / "out"
FEAT = OUT / "feat"
ALIGN_SO = WORK / "align.so"
PHONES = WORK / "ikh_phones.json"
TAJWEED = ROOT / "public/model/tajweed-v2-int7.onnx"
DECIDE = ROOT / "public/model/decide-int7.onnx"

SYMBOLS = ["", *"ءبتثجحخدذرزسشصضطظعغفقكلمنهويا", "ۦ", "ۥ", "\u064E", "\u064F", "\u0650", "\u06EA", "ـ", "ٲ", "ڇ", "ں", "۾", "ۜ", "ؙ"]
V = len(SYMBOLS)  # 43
NONE = 43
BOUNCE = 38
VOWELS = (32, 33, 34)
CONS = tuple(range(1, 29))


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FEAT.mkdir(parents=True, exist_ok=True)


def load_wav(path: str | Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def load_ikhlas() -> list[dict]:
    rows = []
    seen = set()
    with open(IKH / "metadata.csv", encoding="utf8") as f:
        for rec in csv.DictReader(f):
            m = re.search(r"ID(\d+)V(\d)(\w)", rec["file_name"])
            if not m:
                continue
            stem = Path(rec["file_name"]).stem
            if stem in seen:
                continue
            seen.add(stem)
            wav = IKH / rec["file_name"]
            if not wav.exists():
                wav = IKH / "audio" / Path(rec["file_name"]).name
            rows.append(
                {
                    "file": rec["file_name"],
                    "path": str(wav),
                    "who": m[1],
                    "v": int(m[2]),
                    "flag": m[3],
                    "said": rec["transcription"],
                    "id": stem,
                }
            )
    return rows


def speaker_split(rows: list[dict], seed: int = 7) -> tuple[set[str], set[str]]:
    speakers = sorted({r["who"] for r in rows})
    rng = np.random.default_rng(seed)
    order = rng.permutation(speakers)
    cut = len(order) // 2
    train = set(order[:cut].tolist())
    test = set(order[cut:].tolist())
    assert train.isdisjoint(test)
    return train, test


def load_phones() -> dict:
    return json.loads(PHONES.read_text())


def compile_align() -> ctypes.CDLL:
    if not ALIGN_SO.exists():
        src = ROOT / "research/scripts/decide/align.c"
        os.system(f"gcc -O2 -shared -fPIC -o {ALIGN_SO} {src}")
    return ctypes.CDLL(str(ALIGN_SO))


_ALIGN = None


def align_ctc(q: np.ndarray, ids: list[int] | np.ndarray) -> np.ndarray | None:
    """q: (T, 43) uint8 costs, 12 per unit of -log. Returns clearest frame of each sound."""
    global _ALIGN
    if _ALIGN is None:
        _ALIGN = compile_align()
    q = np.ascontiguousarray(q, np.uint8)
    a = np.asarray(ids, np.int32)
    at = np.zeros(len(a), np.int32)
    cost = ctypes.c_int()
    ok = _ALIGN.align(
        q.ctypes.data_as(ctypes.c_void_p),
        q.shape[0],
        q.shape[1],
        a.ctypes.data_as(ctypes.c_void_p),
        len(a),
        168,
        at.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(cost),
    )
    return at if ok else None


OFF = np.array([-8, -5, -3, -1, 0, 1, 3, 5, 8])


def gather(h: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nine 20 ms moments around each sound, plus the mean between neighbours. Matches decide/model.py."""
    T = len(h)
    X = h[np.clip(at[:, None] + OFF, 0, T - 1)]
    lo = np.r_[max(0, at[0] - 8), at[:-1]]
    hi = np.r_[at[1:], min(T - 1, at[-1] + 8)] + 1
    cs = np.r_[np.zeros((1, h.shape[1]), np.float32), np.cumsum(h, 0, dtype=np.float32)]
    m = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
    g = np.stack([np.log1p(at - lo), np.log1p(hi - 1 - at)], 1).astype(np.float32) - 2
    feat = np.concatenate([X.astype(np.float32), m[:, None]], 1)
    return feat, g


def real_labels(row: dict, ids: list[int]) -> list[tuple[str, int, int]]:
    """Marked mistakes in al-Ikhlas, same positions as research/scripts/decide/real.py."""
    s = row["said"].replace(" ", "")
    marks = [c for c in s if c in "ۮݚ"]
    b = {1: [17], 2: [12], 3: [8, 20], 4: [26]}[row["v"]]
    out: list[tuple[str, int, int]] = []
    if len(marks) == len(b):
        out += [("bounce missing", k, int(c == "ݚ")) for k, c in zip(b, marks)]
    if row["v"] == 4:
        i = s.rfind("ف")
        if i >= 0 and i + 1 < len(s):
            out.append(("vowel left out", 17, int(s[i + 1] != "ﹸ")))
    if row["v"] == 3:
        i = s.find("ل", 2)
        if i >= 0 and i + 1 < len(s):
            out.append(("other vowel", 6, int(s[i + 1] == "ﹶ")))
    return out
