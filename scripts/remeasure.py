"""Clean systems numbers and frame agreement, in a fresh process."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, OUT, align_ctc, load_ikhlas, load_phones, load_wav, speaker_split
from encoders import QuranTiny, Tajweed, TinyASREncoder
from experiment import costs


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def measure_one(name, loader, hear, sample):
    rss0 = rss_mb()
    model = loader()
    hear(model, sample[0])
    rss1 = rss_mb()
    audio = 0.0
    t0 = time.perf_counter()
    for x in sample:
        hear(model, x)
        audio += len(x) / 16000
    wall = time.perf_counter() - t0
    chunks = {}
    for sec in (0.16, 0.32):
        n = int(sec * 16000)
        times = []
        for x in sample:
            for a in range(0, max(1, len(x) - n), n):
                t1 = time.perf_counter()
                hear(model, x[a : a + n])
                times.append(1000 * (time.perf_counter() - t1))
        chunks[f"chunk_{int(sec*1000)}"] = {
            "median_ms": float(np.median(times)),
            "p90_ms": float(np.percentile(times, 90)),
            "n": len(times),
        }
    return {
        "name": name,
        "rss_load_mb": rss1 - rss0,
        "rss_mb": rss1,
        "rtf": wall / audio,
        "ms_per_s": 1000 * wall / audio,
        **chunks,
    }


def frame_agreement():
    rows = load_ikhlas()
    phones = load_phones()
    train, test = speaker_split(rows)
    aligned_ok = aligned_n = 0
    nonblank_ok = nonblank_n = 0
    for r in rows:
        if r["who"] not in test:
            continue
        z = np.load(FEAT / f"{r['id']}.npz")
        lp = z["lp"]
        ids = phones[str(r["v"])]["ids"]
        at = align_ctc(costs(lp), ids)
        if at is None:
            continue
        pred = lp.argmax(1)
        for i, t in enumerate(at):
            aligned_n += 1
            aligned_ok += int(int(pred[int(t)]) == ids[i])
        for t, p in enumerate(pred):
            if p == 0:
                continue
            k = int(np.argmin(np.abs(at - t)))
            if abs(int(at[k]) - t) > 1:
                continue
            nonblank_n += 1
            nonblank_ok += int(int(p) == ids[k])
    return {
        "aligned_phone_acc": aligned_ok / max(1, aligned_n),
        "aligned_n": aligned_n,
        "nonblank_near_phone_acc": nonblank_ok / max(1, nonblank_n),
        "nonblank_n": nonblank_n,
    }


def main():
    rows = load_ikhlas()
    sample = [load_wav(r["path"]) for r in rows[:16]]
    out = {
        "tajweed-v2": measure_one("tajweed-v2", lambda: Tajweed(1), lambda m, x: m.hear(x), sample),
        "tinyasr-ar-fp32": measure_one(
            "tinyasr-ar-fp32",
            lambda: TinyASREncoder(),
            lambda m, x: m.hear(x),
            sample,
        ),
        "tinyasr-ar-stream32": measure_one(
            "tinyasr-ar-stream32",
            lambda: TinyASREncoder(stream_chunk=32),
            lambda m, x: m.hear(x),
            sample,
        ),
        "quran-asr-tiny": measure_one("quran-asr-tiny", QuranTiny, lambda m, x: m.hear(x), sample),
        "frame": frame_agreement(),
        "peak_rss_mb": rss_mb(),
    }
    (OUT / "systems.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
