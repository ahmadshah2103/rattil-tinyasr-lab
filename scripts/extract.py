"""Hear every Ikhlas recording with tajweed-v2, TinyASR Arabic, and Quran-tiny; store 20 ms features."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEAT, PHONES, ROOT, ensure_dirs, load_ikhlas, load_wav
from encoders import QuranTiny, Tajweed, TinyASREncoder, resample_to


def main():
    ensure_dirs()
    if not PHONES.exists():
        import subprocess

        subprocess.check_call(
            ["node", "--experimental-strip-types", str(ROOT / "research/scripts/tinyasr/prepare_phones.ts"), str(PHONES)]
        )
    rows = load_ikhlas()
    todo = [r for r in rows if not (FEAT / f"{r['id']}.npz").exists()]
    print(f"{len(rows)} recordings, {len(todo)} still to hear", flush=True)
    if not todo:
        return
    taj = Tajweed(threads=2)
    tiny = TinyASREncoder()
    tiny.eval()
    qt = QuranTiny()
    t0 = time.time()
    for i, r in enumerate(todo):
        x = load_wav(r["path"])
        lp, inner = taj.hear(x)
        T = lp.shape[0]
        h_tiny = resample_to(tiny.hear(x), T)
        h_qt = resample_to(qt.hear(x), T)
        np.savez_compressed(
            FEAT / f"{r['id']}.npz",
            lp=lp.astype(np.float32),
            inner=inner.astype(np.float32),
            tiny=h_tiny.astype(np.float32),
            qtiny=h_qt.astype(np.float32),
            sec=np.float32(len(x) / 16000),
        )
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            print(f"  {i+1}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    meta = [{k: r[k] for k in ("id", "who", "v", "flag", "said", "file")} for r in rows]
    (FEAT / "index.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
