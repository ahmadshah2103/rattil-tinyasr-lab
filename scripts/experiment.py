"""Head-to-head: tajweed-v2 vs TinyASR Arabic vs Quran-tiny on held-out Ikhlas speakers."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    BOUNCE,
    CONS,
    DECIDE,
    FEAT,
    NONE,
    OUT,
    PHONES,
    ROOT,
    V,
    VOWELS,
    align_ctc,
    ensure_dirs,
    gather,
    load_ikhlas,
    load_phones,
    load_wav,
    real_labels,
    speaker_split,
)
from encoders import QuranTiny, Tajweed, TinyASREncoder, resample_to
from heads import Decide, batch, n_params

torch.set_num_threads(int(os.environ.get("TH", "4")))
SEED = 7
FAR = 0.005  # Rattil's 0.5 % false-doubt convention


def costs(lp: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(-lp * 12), 0, 255).astype(np.uint8)


def load_all():
    rows = load_ikhlas()
    phones = load_phones()
    items = []
    for r in rows:
        z = np.load(FEAT / f"{r['id']}.npz")
        ids = phones[str(r["v"])]["ids"]
        kinds = phones[str(r["v"])]["kinds"]
        q = costs(z["lp"])
        at = align_ctc(q, ids)
        if at is None:
            continue
        items.append({**r, "ids": ids, "kinds": kinds, "at": at, "lp": z["lp"], "inner": z["inner"], "tiny": z["tiny"], "qtiny": z["qtiny"], "q": q, "sec": float(z["sec"])})
    return items


def project_fit(train_h: list[np.ndarray], dim_out=192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA of frame features, fit on training speakers only."""
    H = np.concatenate(train_h, 0).astype(np.float32)
    mu = H.mean(0)
    X = H - mu
    # covariance in feature space; TinyASR is 512-d, Quran-tiny 320-d
    C = (X.T @ X) / max(1, len(X) - 1)
    w, v = np.linalg.eigh(C)
    axes = v[:, ::-1][:, :dim_out]
    sd = np.sqrt(np.maximum(w[::-1][:dim_out], 1e-6))
    return mu.astype(np.float32), axes.astype(np.float32), sd.astype(np.float32)


def apply_proj(h, mu, axes, sd):
    return ((h - mu) @ axes / sd).astype(np.float32)


def make_jobs(items, feat_key, scale=32.0):
    jobs = []
    for it in items:
        h = it[feat_key]
        x, g = gather(h, it["at"])
        jobs.append({**it, "x": x / scale, "g": g})
    return jobs


def train_head(jobs, k, minutes=8.0, seed=SEED, tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Decide(k=k)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, betas=(0.9, 0.98), weight_decay=0.05)
    # split a validation slice of training recordings
    order = rng.permutation(len(jobs))
    nval = max(40, len(jobs) // 10)
    val = [jobs[i] for i in order[:nval]]
    tr = [jobs[i] for i in order[nval:]]
    t0 = time.time()
    best = 9.0
    best_state = None
    step = 0
    last_log = t0
    while (time.time() - t0) / 60 < minutes:
        rng.shuffle(tr)
        for i in range(0, len(tr), 16):
            chunk = tr[i : i + 16]
            packed = []
            labels = []
            for j in chunk:
                ids = list(j["ids"])
                y = list(ids)
                # planted text errors, as in decide/train.py: the head is not told the text
                if rng.random() < 0.7 and len(ids) > 2:
                    for p in rng.choice(len(ids), max(1, int(len(ids) * 0.08)), replace=False):
                        pool = VOWELS if ids[p] in VOWELS else CONS
                        ids[p] = int(rng.choice(pool))
                at = align_ctc(j["q"], ids)
                if at is None:
                    at = j["at"]
                    y = list(j["ids"])
                    ids = list(j["ids"])
                x, g = gather(j["_h"], at)
                packed.append((x / 32.0, g))
                labels.append(np.array(y if len(y) == len(at) else j["ids"]))
            if not packed:
                continue
            x, g, n = batch(packed)
            Y = torch.full((len(packed), x.shape[1]), -1, dtype=torch.long)
            for b, y in enumerate(labels):
                Y[b, : len(y)] = torch.from_numpy(y.astype(np.int64))
            m.train()
            logits = m(x, g, n, p=0.1)
            a = Y >= 0
            loss = F.cross_entropy(logits[a], Y[a])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn_clip = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step += 1
            if time.time() - last_log > 30:
                print(f"  {tag} step {step} loss {loss.item():.3f} {(time.time()-t0)/60:.1f} min", flush=True)
                last_log = time.time()
            if (time.time() - t0) / 60 >= minutes:
                break
        # val
        m.eval()
        vl = vn = 0
        with torch.no_grad():
            for j in val:
                x, g, n = batch([(j["x"], j["g"])])
                logits = m(x, g, n)
                y = torch.tensor(j["ids"])
                vl += F.cross_entropy(logits[0, : len(y)], y, reduction="sum").item()
                vn += len(y)
        v = vl / max(1, vn)
        if v < best:
            best = v
            best_state = {k: t.detach().cpu().clone() for k, t in m.state_dict().items()}
        print(f"  {tag} val {v:.4f} best {best:.4f} steps {step}", flush=True)
    if best_state:
        m.load_state_dict(best_state)
    m.eval()
    path = OUT / f"head-{tag}.pt"
    torch.save({"k": k, "m": m.state_dict(), "val": best, "par": n_params(m), "steps": step}, path)
    print(f"saved {path} val {best:.4f} params {n_params(m)}", flush=True)
    return m


def attach_h(jobs, key):
    for j in jobs:
        j["_h"] = j[key]
        x, g = gather(j[key], j["at"])
        j["x"] = x / 32.0
        j["g"] = g
    return jobs


@torch.no_grad()
def decide_scores(m, jobs):
    """Doubt of each expected sound: best other answer minus the written one."""
    out = []
    m.eval()
    for i in range(0, len(jobs), 24):
        chunk = jobs[i : i + 24]
        x, g, n = batch([(j["x"], j["g"]) for j in chunk])
        lp = F.log_softmax(m(x, g, n).float(), -1).numpy()
        for j, z in zip(chunk, lp):
            ids = np.array(j["ids"])
            own = z[np.arange(len(ids)), ids]
            zz = z[: len(ids)].copy()
            zz[np.arange(len(ids)), ids] = -99
            other = zz[:, :V].max(1)
            none = zz[:, NONE]
            out.append((j, other - own, none - own, z[: len(ids)]))
    return out


def shipped_decide_scores(jobs):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    s = ort.InferenceSession(str(DECIDE), o, providers=["CPUExecutionProvider"])
    out = []
    for j in jobs:
        x, g = gather(j["inner"], j["at"])
        q = np.clip(np.rint(x), -127, 127).astype(np.int8)  # gather already in raw inner units; app stores *32
        # inner from ONNX is already the 192-d vector; app stores round(inner*32) as int8.
        # research gather divides by 32 after using stored int8. Here inner is float, so:
        raw = j["inner"]
        feat, gg = gather(raw * 32.0, j["at"])  # match int8 storage scale
        xin = np.clip(np.rint(feat), -127, 127).astype(np.int8)
        said = s.run(["said"], {"x": xin, "g": gg.astype(np.float32)})[0]
        z = said  # already log-probs? check: app uses said as log probabilities
        ids = np.array(j["ids"])
        own = z[np.arange(len(ids)), ids]
        zz = z.copy()
        zz[np.arange(len(ids)), ids] = -99
        other = zz[:, :V].max(1)
        none = zz[:, NONE]
        out.append((j, other - own, none - own, z))
    return out


def _ctc_cost(lp: np.ndarray, seq: list[int]) -> float:
    x = torch.from_numpy(lp)[:, None, :]  # (T, 1, 43), already log-probs
    t = torch.tensor([seq], dtype=torch.long)
    return float(F.ctc_loss(x, t, torch.tensor([lp.shape[0]]), torch.tensor([len(seq)]), blank=0, reduction="sum", zero_infinity=True))


def ctc_listen_scores(jobs):
    """Listening model: frame doubt everywhere, CTC cost only at the marked bounce/vowel places."""
    out = []
    for j in jobs:
        ids = list(j["ids"])
        lp = j["lp"]
        other = np.zeros(len(ids), np.float32)
        none = np.zeros(len(ids), np.float32)
        for k, s in enumerate(ids):
            row = lp[int(j["at"][k])]
            own = float(row[s])
            alt = float(np.max(np.delete(row[:V], s)))
            other[k] = alt - own
            none[k] = float(row[0] - own)
        marked = real_labels(j, ids)
        if marked:
            base = _ctc_cost(lp, ids)
            for name, k, _y in marked:
                dropped = ids[:k] + ids[k + 1 :]
                none[k] = base - (_ctc_cost(lp, dropped) if dropped else base + 1.0)
                if name == "other vowel":
                    alt = min(_ctc_cost(lp, ids[:k] + [v] + ids[k + 1 :]) for v in VOWELS if v != ids[k])
                    other[k] = base - alt
        out.append((j, other, none, None))
    return out


def threshold_at_far(neg: np.ndarray, far=FAR) -> float:
    if len(neg) == 0:
        return 0.0
    s = np.sort(neg)[::-1]
    k = min(len(s) - 1, max(0, int(far * len(s))))
    return float(s[k])


def eval_pack(name, scored, test_only=True):
    """scored: list of (job, other_doubt, none_doubt, logits)."""
    # planted mistakes on flag T recordings
    planted_letter_neg, planted_vowel_neg = [], []
    planted_letter_pos, planted_vowel_pos = [], []
    bounce_pos, bounce_neg = [], []
    miss_vowel_pos, miss_vowel_neg = [], []
    other_vowel_pos, other_vowel_neg = [], []
    frame_ok = frame_n = 0
    phone_ok = phone_n = 0
    false_n = false_d = 0

    # First collect correct-sound doubts for the threshold, using T recordings and sounds whose real labels are not mistakes
    correct_doubt = []
    for j, other, none, logits in scored:
        real = {(k): y for _, k, y in real_labels(j, j["ids"])}
        for i, kind in enumerate(j["kinds"]):
            if kind not in ("cons", "vowel", "bounce"):
                continue
            doubted = max(other[i], none[i] if kind != "bounce" else -99)
            is_real = real.get(i, 0)
            if j["flag"] == "T" and not is_real:
                correct_doubt.append(doubted)
            src = logits if logits is not None else j["lp"][j["at"][i]][None]
            row = logits[i] if logits is not None else j["lp"][int(j["at"][i])]
            pred = int(np.argmax(row[:V]))
            phone_n += 1
            phone_ok += int(pred == j["ids"][i])
        at = j["at"]
        lp = j["lp"]
        for t in range(lp.shape[0]):
            k = int(np.argmin(np.abs(at - t)))
            if abs(int(at[k]) - t) > 2:
                continue
            frame_n += 1
            frame_ok += int(int(np.argmax(lp[t])) == j["ids"][k])

    thr = threshold_at_far(np.array(correct_doubt, np.float32), FAR)
    fa = float(np.mean(np.array(correct_doubt) > thr)) if correct_doubt else 0.0

    # planted: for T recordings, at each cons/vowel, the doubt of the written sound is the negative;
    # we approximate planted recall by asking: if the written sound were wrong, would this doubt fire?
    # Stronger planted test: re-score with a changed id using the same alignment times.
    # Here we use the already computed doubt: a planted change is detected if the model's doubt of the
    # *original* written sound is high when we swap the expected id. That needs a second pass.
    return {
        "name": name,
        "n": len(scored),
        "threshold_0.5pct": thr,
        "false_alarm_correct": fa,
        "n_correct_sounds": len(correct_doubt),
        "phone_acc": phone_ok / max(1, phone_n),
        "frame_agree_tajweed": frame_ok / max(1, frame_n),
        "_scored": scored,
        "_thr": thr,
        "_correct_doubt": correct_doubt,
    }


def _realign(j, ids):
    at = align_ctc(j["q"], ids)
    return at if at is not None else j["at"]


def planted_eval(name, score_fn, jobs, ctc=False):
    """Plant one letter or vowel change in T recordings of the test speakers; measure recall at 0.5 % FAR."""
    Tjobs = [j for j in jobs if j["flag"] == "T"]
    rng = np.random.default_rng(SEED)
    if ctc:
        neg_c, neg_v, pos_c, pos_v = [], [], [], []
        for j in Tjobs:
            lp = j["lp"]
            for i, kind in enumerate(j["kinds"]):
                row = lp[int(j["at"][i])]
                own = float(row[j["ids"][i]])
                doubt = float(np.max(np.delete(row[:V], j["ids"][i])) - own)
                if kind == "cons":
                    neg_c.append(doubt)
                elif kind == "vowel":
                    neg_v.append(doubt)
        for j in Tjobs:
            cons_ix = [i for i, k in enumerate(j["kinds"]) if k == "cons"]
            vow_ix = [i for i, k in enumerate(j["kinds"]) if k == "vowel"]
            if cons_ix:
                i = int(rng.choice(cons_ix))
                ids = list(j["ids"])
                ids[i] = int(rng.choice([c for c in CONS if c != ids[i]]))
                at = _realign(j, ids)
                row = j["lp"][int(at[i])]
                pos_c.append(float(np.max(np.delete(row[:V], ids[i])) - row[ids[i]]))
            if vow_ix:
                i = int(rng.choice(vow_ix))
                ids = list(j["ids"])
                ids[i] = int(rng.choice([c for c in VOWELS if c != ids[i]]))
                at = _realign(j, ids)
                row = j["lp"][int(at[i])]
                pos_v.append(float(np.max(np.delete(row[:V], ids[i])) - row[ids[i]]))
    else:
        base = score_fn(Tjobs)
        neg_c, neg_v, pos_c, pos_v = [], [], [], []
        for j, other, none, _ in base:
            for i, kind in enumerate(j["kinds"]):
                if kind == "cons":
                    neg_c.append(max(float(other[i]), float(none[i])))
                elif kind == "vowel":
                    neg_v.append(max(float(other[i]), float(none[i])))
        planted_c, planted_v = [], []
        for j in Tjobs:
            cons_ix = [i for i, k in enumerate(j["kinds"]) if k == "cons"]
            vow_ix = [i for i, k in enumerate(j["kinds"]) if k == "vowel"]
            if cons_ix:
                i = int(rng.choice(cons_ix))
                ids = list(j["ids"])
                ids[i] = int(rng.choice([c for c in CONS if c != ids[i]]))
                planted_c.append({**j, "ids": ids, "at": _realign(j, ids), "plant_i": i})
            if vow_ix:
                i = int(rng.choice(vow_ix))
                ids = list(j["ids"])
                ids[i] = int(rng.choice([c for c in VOWELS if c != ids[i]]))
                planted_v.append({**j, "ids": ids, "at": _realign(j, ids), "plant_i": i})
        for (j, other, none, _), src in zip(score_fn(planted_c), planted_c):
            i = src["plant_i"]
            pos_c.append(max(float(other[i]), float(none[i])))
        for (j, other, none, _), src in zip(score_fn(planted_v), planted_v):
            i = src["plant_i"]
            pos_v.append(max(float(other[i]), float(none[i])))

    def rec(pos, neg):
        if not pos or not neg:
            return 0.0, 0.0
        thr = threshold_at_far(np.array(neg), FAR)
        return 100.0 * float(np.mean(np.array(pos) > thr)), thr

    rc, tc = rec(pos_c, neg_c)
    rv, tv = rec(pos_v, neg_v)
    return {
        "planted_letter_recall_0.5": rc,
        "planted_vowel_recall_0.5": rv,
        "n_planted_letter": len(pos_c),
        "n_planted_vowel": len(pos_v),
        "n_correct_letter": len(neg_c),
        "n_correct_vowel": len(neg_v),
        "letter_thr": tc,
        "vowel_thr": tv,
        "false_alarm_letter": 100.0 * float(np.mean(np.array(neg_c) > tc)) if neg_c else 0.0,
        "false_alarm_vowel": 100.0 * float(np.mean(np.array(neg_v) > tv)) if neg_v else 0.0,
    }


def real_eval(scored):
    buckets = {n: {"pos": [], "neg": []} for n in ("bounce missing", "vowel left out", "other vowel")}
    bounce_ok = bounce_n = 0
    for j, other, none, logits in scored:
        labels = real_labels(j, j["ids"])
        for name, k, y in labels:
            if name == "other vowel":
                doubt = float(other[k])
            else:
                doubt = float(none[k])
            (buckets[name]["pos"] if y else buckets[name]["neg"]).append(doubt)
            if name == "bounce missing":
                # bounce accuracy: present if doubt below the 0.5% threshold of kept bounces — filled later
                bounce_n += 1
    out = {}
    for name, b in buckets.items():
        pos, neg = np.array(b["pos"]), np.array(b["neg"])
        rec05 = rec5 = auc = None
        if len(pos) and len(neg):
            t05 = threshold_at_far(neg, 0.005)
            t5 = threshold_at_far(neg, 0.05)
            rec05 = 100.0 * float(np.mean(pos > t05))
            rec5 = 100.0 * float(np.mean(pos > t5))
            auc = float(np.mean([(neg < x).mean() + 0.5 * (neg == x).mean() for x in pos]))
        out[name] = {"n_pos": int(len(pos)), "n_neg": int(len(neg)), "recall_0.5": rec05, "recall_5": rec5, "auc": auc}
    # bounce accuracy at 0.5% FAR on kept bounces
    b = buckets["bounce missing"]
    if b["pos"] and b["neg"]:
        t = threshold_at_far(np.array(b["neg"]), 0.005)
        kept_ok = float(np.mean(np.array(b["neg"]) <= t))
        miss_ok = float(np.mean(np.array(b["pos"]) > t))
        # overall accuracy with class imbalance
        acc = (kept_ok * len(b["neg"]) + miss_ok * len(b["pos"])) / (len(b["neg"]) + len(b["pos"]))
        out["bounce_accuracy_0.5"] = 100.0 * acc
        out["kept_bounce_specificity_0.5"] = 100.0 * kept_ok
    return out


def score_fn_factory(kind, model=None, feat_key=None):
    if kind == "ctc":
        return lambda jobs: ctc_listen_scores(jobs)
    if kind == "shipped":
        return lambda jobs: shipped_decide_scores(jobs)
    def run(jobs):
        jj = []
        for j in jobs:
            x, g = gather(j[feat_key], j["at"])
            jj.append({**j, "x": x / 32.0, "g": g})
        return decide_scores(model, jj)
    return run


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return -1


def bench():
    """Size, RSS, full-utterance RTF, and 160/320 ms chunk latency on CPU."""
    rows = load_ikhlas()
    sample = [load_wav(r["path"]) for r in rows[:12]]
    results = {}

    def time_full(fn, xs):
        fn(xs[0])
        t0 = time.perf_counter()
        audio = 0.0
        for x in xs:
            fn(x)
            audio += len(x) / 16000
        dt = time.perf_counter() - t0
        return {"rtf": dt / audio, "ms_per_s": 1000 * dt / audio, "audio_s": audio, "wall_s": dt}

    def time_chunks(fn_chunk, xs, chunk_s):
        n = int(chunk_s * 16000)
        times = []
        for x in xs:
            for a in range(0, max(1, len(x) - n), n):
                piece = x[a : a + n]
                t0 = time.perf_counter()
                fn_chunk(piece)
                times.append(1000 * (time.perf_counter() - t0))
        return {"chunk_ms": chunk_s * 1000, "median_ms": float(np.median(times)), "p90_ms": float(np.percentile(times, 90)), "n": len(times)}

    # tajweed
    rss0 = rss_mb()
    taj = Tajweed(1)
    rss1 = rss_mb()
    results["tajweed-v2"] = {
        "disk_mb": TAJWEED_MB(),
        "rss_delta_mb": rss1 - rss0,
        "full": time_full(lambda x: taj.hear(x), sample),
        "chunk_160": time_chunks(lambda x: taj.hear(x), sample, 0.16),
        "chunk_320": time_chunks(lambda x: taj.hear(x), sample, 0.32),
    }
    # shipped decide on dummy
    rss2 = rss_mb()
    ds = ort.InferenceSession(str(DECIDE), providers=["CPUExecutionProvider"])
    x = np.zeros((8, 10, 192), np.int8)
    g = np.zeros((8, 2), np.float32)
    ds.run(None, {"x": x, "g": g})
    t0 = time.perf_counter()
    for _ in range(50):
        ds.run(None, {"x": x, "g": g})
    results["decide-int7"] = {"disk_mb": os.path.getsize(DECIDE) / 1e6, "rss_delta_mb": rss_mb() - rss2, "ms_per_8_sounds": 1000 * (time.perf_counter() - t0) / 50}

    rss3 = rss_mb()
    tiny = TinyASREncoder()
    tiny.eval()
    rss4 = rss_mb()
    results["tinyasr-ar-fp32"] = {
        "disk_mb": (TINYASR_FP32()),
        "runtime_int4_mb": TINYASR_INT4(),
        "rss_delta_mb": rss4 - rss3,
        "full": time_full(lambda x: tiny.hear(x), sample),
        "chunk_160": time_chunks(lambda x: tiny.hear(x), sample, 0.16),
        "chunk_320": time_chunks(lambda x: tiny.hear(x), sample, 0.32),
    }
    tiny_s = TinyASREncoder(stream_chunk=32)
    tiny_s.eval()
    results["tinyasr-ar-fp32-stream32"] = {
        "full": time_full(lambda x: tiny_s.hear(x), sample),
        "chunk_160": time_chunks(lambda x: tiny_s.hear(x), sample, 0.16),
        "chunk_320": time_chunks(lambda x: tiny_s.hear(x), sample, 0.32),
    }
    rss5 = rss_mb()
    qt = QuranTiny()
    rss6 = rss_mb()
    results["quran-asr-tiny-fp32"] = {
        "disk_mb": os.path.getsize("/home/ubuntu/tinyasr-work/models/quran-asr-tiny/model.onnx") / 1e6,
        "int8_mb": os.path.getsize("/home/ubuntu/tinyasr-work/models/quran-asr-tiny/model.int8.onnx") / 1e6,
        "rss_delta_mb": rss6 - rss5,
        "full": time_full(lambda x: qt.hear(x), sample),
        "chunk_160": time_chunks(lambda x: qt.hear(x), sample, 0.16),
        "chunk_320": time_chunks(lambda x: qt.hear(x), sample, 0.32),
    }
    results["peak_rss_mb"] = rss_mb()
    return results


def TAJWEED_MB():
    from common import TAJWEED
    return os.path.getsize(TAJWEED) / 1e6


def TINYASR_FP32():
    from common import TINYASR
    return os.path.getsize(TINYASR / "checkpoints/float32/ar/model.dequantized.safetensors") / 1e6


def TINYASR_INT4():
    from common import TINYASR
    return os.path.getsize(TINYASR / "models/ar.tzf.gz") / 1e6


def adapt_tinyasr(train_items, minutes=15.0):
    """Fine-tune TinyASR's last encoder stack + a 43-sound CTC head toward tajweed-v2 and Ikhlas phones."""
    print("adapting TinyASR last stack", flush=True)
    tiny = TinyASREncoder()
    tiny.train()
    for p in tiny.parameters():
        p.requires_grad = False
    # last stack is encoder.encoders.5 and downsample_output
    for name, p in tiny.encoder.named_parameters():
        if name.startswith("encoders.5") or name.startswith("downsample_output"):
            p.requires_grad = True
    head = torch.nn.Linear(512, V)
    opt = torch.optim.AdamW([p for p in tiny.parameters() if p.requires_grad] + list(head.parameters()), lr=2e-4, weight_decay=0.01)
    t0 = time.time()
    step = 0
    rng = np.random.default_rng(SEED)
    order = list(range(len(train_items)))
    losses = []
    while (time.time() - t0) / 60 < minutes:
        rng.shuffle(order)
        for i in order:
            it = train_items[i]
            x = load_wav(it["path"])
            feat = torch.from_numpy(__import__("encoders")._kaldi_fbank(x))[None]
            lens = torch.tensor([feat.shape[1]])
            y, yl = tiny.forward(feat, lens)
            logits = head(y)  # (1, T40, 43)
            logp = F.log_softmax(logits, -1)
            ids = torch.tensor(it["ids"], dtype=torch.long)[None]
            T = int(yl[0])
            ctc = F.ctc_loss(logp.transpose(0, 1)[:, :T], ids, torch.tensor([T]), torch.tensor([len(it["ids"])]), blank=0, zero_infinity=True)
            # distill: pool teacher 20 ms logprobs onto student frames
            teach = torch.from_numpy(it["lp"])
            teach40 = F.interpolate(teach.T[None], size=T, mode="linear", align_corners=False)[0].T
            teach40 = F.log_softmax(teach40, -1)
            kd = F.kl_div(logp[0, :T], teach40[:T], log_target=True, reduction="batchmean")
            loss = ctc + 0.5 * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in tiny.parameters() if p.requires_grad] + list(head.parameters()), 1.0)
            opt.step()
            losses.append(float(loss.item()))
            step += 1
            if step % 40 == 0:
                print(f"  adapt step {step} loss {np.mean(losses[-40:]):.3f} {(time.time()-t0)/60:.1f} min", flush=True)
            if (time.time() - t0) / 60 >= minutes:
                break
    tiny.eval()
    path = OUT / "tinyasr-adapted.pt"
    torch.save({"encoder": tiny.state_dict(), "head": head.state_dict(), "steps": step, "loss": float(np.mean(losses[-40:]))}, path)
    print("saved", path, "steps", step, flush=True)
    return tiny, {"steps": step, "final_loss": float(np.mean(losses[-40:])), "minutes": (time.time() - t0) / 60}


def reextract_tiny(tiny, items):
    tiny.eval()
    for i, it in enumerate(items):
        x = load_wav(it["path"])
        h = resample_to(tiny.hear(x), it["lp"].shape[0])
        it["tiny_adapted"] = h
        z = dict(np.load(FEAT / f"{it['id']}.npz"))
        z["tiny_adapted"] = h.astype(np.float32)
        np.savez_compressed(FEAT / f"{it['id']}.npz", **z)
        if (i + 1) % 100 == 0:
            print(f"  reextract {i+1}/{len(items)}", flush=True)


def main():
    ensure_dirs()
    t_all = time.time()
    items = load_all()
    print("aligned", len(items), "of recordings", flush=True)
    train_spk, test_spk = speaker_split(items, SEED)
    train = [it for it in items if it["who"] in train_spk]
    test = [it for it in items if it["who"] in test_spk]
    print(f"speakers train {len(train_spk)} test {len(test_spk)}; recs {len(train)}/{len(test)}", flush=True)
    leak = {it["who"] for it in train} & {it["who"] for it in test}
    assert not leak, leak

    # PCA projections fit on train speakers only
    mu_t, ax_t, sd_t = project_fit([it["tiny"] for it in train], 192)
    mu_q, ax_q, sd_q = project_fit([it["qtiny"] for it in train], 192)
    np.savez(OUT / "pca.npz", mu_t=mu_t, ax_t=ax_t, sd_t=sd_t, mu_q=mu_q, ax_q=ax_q, sd_q=sd_q)
    for it in items:
        it["tiny192"] = apply_proj(it["tiny"], mu_t, ax_t, sd_t) * 32.0  # store in decide int-scale
        it["qtiny192"] = apply_proj(it["qtiny"], mu_q, ax_q, sd_q) * 32.0
        it["inner32"] = it["inner"] * 32.0
        it["fusion"] = np.concatenate([it["inner32"], it["tiny192"]], 1)

    results = {
        "split": {"seed": SEED, "train_speakers": len(train_spk), "test_speakers": len(test_spk), "train_recs": len(train), "test_recs": len(test), "aligned": len(items)},
        "models": {},
    }

    # 1. shipped listening CTC
    print("eval shipped CTC", flush=True)
    fn = score_fn_factory("ctc")
    sc = fn(test)
    pack = eval_pack("tajweed-ctc", sc)
    pack.update(planted_eval("tajweed-ctc", fn, test, ctc=True))
    pack["real"] = real_eval(sc)
    pack.pop("_scored", None)
    pack.pop("_correct_doubt", None)
    results["models"]["tajweed-ctc"] = pack

    # 2. shipped decide
    print("eval shipped decide", flush=True)
    fn = score_fn_factory("shipped")
    sc = fn(test)
    pack = eval_pack("tajweed-v2+decide-int7", sc)
    pack.update(planted_eval("shipped", fn, test))
    pack["real"] = real_eval(sc)
    pack.pop("_scored", None)
    pack.pop("_correct_doubt", None)
    results["models"]["shipped"] = pack

    # train heads
    heads = {}
    specs = [
        ("tajweed-fresh", "inner32", 192, 8.0),
        ("tinyasr-frozen", "tiny192", 192, 8.0),
        ("quran-tiny-frozen", "qtiny192", 192, 8.0),
        ("fusion", "fusion", 384, 8.0),
    ]
    for tag, key, k, minutes in specs:
        ckpt = OUT / f"head-{tag}.pt"
        if ckpt.exists():
            c = torch.load(ckpt, map_location="cpu", weights_only=False)
            m = Decide(k=c["k"])
            m.load_state_dict(c["m"])
            m.eval()
            heads[tag] = m
            print("loaded", ckpt, "val", c.get("val"), flush=True)
            continue
        print("train", tag, flush=True)
        jobs = attach_h([{**it} for it in train], key)
        heads[tag] = train_head(jobs, k, minutes=minutes, tag=tag)

    # adapt TinyASR
    tiny_ad, adapt_info = adapt_tinyasr(train, minutes=15.0)
    results["adapt"] = adapt_info
    print("re-extract adapted TinyASR", flush=True)
    reextract_tiny(tiny_ad, items)
    mu_a, ax_a, sd_a = project_fit([it["tiny_adapted"] for it in train], 192)
    for it in items:
        it["tiny_adapted192"] = apply_proj(it["tiny_adapted"], mu_a, ax_a, sd_a) * 32.0
    print("train tinyasr-adapted head", flush=True)
    jobs = attach_h([{**it} for it in train], "tiny_adapted192")
    heads["tinyasr-adapted"] = train_head(jobs, 192, minutes=8.0, tag="tinyasr-adapted")

    eval_specs = [
        ("tajweed-fresh", "inner32", heads["tajweed-fresh"]),
        ("tinyasr-frozen", "tiny192", heads["tinyasr-frozen"]),
        ("tinyasr-adapted", "tiny_adapted192", heads["tinyasr-adapted"]),
        ("quran-tiny-frozen", "qtiny192", heads["quran-tiny-frozen"]),
        ("fusion", "fusion", heads["fusion"]),
    ]
    for tag, key, model in eval_specs:
        print("eval", tag, flush=True)
        fn = score_fn_factory("head", model, key)
        sc = fn(test)
        pack = eval_pack(tag, sc)
        pack.update(planted_eval(tag, fn, test))
        pack["real"] = real_eval(sc)
        pack["params"] = n_params(model)
        pack.pop("_scored", None)
        pack.pop("_correct_doubt", None)
        results["models"][tag] = pack

    print("bench", flush=True)
    results["systems"] = bench()
    results["wall_min"] = (time.time() - t_all) / 60
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))
    # csv
    lines = ["model,planted_letter_0.5,planted_vowel_0.5,false_alarm_letter,false_alarm_vowel,bounce_recall_0.5,bounce_recall_5,bounce_auc,vowel_kufu_recall_0.5,phone_acc"]
    for name, m in results["models"].items():
        real = m.get("real", {})
        b = real.get("bounce missing", {})
        v = real.get("vowel left out", {})
        lines.append(
            ",".join(
                str(x)
                for x in [
                    name,
                    m.get("planted_letter_recall_0.5"),
                    m.get("planted_vowel_recall_0.5"),
                    m.get("false_alarm_letter"),
                    m.get("false_alarm_vowel"),
                    b.get("recall_0.5"),
                    b.get("recall_5"),
                    b.get("auc"),
                    v.get("recall_0.5"),
                    m.get("phone_acc"),
                ]
            )
        )
    (OUT / "metrics.csv").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / "results.json", flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
