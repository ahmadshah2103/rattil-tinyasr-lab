"""Feature extractors: Rattil tajweed-v2, TinyASR Arabic Zipformer, Quran-tiny Conformer."""
from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from common import QURAN_TINY, TAJWEED, TINYASR, WORK

# --- tajweed-v2 mel, matching src/lib/engine/mel.ts and research/scripts/decide/hear.py ---
def _tajweed_filters():
    fsp = 200 / 3
    mlog = 1000 / fsp
    st = np.log(6.4) / 27

    def mel(f):
        return mlog + np.log(f / 1000) / st if f >= 1000 else f / fsp

    def hz(m):
        return 1000 * np.exp(st * (m - mlog)) if m >= mlog else m * fsp

    top = mel(8000)
    pt = [hz(top * i / 81) for i in range(82)]
    f = np.arange(201) * 40.0
    F = np.zeros((80, 201), np.float32)
    for m in range(80):
        F[m] = np.maximum(0, np.minimum((f - pt[m]) / (pt[m + 1] - pt[m]), (pt[m + 2] - f) / (pt[m + 2] - pt[m + 1]))) * 2 / (
            pt[m + 2] - pt[m]
        )
    return F


_TF = _tajweed_filters()
_TW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)
_PAD = 40


def tajweed_mel(x: np.ndarray) -> np.ndarray:
    x = np.concatenate([np.zeros(200, np.float32), x])
    n = (len(x) - 400) // 160 + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, 400)[::160][:n] * _TW
    p = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32) ** 2
    return np.log10(np.maximum(p @ _TF.T, 1e-10))


def tajweed_input(x: np.ndarray) -> np.ndarray:
    m = tajweed_mel(x)
    top = max(-10.0, float(m.max()) if len(m) else -10.0)
    fl = max(-10.0, top - 8)
    m = (np.maximum(m, fl) + 4) / 4
    n = _PAD * 2 + len(m)
    n -= n % 2
    o = np.full((80, n), (fl + 4) / 4, np.float32)
    k = min(len(m), n - _PAD)
    o[:, _PAD : _PAD + k] = m[:k].T
    return o[None]


class Tajweed:
    def __init__(self, threads: int = 1):
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(TAJWEED), o, providers=["CPUExecutionProvider"])

    def hear(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp, inner = self.s.run(["logprobs", "inner"], {"mel": tajweed_input(x), "riwaya": np.zeros(1, np.int64)})
        return lp[0], inner[0]


def _install_k2_stub() -> None:
    if "k2" in sys.modules and hasattr(sys.modules["k2"], "swoosh_l"):
        return
    k2 = types.ModuleType("k2")

    def swoosh_l(x):
        z = torch.zeros((), dtype=x.dtype, device=x.device)
        return torch.logaddexp(z, x - 4.0) - 0.08 * x - 0.035

    def swoosh_r(x):
        z = torch.zeros((), dtype=x.dtype, device=x.device)
        return torch.logaddexp(z, x - 1.0) - 0.08 * x - 0.313261687

    def swoosh_l_forward_and_deriv(x):
        return swoosh_l(x), torch.sigmoid(x - 4.0) - 0.08

    def swoosh_r_forward_and_deriv(x):
        return swoosh_r(x), torch.sigmoid(x - 1.0) - 0.08

    k2.swoosh_l = swoosh_l
    k2.swoosh_l_forward = swoosh_l
    k2.swoosh_r = swoosh_r
    k2.swoosh_r_forward = swoosh_r
    k2.swoosh_l_forward_and_deriv = swoosh_l_forward_and_deriv
    k2.swoosh_r_forward_and_deriv = swoosh_r_forward_and_deriv
    # Keep the analytic formulae so fine-tuning can back-propagate.
    k2._swoosh_l_pt = swoosh_l
    k2._swoosh_r_pt = swoosh_r
    sys.modules["k2"] = k2
    icefall = types.ModuleType("icefall")
    utils = types.ModuleType("icefall.utils")

    @contextlib.contextmanager
    def torch_autocast(*_a, **_k):
        yield

    utils.torch_autocast = torch_autocast
    sys.modules["icefall"] = icefall
    sys.modules["icefall.utils"] = utils


def _kaldi_fbank(x: np.ndarray) -> np.ndarray:
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0
    opts.mel_opts.num_bins = 80
    opts.frame_opts.snip_edges = False
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(16000, x.tolist())
    fb.input_finished()
    return np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)


class TinyASREncoder(nn.Module):
    """Arabic TinyASR Zipformer encoder. Full-context unless stream_chunk is set."""

    def __init__(self, stream_chunk: int | None = None):
        super().__init__()
        _install_k2_stub()
        recipe = str(TINYASR / "train/zipformer_v9a")
        if recipe not in sys.path:
            sys.path.insert(0, recipe)
        from scaling import ScheduledFloat, SwooshL, SwooshR
        from subsampling import Conv2dSubsampling
        from zipformer import Zipformer2

        def _swoosh_l(self, x):
            z = torch.zeros((), dtype=x.dtype, device=x.device)
            return torch.logaddexp(z, x - 4.0) - 0.08 * x - 0.035

        def _swoosh_r(self, x):
            z = torch.zeros((), dtype=x.dtype, device=x.device)
            return torch.logaddexp(z, x - 1.0) - 0.08 * x - 0.313261687

        SwooshL.forward = _swoosh_l
        SwooshR.forward = _swoosh_r

        self.embed = Conv2dSubsampling(in_channels=80, out_channels=192, dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
        self.encoder = Zipformer2(
            output_downsampling_factor=2,
            downsampling_factor=(1, 2, 4, 8, 4, 2),
            num_encoder_layers=(2, 2, 3, 3, 3, 2),
            encoder_dim=(192, 256, 384, 512, 384, 256),
            encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
            query_head_dim=(32, 32, 32, 32, 32, 32),
            pos_head_dim=(4, 4, 4, 4, 4, 4),
            value_head_dim=(12, 12, 12, 12, 12, 12),
            pos_dim=48,
            num_heads=(4, 4, 4, 8, 4, 4),
            feedforward_dim=(512, 768, 1024, 1536, 1024, 768),
            cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=4000.0,
            causal=True,
            chunk_size=(16, 32, 64, -1),
            left_context_frames=(64, 128, 256, -1),
        )
        self.load_pretrained()
        # Shipped Arabic runtime uses chunk 32 and left context 128 at 50 Hz.
        self.encoder._force_chunk = (-1, -1) if stream_chunk is None else (stream_chunk, max(1, 128 // stream_chunk))
        self.out_dim = 512

    def load_pretrained(self, path: Path | None = None) -> None:
        from safetensors.torch import load_file

        sd = load_file(str(path or (TINYASR / "checkpoints/float32/ar/model.dequantized.safetensors")))
        self.embed.load_state_dict({k[len("encoder_embed.") :]: v for k, v in sd.items() if k.startswith("encoder_embed.")})
        self.encoder.load_state_dict({k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")})

    def forward(self, feat: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e, el = self.embed(feat, lens)
        y, yl = self.encoder(e.permute(1, 0, 2), el)
        return y.permute(1, 0, 2), yl

    @torch.no_grad()
    def hear(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        feat = torch.from_numpy(_kaldi_fbank(x))[None]
        lens = torch.tensor([feat.shape[1]])
        y, yl = self.forward(feat, lens)
        return y[0, : int(yl[0])].cpu().numpy()


def resample_to(h: np.ndarray, T: int) -> np.ndarray:
    """Linear interpolation of encoder frames onto Rattil's 20 ms grid of length T."""
    if len(h) == 0:
        return np.zeros((T, h.shape[1] if h.ndim == 2 else 1), np.float32)
    if len(h) == T:
        return h.astype(np.float32)
    src = np.linspace(0, 1, len(h), dtype=np.float32)
    dst = np.linspace(0, 1, T, dtype=np.float32)
    out = np.empty((T, h.shape[1]), np.float32)
    for d in range(h.shape[1]):
        out[:, d] = np.interp(dst, src, h[:, d])
    return out


class QuranTiny(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(QURAN_TINY / "code"))
        from quran_asr.model import QuranCTC

        ckpt = torch.load(QURAN_TINY / "model.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["model_config"]
        self.model = QuranCTC(
            vocab_size=31,
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            ff_mult=cfg["ff_mult"],
            conv_kernel=cfg["conv_kernel"],
            dropout=cfg["dropout"],
            subsampling_channels=cfg["subsampling_channels"],
        )
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.out_dim = cfg["d_model"]

    @torch.no_grad()
    def hear(self, x: np.ndarray) -> np.ndarray:
        sys.path.insert(0, str(QURAN_TINY / "code"))
        from quran_asr.features import fbank

        feat = fbank(torch.from_numpy(x))[None]
        lens = torch.tensor([feat.shape[1]], dtype=torch.int64)
        m = self.model
        z = (feat - m.feat_mean) / m.feat_std
        z = m.subsample(z)
        t = z.shape[1]
        pad = torch.arange(t)[None, :] >= lens[:, None]
        keep = (~pad).unsqueeze(-1).to(z.dtype)
        z = m.input_norm(z, keep)
        cos, sin = m._rotary_tables(t, z.device, z.dtype)
        for block in m.blocks:
            z = block(z, pad, keep, cos, sin)
        return z[0].cpu().numpy()


def resample_hidden_to_tajweed(h: np.ndarray, T: int) -> np.ndarray:
    return resample_to(h, T)
