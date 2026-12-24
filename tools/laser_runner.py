"""CPU-only TalkNet+LASER active speaker scorer for 2-stage cascade (see laser_asd/LICENSE)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TALKNET_DIR = ROOT / "tools" / "laser_asd" / "TalkNet"
CKPT_PATH = ROOT / "models" / "laser" / "laser_talknet.bin"
CKPT_SHA256 = "5a3854ed3f65a2c0740da97814c55463cde7f0901634f45a8c846724fc7cd67d"


def available() -> bool:
    return CKPT_PATH.is_file() and (TALKNET_DIR / "talkNet.py").is_file()


class LaserScorer:
    """Lazy-loaded CPU-only TalkNet+LASER scorer.
    Uses fast no-lips mode (landmark tensor = -1) by default:
    4-movie benchmark proved +0.0048 F1 difference vs MediaPipe landmarks while saving 42% runtime
    and requiring zero MediaPipe dependency."""

    def __init__(self, ckpt_path: Path | None = None):
        import torch

        self.torch = torch
        torch.set_num_threads(3)
        ckpt = ckpt_path or CKPT_PATH
        if not ckpt.is_file():
            raise FileNotFoundError(f"LASER vazn fayli topilmadi: {ckpt}")
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != CKPT_SHA256:
            raise ValueError("LASER vazn fayli nazorat summasi (SHA-256) mos emas")
        if str(TALKNET_DIR.resolve()) not in sys.path:
            sys.path.insert(0, str(TALKNET_DIR.resolve()))
        src_file = TALKNET_DIR / "talkNet.py"
        # Import only inference methods, adapting CUDA calls for local CPU inference.
        source = src_file.read_text(encoding="utf-8").split("    def train_network(")[0]
        source = source.replace(".cuda()", "").replace("subprocess, pandas, tqdm", "subprocess")
        scope: dict = {}
        exec(compile(source, str(src_file), "exec"), scope)
        net = scope["talkNet"](n_channel=4, layer=1)
        weights = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        net.load_state_dict(weights, strict=True)
        self.net = net.eval()

    def predict(self, mf: np.ndarray, gray_crops: np.ndarray, landmarks: np.ndarray | None = None) -> np.ndarray:
        """Returns per-frame logit difference (speaking - silent) of shape (N,)."""
        torch = self.torch
        n = len(gray_crops)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if landmarks is None:
            lm = np.full((n, 82, 2), -1.0, dtype=np.float32)
        else:
            lm = np.asarray(landmarks, dtype=np.float32)
        with torch.inference_mode():
            vis = torch.tensor(np.asarray(gray_crops, dtype=np.float32)[None], dtype=torch.float32)
            inp = self.net.create_landmark_tensor(torch.from_numpy(lm[None, None]), vis.dtype, vis.device)
            points = self.net.landmark_bottleneck(inp)
            a = self.net.model.forward_audio_frontend(torch.from_numpy(np.asarray(mf, dtype=np.float32)[None]))
            v = self.net.forward_visual_frontend(vis, points)
            a, v = self.net.model.forward_cross_attention(a, v)
            av = self.net.model.forward_audio_visual_backend(a, v)
            logits = self.net.lossAV.FC(av.reshape(n, 256))
            y = (logits[:, 1] - logits[:, 0]).numpy().astype(np.float32)
        if not np.isfinite(y).all():
            raise RuntimeError("LASER chiqishida cheksiz (NaN/Inf) qiymat aniqlandi")
        return y
