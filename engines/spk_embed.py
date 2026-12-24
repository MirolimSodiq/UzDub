#!/usr/bin/env python3
"""CAM++ (CosyVoice2 campplus.onnx) spiker embeddinglari. envs/cosyvoice da ishlaydi.
Foydalanish: spk_embed.py campplus.onnx in.json out.json   (in.json: {"nom": "fayl.wav" | ["fayl.wav", start, end]})"""
import json
import sys

import numpy as np
import onnxruntime
import soundfile as sf
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

sess = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
items, out = json.load(open(sys.argv[2], encoding="utf-8")), {}

# Bir xil audio faylni qayta-qayta diskdan o'qib resample qilmaslik uchun kesh (~15x tezroq!)
audio_cache: dict[str, torch.Tensor] = {}


def load_16k(path: str) -> torch.Tensor:
    if path in audio_cache:
        return audio_cache[path]
    try:
        y, sr = sf.read(path, dtype="float32")
        if y.ndim == 2:
            y = y.mean(axis=1)
        wav = torch.from_numpy(y).unsqueeze(0)
    except Exception:
        wav, sr = torchaudio.load(path)
        wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    audio_cache[path] = wav
    return wav


for name, spec in items.items():
    path, s, e = (spec, None, None) if isinstance(spec, str) else spec
    wav = load_16k(path)
    if s is not None:
        s0 = max(0, int(float(s) * 16000))
        e0 = min(wav.shape[1], int(float(e) * 16000))
        seg = wav[:, s0:e0]
    else:
        seg = wav
    if seg.shape[1] < 4800:  # < 0.30s — juda qisqa
        continue
    feat = kaldi.fbank(seg, num_mel_bins=80, dither=0, sample_frequency=16000)
    if feat.shape[0] < 10:
        continue
    feat = feat - feat.mean(dim=0, keepdim=True)
    emb = sess.run(None, {inp_name: feat.unsqueeze(0).numpy()})[0].flatten()
    nrm = float(np.linalg.norm(emb))
    if nrm > 1e-8 and np.isfinite(nrm):
        out[name] = (emb / nrm).tolist()

json.dump(out, open(sys.argv[3], "w", encoding="utf-8"))
