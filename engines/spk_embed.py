#!/usr/bin/env python3
"""CAM++ (CosyVoice2 campplus.onnx) spiker embeddinglari. envs/cosyvoice da ishlaydi.
Foydalanish: spk_embed.py campplus.onnx in.json out.json   (in.json: {"nom": "fayl.wav" | ["fayl.wav", start, end]})"""
import sys, json, numpy as np, onnxruntime, torch, torchaudio
import torchaudio.compliance.kaldi as kaldi
sess = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
items, out = json.load(open(sys.argv[2])), {}
for name, spec in items.items():
    path, s, e = (spec, None, None) if isinstance(spec, str) else spec
    wav, sr = torchaudio.load(path)
    wav = torchaudio.functional.resample(wav.mean(0, keepdim=True), sr, 16000)
    if s is not None:
        wav = wav[:, int(s * 16000): int(e * 16000)]
    feat = kaldi.fbank(wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    emb = sess.run(None, {sess.get_inputs()[0].name: feat.unsqueeze(0).numpy()})[0].flatten()
    out[name] = (emb / np.linalg.norm(emb)).tolist()
json.dump(out, open(sys.argv[3], "w"))
