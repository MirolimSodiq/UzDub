"""Vocals yo'lidan nutq bo'laklarini topish (energiya VAD) va anime-whisper bilan tanish."""
import json, sys, time, numpy as np, librosa, torch
from transformers import pipeline
wav = sys.argv[1]
y, sr = librosa.load(wav, sr=16000, mono=True)
hop = 160  # 10 ms
rms = librosa.feature.rms(y=y, frame_length=400, hop_length=hop)[0]
db = 20 * np.log10(rms + 1e-9)
thr = db.max() - float(sys.argv[2]) if len(sys.argv) > 2 else db.max() - 32
act = db > thr
# bo'laklar: 250 ms dan qisqa jimlikni yopamiz, 120 ms dan qisqa bo'lakni tashlaymiz
segs, start = [], None
for i, a in enumerate(np.append(act, False)):
    if a and start is None: start = i
    if not a and start is not None: segs.append([start, i]); start = None
merged = []
for s in segs:
    if merged and s[0] - merged[-1][1] < 25: merged[-1][1] = s[1]
    else: merged.append(s)
merged = [[s * hop / sr, e * hop / sr] for s, e in merged if (e - s) * hop / sr >= 0.12]
print(f"threshold {thr:.1f} dB, {len(merged)} bo'lak")
dev, dt = ("mps", torch.float16) if torch.backends.mps.is_available() else ("cpu", torch.float32)
t0 = time.time()
pipe = pipeline("automatic-speech-recognition", model="litagin/anime-whisper", device=dev, torch_dtype=dt)
print(f"model yuklandi {time.time()-t0:.1f}s, {dev}")
gk = {"language": "Japanese", "no_repeat_ngram_size": 0, "repetition_penalty": 1.0}
out = []
t0 = time.time()
for s, e in merged:
    a = y[max(0, int((s - 0.1) * sr)): int((e + 0.1) * sr)]
    pk = 20 * np.log10(np.abs(a).max() + 1e-9)
    txt = pipe({"raw": a, "sampling_rate": sr}, generate_kwargs=gk)["text"]
    out.append({"start": round(s, 2), "end": round(e, 2), "peak_db": round(float(pk), 1), "ja": txt})
    print(f"{s:6.2f}-{e:6.2f}  pk {pk:6.1f}  {txt}")
print(f"ASR {time.time()-t0:.1f}s")
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "asr_segments.json", "w"), ensure_ascii=False, indent=1)
