"""Berilgan oraliqlarni anime-whisper bilan alohida tanish. Foydalanish: asr_ranges.py wav s-e s-e ..."""
import sys, numpy as np, librosa, torch
from transformers import pipeline
y, sr = librosa.load(sys.argv[1], sr=16000)
pipe = pipeline("automatic-speech-recognition", model="litagin/anime-whisper", device="mps", torch_dtype=torch.float16)
for beams in (1, 5):
    gk = {"language": "Japanese", "no_repeat_ngram_size": 0, "repetition_penalty": 1.0, "num_beams": beams}
    for r in sys.argv[2:]:
        s, e = map(float, r.split("-"))
        txt = pipe({"raw": y[int(s*sr):int(e*sr)], "sampling_rate": sr}, generate_kwargs=gk)["text"]
        print(f"beam{beams} {s:6.2f}-{e:6.2f}  {txt}", flush=True)
