"""ElevenLabs ovoz nomzodlarini sinov qatorlarida tinglash/o'lchash.
Natija: audio_tests/elevenlabs_voices/<personaj>__<ovoz>/L09_yigit.wav, _compare/*.wav, audition.json"""
import json, re, sys, shutil, unicodedata, difflib, copy
from pathlib import Path
import numpy as np, librosa, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import dub
CANDS = {
    "ayol": {"lines": ["1", "10"], "voices": {"Lily": "pFZP5JQG7iQjIQuC4Bku", "Alice": "Xb7hH8MSUJpSbSDYk0k2", "Sarah": "EXAVITQu4vr4xnSDxMaL"}},
    # o'zbekcha kutubxona ovozlari (Samariddin tQBN3grEhnGrrqn0n2Rw, Abror nXdUXfIGcAbTyJ2kC04t, Sodiqjon CBeZJ4EnTnrJmhtlMCNC)
    # bepul tarifda API orqali ishlamaydi (402 paid_plan_required), pullik tarifda qo'shing
    "yigit": {"lines": ["4", "9"], "voices": {"Liam": "TX3LPaxmHKxFdv7VOQHJ", "Charlie": "IKne3meq5aSn9XLyUdCD",
                                              "Samariddin_uz": "tQBN3grEhnGrrqn0n2Rw", "Abror_uz": "nXdUXfIGcAbTyJ2kC04t",
                                              "Sodiqjon_uz": "CBeZJ4EnTnrJmhtlMCNC"}},
}
script, voices = json.loads((R / "script.json").read_text()), json.loads((R / "voices.json").read_text())
lines = {l["id"]: l for l in script["lines"]}
work = R / "work"; cache = work / "tts/elevenlabs/cache"
outd = R / "audio_tests/elevenlabs_voices"; outd.mkdir(parents=True, exist_ok=True)
plan = []
for spk, c in CANDS.items():
    for vname, vid in c["voices"].items():
        for i in c["lines"]:
            l = copy.deepcopy(lines[i])
            ov = l.setdefault("overrides", {}).setdefault("elevenlabs", {})
            ov.pop("seed", None)  # ovozlarni bir xil sharoitda solishtiramiz
            ov["voice_id"] = vid
            job = dub.job_for("elevenlabs", voices, l)
            plan.append((spk, vname, i, job, cache / f"{dub.job_hash(job)}.wav"))
todo = [{**j, "out": str(p), "id": i} for spk, vn, i, j, p in plan if not p.exists()]
print(f"yangi chaqiruvlar: {len(todo)}, belgi: {sum(len(j['text']) for j in todo)}")
failed = set()
for j in todo:  # har birini alohida: bitta ovoz ishlamasa qolganlari davom etadi
    try:
        dub.gen_elevenlabs([j], work, allow_paid="--allow-paid" in sys.argv, budget=1500)
    except SystemExit as e:
        print("XATO:", j["voice_id"], str(e)[:200]); failed.add(j["voice_id"])
import torch
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="islomov/rubaistt_v2_medium", device="mps", torch_dtype=torch.float16)
norm = lambda s: re.sub(r"[^\w']", "", unicodedata.normalize("NFC", s.lower().replace("’", "'")))
def cer(ref, hyp):
    r, h = norm(ref), norm(hyp); sm = difflib.SequenceMatcher(None, r, h)
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal") / max(1, len(r))
res = []
for spk, vname, i, job, p in plan:
    if job["voice_id"] in failed or not p.exists():
        continue
    l = lines[i]
    y, sr = librosa.load(p, sr=16000); yt, _ = librosa.effects.trim(y, top_db=38)
    f0, vf, _ = librosa.pyin(yt, fmin=65, fmax=800, sr=sr, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=yt, frame_length=400, hop_length=160)[0]; d = 20 * np.log10(rms + 1e-9); act = d > d.max() - 35
    hyp = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "uz", "task": "transcribe"})["text"].strip()
    dur, avail = len(yt) / sr, l["max_end"] - l["start"]
    res.append({"spk": spk, "voice": vname, "voice_id": job["voice_id"], "id": i, "cer": round(cer(l["tts_text"], hyp), 3), "stt": hyp,
                "dur": round(dur, 2), "avail": round(avail, 2), "atempo_need": round(max(1, dur / avail), 3),
                "voiced": round(float(vf[: len(act)][act].mean()), 2), "rms_db": round(float(20 * np.log10(np.sqrt((rms[act] ** 2).mean()))), 1),
                "f0": round(float(np.nanmedian(f0)), 0) if np.isfinite(np.nanmedian(f0)) else None, "wav": str(p.relative_to(R))})
    d2 = outd / f"{spk}__{vname}"; d2.mkdir(exist_ok=True)
    shutil.copy(p, d2 / f"{dub.line_slug(l)}.wav")
# tinglash uchun: har qator bo'yicha nomzodlar ketma-ket
beep = 0.15 * np.sin(2 * np.pi * 880 * np.arange(int(0.08 * 16000)) / 16000); gap = np.zeros(int(0.35 * 16000))
(outd / "_compare").mkdir(exist_ok=True)
for spk, c in CANDS.items():
    for i in c["lines"]:
        seq, names = [], []
        for r in [r for r in res if r["spk"] == spk and r["id"] == i]:
            y, _ = librosa.load(R / r["wav"], sr=16000); seq += [y / (np.abs(y).max() + 1e-9) * 0.7, gap, beep, gap]; names.append(r["voice"])
        if seq:
            sf.write(outd / "_compare" / f"{dub.line_slug(lines[i])}__{'_'.join(names)}.wav", np.concatenate(seq), 16000)
json.dump(res, open(outd / "audition.json", "w"), ensure_ascii=False, indent=1)
for r in res:
    print(f"{r['spk']:5s} {r['voice']:14s} L{r['id']:>2} CER {r['cer']:.2f} {r['dur']:4.2f}s/{r['avail']:.2f}s atempo {r['atempo_need']:.2f} voiced {r['voiced']:.2f} rms {r['rms_db']:6.1f} F0 {r['f0']} | {r['stt']}")
