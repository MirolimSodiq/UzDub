"""Qayta olish (retake): bir nechta seed bilan yaratish, STT CER + vaqtga sig'ish bo'yicha baholash,
eng yaxshisini script.json overrides ga yozish va faylni keshga qo'yish (qayta yaratish/pul yo'q).
Foydalanish: envs/core/bin/python tools/takes.py --engine navoiy --lines 4,9,10 --seeds 7,42,2026 [--apply] [--allow-paid]
Matn/teg variantlari (faqat shu dvigatel uchun overrides ga yoziladi):
    --alt "6=To-tsu-mu-ra..." --alt "6=Totsumura!" --alt-tags "10=[annoyed]"  (seed bo'sh bo'lsa joriy seed)"""
import argparse, json, re, shutil, sys, unicodedata, difflib
from pathlib import Path
import librosa
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
import dub
ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True); ap.add_argument("--lines", required=True); ap.add_argument("--seeds", default="")
ap.add_argument("--alt", action="append", default=[]); ap.add_argument("--alt-tags", action="append", default=[])
ap.add_argument("--alt-ov", action="append", default=[], help='"10=speed=1.15": istalgan job maydoni (raqam bo\'lsa float)')
ap.add_argument("--apply", action="store_true"); ap.add_argument("--allow-paid", action="store_true")
ap.add_argument("--paid-char-budget", type=int, default=1500)
a = ap.parse_args()
script, voices = json.loads((R / "script.json").read_text()), json.loads((R / "voices.json").read_text())
lines = {l["id"]: l for l in script["lines"]}
work = R / "work"; out = work / "takes" / a.engine; out.mkdir(parents=True, exist_ok=True)
cands, todo = {}, []
alts, altt = {}, {}
for x in a.alt:
    k, v = x.split("=", 1); alts.setdefault(k, []).append(v)
for x in a.alt_tags:
    k, v = x.split("=", 1); altt.setdefault(k, []).append(v)
alto = {}
for x in a.alt_ov:
    k, kv = x.split("=", 1); f, v = kv.split("=", 1)
    try: v = float(v)
    except ValueError: pass
    alto.setdefault(k, []).append({f: v})
seeds = [int(x) for x in a.seeds.split(",") if x] or [None]
for i in a.lines.split(","):
    cands[i] = []
    l = lines[i]; ov0 = l.get("overrides", {}).get(a.engine, {})
    for t in [None] + alts.get(i, []):
        for g in [None] + altt.get(i, []):
          for xo in [None] + alto.get(i, []):
            for sd in seeds:
                if t is None and g is None and sd is None and xo is None:
                    continue  # joriy variant alohida qo'shiladi
                ov = {k: v for k, v in ov0.items() if k != "note"}
                if xo: ov.update(xo)
                if t is not None: ov["tts_text"] = t
                if g is not None: ov["el_tags"] = g
                if sd is not None: ov["seed"] = sd
                lc = {**l, "overrides": {**l.get("overrides", {}), a.engine: ov}}
                job = dub.job_for(a.engine, voices, lc)
                name = " ".join(x for x in [f"matn={t!r}" if t else "", f"teg={g}" if g else "", f"{xo}" if xo else "", f"seed {sd}" if sd is not None else ""] if x)
                p = out / f"L{i}_{dub.job_hash(job)}.wav"
                if any(c[3] == p for c in cands[i]):
                    continue
                cands[i].append((name, ov, job, p))
                if not p.exists():
                    todo.append({**job, "out": str(p), "id": i})
if todo:
    {"edge": lambda: dub.gen_edge(todo), "navoiy": lambda: dub.gen_navoiy(todo, work),
     "elevenlabs": lambda: dub.gen_elevenlabs(todo, work, a.allow_paid, a.paid_char_budget)}[a.engine]()
import torch
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="islomov/rubaistt_v2_medium", device="mps", torch_dtype=torch.float16)
norm = lambda s: re.sub(r"[^\w']", "", unicodedata.normalize("NFC", s.lower().replace("’", "'").replace("‘", "'")))
def cer(ref, hyp):
    r, h = norm(ref), norm(hyp); sm = difflib.SequenceMatcher(None, r, h)
    return sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal") / max(1, len(r))
man = json.loads((work / f"tts/{a.engine}/manifest.json").read_text())
changed = False
for i, cs in cands.items():
    l = lines[i]; avail = l["max_end"] - l["start"]
    allc = [("joriy", None, None, R / man[i]["wav"])] + cs
    print(f"--- {i}: {l['tts_text']}  (joy {avail:.2f}s)")
    scored = []
    for name, ov, job, p in allc:
        y, _ = librosa.load(p, sr=16000); yt, _ = librosa.effects.trim(y, top_db=38)
        hyp = asr({"raw": y, "sampling_rate": 16000}, generate_kwargs={"language": "uz", "task": "transcribe"})["text"].strip()
        c, d = cer(l["tts_text"], hyp), len(yt) / 16000
        tempo = max(1.0, d / avail)
        scored.append((round(c + (0.5 if tempo > 1.15 else 0) + 0.1 * (tempo - 1), 4), name, ov, job, p))
        print(f"   {name:10s} CER {c:.2f}  {d:4.2f}s  atempo {tempo:.2f}  | {hyp}")
    sc, name, ov, job, p = min(scored, key=lambda x: x[0])
    print(f"   => {name}")
    if a.apply and ov is not None:
        l.setdefault("overrides", {})[a.engine] = {**ov, "note": f"takes.py: {name} tanlandi (CER/vaqt bo'yicha)"}
        shutil.copy(p, work / f"tts/{a.engine}/cache/{dub.job_hash(dub.job_for(a.engine, voices, l))}.wav")
        changed = True
if changed:
    (R / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n")
    print("script.json yangilandi; endi: dub.py --stages tts,mix,check (yangi takelar keshdan olinadi)")
