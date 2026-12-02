#!/usr/bin/env python3
"""TTS modellarini o'lchov bilan solishtirish. envs/core da ishlaydi.
Natija: audio_tests/metrics.json, audio_tests/metrics.csv, audio_tests/_compare/*.wav (tinglash uchun)."""
import json, re, subprocess, sys, unicodedata
from pathlib import Path
import numpy as np, librosa, soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ["elevenlabs", "navoiy", "edge"]
script = json.loads((ROOT / "script.json").read_text())
lines = script["lines"]
def slug(l):
    num, suf = re.sub(r"\D", "", l["id"]), re.sub(r"\d", "", l["id"])
    return f"L{int(num):02d}{suf}_{l['speaker']}"
SR = 16000
voc, _ = librosa.load(ROOT / "work/01_separate/vocals.wav", sr=SR)


def feats(y):
    yt, _ = librosa.effects.trim(y, top_db=38)
    f0, vf, _ = librosa.pyin(yt, fmin=65, fmax=800, sr=SR, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=yt, frame_length=400, hop_length=160)[0]
    act = 20 * np.log10(rms + 1e-9) > 20 * np.log10(rms.max() + 1e-9) - 35
    v = f0[vf] if vf is not None else np.array([])
    cent = librosa.feature.spectral_centroid(y=yt, sr=SR, n_fft=1024, hop_length=160)[0][: len(act)]
    return {"dur": len(yt) / SR,
            "rms_db": float(20 * np.log10(np.sqrt((rms[act] ** 2).mean()) + 1e-9)),
            "voiced_frac": float(vf[: len(act)][act].mean()) if vf is not None else 0.0,
            "f0_med": float(np.median(v)) if len(v) > 3 else None,
            "f0_range_st": float(np.percentile(12 * np.log2(v), 90) - np.percentile(12 * np.log2(v), 10)) if len(v) > 10 else None,
            "centroid_hz": float(np.median(cent[act[: len(cent)]])) if act.any() else None}


rows, clips = [], {}
for eng in ENGINES + ["original_ja"]:
    if eng != "original_ja":
        man = json.loads((ROOT / f"work/tts/{eng}/manifest.json").read_text())
        fit = {r["id"]: r for r in json.loads((ROOT / f"work/mix/{eng}/fit.json").read_text())["lines"]}
    for l in lines:
        if eng == "original_ja":
            y = voc[int(l["start"] * SR): int(l["end"] * SR)]
            rec = {"engine": eng, "id": l["id"], "speaker": l["speaker"], **feats(y)}
        else:
            y, _ = librosa.load(ROOT / man[l["id"]]["wav"], sr=SR)
            m = man[l["id"]]
            rec = {"engine": eng, "id": l["id"], "speaker": l["speaker"], **feats(y),
                   "gen_s": m.get("gen_seconds"), "rtf": round(m["gen_seconds"] / m["seconds"], 2) if m.get("gen_seconds") else None,
                   "atempo": fit[l["id"]]["atempo"], "fit": fit[l["id"]]["status"], "shift_s": fit[l["id"]]["start_shift_s"]}
            clips.setdefault(l["id"], {})[eng] = y
        rows.append(rec)

# --- spiker embeddinglari (CAM++)
emb_in = {}
for eng in ENGINES:
    for spk in ("ayol", "yigit"):
        ids = [l for l in lines if l["speaker"] == spk]
        ys = [librosa.load(ROOT / f"audio_tests/{eng}/{slug(l)}.wav", sr=SR)[0] for l in ids]
        p = ROOT / f"work/eval/{eng}_{spk}_all.wav"; p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, np.concatenate(ys), SR); emb_in[f"{eng}:{spk}"] = str(p)
for spk in ("ayol", "yigit"):
    ys = [voc[int(l["start"] * SR): int(l["end"] * SR)] for l in lines if l["speaker"] == spk]
    p = ROOT / f"work/eval/original_{spk}_all.wav"; sf.write(p, np.concatenate(ys), SR); emb_in[f"original_ja:{spk}"] = str(p)
json.dump(emb_in, open(ROOT / "work/eval/emb_in.json", "w"))
subprocess.run([str(ROOT / "envs/cosyvoice/bin/python"), str(ROOT / "engines/spk_embed.py"),
                str(ROOT / "models/CosyVoice2-0.5B/campplus.onnx"), str(ROOT / "work/eval/emb_in.json"),
                str(ROOT / "work/eval/emb_out.json")], check=True, capture_output=True)
E = {k: np.array(v) for k, v in json.load(open(ROOT / "work/eval/emb_out.json")).items()}
cos = lambda a, b: float(E[a] @ E[b])

# --- STT round-trip (o'zbekcha CER), model bo'lsa
cer = {}
try:
    if "--stt" not in sys.argv:
        raise RuntimeError("--stt berilmadi")
    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="islomov/rubaistt_v2_medium",
                   device="mps" if torch.backends.mps.is_available() else "cpu", torch_dtype=torch.float16)
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w' ]", " ", unicodedata.normalize("NFC", s.lower().replace("‘", "'").replace("’", "'").replace("ʻ", "'").replace("`", "'")))).strip()
    import difflib
    def cer_of(ref, hyp):
        r, h = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
        sm = difflib.SequenceMatcher(None, r, h)
        edits = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
        return edits / max(1, len(r))
    for eng in ENGINES:
        for l in lines:
            y = clips[l["id"]][eng]
            hyp = asr({"raw": y, "sampling_rate": SR}, generate_kwargs={"language": "uz", "task": "transcribe"})["text"]
            cer[(eng, l["id"])] = (round(cer_of(l["tts_text"], hyp), 3), hyp.strip())
except Exception as ex:
    print("STT round-trip o'tkazib yuborildi:", type(ex).__name__, str(ex)[:200])
for r in rows:
    if (r["engine"], r["id"]) in cer:
        r["cer"], r["stt"] = cer[(r["engine"], r["id"])]

# --- yig'indi
summ = {}
for eng in ENGINES + ["original_ja"]:
    R = [r for r in rows if r["engine"] == eng]
    g = lambda ids, k: np.mean([r[k] for r in R if r["id"] in ids and r[k] is not None])
    weak, sharp = ["1", "2", "3"], ["10"]
    f0 = {s: np.median([r["f0_med"] for r in R if r["speaker"] == s and r["f0_med"]]) for s in ("ayol", "yigit")}
    s = {"f0_ayol_hz": round(float(f0["ayol"]), 0), "f0_yigit_hz": round(float(f0["yigit"]), 0),
         "f0_gap_semitones": round(float(12 * np.log2(f0["ayol"] / f0["yigit"])), 1),
         "weak_vs_sharp_level_db": round(float(g(sharp, "rms_db") - g(weak, "rms_db")), 1),
         "weak_voiced_frac": round(float(g(weak, "voiced_frac")), 2), "sharp_voiced_frac": round(float(g(sharp, "voiced_frac")), 2),
         "weak_vs_sharp_centroid_ratio": round(float(g(sharp, "centroid_hz") / g(weak, "centroid_hz")), 2),
         "yigit_shout_L9_vs_L4_db": round(float(g(["9"], "rms_db") - g(["4"], "rms_db")), 1),
         "f0_range_st_mean": round(float(np.nanmean([r["f0_range_st"] or np.nan for r in R])), 1)}
    if eng != "original_ja":
        s.update({"spk_cos_ayol_vs_yigit": round(cos(f"{eng}:ayol", f"{eng}:yigit"), 3),
                  "spk_cos_ayol_vs_ja_ayol": round(cos(f"{eng}:ayol", "original_ja:ayol"), 3),
                  "spk_cos_yigit_vs_ja_yigit": round(cos(f"{eng}:yigit", "original_ja:yigit"), 3),
                  "rtf_mean": round(float(np.mean([r["rtf"] for r in R if r["rtf"]])), 2),
                  "max_atempo": max(r["atempo"] for r in R), "lines_not_fit": [r["id"] for r in R if r["fit"] == "SIG'MADI"],
                  "lines_atempo": [r["id"] for r in R if r["atempo"] > 1.001]})
        if cer:
            s["cer_mean"] = round(float(np.mean([r["cer"] for r in R if "cer" in r])), 3)
            s["cer_test_lines"] = round(float(np.mean([r["cer"] for r in R if "cer" in r and r["id"] in ("1", "2", "7a", "7b", "9", "10")])), 3)
    else:
        s["spk_cos_ayol_vs_yigit"] = round(cos("original_ja:ayol", "original_ja:yigit"), 3)
    summ[eng] = s
out = {"summary": summ, "rows": rows}
(ROOT / "audio_tests/metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
keys = ["engine", "id", "speaker", "dur", "rms_db", "voiced_frac", "f0_med", "f0_range_st", "centroid_hz", "atempo", "fit", "shift_s", "rtf", "cer", "stt"]
with open(ROOT / "audio_tests/metrics.csv", "w") as f:
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(round(r[k], 3)) if isinstance(r.get(k), float) else '"' + str(r.get(k, "")).replace('"', "'") + '"' for k in keys) + "\n")
# --- tinglash uchun: asl -> elevenlabs -> navoiy -> edge (orasida qisqa signal)
cmp = ROOT / "audio_tests/_compare"; cmp.mkdir(exist_ok=True)
beep = 0.15 * np.sin(2 * np.pi * 880 * np.arange(int(0.08 * SR)) / SR); gap = np.zeros(int(0.35 * SR))
for l in lines:
    parts = [voc[int(l["start"] * SR): int(l["end"] * SR)]] + [clips[l["id"]][e] for e in ENGINES]
    parts = [p / (np.abs(p).max() + 1e-9) * 0.7 for p in parts]
    seq = []
    for p in parts:
        seq += [p, gap, beep, gap]
    sf.write(cmp / f"{slug(l)}__asl_eleven_navoiy_edge.wav", np.concatenate(seq), SR)
print(json.dumps(summ, ensure_ascii=False, indent=1))
