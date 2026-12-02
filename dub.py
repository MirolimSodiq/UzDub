#!/usr/bin/env python3
"""dub.py - anime sahnasi yoki epizodini o'zbek tiliga AI bilan dublyaj qilish zanjiri.

Ishga tushirish (envs/core muhitida):
    envs/core/bin/python dub.py --video input/source.mp4 --work work --script script.json \
        --voices voices.json --engine navoiy --stages all

Bosqichlar (--stages vergul bilan; "all" = hammasi tartib bilan):
    separate   Demucs htdemucs --two-stems=vocals          -> <work>/01_separate/{vocals,no_vocals}.wav
    asr        energiya VAD + litagin/anime-whisper          -> <work>/02_asr/segments.json
    script     script.json loyihasini yasash (ja, vaqt, taxminiy personaj, --en-srt, --translate claude)
               ** shundan keyin qo'lda tahrirlash uchun TO'XTAYDI **
    tts        har qator uchun ovoz (edge | navoiy | elevenlabs), kesh: <work>/tts/<engine>/cache/<hash>.wav
               ** shundan keyin tinglash/almashtirish uchun TO'XTAYDI **
               (qo'lda almashtirish: <work>/tts/<engine>/override/L09.wav qo'yilsa, mix shuni oladi)
    mix        vaqtga joylash (atempo <= 1.15), fon + ducking, -16 LUFS, video -c:v copy, SRT
    check      yakuniy faylni tekshirish: davomiylik, audio yo'li, sinxron, LUFS

--no-pause bilan to'xtamasdan hammasi bajariladi. Har bosqich natijasi saqlanadi: bitta qator
matni o'zgarsa, tts faqat o'sha qatorni qayta yaratadi (hash o'zgaradi), qolganlari keshdan olinadi.

Kalitlar faqat .env / muhit o'zgaruvchisidan o'qiladi: ELEVENLABS_API_KEY, ANTHROPIC_API_KEY.
ElevenLabs pulli: --allow-paid berilmasa chaqirilmaydi, faqat belgilar soni va narx taxmini chiqadi.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# macOS Homebrew binary path
if "/opt/homebrew/bin" not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
ENVS = ROOT / "envs"
SR_MIX = 44100
SR_TTS = 24000


def log(msg):
    print(msg, flush=True)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise SystemExit(f"buyruq xato bilan tugadi ({r.returncode}): {' '.join(map(str, cmd))[:300]}\n{r.stderr[-2000:]}")
    return r


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save_json(p, data):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def read_audio(path, sr=None, mono=False):
    import librosa
    y, s = librosa.load(str(path), sr=sr, mono=mono)
    return y, s


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def line_slug(line):
    i = str(line["id"])
    num = "".join(c for c in i if c.isdigit())
    suf = "".join(c for c in i if not c.isdigit())
    return f"L{int(num):02d}{suf}_{line['speaker']}" if num else f"L{i}_{line['speaker']}"


def select_lines(script, sel):
    if not sel:
        return script["lines"]
    want = {s.strip() for s in sel.split(",") if s.strip()}
    return [l for l in script["lines"] if str(l["id"]) in want or str(l.get("group", "")) in want]


# --------------------------------------------------------------------------- separate
def stage_separate(a):
    out = a.work / "01_separate"
    if (out / "vocals.wav").exists() and not a.force:
        log("separate: keshdan")
        return
    out.mkdir(parents=True, exist_ok=True)
    orig = out / "original.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(a.video), "-vn", "-ac", "2", "-ar", str(SR_MIX), "-c:a", "pcm_s16le", str(orig)])
    t0 = time.time()
    run([str(ENVS / "core/bin/python"), "-m", "demucs", "--two-stems=vocals", "-n", a.demucs_model,
         "-d", a.device_demucs, "-o", str(out / "demucs"), str(orig)])
    d = out / "demucs" / a.demucs_model / "original"
    shutil.copy(d / "vocals.wav", out / "vocals.wav")
    shutil.copy(d / "no_vocals.wav", out / "no_vocals.wav")
    log(f"separate: tayyor ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- asr
def vad_segments(y, sr, rel_db=32.0, min_gap=0.25, min_len=0.12, max_len=5.0, margin=0.6):
    import librosa
    hop = int(sr * 0.01)
    e = db(librosa.feature.rms(y=y, frame_length=int(sr * 0.025), hop_length=hop)[0])
    act = e > e.max() - rel_db
    segs, start = [], None
    for i, v in enumerate(np.append(act, False)):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append([start, i]); start = None
    merged = []
    for s in segs:
        if merged and (s[0] - merged[-1][1]) * 0.01 < min_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    out = []

    def split(s, t):  # uzun bo'lakni eng past energiyali joyidan bo'lamiz
        if (t - s) * 0.01 <= max_len:
            out.append((s * 0.01, t * 0.01)); return
        lo, hi = s + int(margin / 0.01), t - int(margin / 0.01)
        cut = lo + int(np.argmin(e[lo:hi]))
        split(s, cut); split(cut, t)

    for s, t in merged:
        if (t - s) * 0.01 >= min_len:
            split(s, t)
    return out, e


def stage_asr(a):
    out = a.work / "02_asr" / "segments.json"
    if out.exists() and not a.force:
        log("asr: keshdan"); return
    import librosa, torch
    from transformers import pipeline
    y, sr = librosa.load(str(a.work / "01_separate/vocals.wav"), sr=16000, mono=True)
    segs, _ = vad_segments(y, sr, rel_db=a.vad_db)
    dev, dt = ("mps", torch.float16) if torch.backends.mps.is_available() else ("cpu", torch.float32)
    pipe = pipeline("automatic-speech-recognition", model=a.asr_model, device=dev, torch_dtype=dt)
    gk = {"language": "Japanese", "no_repeat_ngram_size": 0, "repetition_penalty": 1.0}
    res = []
    for s, e in segs:
        clip = y[max(0, int((s - 0.1) * sr)): int((e + 0.1) * sr)]
        txt = pipe({"raw": clip, "sampling_rate": sr}, generate_kwargs=gk)["text"].strip()
        f0, vf, _ = librosa.pyin(clip, fmin=70, fmax=700, sr=sr, frame_length=1024, hop_length=160)
        v = f0[vf] if vf is not None else np.array([])
        res.append({"start": round(s, 2), "end": round(e, 2), "ja": txt,
                    "f0_median": round(float(np.median(v)), 1) if len(v) > 5 else None,
                    "nonverbal": txt.strip("…・。、!?ー 　") == ""})
        log(f"  {s:7.2f}-{e:7.2f}  {txt}")
    save_json(out, {"model": a.asr_model, "vad_db": a.vad_db, "segments": res})
    log(f"asr: {len(res)} bo'lak -> {out}")


# --------------------------------------------------------------------------- script
def parse_srt(path):
    import re
    txt = Path(path).read_text(encoding="utf-8-sig")
    items = []
    for blk in re.split(r"\n\s*\n", txt.strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", blk)
        if not m:
            continue
        g = list(map(int, m.groups()))
        s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        body = " ".join(blk[m.end():].strip().splitlines())
        items.append((s, e, body))
    return items


def translate_claude(lines, characters, usage_log=None):
    """Ixtiyoriy: yaponcha -> o'zbekcha tarjima (Claude API). Kalit ANTHROPIC_API_KEY dan olinadi.
    usage_log berilsa, token sarfi va taxminiy narx shu faylga yoziladi."""
    import anthropic
    client = anthropic.Anthropic()
    schema = {
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "uz": {"type": "string"},
                           "delivery": {"type": "string"}, "note": {"type": "string"}},
            "required": ["id", "uz", "delivery", "note"], "additionalProperties": False}}},
        "required": ["lines"], "additionalProperties": False}
    payload = [{"id": str(l["id"]), "speaker": l["speaker"], "seconds": round(l["end"] - l["start"], 2),
                "ja": l["ja"], "en": l.get("en", "")} for l in lines]
    prompt = (
        "You are translating Japanese anime dialogue into Uzbek (Latin script) for a voice dub.\n"
        "Each line has a time budget in seconds. Uzbek speech runs about 5 syllables per second; "
        "if a literal translation would not fit, shorten it while keeping the meaning and tone. "
        "Keep the speaker's register (casual, rude, polite) and keep names as they are. "
        "The 'en' field, when present, is an existing English subtitle for reference only.\n"
        "For each line return: uz (the dub line), delivery (a few Uzbek words on how to perform it), "
        "note (one short sentence in Uzbek if you changed meaning, shortened, or are unsure; empty otherwise).\n\n"
        f"Characters: {json.dumps(characters, ensure_ascii=False)}\n"
        f"Lines: {json.dumps(payload, ensure_ascii=False)}")
    try:
        resp = client.beta.messages.create(
            model="claude-opus-5-5", max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}])
    except anthropic.AuthenticationError:
        raise SystemExit("ANTHROPIC_API_KEY noto'g'ri yoki yo'q")
    except anthropic.RateLimitError:
        raise SystemExit("Claude API: so'rovlar chegarasi, keyinroq qayta urinib ko'ring")
    except anthropic.APIStatusError as e:
        raise SystemExit(f"Claude API xatosi {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise SystemExit("Claude API: tarmoq xatosi")
    if resp.stop_reason == "refusal":
        raise SystemExit("Claude tarjimani rad etdi; qo'lda tarjima qiling")
    if resp.stop_reason == "max_tokens":
        raise SystemExit("Javob uzunlik chegarasiga yetdi; qatorlarni bo'lib yuboring")
    u = resp.usage
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": resp.model, "lines": len(lines),
           "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
           "usd_approx": round(u.input_tokens * 4 / 1e6 + u.output_tokens * 20 / 1e6, 4)}  # Opus 5.5: $4 / $20 per MTok
    log(f"tarjima: {rec['input_tokens']} kirish + {rec['output_tokens']} chiqish token, ~${rec['usd_approx']}")
    if usage_log:
        with open(usage_log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    text = next(b.text for b in resp.content if b.type == "text")
    return {d["id"]: d for d in json.loads(text)["lines"]}


def stage_script(a):
    if a.script.exists() and not a.force:
        log(f"script: {a.script} bor, ustidan yozilmaydi (--force bilan qayta yasaladi)")
        return
    asr = load_json(a.work / "02_asr/segments.json")["segments"]
    subs = parse_srt(a.en_srt) if a.en_srt else []
    lines, nonverbal = [], []
    speech = [s for s in asr if not s["nonverbal"]]
    dur = sf.info(str(a.work / "01_separate/no_vocals.wav")).duration
    for i, s in enumerate(speech):
        nxt = speech[i + 1]["start"] if i + 1 < len(speech) else min(dur, s["end"] + 1.5) + 0.08
        f0 = s.get("f0_median")
        en = " ".join(t for (ss, ee, t) in subs if ss < s["end"] and ee > s["start"])
        lines.append({"id": str(i + 1), "speaker": "?" if f0 is None else ("ayol?" if f0 >= 210 else "erkak?"),
                      "start": s["start"], "end": s["end"], "max_end": round(max(s["end"], nxt - 0.08), 2),
                      "ja": s["ja"], "en": en, "uz": "", "tts_text": "", "delivery": "",
                      "emotion": {"navoiy": "calm", "el_tags": ""}, "changes": [],
                      "flags": [f"speaker F0 bo'yicha taxmin (median {f0} Hz) - tekshiring"]})
    nonverbal = [{"start": s["start"], "end": s["end"], "what": "ASR: nutq emas"} for s in asr if s["nonverbal"]]
    script = {"meta": {"source": str(a.video), "ja_source": load_json(a.work / "02_asr/segments.json")["model"]},
              "characters": {}, "lines": lines, "nonverbal": nonverbal}
    if a.translate == "claude":
        load_env()
        tr = translate_claude(lines, script["characters"], usage_log=a.work / "translate_usage.jsonl")
        for l in lines:
            t = tr.get(str(l["id"]))
            if t:
                l["uz"] = l["tts_text"] = t["uz"]; l["delivery"] = t["delivery"]
                if t["note"]:
                    l["changes"].append("Claude: " + t["note"])
    save_json(a.script, script)
    log(f"script: {len(lines)} qator -> {a.script}. Endi personaj, tarjima va tts_text ni tekshiring.")


# --------------------------------------------------------------------------- tts
def edge_params(cfg, line):
    p = {"rate": "+0%", "pitch": "+0Hz", "volume": "+0%"}
    p.update({k: v for k, v in cfg[line["speaker"]].items() if k in p})
    emo = line.get("emotion", {}).get("edge") or line.get("emotion", {}).get("navoiy", "")
    for k, v in cfg.get("_per_emotion", {}).get(emo, {}).items():
        if k in ("rate", "pitch"):  # bazaga qo'shiladi
            unit = "%" if k == "rate" else "Hz"
            p[k] = f"{int(p[k].rstrip(unit)) + int(v.rstrip(unit)):+d}{unit}"
        else:
            p[k] = v
    p["voice"] = cfg[line["speaker"]]["voice"]
    return p


def job_for(engine, voices, line):
    """Qator uchun TTS vazifasi. line["overrides"][engine] qo'lda qayta olish uchun:
    tts_text / el_tags (faqat shu dvigatel uchun matn yoki teg), seed va boshqa job maydonlari."""
    ov = line.get("overrides", {}).get(engine, {})
    l2 = dict(line)
    if "tts_text" in ov:
        l2["tts_text"] = ov["tts_text"]
    if "el_tags" in ov:
        l2["emotion"] = {**line.get("emotion", {}), "el_tags": ov["el_tags"]}
    job = _job_for(engine, voices, l2)
    job.update({k: v for k, v in ov.items() if k not in ("note", "tts_text", "el_tags")})
    return job


def apply_aliases(text):
    """Global pronunciation_aliases.json qoidalarini TTS matniga qo'llaydi (subtitr o'zgarmaydi)."""
    ap = ROOT / "pronunciation_aliases.json"
    if not ap.exists():
        return text
    try:
        rules = json.loads(ap.read_text(encoding="utf-8")).get("aliases", [])
    except Exception:
        return text
    out = text
    for r in rules:
        m, rep = r.get("match", ""), r.get("replace", "")
        if m and rep and m in out:
            out = out.replace(m, rep)
    return out


SHOUT_TAGS = ("shouting", "screaming", "yelling", "roaring", "panicked", "furious")


def is_shout_line(line):
    """Qatorda baqiriq / qichqiriq emotsiyasi borligini aniqlaydi (Avto-Baqiriq rejimi)."""
    tags = str((line.get("emotion") or {}).get("el_tags", "")).lower()
    if any(k in tags for k in SHOUT_TAGS):
        return True
    txt = str(line.get("tts_text") or line.get("uz") or "").strip()
    if "!!" in txt:
        return True
    letters = [ch for ch in txt if ch.isalpha()]
    return len(letters) >= 4 and txt.endswith("!") and sum(ch.isupper() for ch in letters) / len(letters) >= 0.8


def _job_for(engine, voices, line):
    cfg = voices[engine]
    text = line.get("tts_text") or line["uz"]
    if engine == "edge":
        return {"engine": engine, "text": text, **edge_params(cfg, line)}
    if engine == "navoiy":
        c = cfg[line["speaker"]]
        return {"engine": engine, "text": text, "emotion": line["emotion"]["navoiy"],
                "instruct": line["emotion"].get("navoiy_instruct", ""),
                "reference": c["reference"], "seed": c.get("seed", 1986), "speed": c.get("speed", 1.0),
                "ckpt": "aisha-org/navoiy-tts@emotion_600h_joint"}
    if engine == "elevenlabs":
        c = cfg[line["speaker"]]
        tags = line["emotion"].get("el_tags", "")
        tts_clean = apply_aliases(text)
        shout = is_shout_line(line)
        # Avto-Baqiriq rejimi: [shouting]/[screaming] da maksimal ekspressiya (stability=0.0)
        # va qichqiriq matniga undov/katta harf kuchaytiruvi
        if shout:
            if "[screaming]" not in tags.lower() and "[shouting]" in tags.lower() and "[panicked]" in tags.lower():
                tags = tags.replace("[shouting]", "[screaming]").replace("[Shouting]", "[screaming]")
            if not tts_clean.endswith("!!"):
                tts_clean = tts_clean.rstrip("!.") + "!!"
        stab = 0.0 if shout else c.get("stability", 0.5)
        job = {"engine": engine, "text": (tags + " " + tts_clean).strip(), "model_id": cfg["model_id"],
               "language_code": cfg.get("language_code", "uz"), "voice_id": c["voice_id"],
               "stability": stab, "seed": c.get("seed", 1986)}
        if c.get("speed"):
            job["speed"] = c["speed"]
        if cfg.get("pronunciation_dictionary_locators"):
            job["pronunciation_dictionary_locators"] = cfg["pronunciation_dictionary_locators"]
        return job
    raise SystemExit(f"noma'lum dvigatel: {engine}")


def job_hash(job):
    return hashlib.sha1(json.dumps(job, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def to_wav(src, dst, sr=SR_TTS):
    run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)])


def gen_edge(jobs):
    import edge_tts

    async def one(j):
        tmp = Path(j["out"]).with_suffix(".mp3")
        await edge_tts.Communicate(j["text"], j["voice"], rate=j["rate"], pitch=j["pitch"], volume=j["volume"]).save(str(tmp))
        to_wav(tmp, j["out"]); tmp.unlink()

    async def all_():
        for j in jobs:
            t0 = time.time(); await one(j); j["gen_seconds"] = round(time.time() - t0, 2)
    asyncio.run(all_())


def gen_navoiy(jobs, work):
    jf = work / "tts/navoiy/jobs.json"
    save_json(jf, [{k: j[k] for k in ("text", "emotion", "reference", "seed", "speed", "out", "instruct")} for j in jobs])
    r = subprocess.run([str(ENVS / "cosyvoice/bin/python"), str(ROOT / "engines/navoiy_worker.py"), "--jobs", str(jf),
                        "--cosyvoice-dir", str(ROOT / "models/CosyVoice"),
                        "--base-model-dir", str(ROOT / "models/CosyVoice2-0.5B"),
                        "--navoiy-dir", str(ROOT / "models/navoiy-tts")],
                       capture_output=True, text=True, cwd=ROOT, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
    if r.returncode != 0:
        raise SystemExit("navoiy ishchisi xatosi:\n" + r.stderr[-3000:])
    rep = json.loads(r.stdout.strip().splitlines()[-1])
    for j, rr in zip(jobs, rep):
        j["gen_seconds"] = rr["gen_seconds"]


def gen_elevenlabs(jobs, work, allow_paid, budget, max_workers=3):
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import requests
    chars = sum(len(j["text"]) for j in jobs)
    if not allow_paid:
        raise SystemExit(f"ElevenLabs pulli: {len(jobs)} qator, {chars} belgi (~${chars / 1000 * 0.08:.3f} API narxida). "
                         "Ruxsat bo'lsa --allow-paid bilan qayta ishga tushiring.")
    usage = work / "tts/elevenlabs/usage.jsonl"
    used = sum(json.loads(x)["chars"] for x in usage.read_text().splitlines()) if usage.exists() else 0
    if used + chars > budget:
        raise SystemExit(f"ElevenLabs limiti: ishlatilgan {used} + yangi {chars} > {budget} belgi. --paid-char-budget ni oshiring.")
    load_env()
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("ELEVENLABS_API_KEY .env da yo'q")
    lock = threading.Lock()

    def _one(j):
        vs = {"stability": j["stability"]}
        if j.get("speed"):
            vs["speed"] = j["speed"]
        body = {"text": j["text"], "model_id": j["model_id"], "language_code": j["language_code"],
                "voice_settings": vs, "seed": j["seed"]}
        if j.get("pronunciation_dictionary_locators"):
            body["pronunciation_dictionary_locators"] = j["pronunciation_dictionary_locators"]
        if j.get("previous_text"):
            body["previous_text"] = j["previous_text"]
        if j.get("next_text"):
            body["next_text"] = j["next_text"]
        t0 = time.time()
        r = None
        for attempt in range(4):
            r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{j['voice_id']}",
                              params={"output_format": "mp3_44100_128"}, headers={"xi-api-key": key}, json=body, timeout=120)
            if r.status_code == 200:
                break
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise RuntimeError(f"ElevenLabs xatosi {r.status_code} (qator {j.get('id')}): {r.text[:400]}")
        tmp = Path(j["out"]).with_suffix(".mp3"); tmp.write_bytes(r.content)
        to_wav(tmp, j["out"]); tmp.unlink()
        j["gen_seconds"] = round(time.time() - t0, 2)
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "chars": len(j["text"]), "model": j["model_id"],
               "character_cost": r.headers.get("character-cost") or r.headers.get("x-character-count"),
               "request_id": r.headers.get("request-id")}
        with lock:
            with usage.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    workers = max(1, min(int(max_workers), len(jobs)))
    if workers == 1:
        for j in jobs:
            _one(j)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, j) for j in jobs]
            for fut in as_completed(futs):
                fut.result()


def stage_tts(a):
    script, voices = load_json(a.script), load_json(a.voices)
    eng = a.engine
    base = a.work / "tts" / eng
    (base / "cache").mkdir(parents=True, exist_ok=True)
    lines = select_lines(script, a.lines)
    empty = [l["id"] for l in lines if not (l.get("tts_text") or l.get("uz"))]
    if empty:
        log(f"tts[{eng}]: OGOHLANTIRISH - matni bo'sh qatorlar o'tkazib yuborildi: {empty}")
        lines = [l for l in lines if l["id"] not in empty]
    todo, manifest = [], {}
    mpath = base / "manifest.json"
    if mpath.exists():
        manifest = load_json(mpath)
    all_lines = script["lines"]
    idx_by_id = {str(x["id"]): i for i, x in enumerate(all_lines)}
    use_ctx = eng == "elevenlabs" and voices.get("elevenlabs", {}).get("use_context", True)
    for l in lines:
        job = job_for(eng, voices, l)
        # Avto-Baqiriq rejimi: qichqiriq qatorida oldingi/keyingi sokin gaplar ohangni pasaytirmasligi uchun kontekstni o'chiramiz
        if use_ctx and not is_shout_line(l):
            pos = idx_by_id.get(str(l["id"]))
            if pos is not None:
                if "previous_text" not in job and pos > 0 and all_lines[pos - 1]["speaker"] == l["speaker"]:
                    if l["start"] - all_lines[pos - 1]["end"] <= 6.0:
                        job["previous_text"] = (all_lines[pos - 1].get("tts_text") or all_lines[pos - 1]["uz"]).strip()
                if "next_text" not in job and pos + 1 < len(all_lines) and all_lines[pos + 1]["speaker"] == l["speaker"]:
                    if all_lines[pos + 1]["start"] - l["end"] <= 6.0:
                        job["next_text"] = (all_lines[pos + 1].get("tts_text") or all_lines[pos + 1]["uz"]).strip()
        h = job_hash(job)
        wav = base / "cache" / f"{h}.wav"
        manifest[str(l["id"])] = {"hash": h, "wav": str(wav.relative_to(ROOT)), "text": job["text"], "slug": line_slug(l)}
        if not wav.exists() or a.force:
            todo.append({**job, "out": str(wav), "id": str(l["id"])})
    if todo:
        log(f"tts[{eng}]: {len(todo)} ta yangi qator ({len(lines) - len(todo)} tasi keshdan)")
        t0 = time.time()
        {"edge": lambda: gen_edge(todo), "navoiy": lambda: gen_navoiy(todo, a.work),
         "elevenlabs": lambda: gen_elevenlabs(todo, a.work, a.allow_paid, a.paid_char_budget,
                                              max_workers=getattr(a, "tts_workers", 3))}[eng]()
        for j in todo:
            manifest[j["id"]]["gen_seconds"] = j.get("gen_seconds")
        log(f"tts[{eng}]: {time.time() - t0:.0f}s")
    else:
        log(f"tts[{eng}]: hammasi keshdan")
    for l in lines:
        m = manifest[str(l["id"])]
        y, _ = sf.read(ROOT / m["wav"])
        m["seconds"] = round(len(y) / SR_TTS, 3)
    save_json(mpath, manifest)
    if a.tests_dir:  # solishtirish uchun qulay nomlar bilan nusxa
        d = a.tests_dir / eng
        d.mkdir(parents=True, exist_ok=True)
        for l in lines:
            shutil.copy(ROOT / manifest[str(l["id"])]["wav"], d / f"{line_slug(l)}.wav")
        log(f"tts[{eng}]: nusxa -> {d}")


# --------------------------------------------------------------------------- mix
def trim_silence(y, sr, top_db=38, pad=0.03):
    import librosa
    _, (s, e) = librosa.effects.trim(y, top_db=top_db, frame_length=512, hop_length=128)
    p = int(pad * sr)
    return y[max(0, s - p): min(len(y), e + p)]


def atempo(y, sr, tempo, tmpdir):
    if abs(tempo - 1.0) < 0.005:
        return y
    i, o = tmpdir / "at_in.wav", tmpdir / "at_out.wav"
    sf.write(i, y, sr)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(i), "-af", f"atempo={tempo:.4f}", str(o)])
    z, _ = sf.read(o)
    return z


VOICE_FX_FILTERS = {
    "none": ("", 0.0, None),
    # Studinniy yopiq ovoz (diktor / anime): past shovqin tozalash, iliq yaqinlik (175Hz), aniqlik (3.2kHz), de-ess (6.8kHz), kompressor
    "studio": (
        "highpass=f=85,equalizer=f=175:t=q:w=1.0:g=2.4,equalizer=f=3200:t=q:w=1.2:g=1.4,"
        "equalizer=f=6800:t=q:w=1.8:g=-2.2,acompressor=threshold=-22dB:ratio=3.2:attack=8:release=90:makeup=2.5",
        0.0,
        None,
    ),
    # Kino yaqin kadr: quruq podkast emas, tabiiy yengil xona hissi (wet=0.045, rt60=0.22s) — kadrga singadi
    "cinema_close": (
        "highpass=f=80,equalizer=f=160:t=q:w=1.0:g=1.8,equalizer=f=2900:t=q:w=1.2:g=0.9,"
        "equalizer=f=6800:t=q:w=1.8:g=-2.0,acompressor=threshold=-21dB:ratio=2.8:attack=10:release=100:makeup=2.0",
        0.0,
        {"rt60": 0.22, "predelay_ms": 6, "wet": 0.045, "hp": 220.0, "lp": 3600.0},
    ),
    # Kino xona / o'rmon / o'rta masofa: yumshoq diffuz xona reverbi (wet=0.10, rt60=0.38s) + yengil masofa EQ
    "cinema_room": (
        "highpass=f=95,equalizer=f=165:t=q:w=1.0:g=1.0,equalizer=f=6200:t=q:w=1.4:g=-2.8,"
        "acompressor=threshold=-22dB:ratio=2.6:attack=10:release=110:makeup=1.8",
        0.0,
        {"rt60": 0.38, "predelay_ms": 11, "wet": 0.10, "hp": 200.0, "lp": 3200.0},
    ),
    # Kino uzoq masofa / ochiq maydon / baqiriq: uzoqdan kelayotgan ovoz EQ + keng yumshoq reverb
    "cinema_far": (
        "highpass=f=145,lowpass=f=5800,equalizer=f=2400:t=q:w=1.2:g=-1.2,"
        "acompressor=threshold=-23dB:ratio=2.4:attack=12:release=120:makeup=1.5",
        0.0,
        {"rt60": 0.56, "predelay_ms": 16, "wet": 0.16, "hp": 240.0, "lp": 2800.0},
    ),
    # Hayol surish / ichki monolog: yumshoq, metalliksiz diffuz studiya reverbi (wet=0.16, rt60=0.70s)
    "thought": (
        "highpass=f=95,equalizer=f=180:t=q:w=1.0:g=2.0,equalizer=f=3000:t=q:w=1.2:g=1.0,"
        "equalizer=f=6800:t=q:w=1.8:g=-2.5,acompressor=threshold=-22dB:ratio=3.0:attack=8:release=90:makeup=2.2",
        0.0,
        {"rt60": 0.70, "predelay_ms": 16, "wet": 0.16, "hp": 180.0, "lp": 3000.0},
    ),
    # Video / ekran / ratsiya ichidagi ovoz
    "video": (
        "highpass=f=300,lowpass=f=3600,acompressor=threshold=-20dB:ratio=4.0:attack=5:release=60:makeup=2.0",
        0.0,
        {"rt60": 0.25, "predelay_ms": 8, "wet": 0.08, "hp": 350.0, "lp": 2800.0},
    ),
    # Lift / mikrofon e'loni (PA speaker)
    "pa": (
        "highpass=f=380,lowpass=f=3800,acompressor=threshold=-20dB:ratio=3.5:attack=6:release=80:makeup=2.0",
        0.0,
        {"rt60": 0.38, "predelay_ms": 12, "wet": 0.14, "hp": 400.0, "lp": 3200.0},
    ),
}


def add_smooth_reverb(y, sr, rt60=0.70, predelay_ms=16, wet=0.16, hp=180.0, lp=3000.0):
    """Metallik aecho o'rniga haqiqiy yumshoq diffuz studiya reverbi (convolution IR)."""
    from scipy.signal import butter, fftconvolve, sosfilt

    rng = np.random.default_rng(1986)
    ir_len = int(sr * rt60)
    t = np.arange(ir_len, dtype=np.float64) / sr
    # Eksponensial yumshoq so'nish (RT60 = -60 dB) + 18ms yumshoq kirish (slap-back yo'q!)
    env = np.exp(-6.9078 * t / rt60)
    atk = min(int(sr * 0.018), ir_len)
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    ir = rng.standard_normal(ir_len) * env
    sos = butter(2, [hp / (sr / 2), lp / (sr / 2)], btype="bandpass", output="sos")
    ir = sosfilt(sos, ir)
    ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-12)

    pre = int(sr * predelay_ms / 1000.0)
    wet_sig = fftconvolve(y.astype(np.float64), ir, mode="full")
    if pre > 0:
        wet_sig = np.concatenate([np.zeros(pre), wet_sig])
    out = np.zeros(len(wet_sig), dtype=np.float64)
    out[: len(y)] += y.astype(np.float64) * (1.0 - wet * 0.35)
    out += wet_sig * wet
    # Dum oxirini yumshoq yopish
    fade = min(int(sr * 0.03), len(out) // 4)
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade)
    return out.astype(np.float32)


def apply_voice_fx(y, sr, fx_mode, tmpdir, tempo=1.0, reverb_wet=None, shout_boost=False):
    """atempo + studinniy EQ/kompressor (bitta FFmpeg chaqiruvi!) va yumshoq diffuz studiya reverbi."""
    af, tail_s, rev_cfg = VOICE_FX_FILTERS.get(fx_mode or "studio", VOICE_FX_FILTERS["studio"])
    chain = []
    if abs(tempo - 1.0) >= 0.005:
        chain.append(f"atempo={tempo:.4f}")
    if af:
        chain.append(af)
    if shout_boost:
        # Baqiriq ovozining portlash/musiqa ichidan keskin yorib chiqishi uchun presence kuchaytiruvi
        chain.append("equalizer=f=2200:t=q:w=1.1:g=2.2,equalizer=f=3800:t=q:w=1.2:g=1.8")
    z = y
    if chain:
        if tail_s > 0:
            z = np.concatenate([z, np.zeros(int(sr * tail_s), dtype=z.dtype)])
        i, o = tmpdir / "fx_in.wav", tmpdir / "fx_out.wav"
        sf.write(i, z, sr)
        run(["ffmpeg", "-v", "error", "-y", "-i", str(i), "-af", ",".join(chain), str(o)])
        z, _ = sf.read(o)
    dry_len = len(z)
    if rev_cfg or (reverb_wet is not None and float(reverb_wet) > 0.001):
        rc = dict(rev_cfg or {"rt60": 0.70, "predelay_ms": 16, "wet": 0.16, "hp": 180.0, "lp": 3000.0})
        if reverb_wet is not None:
            rc["wet"] = float(reverb_wet)
        if rc["wet"] > 0.001:
            z = add_smooth_reverb(z, sr, **rc)
    return z, dry_len / sr


def active_rms_db(x, sr, rel=35):
    hop = int(sr * 0.02)
    n = len(x) // hop
    if n == 0:
        return -90.0
    r = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    d = db(r)
    act = d > d.max() - rel
    return float(db(np.sqrt((r[act] ** 2).mean())))


def soft_limiter(x, sr, ceiling_db=-1.5, look_ms=5, release_ms=80):
    """Oddiy lookahead limiter (4x oversample bilan cho'qqi baholanadi)."""
    from scipy.signal import resample_poly
    c = 10 ** (ceiling_db / 20)
    peak = np.abs(resample_poly(x, 4, 1, axis=0)).reshape(-1, 4, x.shape[1]).max(axis=(1, 2)) if x.ndim == 2 else \
        np.abs(resample_poly(x, 4, 1)).reshape(-1, 4).max(1)
    peak = peak[: len(x)]
    g = np.minimum(1.0, c / np.maximum(peak, 1e-9))
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    la = max(1, int(sr * look_ms / 1000))
    rl = max(1, int(sr * release_ms / 1000))
    # min-filter (la+rl) keyin o'rtacha (rl): natija hech qayerda kerakli g dan katta bo'lmaydi
    out = uniform_filter1d(minimum_filter1d(g, size=2 * (la + rl) + 1), size=2 * rl + 1)
    return x * (out[:, None] if x.ndim == 2 else out)


def stage_mix(a):
    import librosa, pyloudnorm as pyln
    script, voices = load_json(a.script), load_json(a.voices)
    eng = a.engine
    base = a.work / "tts" / eng
    manifest = load_json(base / "manifest.json")
    outdir = a.work / "mix" / eng
    outdir.mkdir(parents=True, exist_ok=True)
    bg, _ = sf.read(a.work / "01_separate/no_vocals.wav")
    voc, _ = sf.read(a.work / "01_separate/vocals.wav")
    n = len(bg)
    vmono = voc.mean(1)
    dialog = np.zeros(n)
    lines = [l for l in script["lines"] if l.get("tts_text") or l.get("uz")]
    # 1) har qator uchun asl yaponcha nutq balandligi (dinamikani saqlash uchun)
    orig_db = {}
    for l in lines:
        seg = vmono[int(l["start"] * SR_MIX): int(l["end"] * SR_MIX)]
        orig_db[l["id"]] = active_rms_db(seg, SR_MIX)
    med = float(np.median(list(orig_db.values())))
    fit = []
    for idx, l in enumerate(lines):
        m = manifest.get(str(l["id"]))
        if not m:
            raise SystemExit(f"{l['id']}-qator uchun {eng} audiosi yo'q: avval --stages tts")
        ov = base / "override" / f"{line_slug(l)}.wav"
        src = ov if ov.exists() else ROOT / m["wav"]
        y, _ = librosa.load(str(src), sr=SR_MIX, mono=True)
        y = trim_silence(y, SR_MIX)
        d = len(y) / SR_MIX
        start = l["start"]
        prev_end = lines[idx - 1]["placed_end"] if idx else 0.0
        # Ikki qator hech qachon ustma-ust tushmasligi uchun minimal 60ms bo'shliq
        if idx and start < prev_end + 0.06:
            start = prev_end + 0.06
        avail = max(0.30, l["max_end"] - start)
        tempo, note = 1.0, "sig'di"
        if d > avail:
            need = d / avail
            # avval boshlanishni oldinga surish (oldingi qator bilan to'qnashmasa, 0.25 s gacha)
            shift = min(0.25, max(0.0, start - prev_end - 0.08), d / a.max_tempo - avail if need > a.max_tempo else 0)
            start -= max(0.0, shift)
            avail = max(0.30, l["max_end"] - start)
            tempo = min(a.max_tempo, d / avail) if d > avail else 1.0
            note = "atempo" if d / tempo <= avail + 1e-3 else "SIG'MADI"
        # 1.5) bitta FFmpeg chaqiruvida atempo + studinniy akustik ishlov va yumshoq reverb
        fx_mode = l.get("fx") or ("studio" if getattr(a, "studio_fx", True) else "none")
        if not getattr(a, "studio_fx", True) and not l.get("fx"):
            fx_mode = "none"
        shout = is_shout_line(l)
        y, d2 = apply_voice_fx(y, SR_MIX, fx_mode, outdir, tempo=tempo, reverb_wet=l.get("reverb_wet"), shout_boost=shout)
        # 2) balandlik: asl qatorning nisbiy balandligini 70% kuch bilan takrorlaymiz (+2 dB baqiriq zarbasi)
        rel = float(np.clip(orig_db[l["id"]] - med, -9, 4)) * a.dynamics
        target = a.dialog_db + rel + (2.0 if shout else 0.0)
        y = y * 10 ** ((target - active_rms_db(y, SR_MIX)) / 20)
        f = int(0.01 * SR_MIX)
        y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
        s0 = int(round(start * SR_MIX))
        e0 = min(n, s0 + len(y))
        dialog[s0:e0] += y[: e0 - s0]
        l["placed_start"], l["placed_end"] = start, start + d2
        fit.append({"id": l["id"], "speaker": l["speaker"], "tts_s": round(d, 2), "window_s": round(l["end"] - l["start"], 2),
                    "avail_s": round(l["max_end"] - l["start"], 2), "start_shift_s": round(l["start"] - start, 2),
                    "atempo": round(tempo, 3), "placed": [round(start, 2), round(start + d2, 2)],
                    "overrun_s": round(max(0.0, start + d2 - l["max_end"]), 2), "status": note,
                    "orig_rel_db": round(orig_db[l["id"]] - med, 1), "gain_rel_db": round(rel, 1),
                    "fx": fx_mode, "source": "override" if ov.exists() else "tts"})
    # 3) nutq bo'lmagan tovushlar (nafas, kulgi, hissiyot reaksiyalari) - asl vocals yo'lidan
    nv = np.zeros_like(bg)
    nv_mask = np.zeros(n, dtype=bool)
    nv_gain = 10 ** (a.nonverbal_db / 20)
    if a.keep_nonverbal:
        for r in script.get("nonverbal", []):
            s0, e0 = max(0, int(r["start"] * SR_MIX)), min(n, int(r["end"] * SR_MIX))
            if e0 <= s0:
                continue
            w = np.ones(e0 - s0); f = min(int(0.05 * SR_MIX), len(w) // 2)
            w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
            nv[s0:e0] += voc[s0:e0] * w[:, None] * nv_gain
            nv_mask[s0:e0] = True
    # 3.5) AVTOMATIK REAKSIYA SAQLASH: dialog oralig'idagi bo'shliqlarda qolib ketgan qisqa hissiyotlarni ushlash
    if a.keep_nonverbal and getattr(a, "auto_keep_reactions", True):
        spoken = np.zeros(n, dtype=bool)
        for l in lines:
            a0 = max(0, int((l["start"] - 0.12) * SR_MIX))
            a1 = min(n, int((l["end"] + 0.12) * SR_MIX))
            spoken[a0:a1] = True
            b0 = max(0, int((l["placed_start"] - 0.06) * SR_MIX))
            b1 = min(n, int((l["placed_end"] + 0.06) * SR_MIX))
            spoken[b0:b1] = True
        hop = int(SR_MIX * 0.02)
        nf = n // hop
        v_rms = np.sqrt((vmono[: nf * hop].reshape(nf, hop) ** 2).mean(1) + 1e-12)
        v_db = db(v_rms)
        v_thresh = float(v_db.max()) - 36.0
        gap_frames = (v_db > v_thresh) & (~spoken[: nf * hop].reshape(nf, hop).any(1)) & (~nv_mask[: nf * hop].reshape(nf, hop).any(1))
        auto_spans, st = [], None
        for fi, flag in enumerate(np.append(gap_frames, False)):
            if flag and st is None:
                st = fi
            elif not flag and st is not None:
                auto_spans.append([st * 0.02, fi * 0.02])
                st = None
        merged_auto = []
        for s_t, e_t in auto_spans:
            if merged_auto and s_t - merged_auto[-1][1] < 0.22:
                merged_auto[-1][1] = e_t
            else:
                merged_auto.append([s_t, e_t])
        rescued = []
        for s_t, e_t in merged_auto:
            if e_t - s_t < 0.12:
                continue
            s0, e0 = max(0, int((s_t - 0.03) * SR_MIX)), min(n, int((e_t + 0.03) * SR_MIX))
            if spoken[s0:e0].any() or nv_mask[s0:e0].any():
                # Bo'shliq ichida aniq kesib olish
                clean_idx = np.where((~spoken[s0:e0]) & (~nv_mask[s0:e0]))[0]
                if len(clean_idx) < int(0.10 * SR_MIX):
                    continue
                s0, e0 = s0 + int(clean_idx[0]), s0 + int(clean_idx[-1]) + 1
            w = np.ones(e0 - s0); f = min(int(0.03 * SR_MIX), len(w) // 2)
            w[:f] = np.linspace(0, 1, f); w[-f:] = np.linspace(1, 0, f)
            nv[s0:e0] += voc[s0:e0] * w[:, None] * nv_gain
            nv_mask[s0:e0] = True
            rescued.append((round(s0 / SR_MIX, 2), round(e0 / SR_MIX, 2)))
        if rescued:
            log(f"auto-reactions: {len(rescued)} ta bo'shliqdagi hissiyot/reaksiya avtomatik saqlandi: {rescued[:12]}")
    # 4) ducking: nutq paytida fonni yengil pasaytirish
    env = np.abs(dialog)
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    env = uniform_filter1d(maximum_filter1d(env, int(0.05 * SR_MIX)), int(0.15 * SR_MIX))
    act = (db(env) > a.dialog_db - 25).astype(float)
    act = uniform_filter1d(maximum_filter1d(act, int(0.2 * SR_MIX)), int(0.12 * SR_MIX))  # yumshoq kirish/chiqish
    duck = 10 ** (-a.duck_db * act / 20)
    mix = bg * duck[:, None] + dialog[:, None] + nv
    # 5) -16 LUFS + limiter (2 marta takrorlab aniqlaymiz)
    meter = pyln.Meter(SR_MIX)
    for _ in range(3):
        lufs = meter.integrated_loudness(mix)
        mix = soft_limiter(mix * 10 ** ((a.lufs - lufs) / 20), SR_MIX)
    lufs = meter.integrated_loudness(mix)
    wav = outdir / "mix.wav"
    sf.write(wav, mix, SR_MIX, subtype="PCM_24")
    sf.write(outdir / "dialog_stem.wav", dialog, SR_MIX, subtype="PCM_24")
    save_json(outdir / "fit.json", {"engine": eng, "lufs": round(lufs, 2), "dialog_db": a.dialog_db,
                                    "duck_db": a.duck_db, "lines": fit})
    for r in fit:
        log(f"  {r['id']:>3} {r['speaker']:5s} tts {r['tts_s']:5.2f}s  joy {r['avail_s']:5.2f}s  "
            f"atempo {r['atempo']:.3f}  surish {r['start_shift_s']:.2f}s  {r['status']}")
    # 6) video: -c:v copy, yangi audio
    out_mp4 = a.out_dir / f"dub_{eng}.mp4"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(a.video), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR_MIX), "-metadata:s:a:0", "language=uzb",
         "-movflags", "+faststart", str(out_mp4)])
    write_srt(lines, a.out_dir / f"dub_{eng}.srt")
    log(f"mix: {out_mp4} ({lufs:.1f} LUFS)")


def write_srt(lines, path):
    def ts(t):
        ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    rows = []
    for i, l in enumerate(lines, 1):
        start = min(l["start"], l.get("placed_start", l["start"]))
        end = max(l["end"], l.get("placed_end", l["end"]))
        rows.append(f"{i}\n{ts(start)} --> {ts(end)}\n{l['uz']}\n")
    Path(path).write_text("\n".join(rows), encoding="utf-8")


# --------------------------------------------------------------------------- check
def stage_check(a):
    import pyloudnorm as pyln, librosa
    out_mp4 = a.out_dir / f"dub_{a.engine}.mp4"
    pr = json.loads(run(["ffprobe", "-v", "error", "-show_entries",
                         "stream=index,codec_type,codec_name,duration,start_time,sample_rate,channels:stream_tags=language:format=duration",
                         "-of", "json", str(out_mp4)]).stdout)
    src = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration:format=duration",
                          "-of", "json", str(a.video)]).stdout)
    v = [s for s in pr["streams"] if s["codec_type"] == "video"]
    au = [s for s in pr["streams"] if s["codec_type"] == "audio"]
    src_v = [s for s in src["streams"] if s["codec_type"] == "video"][0]
    # video bit-ma-bit bir xilmi (-c:v copy)?
    def vhash(p):
        return run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"]).stdout.strip()
    same_video = vhash(out_mp4) == vhash(a.video)
    tmp = a.work / "mix" / a.engine / "check_audio.wav"
    run(["ffmpeg", "-v", "error", "-y", "-i", str(out_mp4), "-map", "0:a:0", "-c:a", "pcm_s16le", str(tmp)])
    y, sr = sf.read(tmp)
    lufs = pyln.Meter(sr).integrated_loudness(y)
    tp = float(db(np.abs(y).max()))
    eb = run(["ffmpeg", "-nostats", "-i", str(out_mp4), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr
    ff_i = [ln for ln in eb.splitlines() if ln.strip().startswith("I:")][-1].split()[1]
    ff_tp = [ln for ln in eb.splitlines() if ln.strip().startswith("Peak:")][-1].split()[1]
    # sinxron: dialog stemidagi har qator boshlanishi rejadagi vaqtga mosmi
    fit = load_json(a.work / "mix" / a.engine / "fit.json")
    ds, _ = sf.read(a.work / "mix" / a.engine / "dialog_stem.wav")
    hop = int(sr * 0.005)
    e = db(np.sqrt(np.convolve(ds ** 2, np.ones(hop) / hop, "same")))
    errs, prev_end = [], 0.0
    for r in fit["lines"]:
        s = int(max(0, r["placed"][0] - 0.2, prev_end + 0.02) * sr)  # oldingi qator dumini ushlamaslik uchun
        prev_end = r["placed"][1]
        w = e[s: s + int(0.6 * sr)]
        on = np.argmax(w > w.max() - 30) / sr + s / sr if len(w) else None
        errs.append(abs(on - r["placed"][0]) if on is not None else None)
    rep = {"file": str(out_mp4), "video_streams": len(v), "audio_streams": len(au),
           "audio_codec": au[0]["codec_name"] if au else None, "audio_lang": au[0].get("tags", {}).get("language") if au else None,
           "duration_out": float(pr["format"]["duration"]), "duration_src": float(src["format"]["duration"]),
           "video_dur_out": float(v[0]["duration"]), "video_dur_src": float(src_v["duration"]),
           "audio_dur_out": float(au[0]["duration"]) if au else None,
           "audio_start": float(au[0].get("start_time", 0)) if au else None,
           "video_bitexact_copy": same_video,
           "lufs_pyloudnorm": round(lufs, 2), "lufs_ffmpeg": float(ff_i), "true_peak_ffmpeg_dbfs": float(ff_tp),
           "sample_peak_dbfs": round(tp, 2),
           "line_onset_error_ms_max": round(1000 * max(x for x in errs if x is not None), 1),
           "lines_overrun": [r["id"] for r in fit["lines"] if r["status"] == "SIG'MADI"],
           "max_atempo": max(r["atempo"] for r in fit["lines"])}
    save_json(a.work / "mix" / a.engine / "check.json", rep)
    for k, val in rep.items():
        log(f"  {k}: {val}")
    return rep


def stage_elevenlabs_dubbing(a):
    """ElevenLabs Dubbing API orqali videodagi personajlar ovozini avtomatik klonlab dublyaj qilish."""
    cmd = [sys.executable, str(ROOT / "tools/dub_elevenlabs.py"), "--video", str(a.video),
           "--output", str(a.out_dir / "dub_elevenlabs_cloned.mp4"),
           "--output-srt", str(a.out_dir / "dub_elevenlabs_cloned.srt")]
    if a.allow_paid:
        cmd.append("--allow-paid")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit("ElevenLabs Dubbing muvaffaqiyatsiz tugadi.")


STAGES = ["separate", "asr", "script", "tts", "mix", "check"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--script", type=Path, default=ROOT / "script.json")
    ap.add_argument("--voices", type=Path, default=ROOT / "voices.json")
    ap.add_argument("--engine", choices=["edge", "navoiy", "elevenlabs", "elevenlabs_dubbing"], default="elevenlabs",
                    help="standart: elevenlabs. 'elevenlabs_dubbing' = videodan ovozlarni klonlab avtomatik dublyaj")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--lines", default="", help="faqat shu qatorlar (id yoki guruh), masalan 1,2,7,9,10")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output")
    ap.add_argument("--tests-dir", type=Path, default=None, help="tts natijasini <dir>/<engine>/L01_ayol.wav ko'rinishida nusxalash")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--allow-paid", action="store_true", help="ElevenLabs kabi pulli chaqiruvlarga ruxsat")
    ap.add_argument("--paid-char-budget", type=int, default=1500, help="ElevenLabs uchun jami belgi limiti (usage.jsonl bo'yicha)")
    ap.add_argument("--tts-workers", type=int, default=3, help="ElevenLabs parallel so'rovlar soni (Starter=3, Pro=10)")
    ap.add_argument("--en-srt", type=Path, default=None)
    ap.add_argument("--translate", choices=["none", "claude"], default="none")
    ap.add_argument("--demucs-model", default="htdemucs")
    ap.add_argument("--device-demucs", default="cpu")
    ap.add_argument("--asr-model", default="litagin/anime-whisper")
    ap.add_argument("--vad-db", type=float, default=32.0)
    ap.add_argument("--max-tempo", type=float, default=1.15)
    ap.add_argument("--dialog-db", type=float, default=-20.0, help="o'rtacha qator balandligi (RMS dBFS) aralashtirishdan oldin")
    ap.add_argument("--dynamics", type=float, default=0.7, help="asl nutq dinamikasini qancha kuch bilan takrorlash (0..1)")
    ap.add_argument("--duck-db", type=float, default=5.0)
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--keep-nonverbal", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--auto-keep-reactions", action=argparse.BooleanOptionalAction, default=True,
                    help="dialog oralig'idagi qisqa hissiyot/nafas/kulgi tovushlarini vocals.wav dan avtomatik saqlash")
    ap.add_argument("--studio-fx", action=argparse.BooleanOptionalAction, default=True,
                    help="studinniy yopiq EQ/kompressor va script.json dagi fx (thought/video/pa) effektlarini qo'llash")
    ap.add_argument("--nonverbal-db", type=float, default=0.0)
    a = ap.parse_args()
    a.work = a.work.resolve(); a.video = a.video.resolve()
    if a.engine == "elevenlabs_dubbing":
        log("== elevenlabs_dubbing: to'liq klonli video dublyaj boshlandi")
        stage_elevenlabs_dubbing(a)
        log(f"Dublyaj yakunlandi: {a.out_dir / 'dub_elevenlabs_cloned.mp4'}")
        return
    stages = STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"noma'lum bosqich: {s}")
    for s in stages:
        log(f"== {s}")
        globals()[f"stage_{s}"](a)
        if s in ("script", "tts") and a.stages == "all" and not a.no_pause:
            log(f"TO'XTADIM: {s} natijasini tekshiring/tahrirlang, keyin "
                f"--stages {','.join(stages[stages.index(s) + 1:])} bilan davom eting (yoki --no-pause).")
            return


if __name__ == "__main__":
    main()
