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
               (qo'lda almashtirish: <work>/tts/<engine>/override/L09_speaker_0.wav qo'yilsa, mix shuni oladi)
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
import re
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
sys.path.insert(0, str(ROOT/"tools"))
import pipeline_state as ps
if ps.is_offline_mode():
    ps.activate_offline()
ENVS = Path(os.environ.get("DUB_ENVS",ROOT / "envs"))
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


line_slug = ps.line_slug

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
    ps.guard_network_call("anthropic",allow_paid=True)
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
        ps.guard_network_call("anthropic",a.allow_paid)
        load_env()
        tr = translate_claude(lines, script["characters"], usage_log=a.work / "translate_usage.jsonl")
        for l in lines:
            t = tr.get(str(l["id"]))
            if t:
                l["uz"] = l["tts_text"] = t["uz"]; l["delivery"] = t["delivery"]
                if t["note"]:
                    l["changes"].append("Claude: " + t["note"])
    ps.ensure_line_uids(lines)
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
    """Global pronunciation_aliases.json qoidalarini TTS matniga so'z chegarasi (\b) bilan qo'llaydi."""
    # Name rules are applied first and only to the TTS copy. The subtitle remains
    # the editor's original Uzbek spelling.
    try:
        from phonetic_names import normalize_tts_text
        out = normalize_tts_text(text)
    except Exception:
        out = text
    ap = ROOT / "pronunciation_aliases.json"
    if not ap.exists():
        return text
    try:
        rules = json.loads(ap.read_text(encoding="utf-8")).get("aliases", [])
    except Exception:
        return text
    # Keep the existing general Uzbek alias layer after the name layer.
    for r in rules:
        if not r.get("enabled",True):
            continue
        m = (r.get("match") or r.get("from") or "").strip()
        rep = (r.get("replace") or r.get("to") or "").strip()
        if m and rep:
            # So'z boshi/oxiri chegarasi (tinish belgili qoidalarda ham xavfsiz ishlashi uchun lookaround)
            out = re.sub(rf"(?<!\w){re.escape(m)}(?!\w)", rep, out)
    return out


SHOUT_TAGS = ("shouting", "screaming", "yelling", "roaring", "panicked", "furious")

MIX_PRESETS = {
    # Balanced Cinema (standart): tabiiy, tiniq va nazoratli kino dublyaji (oddiy gap -6 dB dan past tushmaydi!)
    "balanced": {
        "dynamics": 0.62,
        "min_gain_db": -6.0,
        "whisper_min_gain_db": -9.5,
        "max_gain_db": 4.5,
        "distance_offset_db": 5.0,
        "distance_scale": 0.60,
        "shout_gain_db": 1.0,
    },
    # Original Cinema: asl kinodagi to'liq dinamik diapazon (-13.2 .. +7.0 dB)
    "cinema": {
        "dynamics": 0.88,
        "min_gain_db": -13.2,
        "whisper_min_gain_db": -13.2,
        "max_gain_db": 7.0,
        "distance_offset_db": 3.0,
        "distance_scale": 1.0,
        "shout_gain_db": 1.5,
    },
    # Mobile / YouTube: telefon va kichik dinamiklarda maksimal ravshanlik
    "mobile": {
        "dynamics": 0.40,
        "min_gain_db": -3.5,
        "whisper_min_gain_db": -6.5,
        "max_gain_db": 3.0,
        "distance_offset_db": 7.0,
        "distance_scale": 0.35,
        "shout_gain_db": 0.8,
    },
}


def _line_seed(base_seed, line_id, line_uid=None):
    """Har bir qator uchun deterministik, lekin takrorlanmaydigan seed.
    Agar barqaror `line_uid` mavjud bo'lsa shundan hisoblaydi — qator raqami (id) surilganda
    aloqasiz replikaning seed va keshi asossiz o'zgarmaydi!"""
    if line_uid:
        offset = int(hashlib.sha1(str(line_uid).encode("utf-8")).hexdigest()[:6], 16) % 100000
        return int(base_seed) + offset
    s = str(line_id)
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        offset = (int(digits) * 17) % 100000
    else:
        offset = int(hashlib.sha1(s.encode()).hexdigest()[:6], 16) % 100000
    return int(base_seed) + offset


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


def is_whisper_line(line):
    """Qatorda haqiqiy pichirlash tegi borligini aniqlaydi."""
    tags = str((line.get("emotion") or {}).get("el_tags", "")).lower()
    return "whisper" in tags


def _job_for(engine, voices, line):
    cfg = voices[engine]
    text = line.get("tts_text") or line["uz"]
    if engine == "edge":
        return {"engine": engine, "text": text, **edge_params(cfg, line)}
    if engine == "navoiy":
        c = cfg[line["speaker"]]
        return {"engine": engine, "text": text, "emotion": line["emotion"]["navoiy"],
                "instruct": line["emotion"].get("navoiy_instruct", ""),
                "reference": c["reference"], "seed": _line_seed(c.get("seed", 1986), line.get("id", 0)),
                "speed": c.get("speed", 1.0), "ckpt": "aisha-org/navoiy-tts@emotion_600h_joint"}
    if engine == "elevenlabs":
        sys.path.insert(0, str(ROOT / "tools"))
        c = cfg[line["speaker"]]
        from voice_direction import directed
        plan = directed(line,c,cfg)
        tags = plan["el_tags"]
        tts_clean = apply_aliases(text)
        # The resolved delivery plan is the single source of truth for ElevenLabs
        # tags. Remove tags embedded in an old/manual TTS string so a line cannot
        # receive ``[serious] [serious]`` or contradictory duplicate instructions.
        tts_clean = re.sub(r"\[[^\]]+\]\s*", "", tts_clean).strip()
        stab = plan["stability"]
        seed = _line_seed(c.get("seed", 1986), line.get("legacy_seed_id",line.get("id",0)), None if "legacy_seed_id" in line else line.get("line_uid"))
        job = {"engine": engine, "text": (tags + " " + tts_clean).strip(), "model_id": cfg["model_id"],
               "language_code": cfg.get("language_code", "uz"), "voice_id": c["voice_id"],
               "stability": stab, "seed": seed}
        # Zich/qisqa oynali qatorlarda ElevenLabs native speed (1.05..1.15) orqali tabiiy tezlashtirish
        if c.get("speed"):
            job["speed"] = float(c["speed"])
        else:
            win_est = max(0.35, float(line.get("max_end") or line.get("end") or 0.0) - float(line.get("start") or 0.0))
            cps = len(tts_clean.strip()) / win_est
            if cps > 14.5:
                job["speed"] = min(1.15, round(1.0 + (cps - 14.0) * 0.022, 2))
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
    sys.path.insert(0, str(ROOT / "tools"))
    from auto_cast import is_retired_voice, retired_voice_reassignment_hint
    retired_hits = [j for j in jobs if is_retired_voice(j.get("voice_id", ""))]
    if retired_hits:
        hint = retired_voice_reassignment_hint(retired_hits[0].get("voice_id", ""))
        lids = ", ".join(f"#{j.get('id', '?')}" for j in retired_hits[:10])
        raise SystemExit(f"RETIRED_VOICE: {hint['message']} Ta'sirlangan qatorlar: {lids}")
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
        out_wav = Path(j["out"])
        uniq = re.sub(r"[^A-Za-z0-9_-]+", "", str(j.get("id", "x")))
        tmp_mp3 = out_wav.with_name(f".{out_wav.stem}_{uniq}.mp3")
        tmp_wav = out_wav.with_name(f".{out_wav.stem}_{uniq}.wav")
        tmp_mp3.write_bytes(r.content)
        try:
            to_wav(tmp_mp3, tmp_wav)
            tmp_wav.replace(out_wav)
        finally:
            tmp_mp3.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)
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


def _wav_manifest_ref(wav: Path) -> str:
    try:
        return str(wav.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(wav.resolve())


def _resolve_manifest_wav(work, eng, wav_ref):
    return ps.wav_path(work, eng, wav_ref, ROOT)


def stage_reanalyze(a):
    from studio.server import rebuild_from_asr
    rebuild_from_asr(a)


def stage_tts(a):
    sys.path.insert(0, str(ROOT / "tools"))
    from pipeline_state import atomic_write_json, file_fingerprint, guard_network_call, project_lock, record_stage_state
    script, voices = load_json(a.script), load_json(a.voices)
    eng = a.engine
    base = a.work / "tts" / eng
    (base / "cache").mkdir(parents=True, exist_ok=True)
    inputs = {"script":file_fingerprint(a.script), "voices":file_fingerprint(a.voices)}
    lines = select_lines(script, a.lines)
    if getattr(a,'mode',None):
        lines = [l for l in lines if not ps.override_path(a.work,eng,l).exists()]
    empty = [l["id"] for l in lines if not (l.get("tts_text") or l.get("uz"))]
    if empty:
        log(f"tts[{eng}]: OGOHLANTIRISH - matni bo'sh qatorlar o'tkazib yuborildi: {empty}")
        lines = [l for l in lines if l["id"] not in empty]
    todo, manifest = [], {}
    mpath = base / "manifest.json"
    if mpath.exists():
        manifest = load_json(mpath)
    snapshot = manifest.copy()
    all_lines = script["lines"]
    idx_by_id = {str(x["id"]): i for i,x in enumerate(all_lines)}
    use_ctx = eng == "elevenlabs" and voices.get(eng,{}).get("use_context",True)
    queued_hashes = set()
    for l in lines:
        job = ps.final_job(job_for, eng, voices, all_lines, idx_by_id[str(l["id"])])
        h = job_hash(job)
        wav = base / "cache" / f"{h}.wav"
        manifest[str(l["id"])] = {
            "hash": h,
            "wav": _wav_manifest_ref(wav),
            "text": job["text"],
            "slug": line_slug(l),
            "line_uid": l.get("line_uid", ""),
            "voice_id": job.get("voice_id", ""),
            "speed": float(job.get("speed") or 1.0),
            "stability": job.get("stability"),
            "seed": job.get("seed"),
            "el_tags": " ".join(re.findall(r"\[[^\]]+\]",job["text"])),
        }
        previous=snapshot.get(str(l["id"])) or {}
        corrupted=(previous.get("hash")==h and previous.get("wav_fingerprint")
                   and previous["wav_fingerprint"]!=file_fingerprint(wav))
        if (not wav.is_file() or wav.stat().st_size<=44 or corrupted or a.force) and h not in queued_hashes:
            queued_hashes.add(h)
            todo.append({**job, "out": str(wav), "id": str(l["id"])})
    if todo:
        if eng == "elevenlabs":
            from auto_cast import is_retired_voice, retired_voice_reassignment_hint
            el_cfg = voices.get("elevenlabs", {}) if isinstance(voices, dict) else {}
            retired_todo = []
            for j in todo:
                l_obj = next((x for x in lines if str(x.get("id")) == str(j.get("id"))), {})
                spk = str(l_obj.get("speaker") or "")
                vname = str((el_cfg.get(spk) or {}).get("voice_name") or "") if isinstance(el_cfg.get(spk), dict) else ""
                if is_retired_voice(j.get("voice_id", ""), vname):
                    retired_todo.append((str(j.get("id", "?")), spk, str(j.get("voice_id", "")), vname))
            if retired_todo:
                hint = retired_voice_reassignment_hint(retired_todo[0][2], retired_todo[0][3])
                spks = ", ".join(sorted({x[1] for x in retired_todo if x[1]}))
                lids = ", ".join(f"#{x[0]}" for x in retired_todo[:10])
                raise SystemExit(
                    f"RETIRED_VOICE: {hint['message']} "
                    f"Spikerlar: {spks or '?'} | Qatorlar: {lids}"
                )
        if eng in ("elevenlabs", "edge"):
            guard_network_call(eng, allow_paid=bool(a.allow_paid))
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
        y, _ = sf.read(_resolve_manifest_wav(a.work, eng, m["wav"]))
        m["seconds"] = round(len(y) / SR_TTS, 3)
        m["wav_fingerprint"] = file_fingerprint(_resolve_manifest_wav(a.work,eng,m["wav"]))
    with project_lock(a.work):
        if inputs != {"script":file_fingerprint(a.script), "voices":file_fingerprint(a.voices)}:
            raise RuntimeError("Ssenariy yoki ovozlar o‘zgardi. Rejani yangilang.")
        current = load_json(mpath) if mpath.exists() else {}
        for line in lines:
            key = str(line["id"])
            if current.get(key) != snapshot.get(key) and current.get(key) != manifest[key]:
                raise RuntimeError(f"#{key} parallel tahrirlangan")
            current[key] = manifest[key]
        atomic_write_json(mpath, current)
        output_hash = file_fingerprint(mpath)
    record_stage_state(a.work, "tts", inputs=inputs,
                       settings={"engine":eng, "use_context":use_ctx},outputs={"manifest":output_hash})
    if a.tests_dir:  # solishtirish uchun qulay nomlar bilan nusxa
        d = a.tests_dir / eng
        d.mkdir(parents=True, exist_ok=True)
        for l in lines:
            shutil.copy(_resolve_manifest_wav(a.work, eng, manifest[str(l["id"])]["wav"]), d / f"{line_slug(l)}.wav")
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
    # Kino yaqin kadr (Hollywood ADR boom-mic): qattiq radio kompressiyasiz, zich va tiniq (5% qisqa 0.18s xona — exosiz!)
    "cinema_close": (
        "highpass=f=75,equalizer=f=150:t=q:w=0.9:g=1.5,equalizer=f=3600:t=q:w=1.4:g=-1.2,"
        "equalizer=f=6800:t=q:w=1.8:g=-2.2,lowpass=f=12500,"
        "acompressor=threshold=-18dB:ratio=1.5:attack=18:release=160:makeup=1.05",
        0.0,
        {"rt60": 0.18, "predelay_ms": 5, "wet": 0.045, "hp": 240.0, "lp": 3200.0},
    ),
    # Kino xona / o'rta masofa: zich qisqa xona hissi (7%, 0.24s — yoyilib ketmaydi!)
    "cinema_room": (
        "highpass=f=85,equalizer=f=155:t=q:w=0.9:g=0.8,equalizer=f=3400:t=q:w=1.3:g=-1.8,"
        "equalizer=f=6200:t=q:w=1.4:g=-2.8,lowpass=f=10500,"
        "acompressor=threshold=-18dB:ratio=1.4:attack=20:release=180:makeup=1.0",
        0.0,
        {"rt60": 0.24, "predelay_ms": 7, "wet": 0.07, "hp": 220.0, "lp": 2900.0},
    ),
    # Kino uzoq masofa: uzoqdan kelayotgan ovoz EQ + nazoratli qisqa reverb (10%, 0.34s)
    "cinema_far": (
        "highpass=f=130,equalizer=f=2800:t=q:w=1.1:g=-2.2,lowpass=f=6200,"
        "acompressor=threshold=-19dB:ratio=1.3:attack=22:release=180:makeup=1.0",
        0.0,
        {"rt60": 0.34, "predelay_ms": 10, "wet": 0.10, "hp": 240.0, "lp": 2600.0},
    ),
    # Hayol surish / ichki monolog: yumshoq, metalliksiz diffuz stereo studiya reverbi (wet=0.16, rt60=0.70s)
    "thought": (
        "highpass=f=95,equalizer=f=180:t=q:w=1.0:g=2.0,equalizer=f=3000:t=q:w=1.2:g=1.0,"
        "equalizer=f=6800:t=q:w=1.8:g=-2.5,acompressor=threshold=-22dB:ratio=2.4:attack=10:release=110:makeup=1.5",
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


def pan_gains(pan_db=0.0):
    """Equal-power stereo panning (pan_db > 0 = chap, pan_db < 0 = o'ng; 0 = markaz [1.0, 1.0])."""
    p = float(np.clip(pan_db, -4.5, 4.5))
    r = 10.0 ** (p / 20.0)
    gl = float(np.sqrt(2.0 * (r ** 2) / (1.0 + r ** 2)))
    gr = float(np.sqrt(2.0 / (1.0 + r ** 2)))
    return gl, gr


def add_smooth_reverb(y, sr, rt60=0.70, predelay_ms=16, wet=0.16, hp=180.0, lp=3000.0, pan_db=0.0):
    """Haqiqiy 3D STEREO xona reverbi (erta devor aks-sadolari + korrelyatsiyasiz L/R diffuz dum)."""
    from scipy.signal import butter, fftconvolve, sosfilt

    y64 = y.astype(np.float64)
    ir_len = max(int(sr * rt60), int(sr * 0.08))
    t = np.arange(ir_len, dtype=np.float64) / sr
    env = np.exp(-6.9078 * t / max(rt60, 0.08))
    atk = min(int(sr * 0.016), ir_len)
    env[:atk] *= np.linspace(0.0, 1.0, atk)
    sos = butter(2, [hp / (sr / 2), lp / (sr / 2)], btype="bandpass", output="sos")

    # Chap va O'ng kanallar uchun mustaqil xona IR + erta devor akslari (3D kenglik)
    early_taps = (
        [(0.007, 0.24), (0.013, -0.17), (0.021, 0.12)],  # L
        [(0.009, -0.22), (0.016, 0.18), (0.024, -0.11)],  # R
    )
    pre = int(sr * predelay_ms / 1000.0)
    wets = []
    for ch, seed in enumerate((1986, 2025)):
        rng = np.random.default_rng(seed)
        ir = rng.standard_normal(ir_len) * env
        ir = sosfilt(sos, ir)
        ir = ir / (np.sqrt(np.sum(ir ** 2)) + 1e-12)
        # Erta devor aks-sadolarini yumshoq qo'shish (kadr ichidagi real xona hissi)
        er = np.zeros(ir_len, dtype=np.float64)
        for td, amp in early_taps[ch]:
            idx = int(td * sr)
            if idx < ir_len:
                er[idx] += amp
        er = sosfilt(sos, er)
        ir_full = ir * 0.85 + er * 0.30
        ir_full = ir_full / (np.sqrt(np.sum(ir_full ** 2)) + 1e-12)
        ws = fftconvolve(y64, ir_full, mode="full")
        if pre > 0:
            ws = np.concatenate([np.zeros(pre), ws])
        wets.append(ws)

    out_len = max(len(y64), len(wets[0]), len(wets[1]))
    gl, gr = pan_gains(pan_db)
    dry_gain = 1.0 - min(0.45, wet * 0.40)
    out = np.zeros((out_len, 2), dtype=np.float64)
    out[: len(y64), 0] += y64 * dry_gain * gl
    out[: len(y64), 1] += y64 * dry_gain * gr
    out[: len(wets[0]), 0] += wets[0] * wet
    out[: len(wets[1]), 1] += wets[1] * wet

    fade = min(int(sr * 0.03), out_len // 4)
    if fade > 1:
        ramp = np.linspace(1.0, 0.0, fade)[:, None]
        out[-fade:] *= ramp
    return out.astype(np.float32)


def apply_voice_fx(y, sr, fx_mode, tmpdir, tempo=1.0, reverb_wet=None, shout_boost=False, distance_db=0.0, pan_db=0.0):
    """atempo + kino/studiya EQ + masofa akustikasi (distance_db) + 3D stereo xona reverbi."""
    mode = fx_mode or "studio"
    af, tail_s, rev_cfg = VOICE_FX_FILTERS.get(mode, VOICE_FX_FILTERS["studio"])
    chain = []
    if abs(tempo - 1.0) >= 0.005:
        chain.append(f"atempo={tempo:.4f}")
    if af:
        chain.append(af)
    if distance_db > 0.5 and mode.startswith("cinema_"):
        # Uzoqdan gapirganda yaqin-mikrofon bassi kamayadi va yuqori chastotalar havoda yumshaydi
        prox_cut = -min(2.4, distance_db * 0.22)
        air_cut = -min(4.2, distance_db * 0.38)
        chain.append(f"equalizer=f=150:t=q:w=1.0:g={prox_cut:.2f},equalizer=f=3600:t=q:w=0.9:g={air_cut:.2f}")
    if shout_boost:
        # Baqiriq ovozining portlash/musiqa ichidan keskin yorib chiqishi uchun presence kuchaytiruvi
        chain.append("equalizer=f=2200:t=q:w=1.1:g=2.0,equalizer=f=3800:t=q:w=1.2:g=1.4")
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
        if distance_db > 1.5 and mode.startswith("cinema_") and rc["wet"] > 0.001:
            # Uzoq qatorlarda faqat juda yengil +2% masofa hissi (exoga aylanib yoyilib ketmaydi!)
            rc["wet"] = min(0.085, rc["wet"] + min(0.025, (distance_db - 1.5) * 0.003))
        if rc["wet"] > 0.001:
            z = add_smooth_reverb(z, sr, pan_db=pan_db, **rc)
        else:
            gl, gr = pan_gains(pan_db)
            z = np.stack([z * gl, z * gr], axis=1).astype(np.float32)
    else:
        gl, gr = pan_gains(pan_db)
        z = np.stack([z * gl, z * gr], axis=1).astype(np.float32)
    return z, dry_len / sr


def active_rms_db(x, sr, rel=35):
    if getattr(x, "ndim", 1) == 2:
        x = x.mean(1)
    hop = int(sr * 0.02)
    n = len(x) // hop
    if n == 0:
        return -90.0
    r = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    d = db(r)
    act = d > d.max() - rel
    return float(db(np.sqrt((r[act] ** 2).mean())))


def compute_far_bg_attenuation_db(
    *,
    fx_mode: str,
    orig_rel: float,
    base_rel: float,
    eff_dynamics: float,
    is_whisper: bool,
    is_shout: bool,
    is_manual: bool,
    is_foreground_speaker: bool,
    has_loud_context: bool,
    overlaps_loud_foreground: bool,
    max_extra_db: float = 3.0,
) -> float:
    """Asl juda past (`orig_rel <= -9.5 dB`) + uzoq fon (`cinema_far`) replikalarida daraja farqini
    biroz yaxshiroq saqlaydi (qo'shimcha eng ko'pi bilan `max_extra_db`, standart 3.0 dB).
    Yaqin/bosh nutq, baqiriq, shivir va manual qatorlarga HECH QACHON tegmaydi."""
    if (
        fx_mode != "cinema_far"
        or is_whisper
        or is_shout
        or is_manual
        or orig_rel > -9.5
        or is_foreground_speaker
        or not has_loud_context
    ):
        return 0.0
    cap = max(0.0, min(3.0, float(max_extra_db)))
    desired_rel = orig_rel * max(float(eff_dynamics), 0.72)
    extra = max(0.0, float(base_rel) - desired_rel)
    if overlaps_loud_foreground:
        extra = max(extra + 0.8, min(cap, max(0.0, (-orig_rel - 9.0) * 0.6)))
    # Hech qachon asl orig_rel dan chuqurroq yoki cap (3.0 dB) dan ortiq tushirmaymiz
    max_allowed = max(0.0, float(base_rel) - float(orig_rel))
    att = min(cap, extra, max_allowed)
    return -round(att, 2) if att > 0.05 else 0.0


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
    sys.path.insert(0, str(ROOT / "tools"))
    from casting_policy import compute_placed_voice_overlaps
    from delivery_engine import resolve_delivery_plan
    from pipeline_state import file_fingerprint, record_stage_state, verify_manifest_integrity, override_fingerprint
    from reaction_layers import _load_asr_word_spans, extract_layered_reactions
    from scene_mix import (
        apply_whisper_dsp,
        compute_scene_line_mix_plan,
        evaluate_original_reaction_candidate,
    )

    script, voices = load_json(a.script), load_json(a.voices)
    eng = a.engine
    base = a.work / "tts" / eng
    manifest = load_json(base / "manifest.json") if (base / "manifest.json").is_file() else {}
    use_ctx = eng == "elevenlabs" and voices.get("elevenlabs", {}).get("use_context", True)
    integrity = verify_manifest_integrity(
        a.work, script, voices, eng, job_for, job_hash, ROOT, use_context=use_ctx
    )
    if not integrity["ok"] and not getattr(a, "allow_stale_audio", False):
        bad_ids = [x["id"] for x in integrity["stale_lines"][:8]] + [x["id"] for x in integrity["missing_lines"][:8]]
        raise SystemExit(
            f"Manifest yaxlitlik xatosi: {integrity['stale_count']} ta eskirgan, {integrity['missing_count']} ta yetishmagan WAV "
            f"(qatorlar: {bad_ids}). Xavfsiz variantlar: avval eskirgan qatorlarni qayta yarating yoki "
            f"--allow-stale-audio bilan tasdiqlab miks qiling."
        )
    outdir = a.work / "mix" / eng
    outdir.mkdir(parents=True, exist_ok=True)
    bg, _ = sf.read(a.work / "01_separate/no_vocals.wav")
    voc, _ = sf.read(a.work / "01_separate/vocals.wav")
    n = len(bg)
    vmono = voc.mean(1) if voc.ndim == 2 else voc
    dialog = np.zeros((n, 2), dtype=np.float64)
    lines = [l for l in script["lines"] if l.get("tts_text") or l.get("uz")]
    preset_name = getattr(a, "mix_preset", "balanced") or "balanced"
    preset = MIX_PRESETS.get(preset_name, MIX_PRESETS["balanced"])
    eff_dynamics = float(a.dynamics) if getattr(a, "dynamics", None) is not None else float(preset["dynamics"])
    scene_mix_enabled = bool(getattr(a, "scene_mix", True))
    whisper_dsp_enabled = bool(getattr(a, "whisper_dsp", True)) and scene_mix_enabled

    # 1) har qator uchun asl nutq balandligi va stereo joylashuvi — timeline surilganda buzilmasligi uchun orig_start/orig_end ishlatiladi!
    orig_db, orig_pan = {}, {}
    for l in lines:
        os_t = float(l.get("orig_start") if l.get("orig_start") is not None else l["start"])
        oe_t = float(l.get("orig_end") if l.get("orig_end") is not None else l["end"])
        s0, e0 = max(0, int(os_t * SR_MIX)), min(n, int(oe_t * SR_MIX))
        seg = vmono[s0:e0]
        od = active_rms_db(seg, SR_MIX)
        orig_db[l["id"]] = od
        pan = 0.0
        if voc.ndim == 2 and od > -55.0 and (e0 - s0) >= int(0.08 * SR_MIX):
            seg2 = voc[s0:e0]
            lr = float(db(np.sqrt((seg2[:, 0] ** 2).mean() + 1e-12)) - db(np.sqrt((seg2[:, 1] ** 2).mean() + 1e-12)))
            if abs(lr) > 0.8:
                pan = float(np.clip(lr, -4.5, 4.5))
        orig_pan[l["id"]] = pan
    valid_dbs = [v for v in orig_db.values() if v > -65.0]
    med = float(np.median(valid_dbs)) if valid_dbs else a.dialog_db
    base_db = float(np.clip(med + a.dialog_offset_db, -30.0, -15.0)) if getattr(a, "match_orig_level", True) else a.dialog_db
    log(
        f"cinema-mix[{preset_name}]: asl vocals median={med:.1f} dB -> base_dialog={base_db:.1f} dB, "
        f"dynamics={eff_dynamics:.2f}, duck={a.duck_db} dB, "
        f"scene_mix={'on' if scene_mix_enabled else 'off'}, whisper_dsp={'on' if whisper_dsp_enabled else 'off'}"
    )

    # Har bir spikerning umumiy akustik profili (yaqin/bosh nutq spikerini uzoq fon spikeridan ajratish uchun)
    spk_dur: dict[str, float] = {}
    spk_rels: dict[str, list[float]] = {}
    spk_far_cnt: dict[str, int] = {}
    spk_tot_cnt: dict[str, int] = {}
    line_orig_rel: list[float] = []
    for l in lines:
        s_k = str(l["speaker"])
        or_l = (orig_db[l["id"]] - med) if orig_db[l["id"]] > -65.0 else 0.0
        line_orig_rel.append(or_l)
        spk_dur[s_k] = spk_dur.get(s_k, 0.0) + max(0.0, float(l["end"]) - float(l["start"]))
        spk_rels.setdefault(s_k, []).append(or_l)
        spk_tot_cnt[s_k] = spk_tot_cnt.get(s_k, 0) + 1
        if (l.get("fx") or "") == "cinema_far":
            spk_far_cnt[s_k] = spk_far_cnt.get(s_k, 0) + 1
    tot_spk_dur = max(1e-6, sum(spk_dur.values()))
    fg_speakers: set[str] = set()
    far_bg_speakers: set[str] = set()
    for s_k, rel_list in spk_rels.items():
        share = spk_dur.get(s_k, 0.0) / tot_spk_dur
        s_med = float(np.median(rel_list)) if rel_list else 0.0
        f_frac = spk_far_cnt.get(s_k, 0) / max(1, spk_tot_cnt.get(s_k, 1))
        if share >= 0.12 and s_med > -5.5 and f_frac < 0.45:
            fg_speakers.add(s_k)
        if f_frac >= 0.60 and s_med <= -7.5:
            far_bg_speakers.add(s_k)
    fit = []
    last_end_by_speaker = {}
    last_end_by_voice = {}
    last_end_any = 0.0
    eng_vcfg = voices.get(eng, {}) if isinstance(voices, dict) else {}

    def _line_vid(line_obj):
        ov_p = ps.override_path(a.work, eng, line_obj)
        m_obj = manifest.get(str(line_obj["id"])) or {}
        s_k = line_obj["speaker"]
        ov_v = str(((line_obj.get("overrides") or {}).get(eng) or {}).get("voice_id") or "").strip()
        cfg_v = str((eng_vcfg.get(s_k) or {}).get("voice_id") or "").strip()
        man_v = str(m_obj.get("voice_id") or "").strip()
        return (ov_v or cfg_v or s_k) if ov_p.exists() else (man_v or ov_v or cfg_v or s_k)

    line_vids = [_line_vid(lx) for lx in lines]
    for idx, l in enumerate(lines):
        ov = ps.override_path(a.work,eng,l)
        m = manifest.get(str(l["id"])) or {}
        if not m and not ov.exists():
            raise SystemExit(f"{l['id']}-qator: WAV yo‘q")
        src = ov if ov.exists() else _resolve_manifest_wav(a.work, eng, m["wav"])
        y, _ = librosa.load(str(src), sr=SR_MIX, mono=True)
        y = trim_silence(y, SR_MIX)
        d = len(y) / SR_MIX
        spk = l["speaker"]
        vid = line_vids[idx]
        orig_start_l = float(l["start"])
        start = orig_start_l
        prev_same_end = last_end_by_speaker.get(spk, 0.0)
        prev_voice_end = last_end_by_voice.get(vid, 0.0)
        next_any_start = float(lines[idx + 1]["start"]) if idx + 1 < len(lines) else None
        next_same_start = next((float(nl["start"]) for nl in lines[idx + 1:] if nl["speaker"] == spk), None)
        next_same_voice_start = next(
            (float(lines[j]["start"]) for j in range(idx + 1, len(lines)) if line_vids[j] == vid),
            None,
        )
        # Bir xil personaj o'zining oldingi gapi ustidan gapirmasligi uchun 30ms bo'shliq (0.75s gacha xavfsiz surish)
        if prev_same_end > 0.0 and start < prev_same_end + 0.03:
            max_push = orig_start_l + 0.75
            if next_same_start is not None:
                max_push = min(max_push, max(start, next_same_start - 0.35))
            start = min(prev_same_end + 0.03, max_push)
        pushed_by_prev_s = max(0.0, start - orig_start_l)
        self_overlap_s = max(0.0, prev_same_end - start) if prev_same_end > 0.0 else 0.0
        voice_overlap_s = max(0.0, prev_voice_end - start) if prev_voice_end > 0.0 else 0.0
        next_any_is_diff = (idx + 1 < len(lines) and lines[idx + 1]["speaker"] != spk)
        eff_max_end = float(l.get("max_end",l["end"]))
        if next_any_is_diff:
            # Boshqa personaj gapini kesib kirganda 0.45s gacha yumshoq kino ustma-ustligiga ruxsat
            soft_end = float(l.get("max_end",l["end"])) + 0.45
            if next_same_start is not None:
                soft_end = min(soft_end, next_same_start - 0.05)
            eff_max_end = max(eff_max_end, soft_end)
        elif next_same_start is not None:
            # Xuddi shu personajning keyingi gapi bilan to'qnashmaslik uchun qat'iy chegara
            eff_max_end = min(eff_max_end, next_same_start - 0.04)

        # ElevenLabs native speed + FFmpeg atempo ikki karra (1.42x) tezlashib ketmasligi uchun umumiy tezlik cheklovi
        tts_speed = float(m.get("speed") or 1.0) if not ov.exists() else 1.0
        total_cap = max(1.0,float(a.max_tempo))
        eff_max_tempo = max(1.0, min(float(a.max_tempo), round(total_cap / max(tts_speed, 1.0), 3)))


        avail = max(0.30, eff_max_end - start)
        tempo, note = 1.0, "sig'di"
        tail_borrowed_s = 0.0
        if d > avail:
            need = d / avail
            # 1) Xavfsiz oldinga surish: na o'z/bir xil ovozli oldingi gapga, na BOSHQA ovozli oldingi gapga
            #    yangi kesishuv yaratmasin (max_pre <= 0.25 bo'lsa ham faqat haqiqiy bo'sh joy ishlatiladi!).
            floor_sv = max(prev_same_end, prev_voice_end) + 0.04 if max(prev_same_end, prev_voice_end) > 0.0 else 0.0
            floor_any = (last_end_any + 0.04) if last_end_any > 0.0 else 0.0
            safe_floor = max(floor_sv, floor_any)
            need_extra = (d / eff_max_tempo - avail + 0.02) if need > eff_max_tempo else 0.0
            if need_extra > 0.0:
                free_pre_room = max(0.0, start - safe_floor)
                max_pre = 0.40 if free_pre_room > 0.25 else 0.25
                shift = min(max_pre, free_pre_room, need_extra)
                start = max(0.0, start - max(0.0, shift))
                avail = max(0.30, eff_max_end - start)
            # 2) Agar hali ham sig'masa va keyingi gapdan oldin haqiqiy bo'sh sukut bo'lsa,
            #    chegaralangan (+0.35s gacha) bo'sh vaqtdan foydalanamiz (yangi to'qnashuv, kesish va ortiqcha tezlatish yo'q!)
            if d / eff_max_tempo > avail:
                free_tail_ceil = n / float(SR_MIX)
                if next_any_start is not None:
                    free_tail_ceil = min(free_tail_ceil, next_any_start - 0.06)
                if next_same_start is not None:
                    free_tail_ceil = min(free_tail_ceil, next_same_start - 0.05)
                if next_same_voice_start is not None:
                    free_tail_ceil = min(free_tail_ceil, next_same_voice_start - 0.05)
                tail_room = max(0.0, free_tail_ceil - eff_max_end)
                tail_borrowed_s = min(0.35, tail_room, max(0.0, d / eff_max_tempo - avail + 0.02))
                if tail_borrowed_s > 0.005:
                    eff_max_end += tail_borrowed_s
                    avail = max(0.30, eff_max_end - start)
            raw_need = d / avail if d > avail else 1.0
            if raw_need <= eff_max_tempo:
                tempo, note = raw_need, "atempo"
            else:
                tempo, note = eff_max_tempo, "SIG'MADI"
        # 1.5) bitta FFmpeg chaqiruvida atempo + kino EQ + nazoratli masofa akustikasi + 3D stereo xona reverbi
        fx_mode = l.get("fx") or ("studio" if getattr(a, "studio_fx", True) else "none")
        if not getattr(a, "studio_fx", True) and not l.get("fx"):
            fx_mode = "none"
        orig_rel = (orig_db[l["id"]] - med) if orig_db[l["id"]] > -65.0 else 0.0
        from voice_direction import directed
        dplan = directed(l,eng_vcfg.get(spk,{}) or {},eng_vcfg) if eng=="elevenlabs" else resolve_delivery_plan(l)
        shout = bool(dplan["shout_boost"]) and orig_rel >= -1.5
        whisper = bool(dplan["is_whisper"])
        distance_db = max(0.0, -(orig_rel + float(preset["distance_offset_db"]))) * float(preset["distance_scale"])
        pan_db = orig_pan.get(l["id"], 0.0)
        y, d2 = apply_voice_fx(
            y, SR_MIX, fx_mode, outdir,
            tempo=tempo, reverb_wet=l.get("reverb_wet"),
            shout_boost=shout, distance_db=distance_db, pan_db=pan_db,
        )
        # 2) balandlik: Balanced Cinema (yoki tanlangan preset) chegarasida nazoratli dinamika (oddiy gap -13 dB ga tushib ketmaydi!)
        min_g = float(preset["whisper_min_gain_db"] if whisper else preset["min_gain_db"])
        max_g = float(preset["max_gain_db"])
        base_rel = float(np.clip(orig_rel * eff_dynamics, min_g, max_g))
        # Asl juda past + uzoq fon (`cinema_far`) replikalarida daraja farqini biroz yaxshiroq saqlash (max -3.0 dB);
        # yaqin/bosh nutq, baqiriq, shivir va manual qatorlarga HECH QACHON tegmaydi.
        is_manual_line = bool(
            ov.exists()
            or l.get("manual_delivery_override")
            or bool((l.get("delivery_plan") or {}).get("manual_override"))
            or l.get("locked")
            or l.get("manual_fx")
            or l.get("manual_gain_db") is not None
            or l.get("gain_db") is not None
            or l.get("gain_rel_db") is not None
            or bool((l.get("overrides") or {}).get(eng))
        )
        ov_loud_fg = False
        near_loud_fg = False
        if fx_mode == "cinema_far" and orig_rel <= -9.5 and not whisper and not shout and not is_manual_line:
            p_end_cur = start + d2
            for j, o_l in enumerate(lines):
                if j == idx or str(o_l["speaker"]) == spk:
                    continue
                o_rel = line_orig_rel[j]
                if o_rel < orig_rel + 6.0 or o_rel < -4.5:
                    continue
                ost, oen = float(o_l["start"]), float(o_l["end"])
                if oen >= orig_start_l - 2.5 and ost <= float(l["end"]) + 2.5:
                    near_loud_fg = True
                opl_s = float(o_l.get("placed_start", ost))
                opl_e = float(o_l.get("placed_end", oen))
                if min(float(l["end"]), oen) > max(orig_start_l, ost) - 0.15 or min(p_end_cur, opl_e) > max(start, opl_s):
                    ov_loud_fg = True
        _tags_s = str((l.get("emotion") or {}).get("el_tags") or "")
        _is_whisper_line = bool(
            whisper
            or (l.get("delivery_plan") or {}).get("delivery_style") == "whisper"
            or re.search(r"\[\s*whispers?\s*\]", _tags_s, flags=re.I)
        )
        _is_shout_line = bool(
            shout
            or dplan.get("shout_boost")
            or dplan.get("delivery_style") == "shouting"
            or (l.get("delivery_plan") or {}).get("delivery_style") == "shouting"
            or re.search(r"\[\s*(?:shouting|screaming|yelling|roaring)\s*\]", _tags_s, flags=re.I)
        )
        far_bg_extra_db = compute_far_bg_attenuation_db(
            fx_mode=fx_mode,
            orig_rel=orig_rel,
            base_rel=base_rel,
            eff_dynamics=eff_dynamics,
            is_whisper=_is_whisper_line,
            is_shout=_is_shout_line,
            is_manual=is_manual_line,
            is_foreground_speaker=(spk in fg_speakers),
            has_loud_context=bool(ov_loud_fg or near_loud_fg or spk in far_bg_speakers),
            overlaps_loud_foreground=ov_loud_fg,
            max_extra_db=3.0,
        )
        mix_plan = None
        scene_mix_extra_db = 0.0
        muted = False
        whisper_dsp_rep = {"applied": False, "reason": "scene_mix_off"}
        if scene_mix_enabled:
            mix_plan = compute_scene_line_mix_plan(
                lines,
                idx,
                orig_rel_db=orig_rel,
                base_rel_db=base_rel,
                existing_extra_db=far_bg_extra_db,
                fx_mode=fx_mode,
                adaptive=True,
                has_override_wav=ov.exists(),
                engine=eng,
                audio_features=(l.get("delivery_plan") or {}).get("features"),
                delivery_plan=dplan,
            )
            scene_mix_extra_db = float(mix_plan["extra_gain_db"])
            rel = float(mix_plan["effective_rel_db"])
            muted = bool(mix_plan["mute"])
            if muted:
                target = -99.0
                y = np.zeros_like(y)
                whisper_dsp_rep = {"applied": False, "reason": "manual_mute"}
            else:
                if whisper_dsp_enabled and mix_plan["apply_whisper_dsp"]:
                    y, whisper_dsp_rep = apply_whisper_dsp(
                        y,
                        SR_MIX,
                        enabled=True,
                        is_labeled_whisper=True,
                        preserve_level=True,
                        protect_voiced=True,
                    )
                else:
                    whisper_dsp_rep = {"applied": False, "reason": "not_whisper_or_disabled"}
                if mix_plan.get("manual_gain_db") is not None:
                    target = float(mix_plan["manual_gain_db"])
                    rel = round(target - base_db, 2)
                else:
                    target = base_db + rel + (float(preset["shout_gain_db"]) if shout else 0.0)
                cur_y_db = active_rms_db(y, SR_MIX)
                if cur_y_db > -80.0:
                    y = y * 10 ** ((target - cur_y_db) / 20)
        else:
            rel = base_rel + far_bg_extra_db
            target = base_db + rel + (float(preset["shout_gain_db"]) if shout else 0.0)
            y = y * 10 ** ((target - active_rms_db(y, SR_MIX)) / 20)
        f = min(int(0.01 * SR_MIX), len(y) // 4)
        if f > 1 and not muted:
            ramp = np.linspace(0, 1, f)[:, None]
            y[:f] *= ramp; y[-f:] *= ramp[::-1]
        s0 = max(0, int(round(start * SR_MIX)))
        e0 = min(n, s0 + len(y))
        if e0 > s0 and not muted:
            dialog[s0:e0] += y[: e0 - s0]
        l["placed_start"], l["placed_end"] = start, start + d2
        last_end_by_speaker[spk] = start + d2
        last_end_by_voice[vid] = max(last_end_by_voice.get(vid, 0.0), start + d2)
        last_end_any = max(last_end_any, start + d2)
        raw_overrun_s = max(0.0, start + d2 - eff_max_end)
        if note == "SIG'MADI":
            if raw_overrun_s <= 0.02 + 1e-9:
                ov_cat = "tiny_20ms"
            elif pushed_by_prev_s > 0.02:
                ov_cat = "pushed_by_prev"
            else:
                ov_cat = "real_overrun"
        else:
            ov_cat = "none"
        fit_row = {"id": l["id"], "speaker": spk, "voice_id": vid, "tts_s": round(d, 2), "window_s": round(l["end"] - l["start"], 2),
                   "avail_s": round(eff_max_end - l["start"], 2), "start_shift_s": round(l["start"] - start, 2),
                   "pushed_by_prev_s": round(pushed_by_prev_s, 3), "tail_borrowed_s": round(tail_borrowed_s, 3),
                   "tts_speed": round(tts_speed, 2), "atempo": round(tempo, 3),
                   "total_speed": round(tts_speed * tempo, 3), "self_overlap_s": round(self_overlap_s, 2),
                   "voice_overlap_s": round(voice_overlap_s, 2),
                   "placed": [round(start, 2), round(start + d2, 2)],
                   "overrun_s": round(raw_overrun_s, 3), "overrun_category": ov_cat, "status": note,
                   "orig_rel_db": round(orig_rel, 1), "gain_rel_db": round(rel, 2),
                   "far_bg_extra_db": round(far_bg_extra_db, 2),
                   "scene_mix_extra_db": round(scene_mix_extra_db, 2),
                   "target_db": round(target, 2),
                   "pan_db": round(pan_db, 2), "distance_db": round(distance_db, 1),
                   "fx": fx_mode, "source": "override" if ov.exists() else "tts"}
        if mix_plan is not None:
            fit_row.update({
                "scene_role": mix_plan["role"],
                "role_confidence": mix_plan["role_confidence"],
                "avoided_double_lower": bool(mix_plan["avoided_double_lower"]),
                "whisper_classification": mix_plan["whisper_classification"],
                "whisper_dsp_applied": bool(whisper_dsp_rep.get("applied", False)),
                "whisper_needs_review": bool(mix_plan["whisper_needs_review"]),
                "muted": muted,
            })
        fit.append(fit_row)
    # 3) Qatlamli va oynali reaksiya saqlash (haqiqiy fit.placed + dialog aktivligi bilan dinamik crowd duck)
    reactions_report = []
    if a.keep_nonverbal and getattr(a, "auto_keep_reactions", True):
        nv, reactions_report = extract_layered_reactions(
            voc=voc, bg=bg, sr=SR_MIX, lines=lines,
            manual_nonverbal=script.get("nonverbal", []),
            work_dir=a.work,
            nonverbal_db=float(a.nonverbal_db),
            fit_lines=fit,
            dialog=dialog,
            dialog_base_db=base_db,
            dynamic_crowd_duck=bool(getattr(a, "dynamic_crowd_duck", True)),
        )
        kept_n = sum(1 for r in reactions_report if r.get("decision") in ("kept", "ducked"))
        rev_n = sum(1 for r in reactions_report if r.get("decision") == "needs_review")
        log(f"layered-reactions: {kept_n} ta saqlandi/pasaytirildi, {rev_n} ta ko'rib chiqishga chiqarildi (jami {len(reactions_report)} nomzod)")
    else:
        nv = np.zeros_like(bg)
    reaction_bleed_summary = {"checked": 0, "lexical_bleed_flagged": 0, "needs_review": 0}
    if scene_mix_enabled and reactions_report:
        has_asr_file = (a.work / "02_asr" / "scribe.json").is_file()
        asr_words_opt, asr_events_opt = _load_asr_word_spans(a.work) if has_asr_file else (None, [])
        for rc in reactions_report:
            ev = evaluate_original_reaction_candidate(rc, asr_words=asr_words_opt, asr_events=asr_events_opt)
            rc["lexical_bleed_risk"] = bool(ev["lexical_bleed_risk"])
            rc["bleed_words"] = ev["bleed_words"]
            rc["scene_mix_reaction_decision"] = ev["decision"]
            rc["scene_mix_reaction_reason"] = ev["reason"]
            if ev["lexical_bleed_risk"] and rc.get("decision") in ("kept", "ducked") and rc.get("kind") != "manual_nonverbal":
                rc["needs_review"] = True
        reaction_bleed_summary = {
            "checked": len(reactions_report),
            "lexical_bleed_flagged": sum(1 for r in reactions_report if r.get("lexical_bleed_risk")),
            "needs_review": sum(1 for r in reactions_report if r.get("needs_review") or r.get("decision") == "needs_review"),
        }
    save_json(outdir / "reactions_report.json", {
        "engine": eng,
        "scene_mix": scene_mix_enabled,
        "reaction_bleed_summary": reaction_bleed_summary,
        "candidates": reactions_report,
    })
    # 4) ducking: kinodagi kabi yumshoq proporsional fon pasaytirish (shivirga deyarli tegmaydi, baland nutqda ~2 dB)
    env = np.abs(dialog).max(axis=1)
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    env = uniform_filter1d(maximum_filter1d(env, int(0.05 * SR_MIX)), int(0.15 * SR_MIX))
    act = np.clip((db(env) - (base_db - 22.0)) / 18.0, 0.0, 1.0)
    act = uniform_filter1d(maximum_filter1d(act, int(0.18 * SR_MIX)), int(0.14 * SR_MIX))  # yumshoq kirish/chiqish
    duck = 10 ** (-a.duck_db * act / 20)
    mix = bg * duck[:, None] + dialog + nv
    # 5) -16 LUFS + limiter (3 marta takrorlab aniqlaymiz)
    meter = pyln.Meter(SR_MIX)
    for _ in range(3):
        lufs = meter.integrated_loudness(mix)
        if not np.isfinite(lufs):
            break
        mix = soft_limiter(mix * 10 ** ((a.lufs - lufs) / 20), SR_MIX)
    lufs = meter.integrated_loudness(mix)
    wav = outdir / "mix.wav"
    sf.write(wav, mix, SR_MIX, subtype="PCM_24")
    sf.write(outdir / "dialog_stem.wav", dialog, SR_MIX, subtype="PCM_24")
    # Haqiqiy yakuniy `fit.placed` intervallari bo'yicha barcha >0.02s kesishuvlar (miks audiosiga tegmaydi!)
    voice_ov = compute_placed_voice_overlaps(
        fit, eng_vcfg, threshold_s=0.02, script_lines=lines, manifest=manifest, engine=eng,
    )
    for r in fit:
        row_ov = voice_ov["per_line"].get(str(r["id"]))
        r["self_overlap_s"] = row_ov["self_overlap_s"] if row_ov else 0.0
        r["cross_voice_overlap_s"] = row_ov["cross_voice_overlap_s"] if row_ov else 0.0
        r["voice_overlap_s"] = row_ov["voice_overlap_s"] if row_ov else 0.0
        r["overlap_pairs"] = row_ov["overlap_pairs"] if row_ov else []
    voice_ov_summary = {
        "threshold_s": voice_ov["threshold_s"],
        "total_pairs": voice_ov["total_pairs"],
        "self_pairs": voice_ov["self_pairs"],
        "cross_pairs": voice_ov["cross_pairs"],
        "pairs": voice_ov["pairs"],
    }
    overrun_breakdown = {
        "total_sigmadi": sum(1 for r in fit if r["status"] == "SIG'MADI"),
        "zero_or_20ms": [r["id"] for r in fit if r["status"] == "SIG'MADI" and r.get("overrun_category") == "tiny_20ms"],
        "real_overrun": [r["id"] for r in fit if r["status"] == "SIG'MADI" and r.get("overrun_category") == "real_overrun"],
        "pushed_by_prev": [r["id"] for r in fit if r["status"] == "SIG'MADI" and r.get("overrun_category") == "pushed_by_prev"],
    }
    scene_mix_summary = {
        "enabled": scene_mix_enabled,
        "whisper_dsp_enabled": whisper_dsp_enabled,
        "incidental_crowd_lowered": sum(1 for r in fit if float(r.get("scene_mix_extra_db") or 0.0) < -0.05 and r.get("scene_role") == "incidental_crowd"),
        "double_lower_avoided": sum(1 for r in fit if r.get("avoided_double_lower")),
        "whisper_dsp_lines": sum(1 for r in fit if r.get("whisper_dsp_applied")),
        "whisper_review_lines": sum(1 for r in fit if r.get("whisper_needs_review")),
    }
    save_json(outdir / "fit.json", {"engine": eng, "mix_preset": preset_name, "dynamics": round(eff_dynamics, 2),
                                    "lufs": round(lufs, 2), "dialog_db": round(base_db, 2),
                                    "orig_vocals_med_db": round(med, 2), "duck_db": a.duck_db,
                                    "scene_mix": scene_mix_summary,
                                    "overrun_breakdown": overrun_breakdown,
                                    "voice_overlaps": voice_ov_summary, "lines": fit})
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
    record_stage_state(
        a.work, "mix",
        inputs={"manifest": file_fingerprint(base / "manifest.json"), "script": file_fingerprint(a.script),
                "overrides":override_fingerprint(a.work,eng),
                "voices":file_fingerprint(a.voices),"reactions":file_fingerprint(a.work/"reaction_edits.json"),
                "vocals":file_fingerprint(a.work/"01_separate/vocals.wav"),
                "background":file_fingerprint(a.work/"01_separate/no_vocals.wav")},
        settings={"preset": preset_name, "dynamics": round(eff_dynamics, 2), "duck_db": a.duck_db, "lufs": a.lufs, "max_tempo":a.max_tempo, "keep_nonverbal":a.keep_nonverbal, "dynamic_crowd_duck":bool(getattr(a, "dynamic_crowd_duck", True)), "scene_mix": scene_mix_enabled, "whisper_dsp": whisper_dsp_enabled, "studio_fx":a.studio_fx},
        outputs={"mix_wav": file_fingerprint(wav), "fit_json": file_fingerprint(outdir / "fit.json")},
    )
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
    if ds.ndim == 2:
        ds = ds.mean(1)
    hop = int(sr * 0.005)
    e = db(np.sqrt(np.convolve(ds ** 2, np.ones(hop) / hop, "same")))
    errs, prev_end = [], 0.0
    for r in fit["lines"]:
        # Agar boshqa personaj ustma-ust tushgan bo'lsa, oynani placed[0] atrofiga olamiz
        s_sec = max(0.0, r["placed"][0] - 0.15) if prev_end > r["placed"][0] else max(0.0, r["placed"][0] - 0.2, prev_end + 0.02)
        s = int(s_sec * sr)
        prev_end = max(prev_end, r["placed"][1])
        w = e[s: s + int(0.6 * sr)]
        on = np.argmax(w > w.max() - 30) / sr + s / sr if len(w) else None
        errs.append(abs(on - r["placed"][0]) if on is not None else None)
    sys.path.insert(0, str(ROOT / "tools"))
    from casting_policy import compute_placed_voice_overlaps
    v_ov = fit.get("voice_overlaps")
    if not isinstance(v_ov, dict) or "pairs" not in v_ov:
        eng_vcfg = load_json(a.voices).get(a.engine, {}) if a.voices.is_file() else {}
        sc_lines = load_json(a.script).get("lines", []) if a.script.is_file() else []
        man_p = a.work / "tts" / a.engine / "manifest.json"
        man_data = load_json(man_p) if man_p.is_file() else {}
        comp = compute_placed_voice_overlaps(
            fit.get("lines", []), eng_vcfg, threshold_s=0.02, script_lines=sc_lines, manifest=man_data, engine=a.engine,
        )
        v_ov = {k: comp[k] for k in ("threshold_s", "total_pairs", "self_pairs", "cross_pairs", "pairs")}
    rep = {"file": str(out_mp4), "video_streams": len(v), "audio_streams": len(au),
           "audio_codec": au[0]["codec_name"] if au else None, "audio_lang": au[0].get("tags", {}).get("language") if au else None,
           "duration_out": float(pr["format"]["duration"]), "duration_src": float(src["format"]["duration"]),
           "video_dur_out": float(v[0]["duration"]), "video_dur_src": float(src_v["duration"]),
           "audio_dur_out": float(au[0]["duration"]) if au else None,
           "audio_start": float(au[0].get("start_time", 0)) if au else None,
           "video_bitexact_copy": same_video,
           "lufs_pyloudnorm": round(lufs, 2), "lufs_ffmpeg": float(ff_i), "true_peak_ffmpeg_dbfs": float(ff_tp),
           "sample_peak_dbfs": round(tp, 2),
           "line_onset_error_ms_max": round(1000 * max((x for x in errs if x is not None),default=0), 1),
           "lines_overrun": [r["id"] for r in fit["lines"] if r["status"] == "SIG'MADI"],
           "overrun_breakdown": fit.get("overrun_breakdown") or {
               "total_sigmadi": sum(1 for r in fit["lines"] if r["status"] == "SIG'MADI"),
               "zero_or_20ms": [r["id"] for r in fit["lines"] if r["status"] == "SIG'MADI" and float(r.get("overrun_s") or 0) <= 0.02 + 1e-9],
               "pushed_by_prev": [r["id"] for r in fit["lines"] if r["status"] == "SIG'MADI" and float(r.get("overrun_s") or 0) > 0.02 + 1e-9 and (float(r.get("pushed_by_prev_s") or 0) > 0.02 or float(r.get("start_shift_s") or 0) < -0.02)],
               "real_overrun": [r["id"] for r in fit["lines"] if r["status"] == "SIG'MADI" and float(r.get("overrun_s") or 0) > 0.02 + 1e-9 and not (float(r.get("pushed_by_prev_s") or 0) > 0.02 or float(r.get("start_shift_s") or 0) < -0.02)],
           },
           "lines_self_overlap": [r["id"] for r in fit["lines"] if float(r.get("self_overlap_s") or 0) > 0.02 + 1e-9],
           "voice_overlaps_total": int(v_ov.get("total_pairs", 0)),
           "voice_overlaps_self": int(v_ov.get("self_pairs", 0)),
           "voice_overlaps_cross": int(v_ov.get("cross_pairs", 0)),
           "voice_overlap_pairs": v_ov.get("pairs", []),
           "max_atempo": max((r["atempo"] for r in fit["lines"]),default=1),
           "max_total_speed": max((float(r.get("total_speed") or r["atempo"]) for r in fit["lines"]),default=1)}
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


STAGES = ["separate", "asr", "script", "tts", "mix", "check", "reanalyze"]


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
    ap.add_argument("--dialog-db", type=float, default=-20.0, help="--no-match-orig-level bo'lganda qattiq qator balandligi (RMS dBFS)")
    ap.add_argument("--match-orig-level", action=argparse.BooleanOptionalAction, default=True,
                    help="dialog balandligini asl vocals.wav medianasiga avtomatik moslash (kino singishi uchun)")
    ap.add_argument("--dialog-offset-db", type=float, default=1.5,
                    help="asl vocals.wav darajasiga nisbatan dublyaj aniqligi qo'shimchasi (dB)")
    ap.add_argument("--mix-preset", choices=["balanced", "cinema", "mobile"], default="balanced",
                    help="miks dinamika rejimi: balanced (standart, tiniq), cinema (keng dinamika), mobile (YouTube/telefon)")
    ap.add_argument("--dynamics", type=float, default=None, help="asl nutq dinamikasini qancha kuch bilan takrorlash (0..1; bo'sh bo'lsa presetdan olinadi)")
    ap.add_argument("--duck-db", type=float, default=2.0)
    ap.add_argument("--lufs", type=float, default=-16.0)
    ap.add_argument("--keep-nonverbal", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--auto-keep-reactions", action=argparse.BooleanOptionalAction, default=True,
                    help="dialog oralig'idagi qisqa hissiyot/nafas/kulgi tovushlarini vocals.wav dan avtomatik saqlash")
    ap.add_argument("--dynamic-crowd-duck", action=argparse.BooleanOptionalAction, default=True,
                    help="avtomatik olomon (possible_crowd) qatlamini haqiqiy dialog ostida dinamik pasaytirish (--no-dynamic-crowd-duck bilan o'chiriladi)")
    ap.add_argument("--scene-mix", action=argparse.BooleanOptionalAction, default=True,
                    help="scene_mix konservativ rol/olomon pasaytirishi, pichirlash DSP va reaksiya leksik-bleed tekshiruvi (--no-scene-mix bilan o'chiriladi)")
    ap.add_argument("--whisper-dsp", action=argparse.BooleanOptionalAction, default=True,
                    help="tasdiqlangan pichirlash (whisper) qatorlari uchun silliq voiced-protected DSP (--no-whisper-dsp bilan o'chiriladi)")
    ap.add_argument("--studio-fx", action=argparse.BooleanOptionalAction, default=True,
                    help="studinniy yopiq EQ/kompressor va script.json dagi fx (thought/video/pa) effektlarini qo'llash")
    ap.add_argument("--nonverbal-db", type=float, default=0.0)
    ap.add_argument("--mode", choices=["mix_only", "voice_swap", "reanalyze_from_asr", "full_fresh"], default=None,
                    help="Umumiy rejalashtiruvchi rejimi (mix_only hech qachon TTS/tarjima chaqirmaydi)")
    ap.add_argument("--plan-only", action="store_true", help="Dry-run: fayllarni o'zgartirmasdan bajarish rejasini JSON chiqarish")
    ap.add_argument("--offline", action="store_true", help="100% oflayn rejim (DUB_OFFLINE=1, barcha tashqi API bloklanadi)")
    ap.add_argument("--allow-stale-audio", action="store_true", help="Manifest eskirgan bo'lsa ham qo'lda tasdiqlab miks qilish")
    a = ap.parse_args()
    if a.offline:
        os.environ["DUB_OFFLINE"] = "1"
    a.work = a.work.resolve(); a.video = a.video.resolve()
    if ps.is_offline_mode():
        ps.activate_offline()
    if a.mode and any(k=="--stages" or k.startswith("--stages=") for k in sys.argv[1:]):
        ap.error("--mode va --stages birga ishlatilmaydi")
    if a.mode and a.lines:
        ap.error("Tanlangan qatorlar uchun --stages tts --lines ishlating. --mode butun loyihaga tegishli.")
    if a.mode and a.engine=="elevenlabs_dubbing":
        ap.error("To‘liq bulutli dublyaj bu rejimlarda ishlamaydi")
    if a.mode or a.plan_only:
        for attr,filename in (("script","script.json"),("voices","voices.json")):
            if not any(k=="--"+attr or k.startswith("--"+attr+"=") for k in sys.argv[1:]):
                setattr(a,attr,a.work/filename)
        if a.mode=="full_fresh" and not a.plan_only and any((a.work/k).exists() for k in
            ("01_separate","02_asr","tts","script.json")):
            ap.error("To‘liq tahlil uchun yangi --work kerak")
        if a.mode=="full_fresh" and not a.plan_only and a.script.exists():
            ap.error("Mavjud script ustiga yozilmaydi")
        if a.mode=="full_fresh" and not a.plan_only:
            a.force=True
        settings={"preset":a.mix_preset,"duck_db":a.duck_db,"lufs":a.lufs,
                  "max_tempo":a.max_tempo,"keep_nonverbal":a.keep_nonverbal,"dynamic_crowd_duck":bool(a.dynamic_crowd_duck),"scene_mix":bool(a.scene_mix),"whisper_dsp":bool(a.whisper_dsp),"studio_fx":a.studio_fx}
        plan = ps.plan_pipeline_run(a.work,a.mode or "mix_only",a.engine,job_for,job_hash,ROOT,
                 {"script":a.script,"voices":a.voices,"settings":{"mix":settings}})
        if a.plan_only:
            print(json.dumps(plan,ensure_ascii=False,indent=2))
            return
        if not a.video.is_file():
            ap.error("Asl video topilmadi")
        if a.mode!="full_fresh":
            for path in [a.script,a.voices,a.work/"01_separate/vocals.wav",a.work/"01_separate/no_vocals.wav"]:
                if not path.is_file():
                    ap.error(f"Kerakli manba topilmadi: {path}")
        if a.mode=="voice_swap":
            a.lines=",".join(row["id"] for row in plan["affected_lines"])
            a.force=False
        a.stages=",".join(plan["will_run"])
    if a.engine == "elevenlabs_dubbing":
        ps.guard_network_call("elevenlabs",a.allow_paid)
        log("== elevenlabs_dubbing: to'liq klonli video dublyaj boshlandi")
        stage_elevenlabs_dubbing(a)
        log(f"Dublyaj yakunlandi: {a.out_dir / 'dub_elevenlabs_cloned.mp4'}")
        return
    stages = STAGES[:-1] if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"noma'lum bosqich: {s}")
    for s in stages:
        log(f"== {s}")
        if s=="tts" and a.mode in ("full_fresh","reanalyze_from_asr"):
            lines=load_json(a.script)["lines"]
            if (not a.voices.exists() or not lines or any(
                    x.get("needs_review") or not (x.get("tts_text") or x.get("uz")) for x in lines)):
                raise SystemExit("Reja to‘xtatildi. Tarjima, ovozlar va belgilangan qatorlarni tekshiring.")
        globals()[f"stage_{s}"](a)
        if s=="tts" and a.engine=="elevenlabs" and (a.work/"01_separate/vocals.wav").is_file() and (a.work/"tts/elevenlabs/manifest.json").is_file():
            from director import analyze
            result=analyze(a.work,a.video,a.script,a.voices)
            log(f"Ijro nazorati: {result['summary']['wav']} WAV, qayta sintez avtomatik bajarilmaydi.")
        if s in ("script", "tts") and a.stages == "all" and not a.no_pause:
            log(f"TO'XTADIM: {s} natijasini tekshiring/tahrirlang, keyin "
                f"--stages {','.join(stages[stages.index(s) + 1:])} bilan davom eting (yoki --no-pause).")
            return


if __name__ == "__main__":
    main()
