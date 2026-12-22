#!/usr/bin/env python3
"""UzDub Studio — Async Web Dubbing Studio & Batch Queue Server (aiohttp).

Ishga tushirish:
    ./envs/core/bin/python studio/server.py --port 8765
Brauzerda ochish:
    http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import array
import asyncio
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
STUDIO_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "work"
OUTPUT_DIR = ROOT / "output"
INPUT_DIR = ROOT / "input"
ALIASES_FILE = ROOT / "pronunciation_aliases.json"
PYTHON_BIN = str(ROOT / "envs/core/bin/python")
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE_BIN = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"


def load_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '/usr/bin:/bin')}"
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


ENV = load_env()


def safe_pid(rel_path: str) -> str:
    return rel_path.replace("/", "__")


def discover_projects() -> dict[str, dict[str, Any]]:
    """work/ ichidagi barcha script.json li loyihalarni avtomatik topadi."""
    found: dict[str, dict[str, Any]] = {}
    if not WORK_DIR.exists():
        return found

    for sp in sorted(WORK_DIR.rglob("script.json")):
        wdir = sp.parent
        rel = str(wdir.relative_to(WORK_DIR))
        if rel.startswith("pipeline_test") or rel.startswith("tts_smoke"):
            continue
        pid = safe_pid(rel)
        # Mos voices.json ni topish (loyiha papkasida, ota papkada yoki root'da)
        vpath = next(
            (c for c in (wdir / "voices.json", wdir.parent / "voices.json", ROOT / "voices.json") if c.exists()),
            ROOT / "voices.json",
        )
        # Mos output papkasini topish
        out_candidates = [
            OUTPUT_DIR / rel,
            OUTPUT_DIR / rel.replace("/", "_"),
            OUTPUT_DIR / "demonslayer_climax" if rel == "ep_demonslayer/climax" else OUTPUT_DIR / pid,
            OUTPUT_DIR / "demonslayer_climax_phonetic" if rel == "ep_demonslayer/climax_phonetic" else OUTPUT_DIR / pid,
            OUTPUT_DIR / "demonslayer_climax_ipa" if rel == "ep_demonslayer/climax_ipa" else OUTPUT_DIR / pid,
        ]
        odir = next((c for c in out_candidates if (c / "dub_elevenlabs.mp4").exists()), OUTPUT_DIR / pid)

        try:
            script = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue

        # Asl video yo'lini topish
        src_str = script.get("meta", {}).get("source", "")
        src_path = Path(src_str)
        if not src_path.is_absolute():
            src_path = ROOT / src_str
        if not src_path.exists() and (wdir / "source.mp4").exists():
            src_path = wdir / "source.mp4"

        dub_mp4 = odir / "dub_elevenlabs.mp4"
        qa_path = wdir / "qa_report.json"
        qa_issues = 0
        if qa_path.exists():
            try:
                qa_issues = len(json.loads(qa_path.read_text(encoding="utf-8")).get("stt_issues", []))
            except Exception:
                pass

        fit_path = wdir / "mix/elevenlabs/fit.json"
        overruns = 0
        if fit_path.exists():
            try:
                fit = json.loads(fit_path.read_text(encoding="utf-8"))
                overruns = sum(1 for r in fit.get("lines", []) if r.get("status") == "SIG'MADI")
            except Exception:
                pass

        found[pid] = {
            "id": pid,
            "name": script.get("meta", {}).get("title") or rel,
            "rel": rel,
            "work_dir": wdir,
            "script_path": sp,
            "voices_path": vpath,
            "out_dir": odir,
            "orig_video": src_path if src_path.exists() else None,
            "dub_video": dub_mp4 if dub_mp4.exists() else None,
            "srt_path": odir / "dub_elevenlabs.srt",
            "duration": script.get("meta", {}).get("duration", 0),
            "line_count": len(script.get("lines", [])),
            "nonverbal_count": len(script.get("nonverbal", [])),
            "qa_issues": qa_issues,
            "overruns": overruns,
            "has_dub": dub_mp4.exists(),
            "has_vocals": (wdir / "01_separate/vocals.wav").exists(),
        }
    return found


# ==================== LIVE SSE & BATCH QUEUE ====================
SSE_SUBSCRIBERS: set[asyncio.Queue] = set()
BATCH_JOBS: dict[str, dict[str, Any]] = {}
DEMUCS_SEM = asyncio.Semaphore(1)   # M1 8GB RAM himoyasi (Cloud GPU'da 8-20 qilinadi)
API_SEM = asyncio.Semaphore(3)      # ElevenLabs Starter parallel limiti


def broadcast(event: str, data: dict[str, Any]) -> None:
    payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    dead = []
    for q in SSE_SUBSCRIBERS:
        try:
            q.put_nowait(payload)
        except Exception:
            dead.append(q)
    for q in dead:
        SSE_SUBSCRIBERS.discard(q)


def update_job(job_id: str, **fields: Any) -> None:
    if job_id in BATCH_JOBS:
        BATCH_JOBS[job_id].update(fields)
        BATCH_JOBS[job_id]["updated_at"] = time.strftime("%H:%M:%S")
        broadcast("job_update", BATCH_JOBS[job_id])


async def run_subproc(cmd: list[str], cwd: Path = ROOT) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        env=ENV,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    out, _ = await proc.communicate()
    return proc.returncode or 0, out.decode("utf-8", errors="replace")


# ==================== ELEVENLABS & CLAUDE HELPERS ====================
def el_api_key() -> str:
    k = ENV.get("ELEVENLABS_API_KEY", "")
    if not k:
        raise RuntimeError("ELEVENLABS_API_KEY .env da topilmadi")
    return k


def el_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"xi-api-key": el_api_key()})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def el_multipart(url: str, fields: list[tuple[str, str]], file_field: str, file_path: Path, mime: str) -> dict:
    b = f"----UzDubBoundary{int(time.time()*1000)}"
    body = bytearray()
    for k, v in fields:
        body.extend(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    body.extend(
        f"--{b}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{file_path.name}\"\r\nContent-Type: {mime}\r\n\r\n".encode()
    )
    body.extend(file_path.read_bytes())
    body.extend(f"\r\n--{b}--\r\n".encode())
    req = urllib.request.Request(
        url, data=bytes(body),
        headers={"xi-api-key": el_api_key(), "Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def el_delete_voice(voice_id: str) -> None:
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/voices/{voice_id}",
        headers={"xi-api-key": el_api_key()},
        method="DELETE",
    )
    try:
        with urllib.request.urlopen(req, timeout=30):
            pass
    except Exception:
        pass


def _compute_delivery_hints(voc_path: Path, utts: list[dict]) -> None:
    """Asl vocals.wav dan har bir qatorning ijro uslubini (baland/pichirlash/shoshqaloq/dramatik) aniqlaydi."""
    if not voc_path.exists() or not utts:
        return
    try:
        rms_dbs: list[float | None] = []
        with wave.open(str(voc_path), "rb") as w:
            if w.getsampwidth() != 2:
                return
            sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
            for u in utts:
                s0 = max(0, int(float(u["start"]) * sr))
                e0 = min(nframes, int(float(u["end"]) * sr))
                if e0 <= s0:
                    rms_dbs.append(None)
                    continue
                w.setpos(s0)
                raw = w.readframes(e0 - s0)
                samples = array.array("h")
                samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
                if not samples:
                    rms_dbs.append(None)
                    continue
                stride = max(1, ch * max(1, len(samples) // (ch * 4000)))
                acc = 0.0
                cnt = 0
                for j in range(0, len(samples), stride):
                    v = samples[j] / 32768.0
                    acc += v * v
                    cnt += 1
                rms = math.sqrt(acc / max(1, cnt))
                rms_dbs.append(20.0 * math.log10(max(rms, 1e-6)))
        valid = sorted(x for x in rms_dbs if x is not None)
        if not valid:
            return
        med = valid[len(valid) // 2]
        for u, db_val in zip(utts, rms_dbs):
            dur = max(0.2, float(u["end"]) - float(u["start"]))
            wcnt = max(1, len(u.get("text", "").split()))
            wps = wcnt / dur
            rel = (db_val - med) if db_val is not None else 0.0
            if rel >= 3.8:
                u["delivery"] = "LOUD/SHOUTING"
            elif rel <= -8.5:
                u["delivery"] = "WHISPER/QUIET"
            elif wps >= 4.2 or (dur <= 1.0 and wcnt >= 5):
                u["delivery"] = "RUSHED/URGENT"
            elif wps <= 1.35 and dur >= 2.2:
                u["delivery"] = "SLOW/DRAMATIC"
            else:
                u["delivery"] = "NATURAL"
    except Exception:
        pass


def _build_translation_prompt(utts: list[dict], source_lang: str) -> str:
    payload = []
    for i, u in enumerate(utts):
        secs = round(max(0.4, u["end"] - u["start"]), 2)
        payload.append({
            "id": str(i + 1),
            "speaker": u["speaker"],
            "seconds": secs,
            "max_chars": max(8, int(round(secs * 13))),
            "delivery": u.get("delivery", "NATURAL"),
            "text": u["text"],
        })
    return (
        f"You are an elite Hollywood & Uzbek cinema dubbing director translating from {source_lang} into vivid, natural spoken Uzbek (Latin script).\n"
        "Rules:\n"
        "1. STRICT TIMING BUDGET: Every Uzbek line MUST fit inside 'max_chars' (~13 chars/sec, ~4 syllables/sec)! "
        "For short lines (<1.2s), write only 1-3 punchy spoken words (e.g. 'Ulov topaman.', 'Ketdik!', 'Albatta!'). NEVER write long textbook sentences that overflow.\n"
        "2. Spell out numbers in Uzbek words inside 'tts_text' (e.g. 'uch yuz ming', never '300000').\n"
        "3. CRITICAL FOR UZBEK: ALWAYS preserve every o' and g' apostrophe in BOTH 'uz' and 'tts_text' (e.g., o'rmon, yo'l, qo'ymayman, to'g'ri, o'zim, bo'ldi — NEVER drop apostrophes!).\n"
        "4. Avoid hyphens inside 'tts_text' that cause TTS pauses (write 'tilka pora', 'ko'z ko'z', 'Ool, ey!').\n"
        "5. NATURAL ACTING TAGS: Pick 1 fitting ElevenLabs v4 tag in 'el_tags' (or 2 tags ONLY for intense action/comedy). "
        "Examples: '[casual]', '[curious]', '[playful]', '[serious]', '[confident]', '[sarcastic] [chuckles]', '[angry] [shouting]', '[panicked] [shouting]', '[sad] [softly]', '[dramatic]'.\n"
        "   - NEVER use '[whispers]' unless 'delivery' is 'WHISPER/QUIET' AND the scene truly calls for whispering! Normal quiet lines should use '[casual]' or '[calm]'.\n"
        "   - NEVER overuse '[urgent] [rushed]' on normal comedy/dialogue lines.\n"
        "6. Choose 'fx': 'cinema_close' for normal dialogue, 'thought' for inner monologue, 'video' for phone/radio/screen, 'pa' for loudspeakers.\n"
        "Return ONLY valid JSON array: [{\"id\":\"1\",\"uz\":\"...\",\"tts_text\":\"...\",\"el_tags\":\"[casual]\",\"fx\":\"cinema_close\"}].\n\n"
        f"Lines:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _google_translate_free(text: str, sl: str = "auto", tl: str = "uz") -> str:
    import urllib.parse
    q = urllib.parse.urlencode({"client": "gtx", "sl": sl or "auto", "tl": tl, "dt": "t", "q": text})
    req = urllib.request.Request(
        f"https://translate.googleapis.com/translate_a/single?{q}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()


def _translate_batch_llm(batch_utts: list[dict], source_lang: str, start_id: int = 1) -> list[dict] | None:
    """30 talik bo'lakni Gemini (503/429 retry + 2.0-flash zaxira) / OpenAI / Claude orqali sifatli tarjima qiladi."""
    prompt = _build_translation_prompt(batch_utts, source_lang)
    gem_key = ENV.get("GEMINI_API_KEY", "")
    if gem_key:
        for gmodel, wait_s in (
            ("gemini-2.5-flash", 2.5),
            ("gemini-2.5-flash", 5.0),
            ("gemini-2.5-flash-lite", 2.0),
            ("gemini-2.5-flash", 0.0),
        ):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={gem_key}"
                body = json.dumps({
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read().decode("utf-8"))
                txt = d["candidates"][0]["content"]["parts"][0]["text"]
                m = re.search(r"\[.*\]", txt, flags=re.S)
                if m:
                    arr = json.loads(m.group(0))
                    if isinstance(arr, list) and len(arr) >= max(1, len(batch_utts) // 2):
                        for idx, item in enumerate(arr):
                            item["id"] = str(start_id + idx)
                        return arr
            except Exception as e:
                print(f"[translate] {gmodel} bo'lak xatosi: {e}", flush=True)
                if wait_s > 0:
                    time.sleep(wait_s)

    oai_key = ENV.get("OPENAI_API_KEY", "")
    if oai_key:
        try:
            body = json.dumps({
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions", data=body,
                headers={"Authorization": f"Bearer {oai_key}", "Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", txt, flags=re.S)
            if m:
                arr = json.loads(m.group(0))
                for idx, item in enumerate(arr):
                    item["id"] = str(start_id + idx)
                return arr
        except Exception as e:
            print(f"[translate] OpenAI o'tkazib yuborildi: {e}", flush=True)

    ant_key = ENV.get("ANTHROPIC_API_KEY", "")
    if ant_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=ant_key)
            resp = client.messages.create(
                model="claude-sonnet-4-20250514", max_tokens=8192,
                messages=[{"role": "user", "content": prompt}],
            )
            txt = next(b.text for b in resp.content if b.type == "text").strip()
            m = re.search(r"\[.*\]", txt, flags=re.S)
            if m:
                arr = json.loads(m.group(0))
                for idx, item in enumerate(arr):
                    item["id"] = str(start_id + idx)
                return arr
        except Exception as e:
            print(f"[translate] Claude o'tkazib yuborildi (balans/xato): {e}", flush=True)
    return None


def translate_lines_auto(utts: list[dict], source_lang: str) -> list[dict]:
    """Avto tarjima zanjiri: 30 qatorli bo'laklarda Gemini -> OpenAI -> Claude -> Bepul Google Translate."""
    batch_size = 30
    all_results: list[dict] = []
    sl = source_lang if source_lang and source_lang != "auto" else "auto"

    for offset in range(0, len(utts), batch_size):
        chunk = utts[offset : offset + batch_size]
        llm_res = _translate_batch_llm(chunk, source_lang, start_id=offset + 1)
        if llm_res and len(llm_res) == len(chunk):
            all_results.extend(llm_res)
            continue

        # Agar LLM javob bermasa, xavfsiz fallback (hech qachon sun'iy [whispers] qo'ymaydi!)
        for i, u in enumerate(chunk):
            try:
                uz = _google_translate_free(u["text"], sl=sl, tl="uz")
            except Exception:
                uz = u["text"]
            deliv = u.get("delivery", "NATURAL")
            if deliv == "LOUD/SHOUTING" or u["text"].endswith("!"):
                tag = "[excited]"
            elif deliv == "SLOW/DRAMATIC":
                tag = "[dramatic] [low voice]"
            else:
                tag = "[conversational]"
            all_results.append({"id": str(offset + i + 1), "uz": uz, "tts_text": uz, "el_tags": tag, "fx": "cinema_close"})
    return all_results


async def process_batch_video(job_id: str, pid: str, video_path: Path, opts: dict[str, Any]) -> None:
    """Bitta videoni to'liq avtomatik dublyaj qiladi (Demucs -> Scribe -> Tarjima -> Klon -> TTS -> Mix)."""
    wdir = WORK_DIR / pid
    odir = OUTPUT_DIR / pid
    sep_dir = wdir / "01_separate"
    refs_dir = wdir / "refs"
    sep_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    odir.mkdir(parents=True, exist_ok=True)

    ephemeral_voice_ids: list[str] = []
    try:
        # 1. Audio ajratish + davomiylik
        update_job(job_id, status="extracting", progress=8, message="Audio ajratilmoqda...")
        rc, probe_out = await run_subproc([
            FFPROBE_BIN, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
        ])
        dur = float(probe_out.strip() or 0.0)
        orig_wav = sep_dir / "original.wav"
        rc, out = await run_subproc([
            FFMPEG_BIN, "-v", "error", "-y", "-i", str(video_path),
            "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(orig_wav)
        ])
        if rc != 0:
            raise RuntimeError(f"FFmpeg audio ajratish xatosi: {out[-300:]}")

        # 2. Demucs (semaphore = 1 M1 Mac RAM himoyasi uchun!)
        update_job(job_id, status="queued_demucs", progress=14, message="Demucs navbatida...")
        async with DEMUCS_SEM:
            update_job(job_id, status="separating", progress=20, message="Demucs: musiqa va ovoz ajratilmoqda...")
            # MPS (M1 GPU) sinab ko'ramiz, bo'lmasa CPU
            raw_dir = sep_dir / "raw"
            rc, out = await run_subproc([
                PYTHON_BIN, "-m", "demucs.separate", "-n", "htdemucs",
                "--two-stems=vocals", "-d", "mps", "-o", str(raw_dir), str(orig_wav)
            ])
            if rc != 0:
                rc, out = await run_subproc([
                    PYTHON_BIN, "-m", "demucs.separate", "-n", "htdemucs",
                    "--two-stems=vocals", "-d", "cpu", "-o", str(raw_dir), str(orig_wav)
                ])
            if rc != 0:
                raise RuntimeError(f"Demucs xatosi: {out[-400:]}")
            shutil.move(str(raw_dir / "htdemucs/original/vocals.wav"), str(sep_dir / "vocals.wav"))
            shutil.move(str(raw_dir / "htdemucs/original/no_vocals.wav"), str(sep_dir / "no_vocals.wav"))
            shutil.rmtree(raw_dir, ignore_errors=True)

        # 3. ElevenLabs Scribe v3 ASR + Diarization (10 daqiqagacha bitta yaxlit faylda — spikerlar 12 taga parchalanib ketmaydi!)
        update_job(job_id, status="asr", progress=45, message="Scribe v3 ASR: matn va spikerlar aniqlanmoqda...")
        src_lang = opts.get("source_lang", "ru")
        chunk_sec = 600.0
        chunks_meta: list[tuple[float, Path]] = []
        if dur <= chunk_sec + 30.0:
            voc_mp3 = sep_dir / "vocals_16k.mp3"
            await run_subproc([
                FFMPEG_BIN, "-v", "error", "-y", "-i", str(sep_dir / "vocals.wav"),
                "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k", str(voc_mp3)
            ])
            chunks_meta.append((0.0, voc_mp3))
        else:
            t_cur = 0.0
            ci = 0
            while t_cur < dur - 0.5:
                c_mp3 = sep_dir / f"vocals_16k_c{ci:02d}.mp3"
                await run_subproc([
                    FFMPEG_BIN, "-v", "error", "-y", "-ss", f"{t_cur:.2f}", "-t", f"{chunk_sec:.2f}",
                    "-i", str(sep_dir / "vocals.wav"),
                    "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k", str(c_mp3)
                ])
                chunks_meta.append((t_cur, c_mp3))
                t_cur += chunk_sec
                ci += 1

        all_asr_words: list[dict[str, Any]] = []
        raw_chunks: list[dict[str, Any]] = []
        for ci, (offset_s, c_mp3) in enumerate(chunks_meta):
            if len(chunks_meta) > 1:
                update_job(job_id, status="asr", progress=45 + int(10 * ci / len(chunks_meta)),
                           message=f"Scribe ASR ({ci + 1}/{len(chunks_meta)}-bo'lak)...")
            c_data = None
            last_asr_err: Exception | None = None
            for smodel in ("scribe_v3", "scribe_v2", "scribe_v1"):
                scribe_fields = [
                    ("model_id", smodel),
                    ("diarize", "true"),
                    ("timestamps_granularity", "word"),
                    ("tag_audio_events", "false"),
                ]
                if src_lang and src_lang != "auto":
                    scribe_fields.append(("language_code", src_lang))
                try:
                    async with API_SEM:
                        c_data = await asyncio.to_thread(
                            el_multipart, "https://api.elevenlabs.io/v1/speech-to-text",
                            scribe_fields, "file", c_mp3, "audio/mpeg"
                        )
                    break
                except Exception as e:
                    last_asr_err = e
                    print(f"[asr] {smodel} o'tkazib yuborildi: {e}", flush=True)
            if c_data is None:
                raise RuntimeError(f"Scribe ASR xatosi: {last_asr_err}")
            raw_chunks.append({"offset_s": offset_s, "data": c_data})
            for w in c_data.get("words", []):
                w_copy = dict(w)
                if "start" in w_copy and w_copy["start"] is not None:
                    w_copy["start"] = round(float(w_copy["start"]) + offset_s, 3)
                if "end" in w_copy and w_copy["end"] is not None:
                    w_copy["end"] = round(float(w_copy["end"]) + offset_s, 3)
                if len(chunks_meta) > 1 and w_copy.get("speaker_id"):
                    w_copy["speaker_id"] = f"c{ci}_{w_copy['speaker_id']}"
                all_asr_words.append(w_copy)

        asr_data = {
            "language_code": raw_chunks[0]["data"].get("language_code") if raw_chunks else src_lang,
            "audio_duration_secs": round(dur, 3),
            "chunks": len(chunks_meta),
            "words": all_asr_words,
        }
        (wdir / "02_asr").mkdir(exist_ok=True)
        (wdir / "02_asr/scribe.json").write_text(json.dumps(asr_data, ensure_ascii=False, indent=2), encoding="utf-8")

        words = [w for w in asr_data.get("words", []) if w.get("type") == "word"]
        utts: list[dict[str, Any]] = []
        for w in words:
            spk = w.get("speaker_id") or "speaker_0"
            st, en, txt = float(w["start"]), float(w["end"]), w["text"]
            if utts and utts[-1]["speaker"] == spk and st - utts[-1]["end"] <= 0.50 and not utts[-1]["text"].endswith((".", "!", "?")):
                utts[-1]["end"] = en
                utts[-1]["text"] += " " + txt
            else:
                utts.append({"speaker": spk, "start": st, "end": en, "text": txt})
        # Juda qisqa 1 harfli nafas/reaksiyalarni (masalan "М?", "А") filtrlaymiz (auto-reactions ularni baribir saqlaydi)
        utts = [u for u in utts if len(re.sub(r"[^A-Za-zА-Яа-яЁё0-9]+", "", u["text"])) >= 3]
        if not utts:
            raise RuntimeError("Videoda nutq topilmadi.")

        # 3.5. Har qatorning asl ijro uslubini (baland/pichirlash/shoshqaloq) vocals.wav dan o'lchash
        await asyncio.to_thread(_compute_delivery_hints, sep_dir / "vocals.wav", utts)

        # 4. Tarjima (Gemini -> OpenAI -> Claude -> Bepul Google Translate — 2-tegli Avto-Emotsiya Pro!)
        update_job(job_id, status="translating", progress=58, message=f"O'zbekchaga tarjima va 2-tegli emotsiya ({len(utts)} qator)...")
        tr_list = await asyncio.to_thread(translate_lines_auto, utts, src_lang)
        tr_map = {str(x["id"]): x for x in tr_list}

        lines = []
        speakers_seen = []
        for i, u in enumerate(utts):
            lid = str(i + 1)
            if u["speaker"] not in speakers_seen:
                speakers_seen.append(u["speaker"])
            nxt_st = utts[i + 1]["start"] if i + 1 < len(utts) else min(dur, u["end"] + 1.0)
            tr = tr_map.get(lid, {})
            uz = tr.get("uz") or u["text"]
            tts_t = tr.get("tts_text") or uz
            # Gemini ba'zan tts_text dan o'/g' tutuq belgilarini tushirib qoldiradi — avtomatik himoya!
            uz_og = len(re.findall(r"[oOgG]['’ʻ`]", uz))
            tts_og = len(re.findall(r"[oOgG]['’ʻ`]", tts_t))
            if uz_og > tts_og and not re.search(r"\d", uz):
                tts_t = uz
            lines.append({
                "id": lid,
                "speaker": u["speaker"],
                "start": round(u["start"], 2),
                "end": round(u["end"], 2),
                "max_end": round(max(u["end"] + 0.15, nxt_st - 0.06), 2),
                "src": u["text"],
                "uz": uz,
                "tts_text": tts_t,
                "fx": tr.get("fx") or "studio",
                "emotion": {"el_tags": tr.get("el_tags") or "[serious]"},
            })

        script = {
            "meta": {
                "title": opts.get("title") or video_path.stem,
                "source": str(video_path.relative_to(ROOT)),
                "duration": round(dur, 2),
                "source_lang": src_lang,
            },
            "characters": {s: {"name": s} for s in speakers_seen},
            "lines": lines,
            "nonverbal": [],
        }
        (wdir / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 4.5. Avto-Kasting (Akustik p25 + Gemini 2.5 Flash Visual Kasting) + Avto-Akustika
        update_job(job_id, status="casting", progress=62, message="Avto-Kasting (Gemini Vision + p25 Hz) va Avto-Akustika tahlili...")
        ac_cmd = [
            PYTHON_BIN, str(ROOT / "tools/auto_cast.py"),
            "--work", str(wdir),
            "--script", str(wdir / "script.json"),
            "--video", str(video_path),
            "--apply-acoustics",
        ]
        ac_rc, ac_out = await run_subproc(ac_cmd)
        # script.json yangilangan bo'lishi mumkin (personaj nomlari + jins + kino akustikasi)
        script = json.loads((wdir / "script.json").read_text(encoding="utf-8"))
        lines = script.get("lines", [])
        speakers_seen = list(dict.fromkeys(l["speaker"] for l in lines))
        ac_report = {}
        ac_rep_p = wdir / "auto_cast_report.json"
        if ac_rep_p.exists():
            ac_report = json.loads(ac_rep_p.read_text(encoding="utf-8"))

        # 5. Aqlli Kasting & Ovoz tanlash (bosh qahramonlar birinchi bo'lib asosiy studiya ovozini oladi!)
        update_job(job_id, status="cloning", progress=68, message=f"Aqlli kasting va ovoz tanlash ({len(speakers_seen)} rol)...")
        sys.path.insert(0, str(ROOT / "tools"))
        import auto_cast as ac_mod  # noqa: E402
        bank_cfg = ac_mod.load_voice_bank()
        min_clone_sec = float(bank_cfg.get("min_clone_sec", 18.0))

        voices_cfg: dict[str, Any] = {
            "elevenlabs": {
                "model_id": "eleven_v4",
                "language_code": "uz",
                "use_context": True,
            }
        }
        existing_vs = await asyncio.to_thread(el_get_json, "https://api.elevenlabs.io/v1/voices")
        all_el_voices = existing_vs.get("voices", [])
        used_bank_ids: set[str] = set()
        cast_speakers = ac_report.get("casting", {}).get("speakers", {})

        # Ko'proq gapirgan bosh qahramonlarga birinchi navbatda asosiy studiya ovozi tegishi uchun saralaymiz
        cast_order = sorted(
            speakers_seen,
            key=lambda s: float(cast_speakers.get(s, {}).get("speech_sec", 0.0)),
            reverse=True,
        )
        assigned_voices: dict[str, dict[str, Any]] = {}
        # Agar Scribe bitta aniq personajni (masalan "Shifu") 2 ta speaker_id ga bo'lib yuborgan bo'lsa,
        # Gemini Vision ikkalasini ham bir xil personaj deb topganda bitta izchil ovoz beramiz!
        generic_names = {
            "man", "woman", "boy", "girl", "child", "kid", "male", "female", "person",
            "speaker", "character", "voice", "unknown", "narrator", "guard", "soldier",
            "driver", "doctor", "police", "officer", "boss", "master", "elder", "friend",
            "erkak", "ayol", "bola", "qiz", "yigit", "ustoz", "qariya", "askar", "odam",
            "bosh qahramon", "qahramon", "personaj", "noma'lum",
        }
        named_char_voices: dict[tuple[str, str], tuple[str, str]] = {}

        with wave.open(str(sep_dir / "vocals.wav"), "rb") as vw:
            sr, ch, sw = vw.getframerate(), vw.getnchannels(), vw.getsampwidth()
            for spk in cast_order:
                cinfo = cast_speakers.get(spk, {})
                arch = cinfo.get("archetype") or script.get("characters", {}).get(spk, {}).get("archetype") or "male_mid"
                spk_gender = cinfo.get("gender") or ac_mod.archetype_gender(arch)
                cname_norm = re.sub(r"\s+", " ", str(cinfo.get("character_name") or "").strip()).lower()
                can_share_char = (
                    cinfo.get("cast_source") == "gemini_vision"
                    and cinfo.get("visual_confidence") == "high"
                    and len(cname_norm) >= 2
                    and cname_norm not in generic_names
                    and not cname_norm.startswith("speaker")
                )
                outlier_set = set(cinfo.get("outlier_line_ids", []))
                spans = [(l["start"], l["end"]) for l in lines if l["speaker"] == spk and str(l["id"]) not in outlier_set]
                if not spans:
                    spans = [(l["start"], l["end"]) for l in lines if l["speaker"] == spk]
                total_d = 0.0
                chunks = []
                for st, en in spans:
                    if total_d >= 45.0:
                        break
                    vw.setpos(max(0, int(st * sr)))
                    chunks.append(vw.readframes(int((en - st) * sr)))
                    total_d += (en - st)
                ref_p = refs_dir / f"{spk}_ref.wav"
                with wave.open(str(ref_p), "wb") as ow:
                    ow.setnchannels(ch); ow.setsampwidth(sw); ow.setframerate(sr)
                    ow.writeframes(b"".join(chunks))

                vid, vname = "", spk
                if can_share_char and (cname_norm, spk_gender) in named_char_voices:
                    vid, vname = named_char_voices[(cname_norm, spk_gender)]
                elif opts.get("auto_clone", False) and total_d >= min_clone_sec:
                    try:
                        cname = f"Tmp_{pid[:12]}_{spk}"
                        res = await asyncio.to_thread(
                            el_multipart, "https://api.elevenlabs.io/v1/voices/add",
                            [("name", cname), ("description", f"Auto clone ({arch}) for {pid} {spk}"), ("remove_background_noise", "true")],
                            "files", ref_p, "audio/wav",
                        )
                        vid, vname = res["voice_id"], cname
                        if opts.get("ephemeral_clones", True):
                            ephemeral_voice_ids.append(vid)
                    except Exception:
                        vid, vname = ac_mod.match_elevenlabs_voice(arch, bank_cfg, all_el_voices, used_bank_ids)
                else:
                    vid, vname = ac_mod.match_elevenlabs_voice(arch, bank_cfg, all_el_voices, used_bank_ids)

                if can_share_char and vid and (cname_norm, spk_gender) not in named_char_voices:
                    named_char_voices[(cname_norm, spk_gender)] = (vid, vname)

                arch_cfg = bank_cfg.get("archetypes", {}).get(arch, {})
                assigned_voices[spk] = {
                    "voice_id": vid,
                    "voice_name": vname,
                    "archetype": arch,
                    "stability": float(arch_cfg.get("stability", 0.48)),
                    "seed": 1986,
                }
        for spk in speakers_seen:
            if spk in assigned_voices:
                voices_cfg["elevenlabs"][spk] = assigned_voices[spk]
        (wdir / "voices.json").write_text(json.dumps(voices_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 6. Parallel ElevenLabs TTS + Mix
        update_job(job_id, status="tts", progress=76, message=f"ElevenLabs TTS ({len(lines)} qator, 3 parallel oqim)...")
        max_tempo = str(opts.get("max_tempo", 1.25))
        cmd = [
            PYTHON_BIN, str(ROOT / "dub.py"),
            "--video", str(video_path),
            "--work", str(wdir),
            "--script", str(wdir / "script.json"),
            "--voices", str(wdir / "voices.json"),
            "--engine", "elevenlabs",
            "--stages", "tts,mix,check",
            "--out-dir", str(odir),
            "--allow-paid",
            "--paid-char-budget", str(opts.get("char_budget", 20000)),
            "--tts-workers", str(opts.get("tts_workers", 3)),
            "--max-tempo", max_tempo,
        ]
        if not opts.get("keep_nonverbal", True):
            cmd.append("--no-keep-nonverbal")
        rc, out = await run_subproc(cmd)
        if rc != 0:
            raise RuntimeError(f"dub.py xatosi: {out[-500:]}")

        update_job(job_id, status="ready", progress=100, message="Tayyor!", project_id=pid)
    except Exception as e:
        update_job(job_id, status="error", message=str(e)[:400])
    finally:
        # 20-30 video batch'da 10-slot limiti to'lib qolmasligi uchun vaqtincha klonlarni tozalash
        for vid in ephemeral_voice_ids:
            await asyncio.to_thread(el_delete_voice, vid)


# ==================== HTTP ROUTES ====================
async def handle_index(request: web.Request) -> web.Response:
    html = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
    return web.Response(text=html, content_type="text/html")


async def handle_status(request: web.Request) -> web.Response:
    sub_info: dict[str, Any] = {}
    clones: list[dict[str, str]] = []
    try:
        sub = await asyncio.to_thread(el_get_json, "https://api.elevenlabs.io/v1/user/subscription")
        sub_info = {
            "tier": sub.get("tier"),
            "used": sub.get("character_count", 0),
            "limit": sub.get("character_limit", 0),
            "remaining": sub.get("character_limit", 0) - sub.get("character_count", 0),
            "voice_limit": sub.get("voice_limit", 10),
        }
        vs = await asyncio.to_thread(el_get_json, "https://api.elevenlabs.io/v1/voices")
        clones = [{"name": v["name"], "voice_id": v["voice_id"]} for v in vs.get("voices", []) if v.get("category") == "cloned"]
    except Exception as e:
        sub_info = {"error": str(e)}
    return web.json_response({
        "elevenlabs": sub_info,
        "clones": clones,
        "jobs": list(BATCH_JOBS.values()),
    })


async def handle_list_projects(request: web.Request) -> web.Response:
    projs = discover_projects()
    items = [
        {k: v for k, v in p.items() if not isinstance(v, Path)}
        for p in projs.values()
    ]
    return web.json_response({"projects": items})


def _load_voice_bank_speakers() -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """voice_bank.json dagi barcha doimiy UzBank_* ovozlarini (jumladan alt_voice_id) qaytaradi."""
    bank_p = ROOT / "voice_bank.json"
    entries: dict[str, dict[str, Any]] = {}
    labels: dict[str, str] = {}
    if not bank_p.exists():
        return entries, labels
    try:
        bank = json.loads(bank_p.read_text(encoding="utf-8"))
    except Exception:
        return entries, labels
    seen_vids: set[str] = set()
    for arch, cfg in (bank.get("archetypes") or {}).items():
        if not isinstance(cfg, dict):
            continue
        vid = (cfg.get("voice_id") or "").strip()
        if vid and vid not in seen_vids:
            seen_vids.add(vid)
            key = f"bank_{arch}"
            vname = cfg.get("voice_name") or f"UzBank_{arch}"
            lbl = cfg.get("label") or arch
            entries[key] = {
                "voice_id": vid,
                "voice_name": vname,
                "archetype": arch,
                "stability": float(cfg.get("stability", 0.48)),
                "seed": 1986,
            }
            labels[key] = f"★ {vname} ({lbl})"
    for arch, cfg in (bank.get("archetypes") or {}).items():
        if not isinstance(cfg, dict):
            continue
        alt_vid = (cfg.get("alt_voice_id") or "").strip()
        if alt_vid and alt_vid not in seen_vids:
            seen_vids.add(alt_vid)
            akey = f"bank_{arch}_alt"
            avname = cfg.get("alt_voice_name") or f"UzBank_{arch}_alt"
            entries[akey] = {
                "voice_id": alt_vid,
                "voice_name": avname,
                "archetype": arch,
                "stability": float(cfg.get("stability", 0.48)),
                "seed": 1986,
            }
            labels[akey] = f"★ {avname}"
    return entries, labels


async def handle_get_project(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    projs = discover_projects()
    p = projs.get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)

    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    voices = json.loads(p["voices_path"].read_text(encoding="utf-8")) if p["voices_path"].exists() else {}
    fit = {}
    fit_p = p["work_dir"] / "mix/elevenlabs/fit.json"
    if fit_p.exists():
        fit = {str(r["id"]): r for r in json.loads(fit_p.read_text(encoding="utf-8")).get("lines", [])}
    qa = {}
    qa_p = p["work_dir"] / "qa_report.json"
    if qa_p.exists():
        qa_raw = json.loads(qa_p.read_text(encoding="utf-8"))
        qa = {str(x["id"]): x for x in qa_raw.get("stt_issues", [])}
    manifest = {}
    man_p = p["work_dir"] / "tts/elevenlabs/manifest.json"
    if man_p.exists():
        manifest = json.loads(man_p.read_text(encoding="utf-8"))
    auto_cast = {}
    ac_p = p["work_dir"] / "auto_cast_report.json"
    if ac_p.exists():
        auto_cast = json.loads(ac_p.read_text(encoding="utf-8"))

    el_voices = voices.get("elevenlabs", {})
    speakers = [k for k, v in el_voices.items() if isinstance(v, dict) and "voice_id" in v]
    bank_entries, bank_labels = _load_voice_bank_speakers()

    # Har bir speaker uchun tushunarli yorliq (Hz + ulangan ovoz nomi) + doimiy UzBank_* ovozlar
    cast_spks = auto_cast.get("casting", {}).get("speakers", {}) if isinstance(auto_cast, dict) else {}
    speaker_names: dict[str, str] = dict(script.get("meta", {}).get("speaker_names", {}) or {})
    speaker_labels: dict[str, str] = {}
    for s in speakers:
        custom = speaker_names.get(s, "").strip()
        if s in bank_labels:
            speaker_labels[s] = custom if custom else bank_labels[s]
        else:
            ci = cast_spks.get(s)
            vname = el_voices.get(s, {}).get("voice_name", "")
            hz_val = (ci.get("f0_p25_hz") or ci.get("f0_med_hz")) if ci else 0
            hz = f"{round(hz_val)}Hz" if hz_val else ""
            meta = " · ".join(x for x in (hz, vname) if x)
            base_name = custom if custom else (ci.get("character_name") if ci and ci.get("character_name") else s)
            speaker_labels[s] = f"{base_name} ({meta})" if meta else base_name

    for bkey, blbl in bank_labels.items():
        if bkey not in speakers:
            speakers.append(bkey)
            speaker_labels[bkey] = speaker_names.get(bkey, "").strip() or blbl

    extra_clips = _load_extra_audio(p["work_dir"])
    has_no_vocals = (p["work_dir"] / "01_separate/no_vocals.wav").exists()
    sts_overrides = [
        str(l["id"])
        for l in script.get("lines", [])
        if _override_wav_path(p["work_dir"], l).exists()
    ]

    return web.json_response({
        "id": pid,
        "name": p["name"],
        "has_dub": p["has_dub"],
        "has_orig": p["orig_video"] is not None,
        "has_vocals": p["has_vocals"],
        "has_no_vocals": has_no_vocals,
        "script": script,
        "speakers": speakers,
        "speaker_names": speaker_names,
        "speaker_labels": speaker_labels,
        "fit": fit,
        "qa": qa,
        "manifest": manifest,
        "auto_cast": auto_cast,
        "extra_audio": extra_clips,
        "sts_overrides": sts_overrides,
    })


async def handle_update_line(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    lid = request.match_info["lid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = await request.json()
    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    target = next((l for l in script["lines"] if str(l["id"]) == str(lid)), None)
    if not target:
        return web.json_response({"error": "Qator topilmadi"}, status=404)

    for key in ("uz", "tts_text", "speaker", "fx"):
        if key in body:
            target[key] = body[key]

    # Agar foydalanuvchi doimiy UzBank (bank_*) ovozini tanlagan bo'lsa, loyiha voices.json ga avtomatik yozamiz
    new_spk = body.get("speaker")
    if new_spk and str(new_spk).startswith("bank_") and p["voices_path"].exists():
        bank_entries, _ = _load_voice_bank_speakers()
        if new_spk in bank_entries:
            vcfg = json.loads(p["voices_path"].read_text(encoding="utf-8"))
            el_map = vcfg.setdefault("elevenlabs", {})
            if new_spk not in el_map:
                el_map[new_spk] = bank_entries[new_spk]
                p["voices_path"].write_text(json.dumps(vcfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for fkey in ("start", "end", "max_end"):
        if fkey in body and body[fkey] is not None:
            target[fkey] = round(float(body[fkey]), 2)
    if "reverb_wet" in body:
        val = body["reverb_wet"]
        if val is None or val == "":
            target.pop("reverb_wet", None)
        else:
            target["reverb_wet"] = round(float(val), 3)
    if "el_tags" in body:
        target.setdefault("emotion", {})["el_tags"] = body["el_tags"]

    p["script_path"].write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return web.json_response({"ok": True, "line": target})


def _line_slug(line: dict[str, Any]) -> str:
    i = str(line["id"])
    num = "".join(c for c in i if c.isdigit())
    suf = "".join(c for c in i if not c.isdigit())
    return f"L{int(num):02d}{suf}_{line['speaker']}" if num else f"L{i}_{line['speaker']}"


def _override_wav_path(work_dir: Path, line: dict[str, Any]) -> Path:
    return work_dir / "tts/elevenlabs/override" / f"{_line_slug(line)}.wav"


def el_sts_convert(voice_id: str, wav_path: Path, stability: float = 0.30) -> bytes:
    """ElevenLabs Speech-to-Speech (Voice Changer): tirik ijroni tanlangan personaj ovoziga aylantiradi."""
    b = f"----UzDubSTS{int(time.time()*1000)}"
    body = bytearray()
    fields = [
        ("model_id", "eleven_multilingual_sts_v2"),
        ("remove_background_noise", "true"),
        ("voice_settings", json.dumps({"stability": stability, "similarity_boost": 0.85, "style": 0.35})),
    ]
    for k, v in fields:
        body.extend(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.extend(
        f'--{b}\r\nContent-Disposition: form-data; name="audio"; filename="{wav_path.name}"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
    )
    body.extend(wav_path.read_bytes())
    body.extend(f"\r\n--{b}--\r\n".encode())
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/speech-to-speech/{voice_id}?output_format=mp3_44100_128",
        data=bytes(body),
        headers={"xi-api-key": el_api_key(), "Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


async def handle_sts_line(request: web.Request) -> web.Response:
    """🎙️ Speech-to-Speech: mikrofondan yozilgan tirik aktyorlik ijrosini personaj ovoziga o'girib saqlaydi."""
    pid = request.match_info["pid"]
    lid = request.match_info["lid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)

    reader = await request.multipart()
    raw_audio = b""
    orig_name = "mic.webm"
    req_speaker = ""
    async for part in reader:
        if part.name == "speaker":
            req_speaker = (await part.text()).strip()
        elif part.name == "audio":
            orig_name = Path(part.filename or "mic.webm").name
            raw_audio = await part.read(decode=False)

    if not raw_audio or len(raw_audio) < 500:
        return web.json_response({"error": "Mikrofon yozuvi juda qisqa yoki bo'sh"}, status=400)

    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    target = next((l for l in script.get("lines", []) if str(l["id"]) == str(lid)), None)
    if not target:
        return web.json_response({"error": "Qator topilmadi"}, status=404)

    if req_speaker and req_speaker != target.get("speaker"):
        # Eski spiker bo'yicha override bo'lsa tozalab, yangi spikerga o'tkazamiz
        old_ov = _override_wav_path(p["work_dir"], target)
        old_ov.unlink(missing_ok=True)
        target["speaker"] = req_speaker
        p["script_path"].write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    spk = target["speaker"]
    vcfg = json.loads(p["voices_path"].read_text(encoding="utf-8")) if p["voices_path"].exists() else {"elevenlabs": {}}
    el_map = vcfg.setdefault("elevenlabs", {})
    if str(spk).startswith("bank_") and spk not in el_map:
        bank_entries, _ = _load_voice_bank_speakers()
        if spk in bank_entries:
            el_map[spk] = bank_entries[spk]
            p["voices_path"].write_text(json.dumps(vcfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    spk_cfg = el_map.get(spk) if isinstance(el_map.get(spk), dict) else {}
    vid = (spk_cfg.get("voice_id") or "").strip()
    if not vid:
        return web.json_response({"error": f"'{spk}' uchun ElevenLabs voice_id topilmadi"}, status=400)

    ov_dir = p["work_dir"] / "tts/elevenlabs/override"
    ov_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(orig_name).suffix or ".webm"
    tmp_in = ov_dir / f"_sts_in_{lid}{ext}"
    tmp_wav = ov_dir / f"_sts_clean_{lid}.wav"
    tmp_mp3 = ov_dir / f"_sts_out_{lid}.mp3"
    out_wav = _override_wav_path(p["work_dir"], target)

    try:
        tmp_in.write_bytes(raw_audio)
        rc, out = await run_subproc([
            FFMPEG_BIN, "-v", "error", "-y", "-i", str(tmp_in),
            "-ac", "1", "-ar", "44100",
            "-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11",
            "-c:a", "pcm_s16le", str(tmp_wav),
        ])
        if rc != 0 or not tmp_wav.exists():
            return web.json_response({"error": f"Audio konvert xatosi: {out[-300:]}"}, status=400)

        mp3_bytes = await asyncio.to_thread(el_sts_convert, vid, tmp_wav, 0.30)
        tmp_mp3.write_bytes(mp3_bytes)
        rc2, out2 = await run_subproc([
            FFMPEG_BIN, "-v", "error", "-y", "-i", str(tmp_mp3),
            "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", str(out_wav),
        ])
        if rc2 != 0 or not out_wav.exists():
            return web.json_response({"error": f"STS WAV saqlash xatosi: {out2[-300:]}"}, status=500)

        dur = 0.0
        with wave.open(str(out_wav), "rb") as w:
            dur = round(w.getnframes() / max(1, w.getframerate()), 2)
        peaks = await asyncio.to_thread(_compute_wav_peaks, out_wav, 16.0, 18, 84)
        return web.json_response({
            "ok": True,
            "id": str(lid),
            "speaker": spk,
            "voice_name": spk_cfg.get("voice_name") or spk,
            "seconds": dur,
            "source": "sts",
            "peaks": peaks,
        })
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")[:400]
        return web.json_response({"error": f"ElevenLabs STS xatosi ({e.code}): {err_body}"}, status=502)
    except Exception as e:
        return web.json_response({"error": str(e)[:400]}, status=500)
    finally:
        for tp in (tmp_in, tmp_wav, tmp_mp3):
            try:
                tp.unlink(missing_ok=True)
            except Exception:
                pass


async def handle_regen_line(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    lid = request.match_info["lid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    if not p["orig_video"]:
        return web.json_response({"error": "Asl video topilmadi"}, status=400)

    # Agar avval STS override yozilgan bo'lsa, TTS qayta generatsiya qilinganda override ni olib tashlaymiz
    try:
        sc = json.loads(p["script_path"].read_text(encoding="utf-8"))
        tl = next((l for l in sc.get("lines", []) if str(l.get("id")) == str(lid)), None)
        if tl:
            _override_wav_path(p["work_dir"], tl).unlink(missing_ok=True)
    except Exception:
        pass

    cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "tts",
        "--lines", str(lid),
        "--force",
        "--allow-paid",
        "--paid-char-budget", "50000",
    ]
    rc, out = await run_subproc(cmd)
    # Agar 'Vaqtincha klonni tozalash' tufayli oldingi Tmp_* voice_id o'chib ketgan bo'lsa (404 voice_not_found),
    # refs/<speaker>.wav dan avtomatik qayta tiklab generatsiya qiladi va slotni yana tozalaydi!
    if rc != 0 and "voice_not_found" in out:
        temp_vid = None
        try:
            script = json.loads(p["script_path"].read_text(encoding="utf-8"))
            target_line = next((l for l in script.get("lines", []) if str(l.get("id")) == str(lid)), None)
            spk = target_line.get("speaker") if target_line else None
            if spk and p["voices_path"].exists():
                vcfg = json.loads(p["voices_path"].read_text(encoding="utf-8"))
                el_map = vcfg.setdefault("elevenlabs", {})
                spk_cfg = el_map.get(spk) if isinstance(el_map.get(spk), dict) else {}
                is_tmp_clone = str(spk_cfg.get("voice_name", "")).startswith("Tmp_")
                ref_p = p["work_dir"] / "refs" / f"{spk}_ref.wav"
                if not ref_p.exists():
                    ref_p = p["work_dir"] / "refs" / f"{spk}.wav"
                if is_tmp_clone and ref_p.exists():
                    cname = f"TmpRegen_{pid[:10]}_{spk}"
                    res = await asyncio.to_thread(
                        el_multipart, "https://api.elevenlabs.io/v1/voices/add",
                        [("name", cname), ("description", f"Auto-heal regen for {pid} {spk}"), ("remove_background_noise", "true")],
                        "files", ref_p, "audio/wav",
                    )
                    temp_vid = res["voice_id"]
                    spk_cfg["voice_id"] = temp_vid
                    spk_cfg["voice_name"] = cname
                else:
                    # Doimiy UzBank ovozi o'zgargan/yangilangan bo'lsa voice_bank.json dan yangi voice_id ni olamiz (xorijiy aktyorni klonlamaymiz!)
                    bank_p = ROOT / "voice_bank.json"
                    bank_cfg = json.loads(bank_p.read_text(encoding="utf-8")) if bank_p.exists() else {}
                    vname_wanted = str(spk_cfg.get("voice_name") or "")
                    matched = None
                    for acfg in (bank_cfg.get("archetypes") or {}).values():
                        if isinstance(acfg, dict):
                            if vname_wanted and acfg.get("voice_name") == vname_wanted and acfg.get("voice_id"):
                                matched = (acfg["voice_id"], acfg["voice_name"])
                                break
                            if vname_wanted and acfg.get("alt_voice_name") == vname_wanted and acfg.get("alt_voice_id"):
                                matched = (acfg["alt_voice_id"], acfg["alt_voice_name"])
                                break
                    if not matched:
                        arch = spk_cfg.get("archetype", "male_mid")
                        a_info = bank_cfg.get("archetypes", {}).get(arch) or bank_cfg.get("archetypes", {}).get("male_mid", {})
                        if a_info.get("voice_id"):
                            matched = (a_info["voice_id"], a_info.get("voice_name", f"UzBank_{arch}"))
                    if matched:
                        spk_cfg["voice_id"], spk_cfg["voice_name"] = matched
                el_map[spk] = spk_cfg
                p["voices_path"].write_text(json.dumps(vcfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                rc, out = await run_subproc(cmd)
        except Exception as heal_err:
            out = f"{out}\n[auto-heal xatosi: {heal_err}]"
        finally:
            if temp_vid:
                await asyncio.to_thread(el_delete_voice, temp_vid)

    if rc != 0:
        return web.json_response({"error": out[-600:]}, status=500)
    man = json.loads((p["work_dir"] / "tts/elevenlabs/manifest.json").read_text(encoding="utf-8"))
    return web.json_response({"ok": True, "manifest": man.get(str(lid)), "log": out[-400:]})


async def handle_remix(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    if not p["orig_video"]:
        return web.json_response({"error": "Asl video topilmadi"}, status=400)

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass

    cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "mix,check",
        "--out-dir", str(p["out_dir"]),
        "--max-tempo", str(body.get("max_tempo", 1.20)),
    ]
    if body.get("keep_nonverbal", True) is False:
        cmd.append("--no-keep-nonverbal")
    if body.get("studio_fx", True) is False:
        cmd.append("--no-studio-fx")

    rc, out = await run_subproc(cmd)
    if rc != 0:
        return web.json_response({"error": out[-600:]}, status=500)

    # Agar tashqi MP3/WAV kliplar qo'shilgan bo'lsa, yakuniy MP4 audio trekiga overlay qilamiz
    extra_clips = _load_extra_audio(p["work_dir"])
    p_fresh = discover_projects().get(pid)
    dub_mp4 = p_fresh["dub_video"] if p_fresh else None
    if extra_clips and dub_mp4 and dub_mp4.exists():
        valid = []
        for c in extra_clips:
            fp = p["work_dir"] / c["file"]
            if fp.exists():
                valid.append((c, fp))
        if valid:
            tmp_mp4 = dub_mp4.with_suffix(".extra_tmp.mp4")
            ff_cmd = [FFMPEG_BIN, "-y", "-i", str(dub_mp4)]
            fparts = []
            mix_ins = ["[0:a]"]
            for idx, (c, fp) in enumerate(valid, start=1):
                ff_cmd += ["-i", str(fp)]
                delay_ms = max(0, int(round(float(c.get("start", 0)) * 1000)))
                vol = max(0.0, min(3.0, float(c.get("volume", 1.0))))
                fparts.append(f"[{idx}:a]volume={vol:.3f},adelay={delay_ms}|{delay_ms}[ea{idx}]")
                mix_ins.append(f"[ea{idx}]")
            fparts.append(f"{''.join(mix_ins)}amix=inputs={len(mix_ins)}:duration=first:normalize=0:dropout_transition=0[aout]")
            ff_cmd += [
                "-filter_complex", ";".join(fparts),
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                str(tmp_mp4),
            ]
            rc2, out2 = await run_subproc(ff_cmd)
            if rc2 == 0 and tmp_mp4.exists():
                tmp_mp4.replace(dub_mp4)
            else:
                out += f"\n[extra_audio overlay warning] {out2[-300:]}"
                if tmp_mp4.exists():
                    tmp_mp4.unlink()

    return web.json_response({"ok": True, "log": out[-800:], "ts": int(time.time())})


async def handle_run_qa(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    cmd = [
        PYTHON_BIN, str(ROOT / "tools/qa_dub.py"),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
    ]
    rc, out = await run_subproc(cmd)
    if rc != 0:
        return web.json_response({"error": out[-600:]}, status=500)
    qa_p = p["work_dir"] / "qa_report.json"
    rep = json.loads(qa_p.read_text(encoding="utf-8")) if qa_p.exists() else {}
    return web.json_response({"ok": True, "report": rep, "log": out[-600:]})


async def handle_run_auto_cast(request: web.Request) -> web.Response:
    """Avto-Kasting (Hz/jins tahlili) + Avto-Akustika (kino xona/masofa FX) — 0 kredit!"""
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = await request.json() if request.can_read_body else {}
    cmd = [
        PYTHON_BIN, str(ROOT / "tools/auto_cast.py"),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
    ]
    if p.get("orig_video") and p["orig_video"].exists():
        cmd += ["--video", str(p["orig_video"])]
    if body.get("apply_acoustics", True):
        cmd.append("--apply-acoustics")
    if body.get("split_outliers", False):
        cmd.append("--split-outliers")
    rc, out = await run_subproc(cmd)
    if rc != 0:
        return web.json_response({"error": out[-600:]}, status=500)
    ac_p = p["work_dir"] / "auto_cast_report.json"
    rep = json.loads(ac_p.read_text(encoding="utf-8")) if ac_p.exists() else {}
    return web.json_response({"ok": True, "report": rep, "log": out[-800:]})


async def handle_upload_batch(request: web.Request) -> web.Response:
    """1 ta yoki 20-30 ta videoni oqimli (streaming) yuklash va parallel navbatga qo'yish."""
    reader = await request.multipart()
    opts: dict[str, Any] = {
        "source_lang": "ru",
        "auto_clone": False,
        "ephemeral_clones": True,
        "keep_nonverbal": True,
        "max_tempo": 1.25,
        "tts_workers": 3,
    }
    uploaded: list[tuple[str, str, Path]] = []
    studio_in = INPUT_DIR / "studio"
    studio_in.mkdir(parents=True, exist_ok=True)

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name in ("source_lang", "max_tempo", "tts_workers"):
            opts[part.name] = (await part.text()).strip()
        elif part.name in ("auto_clone", "ephemeral_clones", "keep_nonverbal"):
            opts[part.name] = (await part.text()).strip().lower() in ("1", "true", "yes", "on")
        elif part.filename:
            raw_name = Path(part.filename).name
            slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(raw_name).stem).strip("_")[:28] or "video"
            ext = Path(raw_name).suffix or ".mp4"
            pid = f"studio_{int(time.time())}_{len(uploaded)+1:02d}_{slug}"
            dst = studio_in / f"{pid}{ext}"
            with open(dst, "wb") as f:
                while True:
                    chunk = await part.read_chunk(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            uploaded.append((pid, raw_name, dst))

    if not uploaded:
        return web.json_response({"error": "Hech qanday video fayl yuklanmadi"}, status=400)

    created_jobs = []
    for pid, orig_name, vpath in uploaded:
        job_id = pid
        job = {
            "job_id": job_id,
            "project_id": pid,
            "title": orig_name,
            "status": "queued",
            "progress": 2,
            "message": "Navbatda...",
            "updated_at": time.strftime("%H:%M:%S"),
        }
        BATCH_JOBS[job_id] = job
        broadcast("job_update", job)
        job_opts = {**opts, "title": Path(orig_name).stem}
        asyncio.create_task(process_batch_video(job_id, pid, vpath, job_opts))
        created_jobs.append(job)

    return web.json_response({"ok": True, "count": len(created_jobs), "jobs": created_jobs})


async def handle_media(request: web.Request) -> web.StreamResponse:
    pid = request.match_info["pid"]
    kind = request.match_info["kind"]
    p = discover_projects().get(pid)
    if not p:
        return web.Response(status=404, text="Loyiha topilmadi")

    if kind == "dub_video" and p["dub_video"] and p["dub_video"].exists():
        return web.FileResponse(p["dub_video"])
    if kind == "orig_video" and p["orig_video"] and p["orig_video"].exists():
        return web.FileResponse(p["orig_video"])
    if kind == "no_vocals":
        nv = p["work_dir"] / "01_separate/no_vocals.wav"
        if nv.exists():
            return web.FileResponse(nv)
    if kind == "srt" and p["srt_path"].exists():
        return web.FileResponse(
            p["srt_path"],
            headers={"Content-Disposition": f'attachment; filename="{pid}.srt"'},
        )
    if kind == "download_mp4" and p["dub_video"] and p["dub_video"].exists():
        return web.FileResponse(
            p["dub_video"],
            headers={"Content-Disposition": f'attachment; filename="{pid}_uzbek.mp4"'},
        )
    return web.Response(status=404, text="Fayl topilmadi")


async def handle_line_audio(request: web.Request) -> web.StreamResponse:
    pid = request.match_info["pid"]
    which = request.match_info["which"]
    lid = request.match_info["lid"]
    p = discover_projects().get(pid)
    if not p:
        return web.Response(status=404)

    if which == "tts":
        # Agar Speech-to-Speech (override) fayli bo'lsa, birinchi o'shani eshittiramiz!
        try:
            script = json.loads(p["script_path"].read_text(encoding="utf-8"))
            line = next((l for l in script.get("lines", []) if str(l["id"]) == str(lid)), None)
            if line:
                ov = _override_wav_path(p["work_dir"], line)
                if ov.exists():
                    return web.FileResponse(ov)
        except Exception:
            pass
        man_p = p["work_dir"] / "tts/elevenlabs/manifest.json"
        if not man_p.exists():
            return web.Response(status=404)
        man = json.loads(man_p.read_text(encoding="utf-8"))
        m = man.get(str(lid))
        if not m:
            return web.Response(status=404)
        wav = ROOT / m["wav"]
        return web.FileResponse(wav) if wav.exists() else web.Response(status=404)

    if which == "orig":
        voc_p = p["work_dir"] / "01_separate/vocals.wav"
        if not voc_p.exists():
            return web.Response(status=404)
        script = json.loads(p["script_path"].read_text(encoding="utf-8"))
        line = next((l for l in script["lines"] if str(l["id"]) == str(lid)), None)
        if not line:
            return web.Response(status=404)
        buf = io.BytesIO()
        with wave.open(str(voc_p), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            s0 = max(0, int((line["start"] - 0.05) * sr))
            e0 = min(w.getnframes(), int((line["end"] + 0.10) * sr))
            w.setpos(s0)
            frames = w.readframes(max(1, e0 - s0))
        with wave.open(buf, "wb") as o:
            o.setnchannels(ch); o.setsampwidth(sw); o.setframerate(sr)
            o.writeframes(frames)
        return web.Response(body=buf.getvalue(), content_type="audio/wav")

    return web.Response(status=404)


async def handle_get_aliases(request: web.Request) -> web.Response:
    if ALIASES_FILE.exists():
        data = json.loads(ALIASES_FILE.read_text(encoding="utf-8"))
    else:
        data = {"aliases": []}
    return web.json_response(data)


async def handle_put_aliases(request: web.Request) -> web.Response:
    body = await request.json()
    aliases = body.get("aliases", [])
    ALIASES_FILE.write_text(
        json.dumps({"_izoh": "Global Phonetic Spelling (alias) qoidalari", "aliases": aliases}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return web.json_response({"ok": True, "count": len(aliases)})


async def handle_delete_voice(request: web.Request) -> web.Response:
    vid = request.match_info["vid"]
    await asyncio.to_thread(el_delete_voice, vid)
    return web.json_response({"ok": True, "deleted": vid})


async def handle_sse(request: web.Request) -> web.StreamResponse:
    resp = web.StreamResponse(headers={
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
    })
    await resp.prepare(request)
    q: asyncio.Queue = asyncio.Queue()
    SSE_SUBSCRIBERS.add(q)
    try:
        # Mavjud batch holatini darhol yuborish
        for j in BATCH_JOBS.values():
            await resp.write(f"event: job_update\ndata: {json.dumps(j, ensure_ascii=False)}\n\n".encode())
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20.0)
                await resp.write(msg.encode("utf-8"))
            except asyncio.TimeoutError:
                await resp.write(b": ping\n\n")
    except Exception:
        pass
    finally:
        SSE_SUBSCRIBERS.discard(q)
    return resp


def _load_extra_audio(work_dir: Path) -> list[dict[str, Any]]:
    fp = work_dir / "extra_audio.json"
    if not fp.exists():
        return []
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        return list(data.get("clips", []))
    except Exception:
        return []


def _save_extra_audio(work_dir: Path, clips: list[dict[str, Any]]) -> None:
    fp = work_dir / "extra_audio.json"
    fp.write_text(json.dumps({"clips": clips}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _peaks_from_pcm16(raw: bytes, nchannels: int, bins: int = 44) -> list[int]:
    if not raw or bins <= 0:
        return []
    samples = array.array("h")
    samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if not samples:
        return []
    step = max(1, nchannels)
    total = len(samples) // step
    if total == 0:
        return []
    chunk = max(1, total // bins)
    out: list[int] = []
    max_val = 1
    for i in range(0, total, chunk):
        if len(out) >= bins:
            break
        end = min(total, i + chunk)
        stride = max(1, (end - i) // 180) * step
        pk = 0
        for j in range(i * step, end * step, stride):
            v = abs(samples[j])
            if v > pk:
                pk = v
        if pk > max_val:
            max_val = pk
        out.append(pk)
    # Perceptual / log-like compression (pow 0.48) so quiet voices remain clearly visible
    scale = max(max_val, 2000)
    res: list[int] = []
    for p in out:
        if p < 110:
            res.append(4)  # subtle dot for silence
        else:
            ratio = min(1.0, p / scale)
            boosted = math.pow(ratio, 0.48)
            res.append(min(100, max(10, int(round(boosted * 100)))))
    return res


def _compute_wav_peaks(wav_p: Path, bins_per_sec: float = 16.0, min_bins: int = 18, max_bins: int = 90) -> list[int]:
    if not wav_p.exists():
        return []
    try:
        with wave.open(str(wav_p), "rb") as w:
            if w.getsampwidth() == 2:
                dur = w.getnframes() / max(1, w.getframerate())
                bins = max(min_bins, min(max_bins, int(dur * bins_per_sec)))
                raw = w.readframes(w.getnframes())
                return _peaks_from_pcm16(raw, w.getnchannels(), bins=bins)
    except Exception:
        pass
    return []


def _compute_project_waveforms(p: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"tts": {}, "orig": {}, "extra": {}, "bg": []}
    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    lines = script.get("lines", [])

    man_p = p["work_dir"] / "tts/elevenlabs/manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    for l in lines:
        lid = str(l["id"])
        ov = _override_wav_path(p["work_dir"], l)
        if ov.exists():
            peaks = _compute_wav_peaks(ov, bins_per_sec=16.0, min_bins=18, max_bins=84)
            if peaks:
                result["tts"][lid] = peaks
                continue
        m = man.get(lid)
        wav_rel = m.get("wav") if isinstance(m, dict) else None
        if not wav_rel:
            continue
        peaks = _compute_wav_peaks(ROOT / wav_rel, bins_per_sec=16.0, min_bins=18, max_bins=84)
        if peaks:
            result["tts"][lid] = peaks

    voc_p = p["work_dir"] / "01_separate/vocals.wav"
    if voc_p.exists():
        try:
            with wave.open(str(voc_p), "rb") as w:
                if w.getsampwidth() == 2:
                    sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
                    for l in lines:
                        lid = str(l["id"])
                        s0 = max(0, int(float(l.get("start", 0)) * sr))
                        e0 = min(nframes, int(float(l.get("end", 0)) * sr))
                        if e0 <= s0:
                            continue
                        w.setpos(s0)
                        dur = (e0 - s0) / max(1, sr)
                        bins = max(18, min(84, int(dur * 16)))
                        raw = w.readframes(e0 - s0)
                        result["orig"][lid] = _peaks_from_pcm16(raw, ch, bins=bins)
        except Exception:
            pass

    nv_p = p["work_dir"] / "01_separate/no_vocals.wav"
    if nv_p.exists():
        result["bg"] = _compute_wav_peaks(nv_p, bins_per_sec=3.5, min_bins=80, max_bins=360)

    for c in _load_extra_audio(p["work_dir"]):
        fp = p["work_dir"] / c["file"]
        peaks = _compute_wav_peaks(fp, bins_per_sec=14.0, min_bins=20, max_bins=160)
        if peaks:
            result["extra"][c["id"]] = peaks

    return result


async def handle_waveforms(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    data = await asyncio.to_thread(_compute_project_waveforms, p)
    return web.json_response(data)


async def handle_upload_extra_audio(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)

    reader = await request.multipart()
    start_sec = 0.0
    volume = 1.0
    orig_name = "audio.mp3"
    raw_bytes = b""

    async for part in reader:
        if part.name == "start":
            try:
                start_sec = max(0.0, round(float((await part.text()).strip()), 2))
            except Exception:
                start_sec = 0.0
        elif part.name == "volume":
            try:
                volume = max(0.0, min(3.0, round(float((await part.text()).strip()), 2)))
            except Exception:
                volume = 1.0
        elif part.name == "file":
            orig_name = Path(part.filename or "audio.mp3").name
            raw_bytes = await part.read(decode=False)

    if not raw_bytes:
        return web.json_response({"error": "Audio fayl yuborilmadi"}, status=400)

    extra_dir = p["work_dir"] / "extra_audio"
    extra_dir.mkdir(parents=True, exist_ok=True)
    cid = f"ea_{uuid.uuid4().hex[:8]}"
    ext = Path(orig_name).suffix or ".mp3"
    raw_path = extra_dir / f"{cid}_raw{ext}"
    wav_path = extra_dir / f"{cid}.wav"
    raw_path.write_bytes(raw_bytes)

    rc, out = await run_subproc([
        FFMPEG_BIN, "-y", "-i", str(raw_path),
        "-ac", "2", "-ar", "44100", "-sample_fmt", "s16",
        str(wav_path),
    ])
    try:
        raw_path.unlink(missing_ok=True)
    except Exception:
        pass
    if rc != 0 or not wav_path.exists():
        return web.json_response({"error": f"Audio konvertatsiya xatosi: {out[-300:]}"}, status=400)

    dur = 1.0
    try:
        with wave.open(str(wav_path), "rb") as w:
            dur = round(w.getnframes() / max(1, w.getframerate()), 2)
    except Exception:
        pass

    peaks = await asyncio.to_thread(_compute_wav_peaks, wav_path, 14.0, 20, 160)
    clip = {
        "id": cid,
        "name": orig_name,
        "file": f"extra_audio/{cid}.wav",
        "start": start_sec,
        "duration": dur,
        "volume": volume,
    }
    clips = _load_extra_audio(p["work_dir"])
    clips.append(clip)
    _save_extra_audio(p["work_dir"], clips)
    return web.json_response({"ok": True, "clip": clip, "peaks": peaks})


async def handle_update_extra_audio(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    cid = request.match_info["cid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = await request.json()
    clips = _load_extra_audio(p["work_dir"])
    target = next((c for c in clips if c["id"] == cid), None)
    if not target:
        return web.json_response({"error": "Klip topilmadi"}, status=404)
    if "start" in body and body["start"] is not None:
        target["start"] = max(0.0, round(float(body["start"]), 2))
    if "volume" in body and body["volume"] is not None:
        target["volume"] = max(0.0, min(3.0, round(float(body["volume"]), 2)))
    if "name" in body and body["name"]:
        target["name"] = str(body["name"])
    _save_extra_audio(p["work_dir"], clips)
    return web.json_response({"ok": True, "clip": target})


async def handle_delete_extra_audio(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    cid = request.match_info["cid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    clips = _load_extra_audio(p["work_dir"])
    target = next((c for c in clips if c["id"] == cid), None)
    if not target:
        return web.json_response({"error": "Klip topilmadi"}, status=404)
    clips = [c for c in clips if c["id"] != cid]
    _save_extra_audio(p["work_dir"], clips)
    fp = p["work_dir"] / target["file"]
    try:
        fp.unlink(missing_ok=True)
    except Exception:
        pass
    return web.json_response({"ok": True, "deleted": cid})


async def handle_extra_audio_file(request: web.Request) -> web.StreamResponse:
    pid = request.match_info["pid"]
    cid = request.match_info["cid"]
    p = discover_projects().get(pid)
    if not p:
        return web.Response(status=404)
    clips = _load_extra_audio(p["work_dir"])
    target = next((c for c in clips if c["id"] == cid), None)
    if not target:
        return web.Response(status=404)
    fp = p["work_dir"] / target["file"]
    return web.FileResponse(fp) if fp.exists() else web.Response(status=404)


async def handle_rename_speaker(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = await request.json()
    speaker_id = str(body.get("speaker_id", "")).strip()
    new_name = str(body.get("new_name", "")).strip()
    if not speaker_id:
        return web.json_response({"error": "speaker_id majburiy"}, status=400)
    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    meta = script.setdefault("meta", {})
    names = meta.setdefault("speaker_names", {})
    if new_name:
        names[speaker_id] = new_name
    else:
        names.pop(speaker_id, None)
    p["script_path"].write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return web.json_response({"ok": True, "speaker_id": speaker_id, "new_name": new_name})


async def handle_auto_shorten(request: web.Request) -> web.Response:
    """✂️ Faqat SIG'MADI bo'lgan qatorlarni Gemini bilan ma'nosini saqlab qisqartiradi, faqat o'shalarni qayta TTS qilib remix qiladi."""
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    if not p["orig_video"]:
        return web.json_response({"error": "Asl video topilmadi"}, status=400)

    fit_p = p["work_dir"] / "mix/elevenlabs/fit.json"
    if not fit_p.exists():
        return web.json_response({"error": "Avval videoni yig'ing (fit.json topilmadi)"}, status=400)

    fit_data = json.loads(fit_p.read_text(encoding="utf-8"))
    overrun_rows = [r for r in fit_data.get("lines", []) if r.get("status") == "SIG'MADI"]
    if not overrun_rows:
        return web.json_response({"ok": True, "shortened_count": 0, "message": "Barcha qatorlar allaqachon joyiga sig'gan!"})

    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    line_by_id = {str(l["id"]): l for l in script.get("lines", [])}

    payload = []
    for r in overrun_rows:
        lid = str(r["id"])
        l = line_by_id.get(lid)
        if not l:
            continue
        cur_uz = (l.get("uz") or "").strip()
        tts_s = max(0.5, float(r.get("tts_s") or 1.5))
        avail_s = max(0.4, float(r.get("avail_s") or 1.0))
        ratio = min(0.85, max(0.40, (avail_s / tts_s) * 0.92))
        target_chars = max(5, int(round(len(cur_uz) * ratio)))
        payload.append({
            "id": lid,
            "src": l.get("src", ""),
            "current_uz": cur_uz,
            "tts_seconds": tts_s,
            "available_seconds": avail_s,
            "target_max_chars": target_chars,
        })

    if not payload:
        return web.json_response({"ok": True, "shortened_count": 0, "message": "Qisqartirish uchun qator topilmadi"})

    gem_key = ENV.get("GEMINI_API_KEY", "")
    if not gem_key:
        return web.json_response({"error": "GEMINI_API_KEY .env da topilmadi"}, status=400)

    prompt = (
        "You are an expert Uzbek movie dubbing dialogue tightener (ADR lip-sync editor).\n"
        "Each Uzbek dubbing line below overflowed its time slot ('tts_seconds' > 'available_seconds').\n"
        "Rewrite EACH line in vivid, natural spoken Uzbek so that it keeps the exact meaning/humor, "
        "stays STRICTLY <= 'target_max_chars' characters, and ALWAYS preserves Uzbek o' and g' apostrophes.\n"
        "Spell out numbers in Uzbek words. Do NOT use hyphens.\n"
        "Return ONLY valid JSON array: [{\"id\":\"1\",\"uz\":\"...\",\"tts_text\":\"...\"}].\n\n"
        f"Lines:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    def _call_gemini() -> list[dict[str, Any]]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=90) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        txt = d["candidates"][0]["content"]["parts"][0]["text"]
        m = re.search(r"\[.*\]", txt, flags=re.S)
        if not m:
            raise RuntimeError("Gemini JSON qaytarmadi")
        return json.loads(m.group(0))

    try:
        rewritten = await asyncio.to_thread(_call_gemini)
    except Exception as e:
        return web.json_response({"error": f"Gemini qisqartirish xatosi: {e}"}, status=500)

    changed_ids: list[str] = []
    changes_log: list[dict[str, str]] = []
    for item in rewritten:
        lid = str(item.get("id", ""))
        l = line_by_id.get(lid)
        new_uz = (item.get("uz") or "").strip()
        if not l or not new_uz or new_uz == l.get("uz"):
            continue
        new_tts = (item.get("tts_text") or new_uz).strip()
        old_uz = l.get("uz", "")
        l["uz"] = new_uz
        l["tts_text"] = new_tts
        changed_ids.append(lid)
        changes_log.append({"id": lid, "old": old_uz, "new": new_uz})

    if not changed_ids:
        return web.json_response({"ok": True, "shortened_count": 0, "message": "Qisqartirishga o'zgarish bo'lmadi"})

    p["script_path"].write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 1) Faqat qisqartirilgan qatorlar uchun TTS
    tts_cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "tts",
        "--lines", ",".join(changed_ids),
        "--force",
        "--allow-paid",
        "--paid-char-budget", "50000",
        "--tts-workers", "3",
    ]
    rc1, out1 = await run_subproc(tts_cmd)
    if rc1 != 0:
        return web.json_response({"error": f"TTS xatosi: {out1[-500:]}"}, status=500)

    # 2) Videoni qayta yig'ish (mix + check)
    body_req = {}
    try:
        body_req = await request.json()
    except Exception:
        pass
    mix_cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "mix,check",
        "--out-dir", str(p["out_dir"]),
        "--max-tempo", str(body_req.get("max_tempo", 1.20)),
    ]
    rc2, out2 = await run_subproc(mix_cmd)
    if rc2 != 0:
        return web.json_response({"error": f"Remix xatosi: {out2[-500:]}"}, status=500)

    new_fit = json.loads(fit_p.read_text(encoding="utf-8")) if fit_p.exists() else {}
    rem_overruns = sum(1 for r in new_fit.get("lines", []) if r.get("status") == "SIG'MADI")
    return web.json_response({
        "ok": True,
        "shortened_count": len(changed_ids),
        "remaining_overruns": rem_overruns,
        "changes": changes_log,
    })


def create_app() -> web.Application:
    app = web.Application(client_max_size=4 * 1024 * 1024 * 1024)  # 4 GB gacha video yuklash
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/projects", handle_list_projects)
    app.router.add_get("/api/projects/{pid}", handle_get_project)
    app.router.add_get("/api/projects/{pid}/waveforms", handle_waveforms)
    app.router.add_post("/api/projects/{pid}/rename-speaker", handle_rename_speaker)
    app.router.add_post("/api/projects/{pid}/extra-audio", handle_upload_extra_audio)
    app.router.add_put("/api/projects/{pid}/extra-audio/{cid}", handle_update_extra_audio)
    app.router.add_delete("/api/projects/{pid}/extra-audio/{cid}", handle_delete_extra_audio)
    app.router.add_get("/api/projects/{pid}/extra-audio/{cid}/audio", handle_extra_audio_file)
    app.router.add_post("/api/projects/upload", handle_upload_batch)
    app.router.add_put("/api/projects/{pid}/lines/{lid}", handle_update_line)
    app.router.add_post("/api/projects/{pid}/lines/{lid}/regen", handle_regen_line)
    app.router.add_post("/api/projects/{pid}/lines/{lid}/sts", handle_sts_line)
    app.router.add_post("/api/projects/{pid}/remix", handle_remix)
    app.router.add_post("/api/projects/{pid}/auto-shorten", handle_auto_shorten)
    app.router.add_post("/api/projects/{pid}/qa", handle_run_qa)
    app.router.add_post("/api/projects/{pid}/auto-cast", handle_run_auto_cast)
    app.router.add_get("/api/projects/{pid}/media/{kind}", handle_media)
    app.router.add_get("/api/projects/{pid}/line_audio/{which}/{lid}", handle_line_audio)
    app.router.add_get("/api/aliases", handle_get_aliases)
    app.router.add_put("/api/aliases", handle_put_aliases)
    app.router.add_delete("/api/voices/{vid}", handle_delete_voice)
    app.router.add_get("/api/events", handle_sse)
    if str(STUDIO_DIR) not in sys.path:
        sys.path.insert(0, str(STUDIO_DIR))
    import editor_api
    editor_api.register_editor_routes(app)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="UzDub Studio Web Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"🎬 UzDub Studio ishga tushdi: http://{a.host}:{a.port}", flush=True)
    web.run_app(create_app(), host=a.host, port=a.port, print=None)


if __name__ == "__main__":
    main()
