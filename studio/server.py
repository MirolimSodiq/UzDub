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
import hashlib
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
sys.path[:0] = [str(ROOT/"tools"),str(ROOT)]
import pipeline_state as ps
import workflow
if ps.is_offline_mode():
    ps.activate_offline()
STUDIO_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "work"
OUTPUT_DIR = ROOT / "output"
INPUT_DIR = ROOT / "input"
ALIASES_FILE = ROOT / "pronunciation_aliases.json"
VOICE_LOCKS_FILE = ROOT / "voice_locks.json"
PYTHON_BIN = sys.executable
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE_BIN = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"


def load_env() -> dict[str, str]:
    if ps.is_offline_mode():
        return {k:v for k,v in os.environ.items() if not k.endswith(("_API_KEY","_TOKEN"))}
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '/usr/bin:/bin')}"
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    # This workspace has a separate base installation. Import only the
    # service keys explicitly requested by the online launcher.
    if os.environ.get("DUB_CREDENTIAL_FILE"):
        source = Path(os.environ["DUB_CREDENTIAL_FILE"])
        if source.is_file():
            for entry in source.read_text(encoding="utf-8").splitlines():
                key, sep, val = entry.partition("=")
                if sep and key.strip() in {"ELEVENLABS_API_KEY", "GEMINI_API_KEY"}:
                    env.setdefault(key.strip(), val.strip().strip('"').strip("'"))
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
        if not src_path.is_file() and (wdir / "source.mp4").is_file():
            src_path = wdir / "source.mp4"

        dub_mp4 = odir / "dub_elevenlabs.mp4"
        qa_path = wdir / "qa_report.json"
        qa_issues = 0
        qa_score = None
        if qa_path.exists():
            try:
                qraw = json.loads(qa_path.read_text(encoding="utf-8"))
                stt_n = len(qraw.get("stt_issues", []))
                dqa = qraw.get("director_qa") or {}
                qa_issues = stt_n + int(dqa.get("errors", 0))
                if qa_issues == 0:
                    qa_issues = int(dqa.get("total", 0))
                if isinstance(dqa.get("score"), (int, float)):
                    qa_score = int(dqa["score"])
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
            "orig_video": src_path if src_path.is_file() else None,
            "dub_video": dub_mp4 if dub_mp4.exists() else None,
            "srt_path": odir / "dub_elevenlabs.srt",
            "duration": script.get("meta", {}).get("duration", 0),
            "line_count": len(script.get("lines", [])),
            "nonverbal_count": len(script.get("nonverbal", [])),
            "qa_issues": qa_issues,
            "qa_score": qa_score,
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
        env=load_env() if ps.is_offline_mode() else ENV,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    out, _ = await proc.communicate()
    return proc.returncode or 0, out.decode("utf-8", errors="replace")


# ==================== ELEVENLABS & CLAUDE HELPERS ====================
def _load_voice_locks() -> dict[str, Any]:
    if not VOICE_LOCKS_FILE.exists():
        return {"locks": {}}
    try:
        data = json.loads(VOICE_LOCKS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("locks"), dict):
            return data
    except Exception:
        pass
    return {"locks": {}}


def _save_voice_locks(data: dict[str, Any]) -> None:
    VOICE_LOCKS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _cosine_sim_lists(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    return dot / max(na * nb, 1e-9)


def _match_voice_lock(
    cname_norm: str,
    spk_gender: str,
    emb: list[float] | None,
    locks_map: dict[str, dict[str, Any]],
    generic_names: set[str],
) -> tuple[str, dict[str, Any]] | None:
    """Personaj nomi yoki CAM++ 192-dim embeddingi (cos>=0.78) orqali Voice Lock qoidasini topadi.
    Nafaqaga chiqarilgan (retired) ovozlarga qulflangan eski yozuvlar yangi kastingda o'tkazib yuboriladi."""
    if not locks_map:
        return None
    from auto_cast import is_retired_voice
    # 1) Aniq personaj nomi bo'yicha qulf (masalan "po", "shifu", "tigress")
    if cname_norm and len(cname_norm) >= 2 and cname_norm not in generic_names and not cname_norm.startswith("speaker"):
        lk = locks_map.get(cname_norm)
        if isinstance(lk, dict) and lk.get("voice_id") and not is_retired_voice(lk.get("voice_id", ""), lk.get("voice_name", "")):
            lg = str(lk.get("gender") or "")
            if not lg or not spk_gender or lg == spk_gender:
                return "name_lock", lk
    # 2) Serial qismlari orasida nomsiz ham CAM++ embedding o'xshashligi (>=0.78 + bir xil jins)
    if emb:
        best_lk = None
        best_sim = 0.0
        for lk in locks_map.values():
            if not isinstance(lk, dict) or not lk.get("voice_id") or not lk.get("embedding"):
                continue
            if is_retired_voice(lk.get("voice_id", ""), lk.get("voice_name", "")):
                continue
            lg = str(lk.get("gender") or "")
            if lg and spk_gender and lg != spk_gender:
                continue
            sim = _cosine_sim_lists(emb, lk.get("embedding"))
            if sim >= 0.78 and sim > best_sim:
                best_sim = sim
                best_lk = lk
        if best_lk is not None:
            return f"cam_lock({best_sim:.2f})", best_lk
    return None


async def _run_fast_director_qa(wdir: Path, script_path: Path) -> None:
    """0 kreditlik, <1 soniyalik Rejissyor Avto-QA tekshiruvini avtomatik ishga tushiradi."""
    try:
        rc, out = await run_subproc([
            PYTHON_BIN, str(ROOT / "tools/qa_dub.py"),
            "--work", str(wdir),
            "--script", str(script_path),
            "--skip-stt",
        ])
        if rc != 0:
            print(f"[auto-qa] ogohlantirish (rc={rc}): {out[-300:]}", flush=True)
    except Exception as e:
        print(f"[auto-qa] xatosi: {e}", flush=True)


async def _postflight(work):
    # Keep model memory and offline environment out of the Studio process.
    async with DEMUCS_SEM:
        rc, log = await run_subproc([PYTHON_BIN, str(ROOT/"tools/uz_postflight.py"), str(work)])
    if rc:
        result = {"status":"unavailable", "errors":[log[-280:]], "lines":[]}
        ps.atomic_write_json(work/"uz_postflight.json", result)
        return result
    return workflow.read(work/"uz_postflight.json")


def el_api_key() -> str:
    ps.guard_network_call("voice_service")
    k = ENV.get("ELEVENLABS_API_KEY", "")
    if not k:
        raise RuntimeError("ELEVENLABS_API_KEY .env da topilmadi")
    return k


def el_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"xi-api-key": el_api_key()})
    ps.guard_network_call("external")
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
    ps.guard_network_call("external")
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def el_delete_voice(voice_id: str) -> None:
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/voices/{voice_id}",
        headers={"xi-api-key": el_api_key()},
        method="DELETE",
    )
    try:
        ps.guard_network_call("external")
        with urllib.request.urlopen(req, timeout=30):
            pass
    except Exception:
        pass


def _validate_asr_timestamps(voc_path: Path, utts: list[dict]) -> int:
    """ASR bitta-ikkita so'zga 9-30 soniya cho'zib yuborgan bo'lsa (masalan '#119 What? 30.9s'),
    vocals.wav energiyasi (VAD) orqali haqiqiy nutq oralig'ini topib chegarani tuzatadi."""
    if not voc_path.exists() or not utts:
        return 0
    fixed = 0
    try:
        with wave.open(str(voc_path), "rb") as w:
            if w.getsampwidth() != 2:
                return 0
            sr, ch, nframes = w.getframerate(), w.getnchannels(), w.getnframes()
            hop = max(1, int(sr * 0.02))  # 20ms kadrlar
            for u in utts:
                st = float(u["start"])
                en = float(u["end"])
                dur = en - st
                wcnt = max(1, len(re.findall(r"\w+", u.get("text", ""))))
                # Shubhali cho'zilgan segment: masalan 1 so'z >3.0s yoki so'z boshiga >1.8s
                if dur <= max(3.0, wcnt * 1.8):
                    continue
                s0 = max(0, int(st * sr))
                e0 = min(nframes, int(en * sr))
                if e0 - s0 < hop * 10:
                    continue
                w.setpos(s0)
                raw = w.readframes(e0 - s0)
                samples = array.array("h")
                samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
                total_mono = len(samples) // max(1, ch)
                nf = total_mono // hop
                if nf < 5:
                    continue
                frame_dbs: list[float] = []
                step = max(1, ch)
                for fi in range(nf):
                    base_i = fi * hop * step
                    end_i = base_i + hop * step
                    acc = 0.0
                    cnt = 0
                    for j in range(base_i, end_i, step * 4):
                        v = samples[j] / 32768.0
                        acc += v * v
                        cnt += 1
                    rms = math.sqrt(acc / max(1, cnt))
                    frame_dbs.append(20.0 * math.log10(max(rms, 1e-6)))
                peak_db = max(frame_dbs)
                if peak_db < -50.0:
                    continue
                thresh = max(peak_db - 20.0, -46.0)
                # Faol nutq orolchalarini yig'ish (<= 0.35s bo'shliqlarni birlashtiramiz)
                islands: list[list[int]] = []
                cur_s: int | None = None
                for fi, dbv in enumerate(frame_dbs):
                    if dbv >= thresh:
                        if cur_s is None:
                            cur_s = fi
                    elif cur_s is not None:
                        islands.append([cur_s, fi])
                        cur_s = None
                if cur_s is not None:
                    islands.append([cur_s, nf])
                merged: list[list[int]] = []
                for a_i, b_i in islands:
                    if merged and (a_i - merged[-1][1]) * 0.02 <= 0.35:
                        merged[-1][1] = b_i
                    else:
                        merged.append([a_i, b_i])
                if not merged:
                    continue
                # Scribe CTC cho'zilgan segmentlarda haqiqiy nutq har doim oxirgi (end) chegaraga yopishadi!
                # Shuning uchun oxirgi 3.0s ichida tugaydigan eng oxirgi faol nutq orolchasini olamiz.
                max_expected = max(1.3, wcnt * 0.75 + 0.45)
                best_isl = None
                for a_i, b_i in reversed(merged):
                    isl_dur = (b_i - a_i) * 0.02
                    if isl_dur < 0.10:
                        continue
                    isl_peak = max(frame_dbs[a_i:b_i])
                    if isl_peak < peak_db - 22.0:
                        continue
                    dist_from_end = (nf - b_i) * 0.02
                    if dist_from_end <= 3.0:
                        best_isl = (a_i, b_i)
                        break
                if best_isl is None:
                    # Zaxira: oxirga yaqin va baland orolcha
                    valid_isl = [
                        (a_i, b_i) for a_i, b_i in merged
                        if (b_i - a_i) * 0.02 >= 0.10 and max(frame_dbs[a_i:b_i]) >= peak_db - 20.0
                    ]
                    if valid_isl:
                        best_isl = valid_isl[-1]
                if best_isl is not None:
                    raw_s = st + best_isl[0] * 0.02
                    raw_e = st + best_isl[1] * 0.02
                    # Agar oxirgi orolcha ichida oldindan shovqin ulanib uzun (> max_expected) bo'lsa, oxirga qisqartiramiz
                    if (raw_e - raw_s) > max_expected * 1.8:
                        raw_s = max(raw_s, raw_e - max_expected)
                    new_st = round(max(st, raw_s - 0.06), 3)
                    new_en = round(min(en, raw_e + 0.08), 3)
                    if new_en - new_st < 0.30:
                        new_st = round(max(st, new_en - 0.35), 3)
                    if (new_en - new_st) < dur * 0.72:
                        u["asr_fixed_from"] = [round(st, 2), round(en, 2)]
                        u.update(needs_review=True,timing_confidence="low",timing_source="vad_long",
                                 search_interval=[st,en],review_reason="ASR cho‘zilgan. Vaqtni tinglab tekshiring.")
                        u["start"] = new_st
                        u["end"] = new_en
                        fixed += 1
                        print(f"[asr-vad] Tuzatildi '{u['text'][:24]}': {st:.2f}->{en:.2f} ({dur:.1f}s) => {new_st:.2f}->{new_en:.2f} ({new_en-new_st:.2f}s)", flush=True)
    except Exception as e:
        print(f"[asr-vad] ogohlantirish: {e}", flush=True)
    return fixed


def _clean_and_merge_utts(
    utts: list[dict[str, Any]],
    total_dur: float = 0.0,
    voc_path: Path | None = None,
    scene_cuts: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Tarjimadan oldin ASR natijasini v2 qoidalari bilan tozalaydi:
    - Haqiqiy dublikatlarni birlashtiradi, lekin turli mazmundagi bir vaqtli olomon gaplarini YO'QOTMAYDI.
    - Bitta spikerning uzilgan bo'laklarini kadr chegarasi va mustaqil qisqa javoblarni buzmasdan birlashtiradi.
    - Nol/qisqa (<=0.15s) segmentlarni vocals.wav VAD orqali haqiqiy nutq boshlanishiga qayta joylashtiradi."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from asr_dialogue import clean_and_merge_utts_v2

    cleaned, _crowd_alts = clean_and_merge_utts_v2(
        utts, total_dur=total_dur, voc_path=voc_path, scene_cuts=scene_cuts
    )
    return cleaned


def _compute_delivery_hints(voc_path: Path, utts: list[dict]) -> None:
    """Asl vocals.wav dan ko'p-belgili ijro uslubini (masofa vs pichirlash ajratilgan holda) baholaydi."""
    if not utts:
        return
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from delivery_engine import analyze_dialogue_delivery

    indexed = []
    for idx, u in enumerate(utts, 1):
        u_copy = dict(u)
        u_copy.setdefault("id", str(idx))
        indexed.append(u_copy)
    plans = analyze_dialogue_delivery(voc_path, indexed)
    style_to_legacy = {
        "shouting": "LOUD/SHOUTING",
        "whisper": "WHISPER/QUIET",
        "calm": "QUIET",
        "projecting": "NATURAL",
        "normal": "NATURAL",
        "strained": "LOUD/SHOUTING",
    }
    for u, ui in zip(utts, indexed):
        p = plans.get(str(ui["id"]))
        if not p:
            continue
        u["orig_rel_db"] = p["orig_rel_db"]
        u["delivery_plan"] = p
        if p["pace"] == "fast" and p["delivery_style"] == "normal":
            u["delivery"] = "RUSHED/URGENT"
        elif p["pace"] == "slow" and p["delivery_style"] == "normal":
            u["delivery"] = "SLOW/DRAMATIC"
        else:
            u["delivery"] = style_to_legacy.get(p["delivery_style"], "NATURAL")


_PLAIN_Q_SHOUT_DB = 6.5
_LOUD_TAG_PAT = re.compile(r"\[\s*(?:shouting|screaming|yelling|roaring|panicked|furious)\s*\]", flags=re.I)
_ANGRY_TAG_PAT = re.compile(r"\[\s*angry\s*\]", flags=re.I)
_WHISPER_TAG_PAT = re.compile(r"\[\s*whispers?\s*\]", flags=re.I)
_SOFT_TAG_PAT = re.compile(r"\[\s*softly\s*\]", flags=re.I)


def _sanitize_emotion_tags(
    el_tags: str,
    orig_rel_db: float | None,
    delivery: str = "NATURAL",
    src_text: str = "",
    fx: str = "cinema_close",
) -> str:
    """Yagona resolve_delivery_plan orqali ziddiyatli/takroriy teglar va uzoq masofada pichirlashni bartaraf etadi."""
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from delivery_engine import resolve_delivery_plan

    style_map = {
        "LOUD/SHOUTING": "shouting",
        "WHISPER/QUIET": "whisper",
        "QUIET": "calm",
    }
    plan = resolve_delivery_plan(
        {
            "src": src_text,
            "fx": fx,
            "orig_rel_db": orig_rel_db,
            "emotion": {"el_tags": el_tags},
        },
        analysis={"delivery_style": style_map.get(delivery, "normal"), "orig_rel_db": orig_rel_db, "acoustics": fx},
    )
    return plan["el_tags"]


def _build_translation_prompt(
    utts: list[dict],
    source_lang: str,
    start_id: int = 1,
    glossary: dict[str, str] | None = None,
    max_total_speed: float = 1.25,
) -> str:
    from asr_dialogue import compute_line_timing_budget
    payload = []
    for i, u in enumerate(utts):
        secs = round(max(0.25, u["end"] - u["start"]), 2)
        bud = compute_line_timing_budget(
            utts, i, max_total_speed=max_total_speed, delivery=u.get("delivery", "NATURAL"),
        )
        item = {
            "id": str(start_id + i),
            "speaker": u["speaker"],
            "seconds": secs,
            "available_seconds": bud["avail_s"],
            "max_chars": bud["target_max_chars"],
            "max_syllables": bud["target_max_syllables"],
            "max_total_speed": bud["max_total_speed"],
            "delivery": u.get("delivery", "NATURAL"),
            "text": u["text"],
        }
        if u.get("orig_rel_db") is not None:
            item["orig_rel_db"] = u["orig_rel_db"]
        payload.append(item)

    gloss_block = ""
    if glossary:
        gloss_block = (
            "\nCONSISTENT FILM GLOSSARY (you MUST reuse these exact Uzbek spellings for names & terms):\n"
            + json.dumps(glossary, ensure_ascii=False)
            + "\n"
        )
    return (
        f"You are an elite cinema & Uzbek dubbing director translating from {source_lang} into vivid, natural spoken Uzbek (Latin script).\n"
        f"{gloss_block}"
        "Rules:\n"
        "Preserve intention, sarcasm/irony, relationships, roles/professions, intentional repetition, numbers, negation, and register ('sen' vs 'siz') across adjacent turns. "
        "Translate idioms, exclamations, and surprises as authentic spoken Uzbek reactions — never literal calques or textbook wordiness.\n"
        "1. REAL TIMING BUDGET (<= 1.25x TOTAL CAP): Every Uzbek line MUST fit inside 'max_chars' AND 'max_syllables' "
        "(computed from 'available_seconds', neighbor turns, and safe shift). "
        "For short lines (<1.2s), write only 1-3 punchy spoken words. NEVER pad short lines.\n"
        "   - SHORT RESPONSES BY CONTEXT: When acknowledging being addressed/summoned (e.g. 'Excuse me.' -> 'Oh, yeah?' or 'Hey.' -> 'Yes?'), "
        "use 'Labbay?' if time fits, or 'Ha, eshitaman.' ONLY if >=0.95s is available — NEVER bare fragile 'Ha?'. "
        "Do NOT blanket-translate confirming 'Yes.'/'Yeah.', interrupted directions ('Yeah, it's-' -> 'Ha, ana...'), "
        "negatives ('No.' -> 'Yo'q!'), or proper names as 'Labbay'. Avoid aspirated/breathy tags ('[whispers]', '[softly]', '[sighs]', '[curious]') on 1-syllable replies.\n"
        "2. SPLIT TURNS & ADDRESSES: Read adjacent turns from the same speaker together so split honorifics/clauses stay grammatically natural in Uzbek "
        "(e.g. proper title order like '<Name> xonim' / 'janob <Name>') without dropping any line.\n"
        "3. NUMBERS & NEGATION: Keep EVERY number/ordinal and EVERY negation intact. Spell out numbers in Uzbek words inside 'tts_text' (never leave raw digits in 'tts_text').\n"
        "4. UZBEK ORTHOGRAPHY & TTS: ALWAYS preserve every o' and g' apostrophe in BOTH 'uz' and 'tts_text'. "
        "Respect Uzbek x/h spelling (e.g. 'xohlamayman', 'ham', 'hozir', 'hech' — never 'hohlamayman' or 'xam'). "
        "NEVER leave untranslated English fillers ('uh', 'um') in Uzbek lines. Avoid unnecessary hyphens or extra commas in 'tts_text' that cause robotic TTS pauses.\n"
        "5. NATURAL ACTING TAGS matched to 'delivery' and 'orig_rel_db': Pick 1 fitting ElevenLabs v4 tag in 'el_tags' (or 2 tags ONLY for intense action/comedy). "
        "Examples: '[casual]', '[calm]', '[curious]', '[playful]', '[serious]', '[confident]', '[sarcastic] [chuckles]', '[angry] [shouting]', '[panicked] [shouting]', '[sad]', '[dramatic]'.\n"
        "   - NEVER use '[shouting]', '[screaming]', or '[panicked]' when 'orig_rel_db' is < +4.0 dB or on ordinary questions ('?')!\n"
        "   - NEVER use '[whispers]' OR '[softly]' on normal quiet/distant lines — use '[casual]' or '[calm]' instead!\n"
        "   - NEVER overuse '[urgent] [rushed]' on normal dialogue.\n"
        "6. CONSISTENCY: Keep character names, professions/role titles, and formal/informal address ('siz' vs 'sen') consistent across the entire scene.\n"
        "7. Choose 'fx': 'cinema_close' for normal dialogue, 'thought' for inner monologue, 'video' for phone/radio/screen, 'pa' for loudspeakers.\n"
        "8. EXACT IDs ONLY: Keep EVERY exact 'id' from the input unchanged with NO missing, foreign, or duplicate IDs!\n"
        "Return ONLY valid JSON object:\n"
        "{\"glossary\": {\"Original Term\": \"Uzbek Term\"}, \"lines\": [{\"id\":\"1\",\"uz\":\"...\",\"tts_text\":\"...\",\"el_tags\":\"[casual]\",\"fx\":\"cinema_close\"}]}\n\n"
        f"Lines:\n{json.dumps(payload, ensure_ascii=False)}"
    )


def _google_translate_free(text: str, sl: str = "auto", tl: str = "uz") -> str:
    import urllib.parse
    q = urllib.parse.urlencode({"client": "gtx", "sl": sl or "auto", "tl": tl, "dt": "t", "q": text})
    req = urllib.request.Request(
        f"https://translate.googleapis.com/translate_a/single?{q}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    ps.guard_network_call("external")
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    return "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()


def _parse_translation_llm_payload(
    txt: str,
    expected_ids: list[str],
    start_id: int,
) -> tuple[dict[str, dict], dict[str, str]] | None:
    """LLM qaytargan JSON (yangi {glossary, lines} yoki eski [...]) dan ID ni siljitmasdan lug'atga ajratadi."""
    parsed = None
    try:
        parsed = json.loads(txt)
    except Exception:
        m_obj = re.search(r"\{.*\}", txt, flags=re.S)
        m_arr = re.search(r"\[.*\]", txt, flags=re.S)
        for cand in (m_obj, m_arr):
            if cand:
                try:
                    parsed = json.loads(cand.group(0))
                    break
                except Exception:
                    continue
    if parsed is None:
        return None

    arr: list[dict] = []
    gloss: dict[str, str] = {}
    if isinstance(parsed, dict):
        raw_lines = parsed.get("lines")
        if isinstance(raw_lines, list):
            arr = [x for x in raw_lines if isinstance(x, dict)]
        raw_g = parsed.get("glossary")
        if isinstance(raw_g, dict):
            for k, v in raw_g.items():
                ks, vs = str(k).strip(), str(v).strip()
                if ks and vs and len(ks) <= 48 and len(vs) <= 48:
                    gloss[ks] = vs
    elif isinstance(parsed, list):
        arr = [x for x in parsed if isinstance(x, dict)]

    if not arr:
        return None

    exp_set = set(expected_ids)
    id_counts: dict[str, int] = {}
    for item in arr:
        rid = str(item.get("id", "")).strip()
        if rid:
            id_counts[rid] = id_counts.get(rid, 0) + 1
    mapped: dict[str, dict] = {}
    for item in arr:
        rid = str(item.get("id", "")).strip()
        if rid in exp_set and id_counts.get(rid, 0) == 1:
            mapped[rid] = item

    # Agar model global start_id o'rniga 1..N lokal ID qaytargan bo'lsa (faqat aniq va dublikatsiz mos tushganda!)
    if not mapped and start_id > 1:
        local_set = {str(i + 1) for i in range(len(expected_ids))}
        for item in arr:
            rid = str(item.get("id", "")).strip()
            if rid in local_set and id_counts.get(rid, 0) == 1:
                gid = str(start_id + int(rid) - 1)
                item = dict(item)
                item["id"] = gid
                mapped[gid] = item

    if len(mapped) < max(1, len(expected_ids) // 2):
        return None
    return mapped, gloss


DEFAULT_TRANSLATION_MODEL = "gemini-3.5-flash-lite"
CLI_TRANSLATION_MODELS = (
    "auto-cli",
    "agy-sonnet",
    "agy-neon",
    "claude-cli",
)
ALLOWED_TRANSLATION_MODELS = (
    *CLI_TRANSLATION_MODELS,
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "local",
)
LOCAL_LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"


def is_scene_editor_enabled() -> bool:
    """Scene-aware Uzbek translation toggle (default ON; reversible via UZ_SCENE_EDITOR=0)."""
    raw = os.environ.get("UZ_SCENE_EDITOR")
    if raw is None:
        raw = ENV.get("UZ_SCENE_EDITOR", "1")
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def resolve_translation_model(model_override: str | None = None) -> str:
    """Resolves allowlisted translation model from per-job override or UZ_TRANSLATION_MODEL."""
    raw = model_override if (model_override is not None and str(model_override).strip()) else os.environ.get("UZ_TRANSLATION_MODEL")
    if raw is None:
        raw = ENV.get("UZ_TRANSLATION_MODEL", DEFAULT_TRANSLATION_MODEL)
    cand = str(raw or "").strip().lower()
    if cand in ALLOWED_TRANSLATION_MODELS:
        return cand
    if cand:
        print(f"[translate] Ruxsat etilmagan UZ_TRANSLATION_MODEL='{cand}', standart '{DEFAULT_TRANSLATION_MODEL}' ishlatiladi", flush=True)
    return DEFAULT_TRANSLATION_MODEL


def _gemini_model_schedule(primary_model: str) -> tuple[tuple[str, float], ...]:
    """Bounded <=4 attempt Gemini schedule (no increase in retries vs legacy)."""
    if primary_model == "gemini-2.5-flash":
        return (
            ("gemini-2.5-flash", 2.5),
            ("gemini-2.5-flash", 5.0),
            ("gemini-2.5-flash-lite", 2.0),
            ("gemini-2.5-flash", 0.0),
        )
    if primary_model == "gemini-2.5-flash-lite":
        return (
            ("gemini-2.5-flash-lite", 2.5),
            ("gemini-2.5-flash-lite", 5.0),
            ("gemini-2.5-flash", 2.0),
            ("gemini-2.5-flash-lite", 0.0),
        )
    return (
        (primary_model, 2.5),
        (primary_model, 5.0),
        ("gemini-2.5-flash-lite", 2.0),
        ("gemini-2.5-flash", 0.0),
    )


def _call_local_llm(prompt: str) -> str:
    """Explicit local-only OpenAI-compatible llama-server call (127.0.0.1:8080, no credentials, offline-guarded)."""
    ps.guard_network_call("local_llm")
    local_model = (os.environ.get("UZ_LOCAL_LLM_MODEL") or ENV.get("UZ_LOCAL_LLM_MODEL") or "local").strip()
    body = json.dumps({
        "model": local_model,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        LOCAL_LLM_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    return str(d["choices"][0]["message"]["content"])


def _invoke_translation_llm(
    prompt: str,
    parser_fn: Any,
    *,
    model_choice: str | None = None,
) -> tuple[Any, str] | None:
    """Invokes configured translation LLM (Gemini 3.5/3.1/2.5 or explicit local-only llama-server).
    No sampling params for Gemini 3.5; no increase in retries; local mode never falls back to cloud."""
    chosen = resolve_translation_model(model_choice)
    if chosen in CLI_TRANSLATION_MODELS:
        try:
            from cli_translation import call_cli
            txt = call_cli(prompt, chosen)
            res = parser_fn(txt)
            if res:
                return res, chosen
        except Exception as e:
            print(f"[translate] CLI ({chosen}) xatosi (paid API fallback yo'q): {e}", flush=True)
        return None
    if chosen == "local":
        try:
            txt = _call_local_llm(prompt)
            res = parser_fn(txt)
            if res:
                return res, "local"
        except Exception as e:
            print(f"[translate] local LLM xatosi (cloud fallback yo'q): {e}", flush=True)
        return None

    gem_key = os.environ.get("GEMINI_API_KEY") or ENV.get("GEMINI_API_KEY", "")
    if gem_key:
        for gmodel, wait_s in _gemini_model_schedule(chosen):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{gmodel}:generateContent?key={gem_key}"
                # No sampling params (temperature/topP/topK) — Gemini 3.5 safe config
                body = json.dumps({
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                ps.guard_network_call("external")
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read().decode("utf-8"))
                txt = d["candidates"][0]["content"]["parts"][0]["text"]
                res = parser_fn(txt)
                if res:
                    return res, gmodel
            except ps.OfflineModeError as e:
                print(f"[translate] oflayn himoya ({gmodel}): {e}", flush=True)
                return None
            except Exception as e:
                print(f"[translate] {gmodel} bo'lak xatosi: {e}", flush=True)
                if wait_s > 0:
                    time.sleep(wait_s)

    oai_key = os.environ.get("OPENAI_API_KEY") or ENV.get("OPENAI_API_KEY", "")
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
            ps.guard_network_call("external")
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["choices"][0]["message"]["content"]
            res = parser_fn(txt)
            if res:
                return res, "gpt-4o-mini"
        except ps.OfflineModeError as e:
            print(f"[translate] oflayn himoya (OpenAI): {e}", flush=True)
            return None
        except Exception as e:
            print(f"[translate] OpenAI o'tkazib yuborildi: {e}", flush=True)

    ant_key = os.environ.get("ANTHROPIC_API_KEY") or ENV.get("ANTHROPIC_API_KEY", "")
    if ant_key:
        try:
            ps.guard_network_call("external")
            import anthropic
            client = anthropic.Anthropic(api_key=ant_key)
            resp = client.messages.create(
                model="claude-sonnet-4-20250514", max_tokens=8192,
                messages=[{"role": "user", "content": prompt}],
            )
            txt = next(b.text for b in resp.content if b.type == "text").strip()
            res = parser_fn(txt)
            if res:
                return res, "claude-sonnet-4"
        except ps.OfflineModeError as e:
            print(f"[translate] oflayn himoya (Claude): {e}", flush=True)
            return None
        except Exception as e:
            print(f"[translate] Claude o'tkazib yuborildi (balans/xato): {e}", flush=True)
    return None


def _translate_batch_llm(
    batch_utts: list[dict],
    source_lang: str,
    start_id: int = 1,
    glossary: dict[str, str] | None = None,
    *,
    model_choice: str | None = None,
) -> tuple[dict[str, dict], dict[str, str], str] | None:
    """30 talik bo'lakni konfiguratsiya qilingan Gemini (yoki local) / OpenAI / Claude orqali tarjima qiladi."""
    prompt = _build_translation_prompt(batch_utts, source_lang, start_id=start_id, glossary=glossary)
    expected_ids = [str(start_id + i) for i in range(len(batch_utts))]
    out = _invoke_translation_llm(
        prompt,
        lambda txt: _parse_translation_llm_payload(txt, expected_ids, start_id),
        model_choice=model_choice,
    )
    if not out:
        return None
    (mapped, gloss), used_model = out
    return mapped, gloss, used_model


def _build_guarded_fallback_line(
    u: dict[str, Any],
    gid: str,
    sl: str,
    bad_llm_reason: str,
    *,
    allow_cloud_fallback: bool = True,
    error_model: str = "local_error",
) -> dict[str, Any]:
    if allow_cloud_fallback:
        try:
            uz = _google_translate_free(u["text"], sl=sl, tl="uz")
        except Exception:
            uz = u["text"]
    else:
        uz = u["text"]
    deliv = u.get("delivery", "NATURAL")
    if deliv == "LOUD/SHOUTING":
        tag = "[excited]"
    elif deliv == "SLOW/DRAMATIC":
        tag = "[dramatic]"
    elif deliv == "QUIET":
        tag = "[calm]"
    else:
        tag = "[casual]"
    tag = _sanitize_emotion_tags(tag, u.get("orig_rel_db"), deliv, src_text=u.get("text", ""))
    fb_rec: dict[str, Any] = {
        "id": gid,
        "uz": uz,
        "tts_text": uz,
        "el_tags": tag,
        "fx": "cinema_close",
        "translation_model": "google_translate" if allow_cloud_fallback else error_model,
    }
    if u.get("scene_id"):
        fb_rec["scene_id"] = str(u["scene_id"])
    if bad_llm_reason or uz == u["text"] or not allow_cloud_fallback:
        fb_rec["needs_review"] = True
        fb_rec["review_blocking"] = True
        fb_rec["review_reason"] = bad_llm_reason or (
            f"Tarjima javobi olinmadi ({error_model}, paid API fallback o'chirilgan)"
            if not allow_cloud_fallback
            else "Tarjima fallback bilan qolgan — TTS oldidan ko'rik kerak"
        )
    return fb_rec


def translate_lines_auto(
    utts: list[dict],
    source_lang: str,
    *,
    scene_cuts: list[float] | None = None,
    use_scene_editor: bool | None = None,
    max_total_speed: float = 1.25,
    translation_model: str | None = None,
    cache_dir: Path | str | None = None,
    eight_stage: bool = False,
) -> list[dict]:
    """Avto tarjima zanjiri: standart holda sahna-ongli `scene_editor` (<=30 qatorli bo'laklar,
    global ID/byudjet, lug'at/murojaat davomiyligi, xavfsiz tanlash va fallback himoyasi);
    `UZ_SCENE_EDITOR=0` bilan eski 30-qatorli rejimga qaytadi (CLI rejimi doim scene_editor)."""
    if not utts:
        return []
    sl = source_lang if source_lang and source_lang != "auto" else "auto"
    chosen_model = resolve_translation_model(translation_model)
    is_cli = chosen_model in CLI_TRANSLATION_MODELS
    allow_cloud_fb = chosen_model != "local" and not is_cli
    err_model = "local_error" if chosen_model == "local" else f"{chosen_model}_error"
    scene_mode = True if is_cli else (is_scene_editor_enabled() if use_scene_editor is None else bool(use_scene_editor))
    cache_root = Path(cache_dir) if cache_dir else None

    if scene_mode:
        from scene_editor import (
            apply_scene_editor_chunk_results,
            build_scene_chunks,
            build_scene_continuity_state,
            build_scene_editor_prompt,
            pack_scene_chunks_into_batches,
            parse_scene_editor_response,
        )

        raw_chunks = build_scene_chunks(
            utts,
            scene_cuts=scene_cuts,
            max_editable_lines=28,
            max_whole_scene_lines=30,
            start_id=1,
            max_total_speed=max_total_speed,
        )
        batches = pack_scene_chunks_into_batches(raw_chunks, max_batch_lines=30)
        continuity = build_scene_continuity_state()
        all_results: list[dict] = []

        for batch in batches:
            ed_lines = batch["editable_lines"]
            ed_ids = batch["editable_ids"]
            start_id = int(ed_ids[0]) if ed_ids and str(ed_ids[0]).isdigit() else 1
            prompt = build_scene_editor_prompt(
                batch,
                source_lang=source_lang,
                continuity=continuity,
                budgets=batch["budgets"],
                full_variants=eight_stage,
            )
            cache_file: Path | None = None
            llm_out: tuple[Any, str] | None = None
            if cache_root is not None:
                c_hash = hashlib.sha256(f"{chosen_model}\n{prompt}".encode("utf-8")).hexdigest()[:24]
                cache_file = cache_root / f"{c_hash}.json"
                if cache_file.exists():
                    try:
                        cached_txt = cache_file.read_text(encoding="utf-8")
                        cached_parsed = parse_scene_editor_response(cached_txt, ed_ids, start_id=start_id)
                        if cached_parsed and not (cached_parsed.get("missing_ids") or cached_parsed.get("duplicate_ids")):
                            llm_out = (cached_parsed, chosen_model)
                    except Exception:
                        llm_out = None
            if llm_out is None:
                captured_raw: list[str] = []

                def _parse_and_capture(txt: str, _ids: list[str] = ed_ids, _sid: int = start_id) -> Any:
                    parsed = parse_scene_editor_response(txt, _ids, start_id=_sid)
                    if parsed and not (parsed.get("missing_ids") or parsed.get("duplicate_ids")):
                        captured_raw.clear()
                        captured_raw.append(txt)
                    return parsed

                llm_out = _invoke_translation_llm(
                    prompt,
                    _parse_and_capture,
                    model_choice=chosen_model,
                )
                if llm_out and cache_file is not None and captured_raw:
                    try:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(captured_raw[0], encoding="utf-8")
                    except Exception:
                        pass
            parsed_payload, used_model = (llm_out[0], llm_out[1]) if llm_out else (None, "fallback")
            applied = apply_scene_editor_chunk_results(
                batch,
                parsed_payload,
                budgets=batch["budgets"],
                continuity=continuity,
                fallback_by_id=None,
                translation_model=used_model,
            )
            continuity = applied["updated_continuity"]
            for line_obj in ed_lines:
                gid = str(line_obj["id"])
                dec = applied["decisions"][gid]
                if dec["use_fallback"] or not isinstance(dec.get("selected"), dict):
                    fb_rec = _build_guarded_fallback_line(
                        line_obj,
                        gid,
                        sl,
                        dec.get("review_reason") or ("LLM javobi olinmadi" if not llm_out else ""),
                        allow_cloud_fallback=allow_cloud_fb,
                        error_model=err_model,
                    )
                    fb_rec["scene_editor_fallback"] = True
                    all_results.append(fb_rec)
                    continue
                rec = dict(dec["selected"])
                rec["el_tags"] = _sanitize_emotion_tags(
                    rec.get("el_tags") or "[casual]",
                    line_obj.get("orig_rel_db"),
                    line_obj.get("delivery", "NATURAL"),
                    src_text=line_obj.get("text", ""),
                    fx=rec.get("fx") or "cinema_close",
                )
                if eight_stage:
                    rec["dub_options"] = [v for v in dec["evaluated_candidates"] if v.get("valid")]
                    rec["variant_count"] = len(dec["evaluated_candidates"])
                all_results.append(rec)
        return all_results

    batch_size = 30
    all_results = []
    rolling_glossary: dict[str, str] = {}

    for offset in range(0, len(utts), batch_size):
        chunk = utts[offset : offset + batch_size]
        llm_out = _translate_batch_llm(
            chunk, source_lang, start_id=offset + 1, glossary=rolling_glossary or None, model_choice=chosen_model
        )
        mapped: dict[str, dict] = {}
        used_model = "google_translate" if allow_cloud_fb else err_model
        if llm_out:
            mapped, batch_gloss, used_model = llm_out
            for k, v in batch_gloss.items():
                if len(rolling_glossary) < 40 and k not in rolling_glossary:
                    rolling_glossary[k] = v

        from asr_dialogue import compute_line_timing_budget
        from translation_qa import validate_translation_batch_items
        expected_ids = [str(offset + i + 1) for i in range(len(chunk))]
        utts_by_id = {str(offset + i + 1): u for i, u in enumerate(chunk)}
        budget_by_id = {
            str(offset + i + 1): compute_line_timing_budget(chunk, i, delivery=u.get("delivery", "NATURAL"))
            for i, u in enumerate(chunk)
        }
        qa_checks = validate_translation_batch_items(mapped, expected_ids, utts_by_id, budget_by_id)

        # Har bir qatorni aynan o'z ID si bo'yicha yig'amiz (1 qator tushib qolsa qolganlari siljib ketmaydi!)
        for i, u in enumerate(chunk):
            gid = str(offset + i + 1)
            item = mapped.get(gid)
            qchk = qa_checks.get(gid) or {}
            raw_uz_val = item.get("uz") if isinstance(item, dict) else None
            has_tts_k = isinstance(item, dict) and "tts_text" in item and item.get("tts_text") is not None
            raw_tts_val = item.get("tts_text") if has_tts_k else raw_uz_val
            types_ok = isinstance(raw_uz_val, str) and isinstance(raw_tts_val, str) and bool(raw_uz_val.strip()) and bool(raw_tts_val.strip())
            if item and types_ok:
                el_tags = _sanitize_emotion_tags(
                    item.get("el_tags") or "[casual]",
                    u.get("orig_rel_db"),
                    u.get("delivery", "NATURAL"),
                    src_text=u.get("text", ""),
                )
                rec = {
                    "id": gid,
                    "uz": raw_uz_val.strip(),
                    "tts_text": raw_tts_val.strip(),
                    "el_tags": el_tags,
                    "fx": str(item.get("fx") or "cinema_close").strip(),
                    "translation_model": used_model,
                }
                if qchk.get("needs_review"):
                    rec["needs_review"] = True
                    rec["review_reason"] = qchk.get("review_reason", "")
                if qchk.get("review_blocking"):
                    rec["review_blocking"] = True
                all_results.append(rec)
                continue

            bad_llm_reason = qchk.get("review_reason") or ("LLM javobida noto'g'ri tur yoki bo'sh/dublikat qator" if llm_out else "")
            all_results.append(
                _build_guarded_fallback_line(u, gid, sl, bad_llm_reason, allow_cloud_fallback=allow_cloud_fb)
            )
    return all_results


def build_script_lines_from_utts(
    utts: list[dict[str, Any]],
    tr_list: list[dict[str, Any]],
    dur: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Builds final script.json lines from prepared utterances + translation output,
    carrying role/confidence and timing/translation review metadata cleanly."""
    tr_map = {str(x["id"]): x for x in tr_list}
    lines: list[dict[str, Any]] = []
    speakers_seen: list[str] = []
    carry_tr_keys = (
        "scene_signal", "dub_options", "variant_count",
        "scene_id",
        "scene_role",
        "role_confidence",
        "plot_relevant",
        "selected_candidate",
        "estimated_sec_nnls",
        "natural_budget_s",
        "max_budget_s",
        "intentional_source_overlap",
        "address_style",
        "foreign_kept",
        "scene_editor_fallback",
    )
    for i, u in enumerate(utts):
        lid = str(u.get("id") or (i + 1))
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
        line: dict[str, Any] = {
            "id": lid,
            "speaker": u["speaker"],
            "start": round(u["start"], 2),
            "end": round(u["end"], 2),
            "orig_start": round(u["start"], 2),
            "orig_end": round(u["end"], 2),
            "max_end": round(max(u["end"] + 0.15, nxt_st - 0.06), 2),
            "src": u["text"],
            "uz": uz,
            "tts_text": tts_t,
            "fx": tr.get("fx") or "cinema_close",
            "emotion": {"el_tags": tr.get("el_tags") or "[casual]"},
            "translation_model": tr.get("translation_model", ""),
        }
        for k in carry_tr_keys:
            if k in tr and tr[k] is not None:
                line[k] = tr[k]
            elif k in u and u[k] is not None:
                line[k] = u[k]
        if tr.get("review_blocking"):
            line["review_blocking"] = True

        # Merge translation review metadata with timing/ASR review metadata from `workflow.enrich`
        tr_needs_review = bool(tr.get("needs_review"))
        tr_reason = str(tr.get("review_reason") or "").strip()
        workflow.enrich(line, u)
        u_needs_review = bool(line.get("needs_review"))
        u_reason = str(line.get("review_reason") or "").strip()
        if tr_needs_review or u_needs_review:
            line["needs_review"] = True
            reasons = [r for r in (u_reason, tr_reason) if r]
            if reasons:
                line["review_reason"] = " | ".join(dict.fromkeys(reasons))
        lines.append(line)

    ps.ensure_line_uids(lines)
    return lines, speakers_seen


def prepare_from_asr(asr_data, voc, dur):
    from asr_dialogue import HONORIFIC_END_RE, clean_and_merge_utts_v2
    words = [w for w in asr_data.get("words", []) if w.get("type") == "word"]
    cuts = sorted(float(c) for c in (asr_data.get("scene_cuts") or []))
    utts: list[dict[str, Any]] = []
    for w in words:
        spk = w.get("speaker_id") or "speaker_0"
        st, en, txt = float(w["start"]), float(w["end"]), w["text"]
        if utts and utts[-1]["speaker"] == spk and st - utts[-1]["end"] <= 0.50:
            prev_t = utts[-1]["text"]
            is_open = not prev_t.endswith((".", "!", "?"))
            is_hon = bool(HONORIFIC_END_RE.search(prev_t)) and not any(utts[-1]["end"] < c < st for c in cuts)
            if is_open or is_hon:
                utts[-1]["end"] = en
                utts[-1]["text"] += " " + txt
                continue
        utts.append({"speaker": spk, "start": st, "end": en, "text": txt})
    if "segments" in asr_data:
        utts=[dict(start=r["start"],end=r["end"],speaker=r.get("speaker","speaker_0"),
                   text=r.get("text") or r.get("ja","")) for r in asr_data["segments"] if not r.get("nonverbal")]
    utts=[u for u in utts if any(c.isalnum() for c in u["text"])]
    utts,crowd=clean_and_merge_utts_v2(utts,total_dur=dur,voc_path=voc,scene_cuts=asr_data.get("scene_cuts"))
    _validate_asr_timestamps(voc,utts)
    _compute_delivery_hints(voc,utts)
    return utts,crowd


def rebuild_from_asr(a):
    import workflow
    folder=a.work
    source=folder/"02_asr/scribe.json"
    if not source.exists():
        source=source.with_name("segments.json")
    if not source.is_file():
        raise ValueError("Saqlangan ASR yo‘q")
    voc=folder/"01_separate/vocals.wav"
    original=a.script.read_text()
    old=json.loads(original)
    data=workflow.read(source)
    rows,alts=prepare_from_asr(data,voc,data.get("audio_duration_secs",old.get("meta",{}).get("duration",0)))
    if not rows:
        raise ValueError("ASR nutqsiz. Avvalgi loyiha saqlandi.")
    rebuilt=workflow.resegment(folder,old,rows,alts,a.engine)
    report=workflow.read(folder/"auto_cast_report.json")
    voices=workflow.read(a.voices)
    if a.engine=="elevenlabs":
        rebuilt["cast_review"]=workflow.cast(rebuilt,voices,report)
    # Always stage the draft. An incomplete translation must never replace an edited project.
    with ps.project_lock(folder):
        ps.atomic_write_json(folder/"reanalyzed.draft.json",rebuilt)
        if (rebuilt["lineage"]["conflicts"] or any(x.get("needs_review") or not x.get("uz")
                for x in rebuilt["lines"]) or any(x["needs_review"] for x in rebuilt.get("cast_review",{}).values())):
            raise SystemExit("Ko‘rib chiqish kerak: reanalyzed.draft.json. Mavjud script saqlandi.")
        if workflow.read(a.script)!=json.loads(original):
            raise RuntimeError("Parallel tahrir aniqlandi")
        ps.atomic_write_json(folder/("script-"+ps.sha256_json(json.loads(original))+".backup.json"),json.loads(original))
        ps.atomic_write_json(a.script,rebuilt)
    ps.record_stage_state(folder,"segment",{"asr":ps.file_fingerprint(source),"vocals":ps.file_fingerprint(voc)},
                          {},{"script":ps.file_fingerprint(a.script)})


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

        utts, crowd = await asyncio.to_thread(prepare_from_asr,asr_data,sep_dir/"vocals.wav",dur)
        if not utts:
            raise RuntimeError("Videoda nutq topilmadi.")

        # 4. Tarjima (sahna-ongli scene_editor standart, UZ_SCENE_EDITOR=0 bilan qaytariladi)
        job_tr_model = str(opts.get("translation_model") or "").strip() or None
        resolved_tr_model = resolve_translation_model(job_tr_model)
        pro = resolved_tr_model in CLI_TRANSLATION_MODELS
        cap = float(opts.get("max_tempo") or 1.25)
        if pro:
            from scene_signals import enrich
            update_job(job_id, status="translating", progress=56, message="1/8 · Kadr va ovoz tahlili")
            signals = await asyncio.to_thread(enrich, utts, video_path, sep_dir / "vocals.wav")
            ps.atomic_write_json(wdir / "01_signals.json", signals)
        update_job(job_id, status="translating", progress=58, message=f"O'zbekchaga tarjima ({resolved_tr_model}, {len(utts)} qator)...")
        tr_list = await asyncio.to_thread(
            translate_lines_auto,
            utts,
            src_lang,
            scene_cuts=asr_data.get("scene_cuts"),
            translation_model=job_tr_model,
            cache_dir=wdir / "03_translate_cache",
            eight_stage=pro, max_total_speed=cap,
        )
        lines, speakers_seen = build_script_lines_from_utts(utts, tr_list, dur)
        script = {
            "crowd_review":crowd,
            "meta": {
                "title": opts.get("title") or video_path.stem,
                "source": str(video_path.relative_to(ROOT)),
                "duration": round(dur, 2),
                "source_lang": src_lang,
                "translation_mode": "scene_editor" if (is_scene_editor_enabled() or resolved_tr_model in CLI_TRANSLATION_MODELS) else "legacy",
                "translation_model": resolved_tr_model,
                "eight_stage": pro,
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
        if ac_rc != 0:
            print(f"[auto_cast] XATOLIK (rc={ac_rc}): {ac_out[-500:]}", flush=True)
        # script.json yangilangan bo'lishi mumkin (personaj nomlari + jins + kino akustikasi)
        script = json.loads((wdir / "script.json").read_text(encoding="utf-8"))
        if ac_rc != 0:
            script.setdefault("meta", {})["auto_cast_warning"] = f"auto_cast rc={ac_rc}: {ac_out[-240:].strip()}"
            (wdir / "script.json").write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lines = script.get("lines", [])
        speakers_seen = list(dict.fromkeys(l["speaker"] for l in lines))
        ac_report = {}
        ac_rep_p = wdir / "auto_cast_report.json"
        if ac_rep_p.exists():
            ac_report = json.loads(ac_rep_p.read_text(encoding="utf-8"))

        avmode=opts.get("av_mode","live")
        if avmode in ("live","audio"):
            update_job(job_id,status="casting",progress=66,message="Yuz va ovoz tekshirilmoqda")
            rc_av,avlog=await run_subproc([PYTHON_BIN,str(ROOT/"tools/active_cast.py"),str(wdir),
                "--video",str(video_path),"--mode",avmode])
            if rc_av:
                ac_report["av_warning"]=avlog[-280:]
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

        # Asosiy bosh qahramonlarga (sarlavhadagi ism / is_lead / aniq nomli qahramon) fon personajlaridan ('Student', 'Basketball Player') OLDIN ovoz beramiz!
        generic_names = {
            "man", "woman", "boy", "girl", "child", "kid", "male", "female", "person",
            "speaker", "character", "voice", "unknown", "narrator", "guard", "soldier",
            "driver", "doctor", "police", "officer", "boss", "master", "elder", "friend",
            "student", "basketball player", "player", "bully", "crowd", "teacher", "coach",
            "erkak", "ayol", "bola", "qiz", "yigit", "ustoz", "qariya", "askar", "odam",
            "bosh qahramon", "qahramon", "personaj", "noma'lum",
        }
        title_l = re.sub(r"[^a-z0-9]+", " ", str(script.get("meta", {}).get("title") or "").lower())

        def _cast_priority(spk_id: str) -> tuple[int, int, int, float]:
            ci = cast_speakers.get(spk_id, {})
            cn = re.sub(r"\s+", " ", str(ci.get("character_name") or "").strip()).lower()
            is_named = bool(cn and len(cn) >= 2 and cn not in generic_names and not cn.startswith("speaker") and not cn.startswith("cam_"))
            in_title = 1 if (is_named and any(tok in title_l.split() for tok in cn.split() if len(tok) >= 3)) else 0
            is_lead = 1 if (ci.get("is_lead") and is_named) else 0
            return (in_title, is_lead, 1 if is_named else 0, float(ci.get("speech_sec", 0.0)))

        cast_order = sorted(speakers_seen, key=_cast_priority, reverse=True)
        assigned_voices: dict[str, dict[str, Any]] = {}
        # Global Voice Lock + CAM++ spiker embeddinglari + same_voice_pairs
        locks_map = _load_voice_locks().get("locks", {})
        emb_by_spk: dict[str, list[float]] = {}
        emb_p = wdir / "speaker_embeddings.json"
        if emb_p.exists():
            try:
                emb_raw = json.loads(emb_p.read_text(encoding="utf-8")).get("speakers", {})
                for sk, sv in emb_raw.items():
                    if isinstance(sv, dict) and isinstance(sv.get("embedding"), list):
                        emb_by_spk[sk] = sv["embedding"]
            except Exception:
                pass
        cam_same_map: dict[str, list[str]] = {}
        for pair in (ac_report.get("campplus", {}).get("same_voice_pairs") or []):
            a_s, b_s = pair.get("a"), pair.get("b")
            if a_s and b_s:
                cam_same_map.setdefault(a_s, []).append(b_s)
                cam_same_map.setdefault(b_s, []).append(a_s)

        from casting_policy import select_batch_speaker_voice
        named_char_voices: dict[tuple[str, str], tuple[str, str, str]] = {}
        blocked_speculative_merges: list[dict[str, Any]] = []

        with wave.open(str(sep_dir / "vocals.wav"), "rb") as vw:
            sr, ch, sw = vw.getframerate(), vw.getnchannels(), vw.getsampwidth()
            for spk in cast_order:
                cinfo = cast_speakers.get(spk, {})
                script_char_arch = str(script.get("characters", {}).get(spk, {}).get("archetype") or "")
                spk_lines = [l for l in lines if l["speaker"] == spk]
                outlier_set = set(cinfo.get("outlier_line_ids", []))
                spans = [(l["start"], l["end"]) for l in spk_lines if str(l["id"]) not in outlier_set]
                if not spans:
                    spans = [(l["start"], l["end"]) for l in spk_lines]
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

                sel = select_batch_speaker_voice(
                    spk,
                    cinfo,
                    script_char_arch,
                    spk_lines,
                    generic_names=generic_names,
                    locks_map=locks_map,
                    emb_by_spk=emb_by_spk,
                    match_voice_lock_fn=_match_voice_lock,
                    named_char_voices=named_char_voices,
                    cam_same_map=cam_same_map,
                    assigned_voices=assigned_voices,
                    used_bank_ids=used_bank_ids,
                    bank_cfg=bank_cfg,
                    all_el_voices=all_el_voices,
                    match_el_voice_fn=ac_mod.match_elevenlabs_voice,
                    arch_gender_fn=ac_mod.archetype_gender,
                    auto_clone=bool(opts.get("auto_clone", False)),
                    total_d=total_d,
                    min_clone_sec=min_clone_sec,
                )
                if sel.get("blocked_merge"):
                    blocked_speculative_merges.append(sel["blocked_merge"])

                arch = sel["archetype"]
                vid, vname = sel["voice_id"], sel["voice_name"]
                is_locked = bool(sel["is_locked"])
                lock_src = sel["lock_source"]
                stab_override = sel["stab_override"]

                if sel["decision"] == "auto_clone":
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
                        vid, vname = ac_mod.match_elevenlabs_voice(
                            arch, bank_cfg, all_el_voices, used_bank_ids,
                            age_band=str(sel.get("age_band") or "unknown"),
                        )
                    if sel["can_share_char"] and vid and (sel["cname_norm"], sel["spk_gender"]) not in named_char_voices:
                        named_char_voices[(sel["cname_norm"], sel["spk_gender"])] = (vid, vname, spk)

                arch_cfg = bank_cfg.get("archetypes", {}).get(arch, {})
                v_entry: dict[str, Any] = {
                    "voice_id": vid,
                    "voice_name": vname,
                    "archetype": arch,
                    "stability": stab_override if stab_override is not None else float(arch_cfg.get("stability", 0.48)),
                    "seed": 1986,
                }
                if is_locked:
                    v_entry["locked"] = True
                    v_entry["lock_source"] = lock_src
                if sel["decision"] == "gender_conflict_deferred":
                    v_entry["needs_review"] = True
                    v_entry["gender_conflict"] = True
                    v_entry["review_status"] = "gender_conflict_unassigned"
                elif sel["decision"] == "age_no_compatible_voice":
                    v_entry["needs_review"] = True
                    v_entry["review_status"] = "age_no_compatible_voice"
                if sel.get("age_band"):
                    v_entry["age_band"] = sel["age_band"]
                if (sel.get("age_fit") or {}).get("warning"):
                    v_entry["age_warning"] = sel["age_fit"]["warning"]
                assigned_voices[spk] = v_entry
        for spk in speakers_seen:
            if spk in assigned_voices:
                voices_cfg["elevenlabs"][spk] = assigned_voices[spk]
        ac_report["casting_guard"] = {"blocked_speculative_merges": blocked_speculative_merges}
        from director import av_for
        avail_vids = {str(v["voice_id"]) for v in all_el_voices if isinstance(v, dict) and v.get("voice_id")} or None
        workflow.cast(
            script, voices_cfg, ac_report,
            assign=True,
            av_data=av_for(wdir, lines, video_path),
            resolve_batch_collisions=True,
            available_voice_ids=avail_vids,
        )
        voices_cfg["elevenlabs"]["use_voice_profiles"]=True
        if pro:
            from dub_pipeline import review_and_fit
            update_job(job_id, status="translating", progress=70,
                       message="5–6/8 · Mustaqil tarjima tahriri va ovozga mos vaqt")
            await asyncio.to_thread(review_and_fit, wdir, script, voices_cfg, resolved_tr_model, cap=cap)
            lines = script["lines"]
            ps.atomic_write_json(wdir / "script.json", script)
        ps.atomic_write_json(ac_rep_p,ac_report)
        (wdir / "voices.json").write_text(json.dumps(voices_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        for stage in ("segment","translate","cast"):
            ps.record_stage_state(wdir,stage,{"asr":ps.file_fingerprint(wdir/"02_asr/scribe.json"),
                "vocals":ps.file_fingerprint(sep_dir/"vocals.wav")},{"source_lang":src_lang},
                {"script":ps.file_fingerprint(wdir/"script.json"),**({"voices":ps.file_fingerprint(wdir/"voices.json")} if stage=="cast" else {})})
        tts_blockers = collect_batch_tts_review_blockers(lines, voices_cfg, speakers_seen)
        if tts_blockers["blocked"]:
            update_job(
                job_id, status="needs_review", progress=72,
                message=tts_blockers["message"],
                project_id=pid,
            )
            return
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

        # 7. Avtomatik Rejissyor QA Gate (0 kredit, <1 soniya — barcha muammoli joylarni darhol belgilaydi!)
        update_job(job_id, status="qa", progress=95, message="Rejissyor Avto-QA tekshiruvi...")
        await _run_fast_director_qa(wdir, wdir / "script.json")
        if pro:
            update_job(job_id, status="qa", progress=97, message="8/8 · Mahalliy talaffuz va vaqt tekshiruvi")
            post = await _postflight(wdir)
            if post.get("status") != "passed":
                msg = ("Talaffuz yoki vaqtni tekshiring · " + str(post.get("flagged", 0)) + " qator"
                       if post.get("status") == "needs_review" else "Mahalliy talaffuz tekshiruvi tugamadi")
                update_job(job_id, status="needs_review", progress=100, message=msg, project_id=pid)
                return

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
    if ps.is_offline_mode():
        return web.json_response({"elevenlabs":{"error":"Oflayn rejim"},"clones":[],"jobs":list(BATCH_JOBS.values())})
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
    """voice_bank.json dagi barcha FAOL (retired bo'lmagan) doimiy UzBank_* ovozlarini qaytaradi."""
    from auto_cast import is_retired_voice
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
        # 1) Yangi ko'p ovozli voices[] massivi (har arxetipda 2-5+ ovoz!)
        v_list = cfg.get("voices")
        if isinstance(v_list, list):
            for idx, item in enumerate(v_list):
                if not isinstance(item, dict):
                    continue
                vid = str(item.get("voice_id") or "").strip()
                vname = str(item.get("voice_name") or item.get("name") or f"UzBank_{arch}_{idx + 1}").strip()
                sfile = str(item.get("sample_file") or "").strip()
                if not vid or vid in seen_vids or is_retired_voice(vid, vname, sfile, bank_cfg=bank):
                    continue
                seen_vids.add(vid)
                key = f"bank_{arch}" if idx == 0 and f"bank_{arch}" not in entries else f"bank_{arch}_{idx + 1}"
                style = str(item.get("style") or item.get("label") or cfg.get("label") or arch).strip()
                entries[key] = {
                    "voice_id": vid,
                    "voice_name": vname,
                    "archetype": arch,
                    "age_band": str(item.get("age_band") or cfg.get("age_band") or ""),
                    "stability": float(item.get("stability", cfg.get("stability", 0.48))),
                    "seed": 1986,
                }
                labels[key] = f"★ {vname} ({style})"
        # 2) Asosiy voice_id (eski format bilan 100% mos)
        vid = (cfg.get("voice_id") or "").strip()
        vname = cfg.get("voice_name") or f"UzBank_{arch}"
        sfile = str(cfg.get("sample_file") or "").strip()
        if vid and vid not in seen_vids and not is_retired_voice(vid, vname, sfile, bank_cfg=bank):
            seen_vids.add(vid)
            key = f"bank_{arch}" if f"bank_{arch}" not in entries else f"bank_{arch}_main"
            lbl = cfg.get("label") or arch
            entries[key] = {
                "voice_id": vid,
                "voice_name": vname,
                "archetype": arch,
                "age_band": str(cfg.get("age_band") or ""),
                "stability": float(cfg.get("stability", 0.48)),
                "seed": 1986,
            }
            labels[key] = f"★ {vname} ({lbl})"
    for arch, cfg in (bank.get("archetypes") or {}).items():
        if not isinstance(cfg, dict):
            continue
        alt_vid = (cfg.get("alt_voice_id") or "").strip()
        avname = cfg.get("alt_voice_name") or f"UzBank_{arch}_alt"
        if alt_vid and alt_vid not in seen_vids and not is_retired_voice(alt_vid, avname, bank_cfg=bank):
            seen_vids.add(alt_vid)
            akey = f"bank_{arch}_alt"
            entries[akey] = {
                "voice_id": alt_vid,
                "voice_name": avname,
                "archetype": arch,
                "age_band": str(cfg.get("age_band") or ""),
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
    director_qa: dict[str, Any] = {}
    qa_p = p["work_dir"] / "qa_report.json"
    if qa_p.exists():
        qa_raw = json.loads(qa_p.read_text(encoding="utf-8"))
        qa = {str(x["id"]): x for x in qa_raw.get("stt_issues", [])}
        director_qa = qa_raw.get("director_qa") or {}
    postflight = workflow.read(p["work_dir"] / "uz_postflight.json")
    for row in postflight.get("lines", []):
        if row.get("flags"):
            qa[str(row["id"])] = row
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
    sts_set = set(sts_overrides)

    # Stale TTS tekshiruvi: matn, emotsiya yoki spiker ovozi o'zgargan bo'lsa eski WAV eskirganini ko'rsatamiz
    stale_tts: list[str] = []
    import dub
    try:
        integrity=ps.verify_manifest_integrity(p["work_dir"],script,voices,"elevenlabs",dub.job_for,dub.job_hash,ROOT)
        stale_tts=[r["id"] for key in ("stale_lines","missing_lines") for r in integrity[key]]
    except ValueError:
        stale_tts=[str(l["id"]) for l in script["lines"] if str(l["id"]) not in sts_set]

    # Qulflangan spikerlar (Voice Lock): loyiha voices.json yoki global voice_locks.json
    global_locks = _load_voice_locks().get("locks", {})
    locked_speakers: dict[str, bool] = {}
    retired_speakers: dict[str, dict[str, str]] = {}
    from auto_cast import is_retired_voice, retired_voice_reassignment_hint
    for s in speakers:
        v_obj = el_voices.get(s) if isinstance(el_voices.get(s), dict) else {}
        base_n = (speaker_names.get(s) or (cast_spks.get(s) or {}).get("character_name") or "").strip().lower()
        locked_speakers[s] = bool(v_obj.get("locked") or (base_n and base_n in global_locks))
        if v_obj and is_retired_voice(v_obj.get("voice_id", ""), v_obj.get("voice_name", "")):
            retired_speakers[s] = retired_voice_reassignment_hint(v_obj.get("voice_id", ""), v_obj.get("voice_name", ""))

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
        "postflight_status": postflight.get("status"),
        "director_qa": director_qa,
        "manifest": manifest,
        "auto_cast": auto_cast,
        "extra_audio": extra_clips,
        "sts_overrides": sts_overrides,
        "stale_tts": stale_tts,
        "locked_speakers": locked_speakers,
        "retired_speakers": retired_speakers,
        "global_voice_locks": [
            {"key": k, "character_name": v.get("character_name", k), "voice_name": v.get("voice_name", ""), "archetype": v.get("archetype", "")}
            for k, v in global_locks.items() if isinstance(v, dict)
        ],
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

    previous_text = (target.get("uz"), target.get("tts_text"))
    prev_audio=_override_wav_path(p["work_dir"],target)
    if prev_audio.exists() and "speaker" in body:
        target["manual_audio_slug"]=prev_audio.stem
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
    # Timeline surilganda original vocals tahlil vaqti yo'qolmasligi uchun birinchi tahrirda orig_start/orig_end ni muhrlaymiz
    if ("start" in body or "end" in body) and target.get("orig_start") is None:
        target["orig_start"] = target.get("start")
        target["orig_end"] = target.get("end")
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
        target["manual_delivery_override"]=True
    if "uz" in body or "tts_text" in body:
        target["manual_translation"]=True
        if script.get("meta", {}).get("eight_stage") and previous_text != (target.get("uz"),target.get("tts_text")):
            if (str(target.get("uz") or "").strip() and str(target.get("tts_text") or "").strip()
                    and previous_text[1] != target.get("tts_text")
                    and target["tts_text"].strip() != str(target.get("src") or "").strip()):
                target.pop("uz_review",None)
                target.pop("voice_timing",None)
                target.pop("review_blocking",None)
                target.pop("review_reason",None)
                target["needs_review"]=False

    p["script_path"].write_text(json.dumps(script, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return web.json_response({"ok": True, "line": target})


def _line_slug(line: dict[str, Any]) -> str:
    i = str(line["id"])
    num = "".join(c for c in i if c.isdigit())
    suf = "".join(c for c in i if not c.isdigit())
    return f"L{int(num):02d}{suf}_{line['speaker']}" if num else f"L{i}_{line['speaker']}"


def _override_wav_path(work_dir: Path, line: dict[str, Any]) -> Path:
    return ps.override_path(work_dir,"elevenlabs",line)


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
    ps.guard_network_call("external")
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
        if old_ov.is_file():
            target["manual_audio_slug"]=old_ov.stem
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
    from auto_cast import is_retired_voice, retired_voice_reassignment_hint
    if is_retired_voice(vid, spk_cfg.get("voice_name", "")):
        hint = retired_voice_reassignment_hint(vid, spk_cfg.get("voice_name", ""))
        return web.json_response({"error": hint["message"], "code": "RETIRED_VOICE", "reassignment": hint}, status=400)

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
        if out_wav.is_file():
            shutil.copyfile(out_wav,out_wav.with_suffix(f".{time.time_ns()}.backup.wav"))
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

    # STS override faylini oldindan o'chirmaymiz — agar TTS xato bersa foydalanuvchi yozgan ovoz saqlanib qoladi!
    ov_to_clear: Path | None = None
    try:
        sc = json.loads(p["script_path"].read_text(encoding="utf-8"))
        tl = next((l for l in sc.get("lines", []) if str(l.get("id")) == str(lid)), None)
        if tl:
            if sc.get("meta",{}).get("eight_stage") and tl.get("review_blocking"):
                return web.json_response({"error":tl.get("review_reason") or "Tarjimani tahrirlang"},status=409)
            if p["voices_path"].exists():
                from auto_cast import is_retired_voice, retired_voice_reassignment_hint
                vcfg_chk = json.loads(p["voices_path"].read_text(encoding="utf-8")).get("elevenlabs", {})
                ov_vid = str(((tl.get("overrides") or {}).get("elevenlabs") or {}).get("voice_id") or "").strip()
                spk_cfg_chk = vcfg_chk.get(tl.get("speaker"), {}) if isinstance(vcfg_chk.get(tl.get("speaker")), dict) else {}
                eff_vid = ov_vid or str(spk_cfg_chk.get("voice_id") or "").strip()
                eff_vname = str(spk_cfg_chk.get("voice_name") or "") if not ov_vid else ""
                if is_retired_voice(eff_vid, eff_vname):
                    hint = retired_voice_reassignment_hint(eff_vid, eff_vname)
                    return web.json_response(
                        {"error": hint["message"], "code": "RETIRED_VOICE", "reassignment": hint},
                        status=400,
                    )
            cand_ov = _override_wav_path(p["work_dir"], tl)
            if cand_ov.exists():
                ov_to_clear = cand_ov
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
                    # Doimiy UzBank ovozi o'zgargan/yangilangan bo'lsa voice_bank.json dan yangi FAOL voice_id ni olamiz
                    from auto_cast import is_retired_voice
                    bank_p = ROOT / "voice_bank.json"
                    bank_cfg = json.loads(bank_p.read_text(encoding="utf-8")) if bank_p.exists() else {}
                    vname_wanted = str(spk_cfg.get("voice_name") or "")
                    matched = None
                    if not is_retired_voice(spk_cfg.get("voice_id", ""), vname_wanted, bank_cfg=bank_cfg):
                        for acfg in (bank_cfg.get("archetypes") or {}).values():
                            if isinstance(acfg, dict):
                                if vname_wanted and acfg.get("voice_name") == vname_wanted and acfg.get("voice_id") and not is_retired_voice(acfg["voice_id"], acfg["voice_name"], bank_cfg=bank_cfg):
                                    matched = (acfg["voice_id"], acfg["voice_name"])
                                    break
                                if vname_wanted and acfg.get("alt_voice_name") == vname_wanted and acfg.get("alt_voice_id") and not is_retired_voice(acfg["alt_voice_id"], acfg["alt_voice_name"], bank_cfg=bank_cfg):
                                    matched = (acfg["alt_voice_id"], acfg["alt_voice_name"])
                                    break
                    if not matched:
                        arch = spk_cfg.get("archetype", "male_mid")
                        a_info = bank_cfg.get("archetypes", {}).get(arch) or bank_cfg.get("archetypes", {}).get("male_mid", {})
                        if a_info.get("voice_id") and not is_retired_voice(a_info["voice_id"], a_info.get("voice_name", ""), bank_cfg=bank_cfg):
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
    # Faqat yangi TTS muvaffaqiyatli yaratilgandan so'ng eski STS override ni olib tashlaymiz
    if ov_to_clear is not None:
        try:
            ov_to_clear.rename(ov_to_clear.with_suffix(f".{time.time_ns()}.backup.wav"))
        except Exception:
            pass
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

    mix_preset = str(body.get("mix_preset") or "balanced").strip().lower()
    if mix_preset not in ("balanced", "cinema", "mobile"):
        mix_preset = "balanced"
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
        "--mix-preset", mix_preset,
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

    # Remixdan keyin Rejissyor Avto-QA ni ham darhol yangilaymiz (0 kredit, <1s)
    await _run_fast_director_qa(p["work_dir"], p["script_path"])
    if workflow.read(p["script_path"]).get("meta", {}).get("eight_stage"):
        await _postflight(p["work_dir"])
    return web.json_response({"ok": True, "log": out[-800:], "ts": int(time.time())})


async def handle_run_qa(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = {}
    try:
        if request.can_read_body:
            body = await request.json()
    except Exception:
        pass
    cmd = [
        PYTHON_BIN, str(ROOT / "tools/qa_dub.py"),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
    ]
    if body.get("fast", False):
        cmd.append("--skip-stt")
    rc, out = await run_subproc(cmd)
    if rc != 0:
        return web.json_response({"error": out[-600:]}, status=500)
    qa_p = p["work_dir"] / "qa_report.json"
    rep = json.loads(qa_p.read_text(encoding="utf-8")) if qa_p.exists() else {}
    return web.json_response({"ok": True, "report": rep, "log": out[-600:]})


async def handle_get_voice_locks(request: web.Request) -> web.Response:
    locks = _load_voice_locks().get("locks", {})
    items = [
        {
            "key": k,
            "character_name": v.get("character_name", k),
            "voice_id": v.get("voice_id", ""),
            "voice_name": v.get("voice_name", ""),
            "archetype": v.get("archetype", ""),
            "gender": v.get("gender", ""),
            "has_embedding": bool(v.get("embedding")),
        }
        for k, v in locks.items() if isinstance(v, dict)
    ]
    return web.json_response({"locks": items})


async def handle_toggle_voice_lock(request: web.Request) -> web.Response:
    """Personaj ovozini loyihada va global voice_locks.json da (CAM++ embedding bilan) qulflaydi/ochadi."""
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    body = await request.json()
    spk = str(body.get("speaker") or "").strip()
    if not spk:
        return web.json_response({"error": "speaker ko'rsatilishi kerak"}, status=400)

    vcfg = json.loads(p["voices_path"].read_text(encoding="utf-8")) if p["voices_path"].exists() else {"elevenlabs": {}}
    el_map = vcfg.setdefault("elevenlabs", {})
    v_obj = el_map.get(spk)
    if not isinstance(v_obj, dict) or not v_obj.get("voice_id"):
        return web.json_response({"error": f"'{spk}' uchun ovoz topilmadi"}, status=404)

    script = json.loads(p["script_path"].read_text(encoding="utf-8"))
    spk_names = script.get("meta", {}).get("speaker_names", {}) or {}
    c_info = (script.get("characters") or {}).get(spk) or {}
    char_name = str(body.get("character_name") or spk_names.get(spk) or c_info.get("name") or spk).strip()
    lock_key = re.sub(r"\s+", " ", char_name).lower()

    locks_data = _load_voice_locks()
    locks_map = locks_data.setdefault("locks", {})
    want_lock = body.get("locked")
    if want_lock is None:
        want_lock = not (bool(v_obj.get("locked")) or lock_key in locks_map)
    want_lock = bool(want_lock)

    v_obj["locked"] = want_lock
    v_obj["confirmed"] = want_lock
    el_map[spk] = v_obj
    p["voices_path"].write_text(json.dumps(vcfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # CAM++ embedding bo'lsa qulfga qo'shib saqlaymiz (keyingi qismlarda avtomatik tanish uchun!)
    emb_vec = None
    emb_p = p["work_dir"] / "speaker_embeddings.json"
    if emb_p.exists():
        try:
            e_raw = json.loads(emb_p.read_text(encoding="utf-8")).get("speakers", {})
            if isinstance(e_raw.get(spk), dict):
                emb_vec = e_raw[spk].get("embedding")
        except Exception:
            pass

    if want_lock:
        arch = str(v_obj.get("archetype") or c_info.get("archetype") or "male_mid")
        gender = str(c_info.get("gender") or ("female" if arch.startswith("female") else "child" if arch in ("child", "boy") else "male"))
        locks_map[lock_key] = {
            "character_name": char_name,
            "voice_id": v_obj["voice_id"],
            "voice_name": v_obj.get("voice_name", ""),
            "archetype": arch,
            "gender": gender,
            "stability": float(v_obj.get("stability", 0.48)),
            "embedding": emb_vec,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    else:
        locks_map.pop(lock_key, None)
    _save_voice_locks(locks_data)

    return web.json_response({
        "ok": True,
        "speaker": spk,
        "character_name": char_name,
        "locked": want_lock,
        "voice_name": v_obj.get("voice_name", ""),
        "has_embedding": bool(emb_vec),
    })


async def handle_delete_voice_lock(request: web.Request) -> web.Response:
    key = request.match_info["key"].strip().lower()
    data = _load_voice_locks()
    removed = data.get("locks", {}).pop(key, None) is not None
    _save_voice_locks(data)
    return web.json_response({"ok": True, "removed": removed, "key": key})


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
    with ps.project_lock(p["work_dir"]):
        voices=workflow.read(p["voices_path"])
        from director import av_for
        sc=workflow.read(p["script_path"])
        workflow.cast(sc,voices,rep,assign=True,av_data=av_for(p["work_dir"],sc["lines"],p["orig_video"]))
        ps.atomic_write_json(p["work_dir"]/"voices.json",voices)
        ps.atomic_write_json(ac_p,rep)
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
        if part.name in ("source_lang", "max_tempo", "tts_workers", "av_mode", "translation_model"):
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
        wav = ps.wav_path(p["work_dir"],"elevenlabs",m["wav"],ROOT)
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
        peaks = _compute_wav_peaks(ps.wav_path(p["work_dir"],"elevenlabs",wav_rel,ROOT), bins_per_sec=16.0, min_bins=18, max_bins=84)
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


def prepare_auto_shorten_payload(
    script: dict[str, Any],
    fit_data: dict[str, Any],
    work_dir: Path,
    *,
    engine: str = "elevenlabs",
    max_total_speed: float = 1.25,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, str]], set[str]]:
    """SIG'MADI qatorlar uchun haqiqiy vaqt byudjeti + qo'shni kontekst bilan qisqartirish payloadini tayyorlaydi.
    manual_translation, locked, per-line overrides va override WAV qatorlarini qat'iy himoyalaydi."""
    from asr_dialogue import compute_line_timing_budget, count_uz_syllables
    lines = script.get("lines", [])
    idx_by_id = {str(l["id"]): i for i, l in enumerate(lines)}
    fit_by_id = {str(r["id"]): r for r in fit_data.get("lines", [])}
    overrun_rows = [r for r in fit_data.get("lines", []) if r.get("status") == "SIG'MADI"]

    payload: list[dict[str, Any]] = []
    targets_by_id: dict[str, dict[str, Any]] = {}
    budget_by_id: dict[str, dict[str, Any]] = {}
    protected_skipped: list[dict[str, str]] = []
    override_wav_ids: set[str] = set()

    for r in overrun_rows:
        lid = str(r["id"])
        idx = idx_by_id.get(lid)
        if idx is None:
            continue
        l = lines[idx]
        ov_exists = ps.override_path(work_dir, engine, l).exists()
        if ov_exists:
            override_wav_ids.add(lid)
        if l.get("manual_translation") or l.get("locked") or bool(l.get("overrides")) or ov_exists:
            reason = (
                "manual_translation" if l.get("manual_translation")
                else ("locked" if l.get("locked") else ("override_wav" if ov_exists else "line_override"))
            )
            protected_skipped.append({"id": lid, "reason": reason})
            continue

        cur_uz = (l.get("uz") or "").strip()
        cur_tts = (l.get("tts_text") or cur_uz).strip()
        bud = compute_line_timing_budget(
            lines, idx, max_total_speed=max_total_speed,
            delivery=(l.get("delivery_plan") or {}).get("delivery_style", "NATURAL"),
            fit_row=r,
        )
        budget_by_id[lid] = bud
        prev_ctx = None
        if idx > 0:
            pl = lines[idx - 1]
            prev_ctx = {"id": str(pl["id"]), "speaker": pl.get("speaker", ""), "src": pl.get("src", ""), "uz": pl.get("uz", "")}
        next_ctx = None
        if idx + 1 < len(lines):
            nl = lines[idx + 1]
            next_ctx = {"id": str(nl["id"]), "speaker": nl.get("speaker", ""), "src": nl.get("src", ""), "uz": nl.get("uz", "")}
        item = {
            "id": lid,
            "speaker": l.get("speaker", ""),
            "src": l.get("src", ""),
            "current_uz": cur_uz,
            "current_syllables": count_uz_syllables(cur_tts),
            "tts_seconds": round(max(0.3, float(r.get("tts_s") or 1.0)), 2),
            "available_seconds": bud["avail_s"],
            "pre_shift_avail_s": bud["pre_shift_avail_s"],
            "max_total_speed": bud["max_total_speed"],
            "target_max_chars": bud["target_max_chars"],
            "target_max_syllables": bud["target_max_syllables"],
            "overrun_s": round(float(r.get("overrun_s") or 0.0), 3),
            "pushed_by_prev_s": round(max(0.0, -float(r.get("start_shift_s") or 0.0)), 3),
        }
        if prev_ctx:
            item["prev_context"] = prev_ctx
        if next_ctx:
            item["next_context"] = next_ctx
        payload.append(item)
        targets_by_id[lid] = item

    return payload, targets_by_id, budget_by_id, protected_skipped, override_wav_ids


def apply_auto_shorten_results(
    script: dict[str, Any],
    rewritten: list[dict[str, Any]],
    targets_by_id: dict[str, dict[str, Any]],
    budget_by_id: dict[str, dict[str, Any]],
    *,
    override_wav_ids: set[str] | None = None,
) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    """Qisqartirish javoblarini qat'iy validatsiyadan o'tkazib faqat xavfsiz qatorlarni yozadi;
    yomon javoblar yozilmaydi va `needs_review=True` bilan belgilanadi (qo'shimcha pullik so'rov yo'q)."""
    from asr_dialogue import normalize_uz_display_and_tts
    from translation_qa import validate_shorten_candidates

    line_by_id = {str(l["id"]): l for l in script.get("lines", [])}
    val = validate_shorten_candidates(
        rewritten, targets_by_id, line_by_id, budget_by_id, override_wav_ids=override_wav_ids,
    )
    changed_ids: list[str] = []
    changes_log: list[dict[str, str]] = []
    for acc in val["accepted"]:
        lid = acc["id"]
        l = line_by_id[lid]
        normed = normalize_uz_display_and_tts(acc["new_uz"], acc["new_tts"])
        l["uz"] = normed["uz"]
        l["tts_text"] = normed["tts_text"]
        changed_ids.append(lid)
        changes_log.append({"id": lid, "old": acc["old_uz"], "new": normed["uz"]})

    for lid, reason in val["review_flags"].items():
        l = line_by_id.get(lid)
        if l:
            l["needs_review"] = True
            l["review_reason"] = reason

    return changed_ids, changes_log, val


def collect_batch_tts_review_blockers(
    lines: list[dict[str, Any]],
    voices_cfg: dict[str, Any],
    speakers_seen: list[str],
) -> dict[str, Any]:
    """Pullik ElevenLabs TTS oldidan xavfli kasting ziddiyatlari, retired ovozlar VA review talab qilgan xavfli
    tarjima javoblarini aniqlab, batch ni `needs_review` da to'xtatadi (pullik TTS chaqirilmaydi)."""
    from auto_cast import is_retired_voice, retired_voice_reassignment_hint
    from translation_qa import BLOCKING_QA_CODES, check_uz_spelling_and_style

    el_v = (voices_cfg or {}).get("elevenlabs") or {}
    unassigned_conflicts = [
        spk for spk in speakers_seen
        if not str((el_v.get(spk) or {}).get("voice_id") or "").strip()
    ]
    retired_speakers: dict[str, dict[str, str]] = {}
    for spk in speakers_seen:
        scfg = el_v.get(spk) if isinstance(el_v.get(spk), dict) else {}
        if scfg and is_retired_voice(scfg.get("voice_id", ""), scfg.get("voice_name", "")):
            retired_speakers[spk] = retired_voice_reassignment_hint(scfg.get("voice_id", ""), scfg.get("voice_name", ""))
    translation_review_ids: list[str] = []
    for l in lines:
        lid = str(l.get("id", ""))
        if l.get("review_blocking"):
            translation_review_ids.append(lid)
            continue
        issues = check_uz_spelling_and_style(l.get("uz"), l.get("tts_text"), src=str(l.get("src") or ""))
        if any(x["code"] in BLOCKING_QA_CODES for x in issues):
            l["needs_review"] = True
            l["review_blocking"] = True
            if not l.get("review_reason"):
                l["review_reason"] = "; ".join(x["detail"] for x in issues)
            translation_review_ids.append(lid)
        elif l.get("needs_review") and not (isinstance(l.get("uz"), str) and l.get("uz", "").strip()):
            translation_review_ids.append(lid)

    parts: list[str] = []
    if unassigned_conflicts:
        parts.append(f"kasting ko'rigi ({', '.join(unassigned_conflicts)})")
    if retired_speakers:
        parts.append(f"nafaqadagi (retired) ovoz almashtirilishi kerak ({', '.join(sorted(retired_speakers))})")
    if translation_review_ids:
        sample = ", ".join(f"#{x}" for x in translation_review_ids[:8])
        more = f" +{len(translation_review_ids) - 8}" if len(translation_review_ids) > 8 else ""
        parts.append(f"xavfli tarjima ko'rigi ({sample}{more})")
    return {
        "blocked": bool(unassigned_conflicts or retired_speakers or translation_review_ids),
        "unassigned_conflicts": unassigned_conflicts,
        "retired_speakers": retired_speakers,
        "translation_review_ids": translation_review_ids,
        "message": f"TTS oldidan ko'rik kerak: {' va '.join(parts)}" if parts else "",
    }


def select_safe_shorten_tts_ids(
    script: dict[str, Any],
    changed_ids: list[str],
    val: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Auto-shorten dan keyin FAQAT xavfsiz, review talab qilmaydigan qatorlarni pullik TTSga ruxsat beradi.
    Rad etilgan yoki `needs_review` (`still_tight` va b.) qatorlar pullik TTSga HECH QACHON kiritilmaydi."""
    line_by_id = {str(l["id"]): l for l in script.get("lines", [])}
    review_flags = (val or {}).get("review_flags") or {}
    safe_ids: list[str] = []
    held_review_ids: list[str] = []
    for lid in changed_ids:
        l = line_by_id.get(str(lid))
        if not l or str(lid) in review_flags or l.get("needs_review"):
            held_review_ids.append(str(lid))
        else:
            safe_ids.append(str(lid))
    return safe_ids, held_review_ids


async def handle_auto_shorten(request: web.Request) -> web.Response:
    """✂️ Faqat SIG'MADI bo'lgan (va himoyalanmagan) qatorlarni haqiqiy vaqt byudjeti + kontekst bilan qisqartiradi."""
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
    body_req = {}
    try:
        body_req = await request.json()
    except Exception:
        pass
    max_speed = float(body_req.get("max_tempo", 1.25) or 1.25)

    payload, targets_by_id, budget_by_id, protected_skipped, override_wav_ids = prepare_auto_shorten_payload(
        script, fit_data, p["work_dir"], engine="elevenlabs", max_total_speed=max_speed,
    )
    if not payload:
        return web.json_response({
            "ok": True, "shortened_count": 0,
            "protected_skipped": protected_skipped,
            "message": "Qisqartirish uchun himoyalanmagan qator topilmadi",
        })

    gem_key = ENV.get("GEMINI_API_KEY", "")
    if not gem_key:
        return web.json_response({"error": "GEMINI_API_KEY .env da topilmadi"}, status=400)

    from translation_qa import build_auto_shorten_prompt
    prompt = build_auto_shorten_prompt(payload)

    def _call_gemini() -> list[dict[str, Any]]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
        body = json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        ps.guard_network_call("external")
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

    changed_ids, changes_log, val = apply_auto_shorten_results(
        script, rewritten, targets_by_id, budget_by_id, override_wav_ids=override_wav_ids,
    )
    if val["review_flags"] or changed_ids:
        ps.atomic_write_json(p["script_path"], script)

    safe_tts_ids, held_review_ids = select_safe_shorten_tts_ids(script, changed_ids, val)
    if not safe_tts_ids:
        return web.json_response({
            "ok": True,
            "status": "needs_review",
            "shortened_count": len(changed_ids),
            "tts_count": 0,
            "tts_skipped_review": held_review_ids,
            "rejected": val["rejected"],
            "protected_skipped": protected_skipped,
            "review_flags": val["review_flags"],
            "message": "Pullik TTS to'xtatildi: xavfli yoki review talab qiluvchi javoblar ko'rikka chiqarildi",
        })

    # 1) Faqat qisqartirilgan VA review talab qilmaydigan xavfsiz qatorlar uchun TTS
    tts_cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "tts",
        "--lines", ",".join(safe_tts_ids),
        "--force",
        "--allow-paid",
        "--paid-char-budget", "50000",
        "--tts-workers", "3",
    ]
    rc1, out1 = await run_subproc(tts_cmd)
    if rc1 != 0:
        return web.json_response({"error": f"TTS xatosi: {out1[-500:]}"}, status=500)

    # 2) Videoni qayta yig'ish (mix + check)
    mix_cmd = [
        PYTHON_BIN, str(ROOT / "dub.py"),
        "--video", str(p["orig_video"]),
        "--work", str(p["work_dir"]),
        "--script", str(p["script_path"]),
        "--voices", str(p["voices_path"]),
        "--engine", "elevenlabs",
        "--stages", "mix,check",
        "--out-dir", str(p["out_dir"]),
        "--max-tempo", str(body_req.get("max_tempo", 1.25)),
    ]
    rc2, out2 = await run_subproc(mix_cmd)
    if rc2 != 0:
        return web.json_response({"error": f"Remix xatosi: {out2[-500:]}"}, status=500)

    await _run_fast_director_qa(p["work_dir"], p["script_path"])
    if workflow.read(p["script_path"]).get("meta", {}).get("eight_stage"):
        await _postflight(p["work_dir"])
    new_fit = json.loads(fit_p.read_text(encoding="utf-8")) if fit_p.exists() else {}
    rem_overruns = sum(1 for r in new_fit.get("lines", []) if r.get("status") == "SIG'MADI")
    return web.json_response({
        "ok": True,
        "shortened_count": len(changed_ids),
        "tts_count": len(safe_tts_ids),
        "tts_skipped_review": held_review_ids,
        "rejected": val["rejected"],
        "protected_skipped": protected_skipped,
        "review_flags": val["review_flags"],
        "remaining_overruns": rem_overruns,
        "changes": changes_log,
    })


async def handle_plan_project(request: web.Request) -> web.Response:
    """Dry-run rejalashtiruvchi (fayl o'zgartirmaydi, 0 kredit)."""
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    mode = request.query.get("mode", "mix_only")
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import dub as dub_mod
    from pipeline_state import plan_pipeline_run
    try:
        plan = plan_pipeline_run(
            p["work_dir"], mode=mode, engine="elevenlabs",
            job_builder=dub_mod.job_for, job_hasher=dub_mod.job_hash, root_dir=ROOT, extra_settings={"voices":p["voices_path"]},
        )
    except ValueError as e:
        return web.json_response({"error": str(e)}, status=400)
    return web.json_response(plan)


async def handle_get_reactions(request: web.Request) -> web.Response:
    pid = request.match_info["pid"]
    p = discover_projects().get(pid)
    if not p:
        return web.json_response({"error": "Loyiha topilmadi"}, status=404)
    rp = p["work_dir"] / "review" / "reactions_report.json"
    if not rp.exists():
        rp = p["work_dir"] / "mix" / "elevenlabs" / "reactions_report.json"
    if not rp.exists():
        return web.json_response({"engine": "elevenlabs", "candidates": []})
    return web.json_response(json.loads(rp.read_text(encoding="utf-8")))


async def handle_audit_uzbank(request: web.Request) -> web.Response:
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from audit_uzbank import audit_voice_bank
    rep = await asyncio.to_thread(audit_voice_bank, ROOT / "voice_bank.json", ROOT / "voice_bank_samples")
    return web.json_response(rep)


def create_app() -> web.Application:
    @web.middleware
    async def offline_policy(request, handler):
        remote = {"handle_upload_batch","handle_regen_line","handle_sts_line","handle_delete_voice",
                  "handle_auto_shorten","handle_editor_analyze","handle_editor_tts"}
        if ps.is_offline_mode() and handler.__name__ in remote:
            return web.json_response({"error":"Oflayn rejimda tashqi xizmat o‘chirilgan"},status=409)
        return await handler(request)
    app = web.Application(middlewares=[offline_policy],client_max_size=4 * 1024 * 1024 * 1024)  # 4 GB gacha video yuklash
    async def review_js(request):
        return web.FileResponse(STUDIO_DIR/"review.js")
    app.router.add_get("/review.js",review_js)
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
    app.router.add_get("/api/projects/{pid}/plan", handle_plan_project)
    app.router.add_get("/api/projects/{pid}/reactions", handle_get_reactions)
    app.router.add_get("/api/uzbank/audit", handle_audit_uzbank)
    app.router.add_post("/api/projects/{pid}/auto-shorten", handle_auto_shorten)
    app.router.add_post("/api/projects/{pid}/qa", handle_run_qa)
    app.router.add_post("/api/projects/{pid}/auto-cast", handle_run_auto_cast)
    app.router.add_post("/api/projects/{pid}/voice-lock", handle_toggle_voice_lock)
    app.router.add_get("/api/voice-locks", handle_get_voice_locks)
    app.router.add_delete("/api/voice-locks/{key}", handle_delete_voice_lock)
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
    import review_api
    review_api.register(app,discover_projects)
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
