#!/usr/bin/env python3
"""UzDub Montaj Studio — Backend API (Higgsfield multi-clip editor + AI Casting + Auto-Emotion TTS)."""
from __future__ import annotations

import array
import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/"tools"),str(ROOT)]
import pipeline_state as ps
if ps.is_offline_mode():
    ps.activate_offline()
STUDIO_DIR = Path(__file__).resolve().parent
EDITOR_DIR = ROOT / "work" / "_editor"
ALIASES_FILE = ROOT / "pronunciation_aliases.json"
VOICE_BANK_FILE = ROOT / "voice_bank.json"
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE_BIN = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
PYTHON_BIN = sys.executable

CHAR_COLORS = ["#2563eb", "#9333ea", "#059669", "#d97706", "#e11d48", "#0891b2"]

EMOTION_PRESETS: dict[str, dict[str, Any]] = {
    "auto": {"label": "Avto (AI)", "emoji": "🤖", "el_tags": "", "stability": 0.48},
    "calm": {"label": "Xotirjam (past)", "emoji": "😌", "el_tags": "[calm] [low voice]", "stability": 0.62},
    "serious": {"label": "Jiddiy", "emoji": "😐", "el_tags": "[serious]", "stability": 0.52},
    "angry": {"label": "G'azabli", "emoji": "😠", "el_tags": "[angry] [shouting]", "stability": 0.36},
    "whisper": {"label": "Pichirlab", "emoji": "🤫", "el_tags": "[whispers] [quietly]", "stability": 0.48},
    "excited": {"label": "Hayajonli", "emoji": "⚡", "el_tags": "[excited]", "stability": 0.42},
    "sad": {"label": "G'amgin", "emoji": "😢", "el_tags": "[sad] [softly]", "stability": 0.46},
    "happy": {"label": "Quvnoq / Kulib", "emoji": "😄", "el_tags": "[happy] [chuckles]", "stability": 0.40},
    "dramatic": {"label": "Dramatik", "emoji": "🎭", "el_tags": "[dramatic]", "stability": 0.40},
}


def _load_env() -> dict[str, str]:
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
    return env


def _el_key() -> str:
    k = _load_env().get("ELEVENLABS_API_KEY", "")
    if not k:
        raise RuntimeError("ELEVENLABS_API_KEY .env da topilmadi")
    return k


def _gem_key() -> str:
    return _load_env().get("GEMINI_API_KEY", "")


def _proj_dir(eid: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "", eid)
    if not safe:
        raise web.HTTPBadRequest(text="Noto'g'ri loyiha ID")
    return EDITOR_DIR / safe


def _proj_file(eid: str) -> Path:
    return _proj_dir(eid) / "project.json"


def _load_project(eid: str) -> dict[str, Any]:
    pf = _proj_file(eid)
    if not pf.exists():
        raise web.HTTPNotFound(text="Loyiha topilmadi")
    return json.loads(pf.read_text(encoding="utf-8"))


def _save_project(eid: str, data: dict[str, Any]) -> dict[str, Any]:
    d = _proj_dir(eid)
    d.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _proj_file(eid).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def _apply_aliases(text: str) -> str:
    if not ALIASES_FILE.exists():
        return text
    try:
        rules = json.loads(ALIASES_FILE.read_text(encoding="utf-8")).get("aliases", [])
    except Exception:
        return text
    out = text
    for r in rules:
        src = (r.get("match") or r.get("from") or "").strip()
        dst = (r.get("replace") or r.get("to") or "").strip()
        if not src or not dst:
            continue
        out = re.sub(rf"\b{re.escape(src)}\b", dst, out)
    return out


def _apply_atempo(src_wav: Path, dst_wav: Path, speed: float) -> float:
    """FFmpeg atempo bilan audio tezligini (pitch o'zgarmasdan) sozlaydi va yangi davomiylikni qaytaradi."""
    sp = max(0.65, min(1.60, float(speed)))
    if abs(sp - 1.0) < 0.015:
        if src_wav != dst_wav:
            shutil.copy2(src_wav, dst_wav)
        return _probe_media(dst_wav)["duration"]
    tmp = dst_wav.with_suffix(".tempo_tmp.wav")
    subprocess.run(
        [FFMPEG_BIN, "-y", "-i", str(src_wav), "-filter:a", f"atempo={sp:.4f}", "-ar", "44100", "-ac", "1", str(tmp)],
        capture_output=True, check=True,
    )
    tmp.replace(dst_wav)
    return _probe_media(dst_wav)["duration"]


def _probe_media(path: Path) -> dict[str, Any]:
    cmd = [
        FFPROBE_BIN, "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
        "-of", "json", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    info: dict[str, Any] = {"duration": 0.0, "width": 1920, "height": 1080, "has_audio": False, "fps": 30.0}
    if res.returncode != 0:
        return info
    try:
        d = json.loads(res.stdout)
        info["duration"] = round(float(d.get("format", {}).get("duration") or 0.0), 3)
        for st in d.get("streams", []):
            if st.get("codec_type") == "video":
                info["width"] = int(st.get("width") or 1920)
                info["height"] = int(st.get("height") or 1080)
                rfr = str(st.get("r_frame_rate") or "30/1")
                if "/" in rfr:
                    num, den = rfr.split("/", 1)
                    if float(den) > 0:
                        info["fps"] = round(float(num) / float(den), 2)
            elif st.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception:
        pass
    return info


def _compute_peaks(audio_path: Path, bins: int = 120) -> list[float]:
    """Audio fayldan normallashtirilgan waveform cho'qqilari (0..1) chiqaradi."""
    tmp_wav = audio_path.with_suffix(".peaks_tmp.wav")
    try:
        subprocess.run(
            [FFMPEG_BIN, "-y", "-i", str(audio_path), "-ac", "1", "-ar", "8000", "-f", "wav", str(tmp_wav)],
            capture_output=True, check=False,
        )
        if not tmp_wav.exists():
            return []
        with wave.open(str(tmp_wav), "rb") as wf:
            n = wf.getnframes()
            raw = wf.readframes(n)
        samples = array.array("h")
        samples.frombytes(raw[: (len(raw) // 2) * 2])
        if not samples:
            return []
        step = max(1, len(samples) // bins)
        peaks = []
        for i in range(0, len(samples), step):
            chunk = samples[i : i + step]
            if not chunk:
                continue
            pk = max(abs(x) for x in chunk) / 32768.0
            peaks.append(round(min(1.0, math.sqrt(pk)), 3))
            if len(peaks) >= bins:
                break
        return peaks
    except Exception:
        return []
    finally:
        tmp_wav.unlink(missing_ok=True)


def _generate_filmstrip(video_path: Path, out_jpg: Path, duration: float, frames: int = 12) -> bool:
    """Video klipdan gorizontal filmstrip (kadrlar lentasi) JPEG yaratadi."""
    try:
        n = max(4, min(16, int(round(max(2.0, duration) * 1.2)))) if duration > 0 else frames
        fps = max(0.05, n / max(0.5, duration))
        cmd = [
            FFMPEG_BIN, "-y", "-i", str(video_path),
            "-vf", f"fps={fps:.4f},scale=-2:68,tile={n}x1",
            "-frames:v", "1", "-q:v", "5", str(out_jpg),
        ]
        subprocess.run(cmd, capture_output=True, check=False)
        return out_jpg.exists() and out_jpg.stat().st_size > 200
    except Exception:
        return False


def _ensure_video_clip_assets(pdir: Path, vc: dict[str, Any]) -> bool:
    """Video klipda filmstrip (kadrlar) va asl ovoz waveform (audio_peaks) borligini ta'minlaydi."""
    fp = pdir / (vc.get("file") or "")
    if not fp.exists():
        return False
    changed = False
    # 1. Filmstrip
    strip_rel = vc.get("thumb_strip") or f"clips/{Path(vc['file']).stem}_strip.jpg"
    strip_p = pdir / strip_rel
    if not vc.get("thumb_strip") or not strip_p.exists():
        dur = float(vc.get("orig_duration") or 0.0)
        if _generate_filmstrip(fp, strip_p, dur):
            vc["thumb_strip"] = strip_rel
            changed = True
    # 2. Asl ovoz waveform
    if vc.get("has_audio", True) and not vc.get("audio_peaks"):
        peaks = _compute_peaks(fp, 140)
        vc["audio_peaks"] = peaks
        changed = True
    return changed


def _load_voice_catalog() -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # 1. UzBank doimiy o'zbekcha ovozlar (faqat FAOL, retired bo'lmagan ovozlar)
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from auto_cast import is_retired_voice
    bank: dict[str, Any] = {}
    if VOICE_BANK_FILE.exists():
        try:
            bank = json.loads(VOICE_BANK_FILE.read_text(encoding="utf-8"))
            for arch, cfg in (bank.get("archetypes") or {}).items():
                if not isinstance(cfg, dict):
                    continue
                v_list = cfg.get("voices")
                if isinstance(v_list, list):
                    for idx, item in enumerate(v_list):
                        if not isinstance(item, dict):
                            continue
                        ivid = str(item.get("voice_id") or "").strip()
                        iname = str(item.get("voice_name") or item.get("name") or f"UzBank_{arch}_{idx + 1}").strip()
                        isample = str(item.get("sample_file") or "").strip()
                        if not ivid or ivid in seen_ids or is_retired_voice(ivid, iname, isample, bank_cfg=bank):
                            continue
                        seen_ids.add(ivid)
                        istyle = str(item.get("style") or item.get("label") or cfg.get("label") or arch).strip()
                        voices.append({
                            "voice_id": ivid,
                            "name": iname,
                            "label": f"★ {iname} — {istyle}",
                            "category": "uzbank",
                            "archetype": arch,
                            "age_band": str(item.get("age_band") or cfg.get("age_band") or ""),
                            "stability": float(item.get("stability", cfg.get("stability", 0.46))),
                            "preview_url": "",
                        })
                vid = (cfg.get("voice_id") or "").strip()
                vname = cfg.get("voice_name") or f"UzBank_{arch}"
                sample = cfg.get("sample_file") or ""
                if vid and vid not in seen_ids and not is_retired_voice(vid, vname, sample, bank_cfg=bank):
                    seen_ids.add(vid)
                    voices.append({
                        "voice_id": vid,
                        "name": vname,
                        "label": f"★ {cfg.get('voice_name') or arch} — {cfg.get('label') or arch}",
                        "category": "uzbank",
                        "archetype": arch,
                        "age_band": str(cfg.get("age_band") or ""),
                        "stability": float(cfg.get("stability", 0.46)),
                        "preview_url": f"/api/editor/voice-sample/{arch}" if sample else "",
                    })
                alt_vid = (cfg.get("alt_voice_id") or "").strip()
                alt_vname = cfg.get("alt_voice_name") or f"UzBank_{arch}_alt"
                if alt_vid and alt_vid not in seen_ids and not is_retired_voice(alt_vid, alt_vname, bank_cfg=bank):
                    seen_ids.add(alt_vid)
                    voices.append({
                        "voice_id": alt_vid,
                        "name": alt_vname,
                        "label": f"★ {cfg.get('alt_voice_name') or arch + '_alt'}",
                        "category": "uzbank",
                        "archetype": arch,
                        "age_band": str(cfg.get("age_band") or ""),
                        "stability": float(cfg.get("stability", 0.46)),
                        "preview_url": "",
                    })
        except Exception:
            pass

    # 2. ElevenLabs akkauntdagi klonlangan va boshqa ovozlar (retired ovozlar UI picker'dan chiqariladi!)
    try:
        req = urllib.request.Request(
            "https://api.elevenlabs.io/v1/voices",
            headers={"xi-api-key": _el_key()},
        )
        ps.guard_network_call("external")
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8"))
        for v in data.get("voices", []):
            vid = v.get("voice_id", "")
            vname = str(v.get("name", vid))
            if not vid or vid in seen_ids or is_retired_voice(vid, vname, bank_cfg=bank):
                continue
            seen_ids.add(vid)
            cat = v.get("category", "premade")
            prefix = "🎙 " if cat == "cloned" else "🌐 "
            voices.append({
                "voice_id": vid,
                "name": v.get("name", vid),
                "label": f"{prefix}{v.get('name', vid)}",
                "category": cat,
                "archetype": "",
                "stability": 0.45,
                "preview_url": v.get("preview_url") or "",
            })
    except Exception:
        pass
    return voices


def _default_characters() -> list[dict[str, Any]]:
    bank_map: dict[str, dict[str, Any]] = {}
    if VOICE_BANK_FILE.exists():
        try:
            bank_map = json.loads(VOICE_BANK_FILE.read_text(encoding="utf-8")).get("archetypes", {})
        except Exception:
            pass

    def _pick(arch: str, fallback_name: str) -> tuple[str, str, float]:
        c = bank_map.get(arch) or {}
        return (
            c.get("voice_id") or "",
            c.get("voice_name") or fallback_name,
            float(c.get("stability", 0.46)),
        )

    v1, n1, s1 = _pick("male_mid", "UzBank_male_mid")
    v2, n2, s2 = _pick("female_mid", "UzBank_female_mid")
    v3, n3, s3 = _pick("male_bass", "UzBank_male_bass")
    return [
        {"id": "char_1", "name": "1-odam", "color": CHAR_COLORS[0], "voice_id": v1, "voice_name": n1, "stability": s1},
        {"id": "char_2", "name": "2-odam", "color": CHAR_COLORS[1], "voice_id": v2, "voice_name": n2, "stability": s2},
        {"id": "char_3", "name": "3-odam", "color": CHAR_COLORS[2], "voice_id": v3, "voice_name": n3, "stability": s3},
    ]


def _el_multipart(url: str, fields: list[tuple[str, str]], file_field: str, file_path: Path, mime: str) -> dict:
    b = f"----UzDubEditor{int(time.time() * 1000)}"
    body = bytearray()
    for k, v in fields:
        body.extend(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.extend(
        f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\nContent-Type: {mime}\r\n\r\n'.encode()
    )
    body.extend(file_path.read_bytes())
    body.extend(f"\r\n--{b}--\r\n".encode())
    req = urllib.request.Request(
        url, data=bytes(body),
        headers={"xi-api-key": _el_key(), "Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    ps.guard_network_call("external")
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def _stitch_temp_video_and_audio(pdir: Path, proj: dict[str, Any]) -> tuple[Path | None, Path | None, float]:
    """Timeline'dagi barcha qirqilgan video kadrlarni vaqtincha bitta video va audio faylga birlashtiradi."""
    vclips = proj.get("video_clips") or []
    if not vclips:
        return None, None, 0.0

    tmp_dir = pdir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stitched_mp4 = tmp_dir / "stitched.mp4"
    stitched_wav = tmp_dir / "stitched_audio.wav"

    # Har bir klipning haqiqiy o'lchamini birinchisidan olamiz
    first_w = int(vclips[0].get("width") or 1280)
    first_h = int(vclips[0].get("height") or 720)
    # Tahlil uchun tezroq bo'lishi uchun max 720p ga kichraytiramiz
    scale_h = min(720, first_h)
    scale_w = int(round(scale_h * (first_w / max(1, first_h)) / 2) * 2)

    inputs: list[str] = []
    v_filters: list[str] = []
    a_filters: list[str] = []
    total_dur = 0.0
    valid_idx = 0

    for vc in vclips:
        fp = pdir / vc["file"]
        if not fp.exists():
            continue
        ts = max(0.0, float(vc.get("trim_start") or 0.0))
        te = float(vc.get("trim_end") or vc.get("orig_duration") or 0.0)
        dur = max(0.1, te - ts)
        total_dur += dur
        has_a = bool(vc.get("has_audio", True))
        inputs.extend(["-ss", f"{ts:.3f}", "-t", f"{dur:.3f}", "-i", str(fp)])
        v_filters.append(
            f"[{valid_idx}:v]scale={scale_w}:{scale_h}:force_original_aspect_ratio=decrease,"
            f"pad={scale_w}:{scale_h}:(ow-iw)/2:(oh-ih)/2,fps=24,setsar=1,setpts=PTS-STARTPTS[v{valid_idx}]"
        )
        if has_a:
            a_filters.append(
                f"[{valid_idx}:a]aresample=16000,aformat=channel_layouts=mono,asetpts=PTS-STARTPTS[a{valid_idx}]"
            )
        else:
            a_filters.append(
                f"anullsrc=channel_layout=mono:sample_rate=16000:d={dur:.3f}[a{valid_idx}]"
            )
        valid_idx += 1

    if valid_idx == 0:
        return None, None, 0.0

    v_concat = "".join(f"[v{i}]" for i in range(valid_idx)) + f"concat=n={valid_idx}:v=1:a=0[vout]"
    a_concat = "".join(f"[a{i}]" for i in range(valid_idx)) + f"concat=n={valid_idx}:v=0:a=1[aout]"
    fc = ";".join(v_filters + a_filters + [v_concat, a_concat])

    cmd = [
        FFMPEG_BIN, "-y", *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-an", str(stitched_mp4),
        "-map", "[aout]", "-ac", "1", "-ar", "16000", str(stitched_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        # Agar biror klipda audio oqimi yo'q bo'lsa xavfsiz fallback
        a_filters_safe = [
            f"anullsrc=channel_layout=mono:sample_rate=16000:d={max(0.1, float(vc.get('trim_end') or vc.get('orig_duration') or 1.0) - float(vc.get('trim_start') or 0.0)):.3f}[a{i}]"
            for i, vc in enumerate(vclips[:valid_idx])
        ]
        fc_safe = ";".join(v_filters + a_filters_safe + [v_concat, a_concat])
        subprocess.run(
            [
                FFMPEG_BIN, "-y", *inputs,
                "-filter_complex", fc_safe,
                "-map", "[vout]", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-an", str(stitched_mp4),
                "-map", "[aout]", "-ac", "1", "-ar", "16000", str(stitched_wav),
            ],
            capture_output=True, check=False,
        )
    return (stitched_mp4 if stitched_mp4.exists() else None), (stitched_wav if stitched_wav.exists() else None), round(total_dur, 3)


def _extract_frame_b64(video_path: Path, sec: float) -> str | None:
    tmp_jpg = video_path.parent / f"frame_{int(sec * 1000)}_{uuid.uuid4().hex[:6]}.jpg"
    try:
        subprocess.run(
            [
                FFMPEG_BIN, "-y", "-ss", f"{max(0.0, sec):.3f}", "-i", str(video_path),
                "-frames:v", "1", "-vf", "scale=420:-2", "-q:v", "5", str(tmp_jpg),
            ],
            capture_output=True, check=False,
        )
        if tmp_jpg.exists() and tmp_jpg.stat().st_size > 200:
            return base64.b64encode(tmp_jpg.read_bytes()).decode("ascii")
        return None
    finally:
        tmp_jpg.unlink(missing_ok=True)


def _gemini_direct_lines(
    utts: list[dict[str, Any]],
    video_path: Path | None,
    source_lang: str = "auto",
) -> dict[str, Any]:
    """Gemini 2.5 Flash Multimodal AI Rejissyor:
    Har bir gapning kadrdagi yuz ifodasi + kontekstini ko'rib:
    - O'zbekcha tabiiy dublyaj matni
    - ElevenLabs v4 emotsiya teglari (el_tags) va stability
    - O'zbekcha emotsiya preset nomi
    - Har bir speaker uchun mos arxetip (male_bass/male_mid/male_young/female_mid/female_young/child)
    aniqlab beradi.
    """
    gem_key = _gem_key()
    payload_lines = [
        {
            "id": str(i + 1),
            "speaker": u["speaker"],
            "start": round(u["start"], 2),
            "end": round(u["end"], 2),
            "seconds": round(max(0.4, u["end"] - u["start"]), 2),
            "text": u["text"],
        }
        for i, u in enumerate(utts)
    ]

    prompt = (
        "You are an elite Uzbek cinema & AI-video dubbing director.\n"
        "You are given dialogue lines extracted from a video AND keyframes captured at the midpoint of lines (in order).\n"
        "Your job:\n"
        "1. Translate each line into SHORT, punchy, natural Uzbek (Latin script). If already Uzbek, keep it concise.\n"
        "2. STRICT TIMING: Keep each Uzbek line compact (~4.5 syllables/sec) so it fits comfortably inside 'seconds' without rushing or overflowing.\n"
        "3. CRITICAL FOR UZBEK: ALWAYS preserve every o' and g' apostrophe (o'zim, yo'q, bo'ldi, to'g'ri, qo'y). Never omit apostrophes!\n"
        "4. VISUAL SPEAKER VERIFICATION (VERY IMPORTANT): Audio diarization often swaps speakers when two characters have similar voices! "
        "Look at WHO is actually visible/speaking in each frame (clothing, hat, mustache/beard, face) AND the conversational logic (who is asking vs answering). "
        "Return the corrected consistent 'speaker' ID (e.g. 'speaker_0', 'speaker_1', 'speaker_2') for EVERY line so the SAME visual person ALWAYS keeps the same speaker ID from start to finish!\n"
        "5. Look closely at facial expression, scene mood, and dialogue meaning. Assign fitting ElevenLabs v4 'el_tags'. "
        "For short calm/deadpan questions like 'Aslida-chi?' use '[calm] [low voice]' (NEVER exaggerated high-pitched curious!).\n"
        "6. Choose 'emotion_preset' from: calm, serious, angry, whisper, excited, sad, happy, dramatic.\n"
        "7. Choose optimal ElevenLabs 'stability' (0.40-0.46 for excited/angry/happy, 0.50-0.62 for calm/serious/whisper so the voice stays faithful to the speaker's true timbre!).\n"
        "8. For each unique corrected 'speaker', guess their best Uzbek voice archetype from: male_bass, male_mid, male_young, female_mid, female_young, child.\n"
        "Return ONLY valid JSON object:\n"
        "{\n"
        '  "speaker_archetypes": {"speaker_0": "male_young", "speaker_1": "male_bass"},\n'
        '  "lines": [\n'
        '    {"id": "1", "speaker": "speaker_0", "uz": "...", "el_tags": "[serious]", "emotion_preset": "serious", "stability": 0.52}\n'
        "  ]\n"
        "}\n\n"
        f"Source language hint: {source_lang}\n"
        f"Lines:\n{json.dumps(payload_lines, ensure_ascii=False)}"
    )

    parts: list[dict[str, Any]] = [{"text": prompt}]
    # Har bir qator uchun (ko'pi bilan 24 ta) kadr ilova qilamiz — personaj almashib ketmasligi uchun!
    if video_path and video_path.exists():
        step = max(1, math.ceil(len(utts) / 24))
        for i in range(0, len(utts), step):
            u = utts[i]
            mid = (u["start"] + u["end"]) / 2.0
            b64 = _extract_frame_b64(video_path, mid)
            if b64:
                parts.append({"text": f"Frame for line #{i + 1} (asr_speaker={u['speaker']}, t={mid:.1f}s):"})
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    if gem_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
            body = json.dumps({"contents": [{"parts": parts}]}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            ps.guard_network_call("external")
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict) and "lines" in parsed:
                    return parsed
        except Exception as e:
            print(f"[editor-ai] Gemini xatosi: {e}", flush=True)

    # Fallback: hech qachon yiqilmaydi
    out_lines = []
    for i, u in enumerate(utts):
        t = u["text"].strip()
        if t.endswith("!"):
            ep, tag, stab = "excited", "[excited]", 0.35
        elif t.endswith("?"):
            ep, tag, stab = "serious", "[curious]", 0.45
        else:
            ep, tag, stab = "serious", "[serious]", 0.48
        out_lines.append({"id": str(i + 1), "uz": t, "el_tags": tag, "emotion_preset": ep, "stability": stab})
    return {"speaker_archetypes": {}, "lines": out_lines}


def _gemini_auto_emotion_single(text: str, video_path: Path | None, sec: float, context_lines: list[str]) -> dict[str, Any]:
    """Qo'lda yozilgan bitta o'zbekcha gap uchun kadr + matnga qarab avtomatik emotsiya tanlaydi."""
    gem_key = _gem_key()
    prompt = (
        "You are an Uzbek dubbing director. Given an Uzbek dialogue line, surrounding context, and optionally the video frame at that moment, "
        "pick the best ElevenLabs v4 emotion tags ('el_tags'), 'emotion_preset' (one of: calm, serious, angry, whisper, excited, sad, happy, dramatic), "
        "and 'stability' (0.38-0.60).\n"
        "Return ONLY valid JSON: {\"el_tags\": \"[serious]\", \"emotion_preset\": \"serious\", \"stability\": 0.50}\n\n"
        f"Context: {json.dumps(context_lines, ensure_ascii=False)}\n"
        f"Target line: {text}"
    )
    parts: list[dict[str, Any]] = [{"text": prompt}]
    if video_path and video_path.exists():
        b64 = _extract_frame_b64(video_path, sec)
        if b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    if gem_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
            body = json.dumps({"contents": [{"parts": parts}]}).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            ps.guard_network_call("external")
            with urllib.request.urlopen(req, timeout=35) as r:
                d = json.loads(r.read().decode("utf-8"))
            txt = d["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"\{.*\}", txt, flags=re.S)
            if m:
                res = json.loads(m.group(0))
                if res.get("el_tags"):
                    return {
                        "el_tags": str(res["el_tags"]),
                        "emotion_preset": str(res.get("emotion_preset") or "serious"),
                        "stability": max(0.38, min(0.68, float(res.get("stability") or 0.48))),
                    }
        except Exception as e:
            print(f"[editor-auto-emotion] Gemini xatosi: {e}", flush=True)

    # Oddiy heuristik fallback
    if "!" in text:
        return {"el_tags": "[excited]", "emotion_preset": "excited", "stability": 0.36}
    if "?" in text:
        return {"el_tags": "[curious]", "emotion_preset": "serious", "stability": 0.45}
    return {"el_tags": "[serious]", "emotion_preset": "serious", "stability": 0.48}


def _generate_tts_wav(
    voice_id: str,
    text: str,
    el_tags: str,
    stability: float,
    out_wav: Path,
    seed: int = 1986,
    speed: float = 1.0,
    max_dur: float = 0.0,
) -> tuple[float, float]:
    """ElevenLabs v4 bilan TTS yaratib WAV ga o'giradi. Agar max_dur dan uzun chiqsa atempo bilan joyiga sig'diradi.
    Qaytaradi: (final_duration, applied_speed).
    """
    import requests
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from auto_cast import is_retired_voice, retired_voice_reassignment_hint
    if is_retired_voice(voice_id):
        hint = retired_voice_reassignment_hint(voice_id)
        raise RuntimeError(f"RETIRED_VOICE: {hint['message']}")

    clean_text = _apply_aliases(text.strip())
    full_text = f"{el_tags.strip()} {clean_text}".strip() if el_tags.strip() else clean_text

    # ElevenLabs native speed 0.70..1.20 oralig'ida juda tabiiy chiqadi
    req_speed = max(0.75, min(1.45, float(speed or 1.0)))
    el_speed = max(0.75, min(1.20, req_speed))
    vs: dict[str, Any] = {"stability": max(0.25, min(0.85, float(stability)))}
    if abs(el_speed - 1.0) >= 0.02:
        vs["speed"] = round(el_speed, 2)

    body: dict[str, Any] = {
        "text": full_text,
        "model_id": "eleven_v4",
        "language_code": "uz",
        "voice_settings": vs,
        "seed": int(seed),
    }

    r = None
    for attempt in range(4):
        ps.guard_network_call("external")
        r = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            params={"output_format": "mp3_44100_128"},
            headers={"xi-api-key": _el_key()},
            json=body,
            timeout=120,
        )
        if r.status_code == 200:
            break
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(1.5 * (2 ** attempt))
            continue
        raise RuntimeError(f"ElevenLabs TTS xatosi ({r.status_code}): {r.text[:300]}")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".mp3")
    raw_wav = out_wav.with_name(out_wav.stem + "_raw.wav")
    tmp_mp3.write_bytes(r.content)
    subprocess.run(
        [FFMPEG_BIN, "-y", "-i", str(tmp_mp3), "-ar", "44100", "-ac", "1", str(raw_wav)],
        capture_output=True, check=True,
    )
    tmp_mp3.unlink(missing_ok=True)

    raw_dur = _probe_media(raw_wav)["duration"]
    # Qo'shimcha atempo: foydalanuvchi 1.2x dan tez so'ragan bo'lsa yoki max_dur dan oshib ketgan bo'lsa
    extra_tempo = req_speed / el_speed
    if max_dur and max_dur > 0.4 and (raw_dur / max(0.5, extra_tempo)) > max_dur:
        needed = raw_dur / max_dur
        extra_tempo = min(1.30, max(extra_tempo, needed))

    final_dur = _apply_atempo(raw_wav, out_wav, extra_tempo)
    applied_speed = round(el_speed * extra_tempo, 2)
    return final_dur, applied_speed


# ==================== HTTP HANDLERS ====================

async def handle_editor_page(request: web.Request) -> web.Response:
    html = (STUDIO_DIR / "editor.html").read_text(encoding="utf-8")
    return web.Response(text=html, content_type="text/html")


async def handle_editor_voices(request: web.Request) -> web.Response:
    voices = await asyncio.to_thread(_load_voice_catalog)
    return web.json_response({"voices": voices, "emotions": EMOTION_PRESETS})


async def handle_editor_voice_sample(request: web.Request) -> web.StreamResponse:
    arch = request.match_info["arch"]
    if not VOICE_BANK_FILE.exists():
        return web.Response(status=404)
    bank = json.loads(VOICE_BANK_FILE.read_text(encoding="utf-8"))
    cfg = (bank.get("archetypes") or {}).get(arch)
    if not cfg or not cfg.get("sample_file"):
        return web.Response(status=404)
    fp = ROOT / cfg["sample_file"]
    return web.FileResponse(fp) if fp.exists() else web.Response(status=404)


async def handle_editor_list_projects(request: web.Request) -> web.Response:
    EDITOR_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for pf in sorted(EDITOR_DIR.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            d = json.loads(pf.read_text(encoding="utf-8"))
            items.append({
                "id": d["id"],
                "name": d.get("name") or d["id"],
                "clip_count": len(d.get("video_clips", [])),
                "dub_count": len(d.get("dub_clips", [])),
                "updated_at": d.get("updated_at", ""),
                "has_export": (pf.parent / "export.mp4").exists(),
            })
        except Exception:
            continue
    return web.json_response({"projects": items})


async def handle_editor_create_project(request: web.Request) -> web.Response:
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    eid = f"ed_{int(time.time())}_{uuid.uuid4().hex[:5]}"
    name = (body.get("name") or "").strip() or f"Montaj {time.strftime('%d.%m %H:%M')}"
    proj = {
        "id": eid,
        "name": name,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "video_clips": [],
        "characters": _default_characters(),
        "dub_clips": [],
        "music_clips": [],
        "exported_file": "",
    }
    _save_project(eid, proj)
    return web.json_response({"ok": True, "project": proj})


async def handle_editor_get_project(request: web.Request) -> web.Response:
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    changed = False
    for vc in proj.get("video_clips") or []:
        if await asyncio.to_thread(_ensure_video_clip_assets, pdir, vc):
            changed = True
    if changed:
        _save_project(eid, proj)
    return web.json_response({"project": proj})


async def handle_editor_save_project(request: web.Request) -> web.Response:
    eid = request.match_info["eid"]
    existing = _load_project(eid)
    body = await request.json()
    for k in ("name", "video_clips", "characters", "dub_clips", "music_clips", "width", "height", "fps"):
        if k in body:
            existing[k] = body[k]
    _save_project(eid, existing)
    return web.json_response({"ok": True, "project": existing})


async def handle_editor_delete_project(request: web.Request) -> web.Response:
    eid = request.match_info["eid"]
    d = _proj_dir(eid)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
    return web.json_response({"ok": True})


async def handle_editor_upload_video(request: web.Request) -> web.Response:
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    clips_dir = pdir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    reader = await request.multipart()
    added = []
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name != "files":
            continue
        orig_name = Path(part.filename or "clip.mp4").name
        ext = Path(orig_name).suffix.lower() or ".mp4"
        cid = f"vc_{uuid.uuid4().hex[:8]}"
        rel_path = f"clips/{cid}{ext}"
        dest = pdir / rel_path
        with dest.open("wb") as f:
            while True:
                chunk = await part.read_chunk(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        meta = await asyncio.to_thread(_probe_media, dest)
        clip = {
            "id": cid,
            "name": orig_name,
            "file": rel_path,
            "orig_duration": meta["duration"],
            "trim_start": 0.0,
            "trim_end": meta["duration"],
            "muted": False,
            "volume": 1.0,
            "width": meta["width"],
            "height": meta["height"],
            "has_audio": meta["has_audio"],
            "thumb_strip": "",
            "audio_peaks": [],
        }
        await asyncio.to_thread(_ensure_video_clip_assets, pdir, clip)
        proj["video_clips"].append(clip)
        if len(proj["video_clips"]) == 1:
            proj["width"] = meta["width"]
            proj["height"] = meta["height"]
        added.append(clip)

    _save_project(eid, proj)
    return web.json_response({"ok": True, "added": added, "project": proj})


async def handle_editor_upload_music(request: web.Request) -> web.Response:
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    music_dir = pdir / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    reader = await request.multipart()
    start_sec = 0.0
    added = []
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "start":
            try:
                start_sec = max(0.0, float((await part.text()).strip()))
            except Exception:
                start_sec = 0.0
        elif part.name == "file":
            orig_name = Path(part.filename or "music.mp3").name
            ext = Path(orig_name).suffix.lower() or ".mp3"
            mid = f"mc_{uuid.uuid4().hex[:8]}"
            rel_path = f"music/{mid}{ext}"
            dest = pdir / rel_path
            with dest.open("wb") as f:
                while True:
                    chunk = await part.read_chunk(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            meta = await asyncio.to_thread(_probe_media, dest)
            peaks = await asyncio.to_thread(_compute_peaks, dest, 120)
            # Agar video umumiy uzunligidan uzun bo'lsa, trim_end ni moslaymiz
            total_v = sum(max(0.1, float(c.get("trim_end", c["orig_duration"])) - float(c.get("trim_start", 0))) for c in proj.get("video_clips", []))
            trim_end = min(meta["duration"], total_v) if total_v > 0 else meta["duration"]
            clip = {
                "id": mid,
                "name": orig_name,
                "file": rel_path,
                "start": round(start_sec, 2),
                "orig_duration": meta["duration"],
                "trim_start": 0.0,
                "trim_end": round(max(0.5, trim_end), 2),
                "volume": 0.25,
                "peaks": peaks,
            }
            proj["music_clips"].append(clip)
            added.append(clip)

    _save_project(eid, proj)
    return web.json_response({"ok": True, "added": added, "project": proj})


async def handle_editor_analyze(request: web.Request) -> web.Response:
    """AI Tahlil: videodagi 1-3 ta gapiruvchini ajratish + O'zbekchaga tarjima + Kadrdan Avto-Emotsiya!"""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    if not proj.get("video_clips"):
        return web.json_response({"error": "Avval kamida 1 ta video kadr yuklang"}, status=400)

    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    source_lang = (body.get("source_lang") or "auto").strip()

    try:
        stitched_mp4, stitched_wav, total_dur = await asyncio.to_thread(_stitch_temp_video_and_audio, pdir, proj)
        if not stitched_wav or not stitched_wav.exists():
            return web.json_response({"error": "Videodan audio chiqarib bo'lmadi"}, status=500)

        # 1. ElevenLabs Scribe v3 ASR + Diarization (fallback: scribe_v2 -> scribe_v1)
        asr = None
        last_err: Exception | None = None
        for smodel in ("scribe_v3", "scribe_v2", "scribe_v1"):
            fields = [
                ("model_id", smodel),
                ("diarize", "true"),
                ("timestamps_granularity", "word"),
                ("tag_audio_events", "false"),
            ]
            if source_lang and source_lang != "auto":
                fields.append(("language_code", source_lang))
            try:
                asr = await asyncio.to_thread(
                    _el_multipart, "https://api.elevenlabs.io/v1/speech-to-text",
                    fields, "file", stitched_wav, "audio/wav",
                )
                break
            except Exception as e:
                last_err = e
                print(f"[editor-asr] {smodel} o'tkazib yuborildi: {e}", flush=True)
        if asr is None:
            raise RuntimeError(f"Scribe ASR xatosi: {last_err}")

        # So'zlarni gaplarga yig'ish (diarization + tinish belgisi + pauza bo'yicha — 2 kishi aralashib ketmasligi uchun!)
        utts: list[dict[str, Any]] = []
        cur: dict[str, Any] | None = None
        for w in asr.get("words", []):
            if w.get("type") != "word":
                continue
            spk = w.get("speaker_id") or "speaker_0"
            ws = float(w.get("start") or 0.0)
            we = float(w.get("end") or ws)
            txt = w.get("text") or ""
            prev_ends_sent = bool(cur and re.search(r"[.!?…]$", cur["text"].strip()))
            gap = (ws - cur["end"]) if cur else 0.0
            should_split = (
                not cur
                or cur["speaker"] != spk
                or gap >= 0.65
                or (prev_ends_sent and gap >= 0.30)
                or (we - cur["start"]) >= 5.5
            )
            if not should_split and cur is not None:
                cur["end"] = we
                cur["text"] = (cur["text"] + " " + txt).strip()
            else:
                if cur and cur["text"].strip():
                    utts.append(cur)
                cur = {"speaker": spk, "start": ws, "end": we, "text": txt}
        if cur and cur["text"].strip():
            utts.append(cur)

        if not utts:
            return web.json_response({
                "ok": False,
                "error": "Videoda nutq topilmadi (ovozsiz kadr bo'lishi mumkin). '+ Gap qo'shish' tugmasi bilan o'zingiz matn yozib dublyaj qilishingiz mumkin.",
            }, status=200)

        # 2. Gemini 2.5 Flash Multimodal Rejissyor (Tarjima + Yuzdan Speaker tekshirish + Avto-Emotsiya)
        ai_res = await asyncio.to_thread(_gemini_direct_lines, utts, stitched_mp4, source_lang)
        spk_archs = ai_res.get("speaker_archetypes") or {}
        tr_by_id = {str(x.get("id")): x for x in (ai_res.get("lines") or [])}

        # Gemini kadrga qarab tuzatgan speaker ID larni qo'llaymiz
        for i, u in enumerate(utts):
            tr = tr_by_id.get(str(i + 1), {})
            if tr.get("speaker"):
                u["speaker"] = str(tr["speaker"]).strip()

        # 3. Personajlarni (Casting) jins-xavfsiz yagona algoritm bilan shakllantirish (auto_cast bilan bir xil!)
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        import auto_cast as ac_mod  # noqa: E402

        bank_cfg = ac_mod.load_voice_bank(VOICE_BANK_FILE)
        bank_archs = bank_cfg.get("archetypes", {}) or {}
        # Agar Gemini arxetip qaytarmagan bo'lsa, hech qachon tasodifan boshqa jinsga sakramaydigan default tartib
        default_male_order = ["male_mid", "male_bass", "male_deep", "male_young"]
        unique_spks = list(dict.fromkeys(u["speaker"] for u in utts))
        used_vids: set[str] = set()
        new_chars: list[dict[str, Any]] = []
        spk_to_char: dict[str, str] = {}

        for idx, spk in enumerate(unique_spks):
            cid = f"char_{idx + 1}"
            spk_to_char[spk] = cid
            arch = str(spk_archs.get(spk) or "").strip().lower()
            if arch not in bank_archs:
                arch = default_male_order[idx % len(default_male_order)]
            vid, vname = ac_mod.match_elevenlabs_voice(arch, bank_cfg, [], used_vids)
            cfg = bank_archs.get(arch) or {}
            new_chars.append({
                "id": cid,
                "name": f"{idx + 1}-odam",
                "color": CHAR_COLORS[idx % len(CHAR_COLORS)],
                "archetype": arch,
                "gender": ac_mod.archetype_gender(arch),
                "voice_id": vid,
                "voice_name": vname or cfg.get("voice_name") or f"UzBank_{arch}",
                "stability": float(cfg.get("stability", 0.48)),
            })

        # 4. Dublyaj kliplarini yaratish — default 'Xotirjam (past)', lekin Gemini AI emotsiyasi ham saqlanadi (Avto AI tanlansa ishlaydi!)
        new_dubs: list[dict[str, Any]] = []
        calm_cfg = EMOTION_PRESETS["calm"]
        for i, u in enumerate(utts):
            tr = tr_by_id.get(str(i + 1), {})
            uz = (tr.get("uz") or u["text"]).strip()
            ep = "calm"
            el_tags = calm_cfg["el_tags"]
            stab = float(calm_cfg["stability"])
            ai_ep = str(tr.get("emotion_preset") or "serious").strip().lower()
            if ai_ep not in EMOTION_PRESETS:
                ai_ep = "serious"
            ai_tags = str(tr.get("el_tags") or EMOTION_PRESETS[ai_ep]["el_tags"]).strip()
            ai_stab = max(0.38, min(0.68, float(tr.get("stability") or EMOTION_PRESETS[ai_ep]["stability"])))
            orig_dur = round(max(0.5, u["end"] - u["start"]), 2)
            new_dubs.append({
                "id": f"dc_{uuid.uuid4().hex[:8]}",
                "character_id": spk_to_char[u["speaker"]],
                "start": round(u["start"], 2),
                "duration": orig_dur,
                "target_duration": orig_dur,
                "speed": 1.0,
                "orig_text": u["text"],
                "text": uz,
                "tts_text": "",
                "el_tags": el_tags,
                "emotion_preset": ep,
                "stability": round(stab, 2),
                "ai_el_tags": ai_tags,
                "ai_emotion_preset": ai_ep,
                "ai_stability": round(ai_stab, 2),
                "volume": 1.0,
                "file": "",
                "peaks": [],
            })

        proj["characters"] = new_chars
        proj["dub_clips"] = new_dubs
        _save_project(eid, proj)
        return web.json_response({
            "ok": True,
            "detected_speakers": len(new_chars),
            "detected_lines": len(new_dubs),
            "project": proj,
        })
    except Exception as e:
        return web.json_response({"error": f"AI Tahlil xatosi: {e}"}, status=500)


async def handle_editor_tts(request: web.Request) -> web.Response:
    """Bitta yoki barcha dublyaj kliplari uchun ElevenLabs v4 TTS yaratish (Avto-Emotsiya bilan)."""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    body = await request.json()

    clip_ids = body.get("clip_ids")  # list of ids or ["all"]
    new_take = bool(body.get("new_take", False))
    auto_mute_video = bool(body.get("auto_mute_video", True))

    char_map = {c["id"]: c for c in proj.get("characters", [])}
    dubs = proj.get("dub_clips", [])

    if clip_ids == ["all"] or clip_ids == "all":
        targets = [d for d in dubs if d.get("text", "").strip()]
    else:
        id_set = set(clip_ids or [])
        targets = [d for d in dubs if d["id"] in id_set and d.get("text", "").strip()]

    if not targets:
        return web.json_response({"error": "Ovozlashtirish uchun matnli gap topilmadi"}, status=400)

    # Sukut bo'yicha emotsiya belgilanmagan bo'lsa 'Xotirjam (past)' qo'yiladi.
    # Agar foydalanuvchi ataylab 'Avto (AI)' ("auto") tanlagan bo'lsa, saqlangan AI emotsiya yoki Gemini AI emotsiyasi ishlaydi!
    calm_cfg = EMOTION_PRESETS["calm"]
    ctx_texts = [str(x.get("text") or "").strip() for x in dubs if x.get("text")]
    first_vpath: Path | None = None
    if proj.get("video_clips"):
        vp_cand = pdir / str(proj["video_clips"][0].get("file") or "")
        if vp_cand.exists():
            first_vpath = vp_cand
    for d in targets:
        ep = str(d.get("emotion_preset") or "").strip().lower()
        if ep == "auto":
            if (d.get("ai_el_tags") or "").strip():
                d["el_tags"] = str(d["ai_el_tags"]).strip()
                d["stability"] = float(d.get("ai_stability") or 0.48)
            else:
                ai_em = await asyncio.to_thread(
                    _gemini_auto_emotion_single,
                    str(d.get("text") or ""),
                    first_vpath,
                    float(d.get("start") or 0.0),
                    ctx_texts[:12],
                )
                d["ai_el_tags"] = ai_em["el_tags"]
                d["ai_emotion_preset"] = ai_em["emotion_preset"]
                d["ai_stability"] = round(float(ai_em["stability"]), 2)
                d["el_tags"] = ai_em["el_tags"]
                d["stability"] = round(float(ai_em["stability"]), 2)
        elif not ep or not (d.get("el_tags") or "").strip():
            d["emotion_preset"] = "calm"
            d["el_tags"] = calm_cfg["el_tags"]
            d["stability"] = float(calm_cfg["stability"])

    # Har bir klip uchun keyingi gapgacha bo'lgan maksimal bo'sh joyni (slot_budget) hisoblaymiz
    sorted_dubs = sorted(dubs, key=lambda x: float(x.get("start") or 0.0))
    slot_budgets: dict[str, float] = {}
    for idx, item in enumerate(sorted_dubs):
        st = float(item.get("start") or 0.0)
        td = float(item.get("target_duration") or 0.0)
        nxt_gap = (float(sorted_dubs[idx + 1].get("start") or 0.0) - st - 0.08) if idx + 1 < len(sorted_dubs) else 0.0
        if nxt_gap > 0.35 and td > 0.35:
            slot_budgets[item["id"]] = min(nxt_gap, td + 0.35)
        elif nxt_gap > 0.35:
            slot_budgets[item["id"]] = nxt_gap
        elif td > 0.35:
            slot_budgets[item["id"]] = td + 0.35
        else:
            slot_budgets[item["id"]] = 0.0

    def _run_batch() -> list[str]:
        errs: list[str] = []

        def _one(d: dict[str, Any]) -> None:
            ch = char_map.get(d.get("character_id", ""))
            if not ch or not ch.get("voice_id"):
                raise RuntimeError(f"Personaj ovozi tanlanmagan ({d.get('text', '')[:25]})")
            out_rel = f"dub/{d['id']}.wav"
            out_wav = pdir / out_rel
            if new_take:
                seed = random.randint(100, 999999)
            elif d.get("seed"):
                seed = int(d["seed"])
            else:
                # Har klipga deterministik, lekin takrorlanmaydigan seed (bir xil so'zlar robotdek bir xil chiqmasligi uchun)
                seed = 1986 + (int(hashlib.sha1(str(d["id"]).encode()).hexdigest()[:6], 16) % 50000)
            d["seed"] = seed
            spoken_text = (d.get("tts_text") or "").strip() or d["text"]
            dur, applied_sp = _generate_tts_wav(
                voice_id=ch["voice_id"],
                text=spoken_text,
                el_tags=d.get("el_tags") or "",
                stability=float(d.get("stability") or ch.get("stability") or 0.50),
                out_wav=out_wav,
                seed=seed,
                speed=float(d.get("speed") or 1.0),
                max_dur=slot_budgets.get(d["id"], 0.0),
            )
            d["file"] = out_rel
            d["duration"] = round(max(0.3, dur), 2)
            d["speed"] = applied_sp
            d["peaks"] = _compute_peaks(out_wav, 80)

        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_one, d) for d in targets]
            for fut in as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    errs.append(str(exc))
        return errs

    errors = await asyncio.to_thread(_run_batch)

    # Dublyaj tayyor bo'lganda Higgsfield'ning yomon ovozini avtomatik o'chirish
    if auto_mute_video and not errors:
        for vc in proj.get("video_clips", []):
            vc["muted"] = True

    _save_project(eid, proj)
    if errors:
        return web.json_response({"ok": False, "error": " | ".join(errors[:3]), "project": proj}, status=500)
    return web.json_response({"ok": True, "generated": len(targets), "project": proj})


async def handle_editor_export(request: web.Request) -> web.Response:
    """Barcha qirqilgan kadrlar + Dublyaj ovozlari + Fon musiqasini bitta sifatli MP4 ga yig'adi."""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    vclips = proj.get("video_clips") or []
    if not vclips:
        return web.json_response({"error": "Export uchun kamida 1 ta video kadr kerak"}, status=400)

    def _do_export() -> str:
        # Birinchi klip nisbatini saqlaymiz (9:16 Reels/Shorts ham, 16:9 ham chiroyli chiqadi!)
        w = int(vclips[0].get("width") or proj.get("width") or 1920)
        h = int(vclips[0].get("height") or proj.get("height") or 1080)
        w = w - (w % 2)
        h = h - (h % 2)
        fps = 30

        inputs: list[str] = []
        v_filters: list[str] = []
        a_mix_labels: list[str] = []
        a_filters: list[str] = []

        inp_idx = 0
        timeline_t = 0.0
        ALLOWED_XFADE = {
            "fade", "fadeblack", "fadewhite", "fadefast", "fadeslow", "fadegrays", "dissolve",
            "hblur", "zoomin", "squeezeh", "squeezev", "pixelize", "radial",
            "smoothleft", "smoothright", "smoothup", "smoothdown",
            "slideleft", "slideright", "slideup", "slidedown",
            "coverleft", "coverright", "coverup", "coverdown",
            "revealleft", "revealright", "revealup", "revealdown",
            "wipeleft", "wiperight", "wipeup", "wipedown",
            "circleopen", "circleclose", "circlecrop", "rectcrop",
            "horzopen", "horzclose", "vertopen", "vertclose",
            "diagtl", "diagtr", "diagbl", "diagbr",
            "hlwind", "hrwind", "vuwind", "vdwind",
            "hlslice", "hrslice", "vuslice", "vdslice",
        }
        v_count = 0
        valid_clips: list[dict[str, Any]] = []
        valid_durs: list[float] = []

        # 1. Video kadrlar + ularning o'chirilmagan (unmuted) asl ovozlari
        for vc in vclips:
            fp = pdir / vc["file"]
            if not fp.exists():
                continue
            ts = max(0.0, float(vc.get("trim_start") or 0.0))
            te = float(vc.get("trim_end") or vc.get("orig_duration") or 0.0)
            dur = max(0.15, te - ts)
            inputs.extend(["-ss", f"{ts:.3f}", "-t", f"{dur:.3f}", "-i", str(fp)])
            v_filters.append(
                f"[{inp_idx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p,setsar=1,setpts=PTS-STARTPTS,settb=AVTB[v{v_count}]"
            )
            valid_clips.append({"vc": vc, "inp_idx": inp_idx, "v_idx": v_count})
            valid_durs.append(dur)
            inp_idx += 1
            v_count += 1

        if v_count == 0:
            raise RuntimeError("Yaroqli video kadr topilmadi")

        # O'tish effektlari (xfade) zanjirini qurish va har bir kadrning aniq start vaqtini hisoblash
        clip_starts = [0.0]
        cur_dur = valid_durs[0]
        cur_lbl = "v0"
        has_any_tr = any(
            ((c["vc"].get("transition") or {}).get("type") in ALLOWED_XFADE)
            and float((c["vc"].get("transition") or {}).get("duration") or 0.0) >= 0.05
            for c in valid_clips[1:]
        )

        if not has_any_tr or v_count == 1:
            for i in range(1, v_count):
                clip_starts.append(cur_dur)
                cur_dur += valid_durs[i]
            v_chain = ["".join(f"[v{i}]" for i in range(v_count)) + f"concat=n={v_count}:v=1:a=0[vout]"]
        else:
            v_chain = []
            for i in range(1, v_count):
                tr = valid_clips[i]["vc"].get("transition") or {}
                t_type = str(tr.get("type") or "none")
                t_dur = float(tr.get("duration") or 0.0)
                td = min(t_dur, cur_dur - 0.1, valid_durs[i] - 0.1) if t_type in ALLOWED_XFADE else 0.0
                out_lbl = "vout" if i == v_count - 1 else f"vx{i}"
                if t_type in ALLOWED_XFADE and td >= 0.05:
                    offset = max(0.0, cur_dur - td)
                    v_chain.append(f"[{cur_lbl}][v{i}]xfade=transition={t_type}:duration={td:.3f}:offset={offset:.3f}[{out_lbl}]")
                    clip_starts.append(offset)
                    cur_dur = offset + valid_durs[i]
                else:
                    v_chain.append(f"[{cur_lbl}][v{i}]concat=n=2:v=1:a=0[{out_lbl}]")
                    clip_starts.append(cur_dur)
                    cur_dur += valid_durs[i]
                cur_lbl = out_lbl

        # Har bir o'chirilmagan (unmuted) video klipning asl ovozini aniq sinxron start'ga qo'yish
        for i, item in enumerate(valid_clips):
            vc = item["vc"]
            if not vc.get("muted", False) and vc.get("has_audio", True):
                delay_ms = max(0, int(round(clip_starts[i] * 1000)))
                vol = max(0.0, min(2.0, float(vc.get("volume", 1.0))))
                lbl = f"va{i}"
                a_filters.append(
                    f"[{item['inp_idx']}:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.2f},"
                    f"adelay={delay_ms}|{delay_ms}[{lbl}]"
                )
                a_mix_labels.append(f"[{lbl}]")

        total_dur = max(0.2, cur_dur)

        # Timeline vaqtini (perexodsiz) -> Export vaqtiga (xfade qisqarishi bilan) aniq ko'chirish
        raw_starts = [0.0]
        for i in range(1, v_count):
            raw_starts.append(raw_starts[-1] + valid_durs[i - 1])

        def _map_t(t_raw: float) -> float:
            if not has_any_tr or t_raw <= 0.0:
                return max(0.0, t_raw)
            for idx in range(v_count - 1, -1, -1):
                if t_raw >= raw_starts[idx]:
                    return max(0.0, clip_starts[idx] + (t_raw - raw_starts[idx]))
            return max(0.0, t_raw)

        # Asosiy jimlik bazasi (duration=total_dur aniq bo'lishi uchun)
        a_filters.insert(0, f"anullsrc=channel_layout=stereo:sample_rate=44100:d={total_dur:.3f}[abase]")
        a_mix_labels.insert(0, "[abase]")

        # 2. Dublyaj ovozlari (alohida [dubbus] ga yig'amiz — SFX ducking uchun ham ishlatiladi!)
        dub_labels: list[str] = []
        for i, dc in enumerate(proj.get("dub_clips") or []):
            rel = dc.get("file") or ""
            if not rel:
                continue
            fp = pdir / rel
            if not fp.exists():
                continue
            delay_ms = max(0, int(round(_map_t(float(dc.get("start") or 0.0)) * 1000)))
            vol = max(0.0, min(3.0, float(dc.get("volume", 1.0))))
            inputs.extend(["-i", str(fp)])
            lbl = f"dub{i}"
            a_filters.append(
                f"[{inp_idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.2f},"
                f"adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            dub_labels.append(f"[{lbl}]")
            inp_idx += 1

        # 3. Fon musiqasi / SFX (is_auto_sfx va oddiy musiqa alohida)
        sfx_labels: list[str] = []
        for i, mc in enumerate(proj.get("music_clips") or []):
            if mc.get("muted", False):
                continue
            rel = mc.get("file") or ""
            if not rel:
                continue
            fp = pdir / rel
            if not fp.exists():
                continue
            ts = max(0.0, float(mc.get("trim_start") or 0.0))
            te = float(mc.get("trim_end") or mc.get("orig_duration") or total_dur)
            dur = max(0.1, te - ts)
            delay_ms = max(0, int(round(_map_t(float(mc.get("start") or 0.0)) * 1000)))
            vol = max(0.0, min(2.0, float(mc.get("volume", 0.25))))
            inputs.extend(["-ss", f"{ts:.3f}", "-t", f"{dur:.3f}", "-i", str(fp)])
            lbl = f"mus{i}"
            fade_d = 0.15 if mc.get("is_auto_sfx") else 1.0
            fade_st = max(0.0, dur - fade_d)
            a_filters.append(
                f"[{inp_idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol:.2f},"
                f"afade=t=out:st={fade_st:.2f}:d={fade_d:.2f},adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            if mc.get("is_auto_sfx"):
                sfx_labels.append(f"[{lbl}]")
            else:
                a_mix_labels.append(f"[{lbl}]")
            inp_idx += 1

        # Dublyaj gapirilayotgan paytda ajratilgan SFX (shamol/fon) ni yumshoq pasaytirish (auto-ducking)
        # apad=whole_dur bilan [dubsc] to'liq video oxirigacha uzaytiriladi — oxirgi gapdan keyin fon kesilib qolmaydi!
        if dub_labels and sfx_labels:
            if len(dub_labels) == 1:
                a_filters.append(f"{dub_labels[0]}asplit=2[dubout][dubsc_raw]")
            else:
                a_filters.append(
                    "".join(dub_labels) + f"amix=inputs={len(dub_labels)}:duration=longest:normalize=0,asplit=2[dubout][dubsc_raw]"
                )
            a_filters.append(f"[dubsc_raw]apad=whole_dur={total_dur:.3f}[dubsc]")
            if len(sfx_labels) == 1:
                sfx_in = sfx_labels[0]
            else:
                a_filters.append(
                    "".join(sfx_labels) + f"amix=inputs={len(sfx_labels)}:duration=longest:normalize=0[sfxraw]"
                )
                sfx_in = "[sfxraw]"
            a_filters.append(
                f"{sfx_in}[dubsc]sidechaincompress=threshold=0.025:ratio=4.5:attack=20:release=260:makeup=1[sfxduck]"
            )
            a_mix_labels.append("[dubout]")
            a_mix_labels.append("[sfxduck]")
        else:
            a_mix_labels.extend(dub_labels)
            a_mix_labels.extend(sfx_labels)

        amix = (
            "".join(a_mix_labels)
            + f"amix=inputs={len(a_mix_labels)}:duration=first:normalize=0,alimiter=limit=0.95[aout]"
        )
        fc = ";".join(v_filters + v_chain + a_filters + [amix])

        out_mp4 = pdir / "export.mp4"
        cmd = [
            FFMPEG_BIN, "-y", *inputs,
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total_dur:.3f}",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg export xatosi: {res.stderr[-500:]}")
        return "export.mp4"

    try:
        rel_out = await asyncio.to_thread(_do_export)
        proj["exported_file"] = rel_out
        _save_project(eid, proj)
        return web.json_response({
            "ok": True,
            "url": f"/api/editor/projects/{eid}/file/{rel_out}?t={int(time.time())}",
        })
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_editor_dub_speed(request: web.Request) -> web.Response:
    """Mavjud dublyaj audio klipining tezligini ElevenLabs kredit sarflamasdan 0.1 soniyada atempo bilan sozlaydi."""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    body = await request.json()
    clip_id = str(body.get("clip_id") or "")
    speed = max(0.70, min(1.55, float(body.get("speed") or 1.0)))
    fit_to_next = bool(body.get("fit_to_next", False))

    dc = next((d for d in (proj.get("dub_clips") or []) if d["id"] == clip_id), None)
    if not dc or not dc.get("file"):
        return web.json_response({"error": "Avval ushbu gap uchun ovoz yarating"}, status=400)

    out_wav = pdir / dc["file"]
    if not out_wav.exists():
        return web.json_response({"error": "Audio fayl topilmadi"}, status=404)
    raw_wav = out_wav.with_name(out_wav.stem + "_raw.wav")
    if not raw_wav.exists():
        shutil.copy2(out_wav, raw_wav)

    if fit_to_next:
        sorted_dubs = sorted(proj.get("dub_clips") or [], key=lambda x: float(x.get("start") or 0.0))
        idx = next((i for i, x in enumerate(sorted_dubs) if x["id"] == clip_id), -1)
        raw_dur = _probe_media(raw_wav)["duration"]
        target_gap = 0.0
        if idx >= 0 and idx + 1 < len(sorted_dubs):
            target_gap = float(sorted_dubs[idx + 1].get("start") or 0.0) - float(dc.get("start") or 0.0) - 0.08
        elif dc.get("target_duration"):
            target_gap = float(dc["target_duration"])
        if target_gap > 0.35 and raw_dur > target_gap:
            speed = max(1.0, min(1.45, raw_dur / target_gap))
        else:
            speed = 1.0

    new_dur = await asyncio.to_thread(_apply_atempo, raw_wav, out_wav, speed)
    dc["duration"] = round(max(0.3, new_dur), 2)
    dc["speed"] = round(speed, 2)
    dc["peaks"] = await asyncio.to_thread(_compute_peaks, out_wav, 80)
    _save_project(eid, proj)
    return web.json_response({"ok": True, "clip": dc, "project": proj})


def _extract_background_sfx_sync(pdir: Path, proj: dict[str, Any]) -> dict[str, Any]:
    """Demucs (htdemucs --two-stems=vocals) bilan barcha videolardagi odam ovozini olib tashlab,
    faqat fon shovqinlari, shamol, stakan, qadam tovushlari (no_vocals.wav) ni alohida ajratadi!"""
    vclips = proj.get("video_clips") or []
    if not vclips:
        raise RuntimeError("Avval kamida 1 ta video kadr yuklang")

    tmp_dir = pdir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    src_wav = tmp_dir / "sfx_src.wav"
    demucs_out = tmp_dir / "demucs_sfx"
    if demucs_out.exists():
        shutil.rmtree(demucs_out, ignore_errors=True)

    # 1. Barcha qirqilgan kadrlarning stereo 44.1kHz audiosini ketma-ket birlashtiramiz
    inputs: list[str] = []
    a_filters: list[str] = []
    valid_idx = 0
    for vc in vclips:
        fp = pdir / vc["file"]
        if not fp.exists():
            continue
        ts = max(0.0, float(vc.get("trim_start") or 0.0))
        te = float(vc.get("trim_end") or vc.get("orig_duration") or 0.0)
        dur = max(0.1, te - ts)
        inputs.extend(["-ss", f"{ts:.3f}", "-t", f"{dur:.3f}", "-i", str(fp)])
        if vc.get("has_audio", True):
            a_filters.append(
                f"[{valid_idx}:a]aresample=44100,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{valid_idx}]"
            )
        else:
            a_filters.append(
                f"anullsrc=channel_layout=stereo:sample_rate=44100:d={dur:.3f}[a{valid_idx}]"
            )
        valid_idx += 1

    if valid_idx == 0:
        raise RuntimeError("Yaroqli video kadr topilmadi")

    a_concat = "".join(f"[a{i}]" for i in range(valid_idx)) + f"concat=n={valid_idx}:v=0:a=1[aout]"
    res = subprocess.run(
        [
            FFMPEG_BIN, "-y", *inputs,
            "-filter_complex", ";".join(a_filters + [a_concat]),
            "-map", "[aout]", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(src_wav),
        ],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not src_wav.exists():
        raise RuntimeError(f"Audio birlashtirish xatosi: {res.stderr[-300:]}")

    # 2. Demucs htdemucs (4 ta alohida qatlam: other=shamol/muhit, drums=qadam/taqillash, bass=past shovqin, vocals=nutq)
    py_exe = PYTHON_BIN if Path(PYTHON_BIN).exists() else shutil.which("python3") or "python3"
    dres = subprocess.run(
        [py_exe, "-m", "demucs", "-n", "htdemucs", "-d", "cpu", "-o", str(demucs_out), str(src_wav)],
        capture_output=True, text=True, env=_load_env(),
    )
    stem_dir = demucs_out / "htdemucs" / "sfx_src"
    if dres.returncode != 0 or not stem_dir.exists():
        raise RuntimeError(f"Demucs xatosi: {(dres.stderr or dres.stdout)[-400:]}")

    music_dir = pdir / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    def _clean_sfx_stem(src_p: Path, dst_p: Path, key: str) -> None:
        """Demucs ajratgan SFX qatlamlaridagi metallik shovqin, gumburlash va ovoz qoldig'ini (bleed) tozalaydi."""
        if key == "other":
            af = "highpass=f=90,lowpass=f=11000,afftdn=nf=-25:tn=1,agate=threshold=0.012:ratio=2.5:attack=15:release=180"
        elif key == "drums":
            af = "highpass=f=70,lowpass=f=12000,afftdn=nf=-28:tn=1"
        elif key == "bass":
            af = "highpass=f=45,lowpass=f=280,afftdn=nf=-25:tn=1"
        else:
            shutil.copy2(src_p, dst_p)
            return
        r = subprocess.run(
            [FFMPEG_BIN, "-y", "-i", str(src_p), "-af", af, "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(dst_p)],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not dst_p.exists():
            shutil.copy2(src_p, dst_p)

    stem_specs = [
        ("other",  "🌬 Fon / Shamol (Tozalangan)", 0.65, False, "#059669", 0),
        ("drums",  "🥁 Zarb / Taqillash (Drums)",  0.75, False, "#0284c7", 1),
        ("bass",   "🔊 Past shovqin (Bass)",       0.55, True,  "#d97706", 2),
        ("vocals", "🗣 Ajratilgan nutq (Vocals)",  1.00, True,  "#71717a", 3),
    ]
    clips: list[dict[str, Any]] = []
    for key, label, vol, muted, color, lane in stem_specs:
        sfp = stem_dir / f"{key}.wav"
        if not sfp.exists():
            continue
        mid = f"sfx_{key}_{uuid.uuid4().hex[:6]}"
        rel_path = f"music/{mid}.wav"
        dest = pdir / rel_path
        _clean_sfx_stem(sfp, dest, key)
        meta = _probe_media(dest)
        peaks = _compute_peaks(dest, 160)
        clips.append({
            "id": mid,
            "name": label,
            "file": rel_path,
            "start": 0.0,
            "orig_duration": meta["duration"],
            "trim_start": 0.0,
            "trim_end": round(meta["duration"], 2),
            "volume": vol,
            "muted": muted,
            "color": color,
            "lane": lane,
            "stem_type": key,
            "is_auto_sfx": True,
            "peaks": peaks,
        })

    # Vaqtinchalik demucs papkasini tozalash
    shutil.rmtree(demucs_out, ignore_errors=True)
    src_wav.unlink(missing_ok=True)
    if not clips:
        raise RuntimeError("Demucs hech qanday audio qatlam chiqarmadi")
    return clips


async def handle_editor_extract_sfx(request: web.Request) -> web.Response:
    """Videodagi audio qatlamlarni (Shamol/Muhit, Zarb/Taqillash, Past shovqin, Nutq) alohida-alohida ajratib ko'rsatadi."""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    pdir = _proj_dir(eid)
    try:
        new_clips = await asyncio.to_thread(_extract_background_sfx_sync, pdir, proj)
        # Oldingi avto-SFX kliplarni almashtiramiz
        old_sfx = [m for m in (proj.get("music_clips") or []) if m.get("is_auto_sfx")]
        for om in old_sfx:
            (pdir / (om.get("file") or "")).unlink(missing_ok=True)
        # Foydalanuvchi qo'lda yuklagan musiqalarni pastki qatorlarga (lane) tushiramiz
        user_music = [m for m in (proj.get("music_clips") or []) if not m.get("is_auto_sfx")]
        base_lane = len(new_clips)
        for idx, um in enumerate(user_music):
            um["lane"] = base_lane + idx
        proj["music_clips"] = new_clips + user_music
        # Asl nutq aralashmasligi uchun video kadrlarning asl ovozini o'chiramiz
        for vc in proj.get("video_clips") or []:
            vc["muted"] = True
        _save_project(eid, proj)
        return web.json_response({"ok": True, "clips": new_clips, "clip": new_clips[0], "project": proj})
    except Exception as e:
        return web.json_response({"error": f"SFX ajratish xatosi: {e}"}, status=500)


def _parse_srt_vtt(raw: str) -> list[dict[str, Any]]:
    """SRT yoki WebVTT subtitr faylini aniq soniya va matnlarga ajratadi."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text.strip())
    ts_re = re.compile(
        r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[,.](\d{3})"
    )
    cues: list[dict[str, Any]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        if not lines:
            continue
        t_idx = -1
        m = None
        for i, ln in enumerate(lines):
            m = ts_re.search(ln)
            if m:
                t_idx = i
                break
        if t_idx < 0 or m is None:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
        start = int(h1 or 0) * 3600 + int(m1) * 60 + int(s1) + int(ms1) / 1000.0
        end = int(h2 or 0) * 3600 + int(m2) * 60 + int(s2) + int(ms2) / 1000.0
        body = " ".join(lines[t_idx + 1 :])
        body = re.sub(r"<[^>]+>", "", body).strip()
        if not body:
            continue
        # Ixtiyoriy spiker yorlig'ini ajratish: masalan "1-odam: ...", "Jasur: ...", "[Speaker 2] ..."
        speaker = ""
        sm = re.match(r"^(?:\[([^\]]{1,24})\]|([A-Za-z0-9А-Яа-яЁёO'o'G'g'\- ]{1,24}):)\s*(.+)$", body)
        if sm:
            cand = (sm.group(1) or sm.group(2) or "").strip()
            rest = (sm.group(3) or "").strip()
            if cand and rest and not cand.isdigit():
                speaker = cand
                body = rest
        cues.append({
            "start": round(max(0.0, start), 2),
            "end": round(max(start + 0.35, end), 2),
            "speaker": speaker,
            "text": body,
        })
    return cues


async def handle_editor_upload_srt(request: web.Request) -> web.Response:
    """Tayyor .srt / .vtt subtitrni yuklab, A2 Dublyaj trekiga aniq vaqtlari va 'Xotirjam (past)' emotsiya bilan qo'yadi."""
    eid = request.match_info["eid"]
    proj = _load_project(eid)
    reader = await request.multipart()
    raw_bytes = b""
    do_translate = False
    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "translate":
            val = (await part.text()).strip().lower()
            do_translate = val in ("1", "true", "yes")
        elif part.name == "file":
            raw_bytes = await part.read()

    if not raw_bytes:
        return web.json_response({"error": "Subtitr fayli bo'sh"}, status=400)

    raw_text = raw_bytes.decode("utf-8", errors="replace")
    cues = _parse_srt_vtt(raw_text)
    if not cues:
        return web.json_response({"error": "SRT/VTT ichida vaqtli subtitr qatorlari topilmadi"}, status=400)

    # Agar foydalanuvchi chet tilidagi SRT ni o'zbekchaga tarjima qilishni tanlagan bo'lsa
    tr_by_id: dict[str, dict[str, Any]] = {}
    if do_translate:
        utts = [
            {"speaker": c["speaker"] or "speaker_0", "start": c["start"], "end": c["end"], "text": c["text"]}
            for c in cues
        ]
        ai_res = await asyncio.to_thread(_gemini_direct_lines, utts, None, "auto")
        tr_by_id = {str(x.get("id")): x for x in (ai_res.get("lines") or [])}

    # Mavjud personajlar ro'yxatini tayyorlash
    chars = proj.get("characters") or _default_characters()
    name_to_cid = {c["name"].strip().lower(): c["id"] for c in chars}
    default_cid = chars[0]["id"]

    calm_cfg = EMOTION_PRESETS["calm"]
    new_dubs: list[dict[str, Any]] = []
    for i, c in enumerate(cues):
        cid = default_cid
        if c["speaker"]:
            sk = c["speaker"].strip().lower()
            if sk in name_to_cid:
                cid = name_to_cid[sk]
            else:
                new_cid = f"char_{len(chars) + 1}"
                base_c = chars[len(chars) % len(chars)]
                chars.append({
                    "id": new_cid,
                    "name": c["speaker"].strip(),
                    "color": CHAR_COLORS[len(chars) % len(CHAR_COLORS)],
                    "voice_id": base_c.get("voice_id", ""),
                    "voice_name": base_c.get("voice_name", ""),
                    "stability": 0.62,
                })
                name_to_cid[sk] = new_cid
                cid = new_cid

        tr = tr_by_id.get(str(i + 1), {})
        uz_text = (tr.get("uz") or c["text"]).strip() if do_translate else c["text"]
        dur = round(max(0.4, c["end"] - c["start"]), 2)
        new_dubs.append({
            "id": f"dc_{uuid.uuid4().hex[:8]}",
            "character_id": cid,
            "start": c["start"],
            "duration": dur,
            "target_duration": dur,
            "speed": 1.0,
            "orig_text": c["text"] if do_translate else "",
            "text": uz_text,
            "tts_text": "",
            "el_tags": calm_cfg["el_tags"],
            "emotion_preset": "calm",
            "stability": float(calm_cfg["stability"]),
            "volume": 1.0,
            "file": "",
            "peaks": [],
        })

    proj["characters"] = chars
    proj["dub_clips"] = new_dubs
    _save_project(eid, proj)
    return web.json_response({"ok": True, "imported": len(new_dubs), "project": proj})


async def handle_editor_file(request: web.Request) -> web.StreamResponse:
    eid = request.match_info["eid"]
    sub = request.match_info["subpath"]
    pdir = _proj_dir(eid).resolve()
    fp = (pdir / sub).resolve()
    if not str(fp).startswith(str(pdir)) or not fp.exists() or not fp.is_file():
        return web.Response(status=404)
    return web.FileResponse(fp)


def register_editor_routes(app: web.Application) -> None:
    app.router.add_get("/editor", handle_editor_page)
    app.router.add_get("/api/editor/voices", handle_editor_voices)
    app.router.add_get("/api/editor/voice-sample/{arch}", handle_editor_voice_sample)
    app.router.add_get("/api/editor/projects", handle_editor_list_projects)
    app.router.add_post("/api/editor/projects", handle_editor_create_project)
    app.router.add_get("/api/editor/projects/{eid}", handle_editor_get_project)
    app.router.add_put("/api/editor/projects/{eid}", handle_editor_save_project)
    app.router.add_delete("/api/editor/projects/{eid}", handle_editor_delete_project)
    app.router.add_post("/api/editor/projects/{eid}/upload-video", handle_editor_upload_video)
    app.router.add_post("/api/editor/projects/{eid}/upload-music", handle_editor_upload_music)
    app.router.add_post("/api/editor/projects/{eid}/upload-srt", handle_editor_upload_srt)
    app.router.add_post("/api/editor/projects/{eid}/analyze", handle_editor_analyze)
    app.router.add_post("/api/editor/projects/{eid}/tts", handle_editor_tts)
    app.router.add_post("/api/editor/projects/{eid}/dub-speed", handle_editor_dub_speed)
    app.router.add_post("/api/editor/projects/{eid}/extract-sfx", handle_editor_extract_sfx)
    app.router.add_post("/api/editor/projects/{eid}/export", handle_editor_export)
    app.router.add_get("/api/editor/projects/{eid}/file/{subpath:.*}", handle_editor_file)
