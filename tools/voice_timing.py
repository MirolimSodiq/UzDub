"""Learn per-voice TTS duration correction factors from past projects (offline)."""
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_editor import estimate_tts_duration_nnls  # noqa: E402

MIN_SAMPLES = 3
SHRINK_K = 5.0
CLIP = (0.75, 1.25)
_TAG_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+")


def _strip_tags(text):
    return re.sub(r"\s+", " ", _TAG_RE.sub("", str(text or ""))).strip()


def _is_whisper(tags, text=""):
    if isinstance(tags, (list, tuple, set)):
        s = " ".join(map(str, tags))
    else:
        s = str(tags or "")
    return "whisper" in s.lower() or "[whisper" in str(text or "").lower()


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def active_duration(path, frac=0.04, frame_ms=10):
    """Seconds of audio between first/last 10ms frame with RMS >= frac*peak RMS."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return None
    if data.size == 0 or sr <= 0:
        return None
    x = data.mean(axis=1)
    n = max(1, int(sr * frame_ms / 1000))
    nf = len(x) // n
    if nf < 1:
        return None
    rms = np.sqrt(np.mean(x[: nf * n].reshape(nf, n) ** 2, axis=1))
    peak = float(rms.max())
    if not np.isfinite(peak) or peak <= 0:
        return None
    idx = np.nonzero(rms >= frac * peak)[0]
    return float((idx[-1] - idx[0] + 1) * n / sr)


def _script_lines(proj):
    for p in (os.path.join(proj, "script.json"), os.path.join(proj, "tts", "script.json")):
        s = _load(p)
        if isinstance(s, dict) and isinstance(s.get("lines"), list):
            return {str(l.get("id")): l for l in s["lines"] if isinstance(l, dict)}
    return {}


def _fit(ratios):
    n = len(ratios)
    if n < MIN_SAMPLES:
        return None
    med = float(np.median(ratios))
    f = 1.0 + (med - 1.0) * n / (n + SHRINK_K)
    return {"factor": float(min(max(f, CLIP[0]), CLIP[1])), "n": n, "median_ratio": med}


def learn_profiles(work_root, exclude_work=None):
    profiles = {}
    if not work_root or not os.path.isdir(work_root):
        return profiles
    excl = os.path.realpath(exclude_work) if exclude_work else None
    samples = {}
    seen = set()
    for name in sorted(os.listdir(work_root)):
        proj = os.path.join(work_root, name)
        if not os.path.isdir(proj):
            continue
        if excl and os.path.realpath(proj) == excl:
            continue
        man = _load(os.path.join(proj, "tts", "elevenlabs", "manifest.json"))
        if not isinstance(man, dict):
            continue
        lines = _script_lines(proj)
        cache = os.path.join(proj, "tts", "elevenlabs", "cache")
        for lid, e in man.items():
            if not isinstance(e, dict):
                continue
            try:
                line = lines.get(str(lid))
                voice = e.get("voice_id")
                mtext = _strip_tags(e.get("text"))
                if not line or not voice or not mtext or not e.get("wav"):
                    continue
                cur = _strip_tags(line.get("tts_text") or line.get("uz"))
                if cur != mtext:
                    continue  # stale
                speed = float(e.get("speed") or 1.0)
                tags = e.get("el_tags") or ""
                if isinstance(tags, list):
                    tags = " ".join(map(str, tags))
                key = (voice, mtext, speed, json.dumps(tags, sort_keys=True, default=str))
                if key in seen:
                    continue
                wav = os.path.join(cache, os.path.basename(str(e["wav"]).replace("\\", "/")))
                if not os.path.isfile(wav) or os.path.islink(wav):
                    continue
                act = active_duration(wav)
                est = float(estimate_tts_duration_nnls(mtext, planned_tts_speed=speed, el_tags=tags))
                if not act or not est or est <= 0 or not np.isfinite(est):
                    continue
                seen.add(key)
                mode = "whisper" if _is_whisper(tags, e.get("text")) else "normal"
                samples.setdefault(voice, {}).setdefault(mode, []).append(act / est)
            except Exception:
                continue
    for voice, modes in samples.items():
        for mode, r in modes.items():
            fit = _fit(r)
            if fit:
                profiles.setdefault(voice, {})[mode] = fit
    return profiles


def factor(profiles, voice_id, tags=None):
    try:
        p = (profiles or {}).get(voice_id) or {}
        mode = "whisper" if _is_whisper(tags) else "normal"
        return float(p[mode]["factor"]) if mode in p else 1.0
    except Exception:
        return 1.0
