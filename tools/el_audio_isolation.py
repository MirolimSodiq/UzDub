#!/usr/bin/env python3
"""
el_audio_isolation.py — ElevenLabs Audio Isolation API (v1/audio-isolation)
orqali audio fayldagi orqa fon shovqinlari va past inglizcha ovozlarni tozalash.

Ishlatish:
  ./envs/core/bin/python tools/el_audio_isolation.py <input.wav> [output.wav]
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if __package__:
    from . import pipeline_state as ps
else:
    import pipeline_state as ps
ENV_PATH = ROOT / ".env"
FFMPEG_BIN = "/opt/homebrew/bin/ffmpeg"
API_URL = "https://api.elevenlabs.io/v1/audio-isolation"


def load_api_key() -> str:
    ps.guard_network_call("voice_service")
    if os.environ.get("ELEVENLABS_API_KEY"):
        return os.environ["ELEVENLABS_API_KEY"].strip()
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ELEVENLABS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ELEVENLABS_API_KEY topilmadi (.env da tekshiring)!")


def measure_levels(wav_path: Path) -> tuple[float, float, float]:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    dur = len(y) / sr
    fl, hop = int(sr * 0.025), int(sr * 0.010)
    nf = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + (np.arange(nf) * hop)[:, None]
    rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12), 1e-6))
    ng = rms_db[rms_db > -65.0]
    if len(ng) == 0:
        return dur, -65.0, -65.0
    return dur, float(np.percentile(ng, 15)), float(np.percentile(ng, 90))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Foydalanish: el_audio_isolation.py <input.wav> [output.wav]")

    in_path = Path(sys.argv[1]).resolve()
    if not in_path.exists():
        raise SystemExit(f"Fayl topilmadi: {in_path}")

    if len(sys.argv) >= 3:
        out_path = Path(sys.argv[2]).resolve()
    else:
        out_path = in_path.with_name(in_path.stem + "_el_isolated.wav")

    api_key = load_api_key()
    b_dur, b_p15, b_p90 = measure_levels(in_path)
    print(f"[EL] Yuborilmoqda: {in_path.name} ({b_dur:.1f}s, {in_path.stat().st_size/1e6:.1f} MB)...", flush=True)

    t0 = time.time()
    with open(in_path, "rb") as f:
        resp = requests.post(
            API_URL,
            headers={"xi-api-key": api_key},
            files={"audio": (in_path.name, f, "audio/wav")},
            timeout=300,
        )

    if resp.status_code != 200:
        raise SystemExit(f"ElevenLabs API xatosi ({resp.status_code}): {resp.text[:500]}")

    ctype = resp.headers.get("content-type", "audio/mpeg")
    ext = ".mp3" if "mpeg" in ctype or "mp3" in ctype else ".wav"
    print(f"[EL] Qabul qilindi ({time.time()-t0:.1f}s, {len(resp.content)/1e6:.2f} MB, {ctype})", flush=True)

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tf.write(resp.content)
        tmp_raw = Path(tf.name)

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                FFMPEG_BIN, "-y", "-v", "warning",
                "-i", str(tmp_raw),
                "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
                str(out_path),
            ],
            check=True,
        )
    finally:
        tmp_raw.unlink(missing_ok=True)

    a_dur, a_p15, a_p90 = measure_levels(out_path)
    print(
        f"[EL] ✅ TAYYOR: {out_path}\n"
        f"     Davomiylik: {b_dur:.1f}s -> {a_dur:.1f}s | "
        f"Fon p15: {b_p15:.1f} -> {a_p15:.1f} dB | Asosiy p90: {b_p90:.1f} -> {a_p90:.1f} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
