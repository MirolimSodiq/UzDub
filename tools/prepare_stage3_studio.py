#!/usr/bin/env python3
"""
Stage 3 Studio & Expressive Dubbing Dataset Builder (F5-TTS v1 Uzbek)
=====================================================================
Processes YouTube podcasts, audiobooks, and dubbed movies into a studio-grade
24kHz FLAC dataset stored incrementally per-video in Google Drive:
  MyDrive/F5TTS_Uzbek_Stage3_Studio/sources/<video_id>/
    - clips.tar
    - metadata.csv
    - info.json

Pipeline per video:
  1. yt-dlp (--no-playlist) audio-only download with multi-client fallback
  2. Chunked Demucs (htdemucs --two-stems=vocals) on GPU (10-min chunks -> OOM-proof!)
  3. Silero VAD neural speech segmentation (2.0s - 11.0s natural phrases)
  4. Strict Studio Acoustic Filter (70Hz HPF, SNR >= 18 dB, no clipping, -1.5 dBFS)
  5. Batched Uzbek Whisper ASR (islomov/rubaistt_v2_medium fp16) + Anti-Hallucination filter
  6. Per-video tar + metadata saved to Drive (incremental: re-running skips done videos!)

Also supports `--build-mix` to assemble all Stage 3 sources + 20% UzbekVoice 200K
anti-forgetting replay into F5-TTS `raw.arrow` format for Stage 3 Polish training.
"""

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

# ==================== CONFIG ====================
TARGET_SR = 24000
ASR_SR = 16000
CHUNK_SECONDS = 600          # 10-minute chunks for Demucs (never OOMs on T4 15GB)
MIN_DUR = 2.0
MAX_DUR = 11.0
MIN_SNR_DB = 18.0            # Strict studio/clean vocal threshold
MIN_ACTIVE_RATIO = 0.50
MIN_CPS = 5.5
MAX_CPS = 22.0
ASR_MODEL = "islomov/rubaistt_v2_medium"
ASR_BATCH_SIZE = 16 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else 4

HP_SOS = butter(4, 70.0 / (TARGET_SR / 2.0), btype="highpass", output="sos")

CYRILLIC_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d",
    "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "x", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'",
    "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "ё": "yo", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}
CYRILLIC_VOWELS = set("аеёиоуыэюяўАЕЁИОУЫЭЮЯЎ")
CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁўЎқҚғҒҳҲ]")
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02BC\u02BB\u02B9\u02BE\u02BF\u0060\u00B4\u2032\uFF07]")
ALLOWED_RE = re.compile(r"^[A-Za-z' ,.\?!\-:;]+$")
REPEAT_LOOP_RE = re.compile(r"\b([A-Za-z']{2,})(?:\s+\1){2,}\b", re.IGNORECASE)
BOILERPLATE_PHRASES = (
    "obuna bo'ling",
    "kanalga obuna",
    "layk bosing",
    "like bosing",
    "subtitr",
    "izoh qoldiring",
    "qo'ng'iroqcha",
)
# ================================================


def extract_video_id(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if "youtu.be" in parsed.netloc:
        vid = parsed.path.lstrip("/").split("/")[0]
        if vid:
            return vid
    qs = parse_qs(parsed.query)
    if "v" in qs and qs["v"]:
        return qs["v"][0]
    m = re.search(r"([A-Za-z0-9_-]{11})", url)
    if m:
        return m.group(1)
    raise ValueError(f"YouTube video ID ajratib bo'lmadi: {url}")


def clean_watch_url(url: str) -> tuple[str, str]:
    vid = extract_video_id(url)
    return vid, f"https://www.youtube.com/watch?v={vid}"


def cyrillic_to_latin(text: str) -> str:
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        low = ch.lower()
        is_up = ch.isupper()
        if low == "е":
            prev = text[i - 1] if i > 0 else ""
            rep = "ye" if (i == 0 or not prev.isalpha() or prev in CYRILLIC_VOWELS or prev.lower() in ("ъ", "ь")) else "e"
        elif low == "ц":
            prev = text[i - 1] if i > 0 else ""
            rep = "ts" if (i > 0 and prev in CYRILLIC_VOWELS) else "s"
        elif low in CYRILLIC_MAP:
            rep = CYRILLIC_MAP[low]
        else:
            out.append(ch)
            continue
        if is_up and rep:
            nxt = text[i + 1] if i + 1 < n else ""
            rep = rep.upper() if nxt.isupper() else rep[0].upper() + rep[1:]
        out.append(rep)
    return "".join(out)


def normalize_uzbek_text(raw_text: str):
    if not raw_text or not isinstance(raw_text, str):
        return None
    t = raw_text.strip()
    if not t or any(x in t for x in ("http://", "https://", "www.", "@")):
        return None
    t = re.sub(r"<[^>]+>|\[[^\]]*\]|\([^\)]*\)", " ", t)
    if CYRILLIC_RE.search(t):
        t = cyrillic_to_latin(t)
    t = APOSTROPHE_RE.sub("'", t)
    t = t.replace("\u2014", " - ").replace("\u2013", "-").replace("\u2026", ".")
    t = re.sub(r"[\"\u00AB\u00BB\u201C\u201D\u201E]", "", t)
    t = re.sub(r"\b([oOgG])\s+'(?=[A-Za-z])", r"\1'", t)
    t = re.sub(r"'+", "'", t)
    t = re.sub(r"\s+([,.?!:;])", r"\1", t)
    t = re.sub(r"([,.?!:;]){2,}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" '-")
    if not t or re.search(r"\d", t) or len(t) < 8 or len(t) > 260:
        return None
    if len([w for w in t.split() if re.search(r"[A-Za-z]", w)]) < 2:
        return None
    low = t.lower()
    if any(bp in low for bp in BOILERPLATE_PHRASES):
        return None
    if REPEAT_LOOP_RE.search(t):
        return None
    return t if ALLOWED_RE.match(t) else None


def download_youtube_audio(vid: str, url: str, out_dir: Path, cookies_path: Path | None = None) -> tuple[Path, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{vid}_raw.wav"
    meta_path = out_dir / f"{vid}_yt.json"

    if wav_path.exists() and meta_path.exists():
        return wav_path, json.loads(meta_path.read_text(encoding="utf-8"))

    # Try multiple player clients for reliability on cloud IPs
    clients = ["android_vr", "android,web", "ios,web", "tv_embedded", "default"]
    last_err = ""
    downloaded_file = None
    info_dict = {"id": vid, "url": url, "title": vid, "duration": 0}

    for client in clients:
        base_args = [
            "yt-dlp",
            "--no-playlist",
            "--no-warnings",
            "-f", "bestaudio/best",
            "--write-info-json",
            "-o", str(out_dir / f"{vid}_dl.%(ext)s"),
        ]
        if cookies_path and cookies_path.exists():
            base_args += ["--cookies", str(cookies_path)]
        if client != "default":
            base_args += ["--extractor-args", f"youtube:player_client={client}"]
        base_args.append(url)

        print(f"  [yt-dlp] Trying client={client} for {vid}...", flush=True)
        res = subprocess.run(base_args, capture_output=True, text=True)
        if res.returncode == 0:
            cands = [p for p in out_dir.glob(f"{vid}_dl.*") if not p.name.endswith(".json") and not p.name.endswith(".part")]
            if cands:
                downloaded_file = cands[0]
                ij = out_dir / f"{vid}_dl.info.json"
                if ij.exists():
                    raw_info = json.loads(ij.read_text(encoding="utf-8"))
                    info_dict = {
                        "id": vid,
                        "url": url,
                        "title": raw_info.get("title", vid),
                        "channel": raw_info.get("channel") or raw_info.get("uploader", ""),
                        "duration": float(raw_info.get("duration") or 0),
                    }
                break
        last_err = (res.stderr or res.stdout)[-400:]

    if downloaded_file is None:
        raise RuntimeError(f"yt-dlp yuklay olmadi ({vid}): {last_err}")

    # Convert to 44.1kHz stereo WAV for Demucs (optimal native SR for htdemucs)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(downloaded_file),
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            str(wav_path),
        ],
        check=True,
    )
    downloaded_file.unlink(missing_ok=True)
    meta_path.write_text(json.dumps(info_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    return wav_path, info_dict


def separate_vocals_chunked(raw_wav: Path, work_dir: Path, device: str = "cuda") -> Path:
    """Run Demucs htdemucs --two-stems=vocals in 10-minute chunks to stay OOM-proof."""
    vocals_24k = work_dir / f"{raw_wav.stem}_vocals_24k.wav"
    if vocals_24k.exists():
        return vocals_24k

    info = sf.info(str(raw_wav))
    total_sec = info.duration
    n_chunks = max(1, math.ceil(total_sec / CHUNK_SECONDS))
    chunks_dir = work_dir / "demucs_chunks"
    demucs_out = work_dir / "demucs_out"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    demucs_out.mkdir(parents=True, exist_ok=True)

    print(f"  [Demucs] {total_sec/60:.1f} min -> {n_chunks} chunk(s) on {device}...", flush=True)
    chunk_vocals = []

    for ci in range(n_chunks):
        st = ci * CHUNK_SECONDS
        dur = min(CHUNK_SECONDS, total_sec - st)
        if dur < 1.0:
            continue
        c_in = chunks_dir / f"chunk_{ci:03d}.wav"
        c_voc = demucs_out / "htdemucs" / f"chunk_{ci:03d}" / "vocals.wav"
        if not c_voc.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{st:.2f}", "-t", f"{dur:.2f}",
                    "-i", str(raw_wav),
                    "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                    str(c_in),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "demucs", "-d", device,
                    "-n", "htdemucs",
                    "--two-stems=vocals",
                    "-o", str(demucs_out),
                    str(c_in),
                ],
                check=True,
            )
            c_in.unlink(missing_ok=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        chunk_vocals.append(c_voc)
        print(f"    Demucs chunk {ci+1}/{n_chunks} done.", flush=True)

    # Concatenate all vocal chunks -> single 24kHz mono WAV
    concat_list = work_dir / "concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for cv in chunk_vocals:
            f.write(f"file '{cv.resolve()}'\n")
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le",
            str(vocals_24k),
        ],
        check=True,
    )
    shutil.rmtree(chunks_dir, ignore_errors=True)
    shutil.rmtree(demucs_out, ignore_errors=True)
    return vocals_24k


def segment_with_silero_vad(y_24k: np.ndarray, vad_model, get_speech_timestamps) -> list[tuple[int, int]]:
    """Use Silero VAD (16kHz) to find clean natural speech spans (2.0s - 11.0s) in 24kHz indices."""
    # Resample 24k -> 16k for Silero VAD
    g = math.gcd(TARGET_SR, ASR_SR)
    y_16k = resample_poly(y_24k, ASR_SR // g, TARGET_SR // g).astype(np.float32, copy=False)

    # Process in 15-min windows so Silero VAD uses tiny RAM even on 3-hour movies
    win_16k = 900 * ASR_SR
    raw_segs_sec = []
    for offset in range(0, len(y_16k), win_16k):
        piece = torch.from_numpy(y_16k[offset:offset + win_16k])
        if len(piece) < ASR_SR:
            continue
        ts = get_speech_timestamps(
            piece,
            vad_model,
            sampling_rate=ASR_SR,
            threshold=0.45,
            min_speech_duration_ms=400,
            min_silence_duration_ms=280,
            speech_pad_ms=60,
        )
        base_sec = offset / float(ASR_SR)
        for seg in ts:
            raw_segs_sec.append((base_sec + seg["start"] / ASR_SR, base_sec + seg["end"] / ASR_SR))

    if not raw_segs_sec:
        return []

    # Smart merge: combine adjacent phrases if gap <= 0.35s and merged dur <= MAX_DUR - 0.5s
    merged = [list(raw_segs_sec[0])]
    for st, en in raw_segs_sec[1:]:
        prev_st, prev_en = merged[-1]
        if (st - prev_en) <= 0.35 and (en - prev_st) <= (MAX_DUR - 0.4):
            merged[-1][1] = en
        else:
            merged.append([st, en])

    # Keep natural 2.0s .. 11.0s phrases (add 60ms margin)
    out = []
    n_samples = len(y_24k)
    for st, en in merged:
        dur = en - st
        if MIN_DUR <= dur <= MAX_DUR:
            s_i = max(0, int((st - 0.06) * TARGET_SR))
            e_i = min(n_samples, int((en + 0.06) * TARGET_SR))
            out.append((s_i, e_i))
    return out


def acoustic_filter_clip(chunk_24k: np.ndarray):
    """Apply Stage 3 studio acoustic filter (70Hz HPF, SNR>=18dB, no clipping, -1.5 dBFS)."""
    if len(chunk_24k) < int(MIN_DUR * TARGET_SR) or not np.isfinite(chunk_24k).all():
        return None, 0.0, "invalid"
    y = chunk_24k.astype(np.float32, copy=True)
    y -= float(np.mean(y))
    if float(np.mean(np.abs(y) >= 0.99)) > 0.003:
        return None, 0.0, "clipped"
    if float(np.max(np.abs(y))) < 0.025:
        return None, 0.0, "too_quiet"

    if len(y) > 64:
        y = sosfiltfilt(HP_SOS, y).astype(np.float32, copy=False)

    fl, hop = int(TARGET_SR * 0.025), int(TARGET_SR * 0.010)
    if len(y) <= fl:
        return None, 0.0, "too_short"
    n_f = 1 + (len(y) - fl) // hop
    idx = np.arange(fl)[None, :] + (np.arange(n_f) * hop)[:, None]
    rms_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12), 1e-6))

    snr_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10))
    if snr_db < MIN_SNR_DB:
        return None, snr_db, "low_snr"

    active = np.where(rms_db > (float(np.max(rms_db)) - 30.0))[0]
    if len(active) == 0:
        return None, snr_db, "silent"
    pad = int(TARGET_SR * 0.060)
    st = max(0, int(active[0] * hop) - pad)
    en = min(len(y), int(active[-1] * hop + fl) + pad)
    y_trim = y[st:en].copy()

    dur = len(y_trim) / float(TARGET_SR)
    if dur < MIN_DUR or dur > MAX_DUR:
        return None, snr_db, "bad_dur"
    if float(np.mean(rms_db[active[0]:active[-1] + 1] > (float(np.max(rms_db)) - 35.0))) < MIN_ACTIVE_RATIO:
        return None, snr_db, "excessive_silence"

    peak = float(np.max(np.abs(y_trim)))
    y_trim = (y_trim / max(peak, 1e-4)) * 0.841  # -1.5 dBFS
    fade = min(int(TARGET_SR * 0.010), len(y_trim) // 8)
    if fade > 1:
        r = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y_trim[:fade] *= r
        y_trim[-fade:] *= r[::-1]
    return y_trim, snr_db, "ok"


def process_single_video(
    url: str,
    stage3_drive_dir: Path,
    work_root: Path,
    vad_model,
    get_speech_timestamps,
    asr_pipe,
    cookies_path: Path | None = None,
    force: bool = False,
):
    vid, clean_url = clean_watch_url(url)
    src_drive_dir = stage3_drive_dir / "sources" / vid
    done_marker = src_drive_dir / "info.json"
    tar_path = src_drive_dir / "clips.tar"

    if done_marker.exists() and tar_path.exists() and not force:
        info = json.loads(done_marker.read_text(encoding="utf-8"))
        print(f"[SKIP] {vid} allaqachon Drive'da tayyor: {info.get('clean_clips', 0)} klip ({info.get('clean_hours', 0):.2f} soat) — {info.get('title', '')[:60]}", flush=True)
        return info

    t0 = time.time()
    print("=" * 72, flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] PROCESSING VIDEO: {vid} ({clean_url})", flush=True)

    v_work = work_root / vid
    if v_work.exists():
        shutil.rmtree(v_work)
    v_work.mkdir(parents=True, exist_ok=True)
    clips_dir = v_work / "clips"
    clips_dir.mkdir(exist_ok=True)

    # 1. Download audio
    raw_wav, yt_info = download_youtube_audio(vid, clean_url, v_work, cookies_path=cookies_path)
    print(f"  Title: {yt_info.get('title', vid)} | Raw duration: {yt_info.get('duration', 0)/60:.1f} min", flush=True)

    # 2. Chunked Demucs vocal separation (offload Whisper to CPU first to prevent VRAM OOM)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and asr_pipe is not None:
        asr_pipe.model.to("cpu")
        torch.cuda.empty_cache()
    vocals_24k = separate_vocals_chunked(raw_wav, v_work, device=device)
    raw_wav.unlink(missing_ok=True)

    # 3. Silero VAD segmentation
    print("  [Silero VAD] Segmenting speech phrases...", flush=True)
    y_24k, sr = sf.read(str(vocals_24k), dtype="float32", always_2d=False)
    if y_24k.ndim == 2:
        y_24k = y_24k.mean(axis=1)
    assert sr == TARGET_SR
    segments = segment_with_silero_vad(y_24k, vad_model, get_speech_timestamps)
    print(f"  [Silero VAD] Found {len(segments)} candidate phrases (2-11s)", flush=True)

    # 4. Acoustic filter before Whisper (saves GPU time!)
    rejects = Counter()
    candidates = []  # (y_24k_clean, y_16k_asr, dur, snr_db)
    g = math.gcd(TARGET_SR, ASR_SR)
    for st, en in segments:
        y_clean, snr_db, status = acoustic_filter_clip(y_24k[st:en])
        if status != "ok":
            rejects[status] += 1
            continue
        dur = len(y_clean) / float(TARGET_SR)
        y_16k = resample_poly(y_clean, ASR_SR // g, TARGET_SR // g).astype(np.float32, copy=False)
        candidates.append((y_clean, y_16k, dur, snr_db))

    del y_24k
    vocals_24k.unlink(missing_ok=True)
    gc.collect()
    print(f"  [Acoustic Filter] Passed: {len(candidates)} / {len(segments)} (rejects: {dict(rejects)})", flush=True)

    # 5. Batched Uzbek Whisper ASR + Hallucination/CPS Filter
    kept_rows = []
    if candidates:
        if torch.cuda.is_available() and asr_pipe is not None:
            asr_pipe.model.to("cuda:0")
        print(f"  [Whisper ASR] Transcribing {len(candidates)} clips in batches of {ASR_BATCH_SIZE}...", flush=True)
        asr_inputs = [{"raw": c[1], "sampling_rate": ASR_SR} for c in candidates]
        asr_results = []
        for bi in range(0, len(asr_inputs), ASR_BATCH_SIZE):
            batch = asr_inputs[bi:bi + ASR_BATCH_SIZE]
            out_b = asr_pipe(batch, batch_size=len(batch))
            asr_results.extend(out_b)
            if (bi // ASR_BATCH_SIZE) % 10 == 0:
                print(f"    ASR progress: {min(bi + len(batch), len(asr_inputs))}/{len(asr_inputs)}", flush=True)

        seen_texts = Counter()
        for idx_c, ((y_clean, _, dur, snr_db), res) in enumerate(zip(candidates, asr_results)):
            raw_txt = res.get("text", "") if isinstance(res, dict) else ""
            txt = normalize_uzbek_text(raw_txt)
            if not txt:
                rejects["bad_text"] += 1
                continue
            cps = len(txt) / dur
            if cps < MIN_CPS or cps > MAX_CPS:
                rejects["bad_cps"] += 1
                continue
            if seen_texts[txt.lower()] >= 2:
                rejects["duplicate"] += 1
                continue

            fname = f"s3_{vid}_{len(kept_rows):05d}.flac"
            sf.write(str(clips_dir / fname), y_clean, TARGET_SR, subtype="PCM_16")
            kept_rows.append((fname, txt, dur, snr_db))
            seen_texts[txt.lower()] += 1

    # 6. Package per-video tar + metadata + info into Google Drive
    src_drive_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = src_drive_dir / "metadata.csv"
    with open(meta_csv, "w", encoding="utf-8") as mf:
        mf.write("audio_file|text|duration|snr_db\n")
        for fname, txt, dur, snr_db in kept_rows:
            mf.write(f"{vid}/{fname}|{txt}|{dur:.3f}|{snr_db:.1f}\n")

    tmp_tar = v_work / "clips.tar"
    with tarfile.open(tmp_tar, "w") as tf:
        for fname, _, _, _ in kept_rows:
            tf.add(clips_dir / fname, arcname=f"{vid}/{fname}")
    shutil.move(str(tmp_tar), str(tar_path))

    total_sec = sum(r[2] for r in kept_rows)
    info = {
        "video_id": vid,
        "url": clean_url,
        "title": yt_info.get("title", vid),
        "channel": yt_info.get("channel", ""),
        "raw_duration_min": round(yt_info.get("duration", 0) / 60.0, 2),
        "vad_candidates": len(segments),
        "acoustic_passed": len(candidates),
        "clean_clips": len(kept_rows),
        "clean_hours": round(total_sec / 3600.0, 3),
        "avg_sec": round(total_sec / max(1, len(kept_rows)), 2),
        "avg_snr_db": round(sum(r[3] for r in kept_rows) / max(1, len(kept_rows)), 1),
        "rejections": dict(rejects),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sample_texts": [r[1] for r in kept_rows[:5]],
    }
    done_marker.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # Free local disk
    shutil.rmtree(v_work, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"✅ VIDEO TAYYOR [{vid}]: {info['clean_clips']} klip | {info['clean_hours']:.2f} soat "
        f"| avg SNR={info['avg_snr_db']} dB | {info['elapsed_min']} min",
        flush=True,
    )
    return info


def build_stage3_training_mix(
    stage3_drive_dir: Path,
    f5_dir: Path,
    replay_ratio: float = 0.20,
    uz200k_tar: Path = Path("/content/drive/MyDrive/F5TTS_UzbekVoice_200K/uzbekvoice_200k_cache.tar"),
):
    """Assemble all completed Stage 3 studio sources + 20% UzbekVoice 200K anti-forgetting replay."""
    from datasets import Dataset
    from datasets.arrow_writer import ArrowWriter

    dataset_name = "uzbek_stage3_studio"
    data_dir = f5_dir / "data" / dataset_name
    wavs_dir = data_dir / "wavs"
    arrow_dir = f5_dir / "data" / f"{dataset_name}_pinyin"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    arrow_dir.mkdir(parents=True, exist_ok=True)

    sources_dir = stage3_drive_dir / "sources"
    studio_rows = []
    source_summaries = []

    for sdir in sorted(sources_dir.iterdir()):
        if not sdir.is_dir():
            continue
        info_p = sdir / "info.json"
        meta_p = sdir / "metadata.csv"
        tar_p = sdir / "clips.tar"
        if not (info_p.exists() and meta_p.exists() and tar_p.exists()):
            continue
        info = json.loads(info_p.read_text(encoding="utf-8"))
        # Unpack clips into data_dir/wavs/<vid>/
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(path=wavs_dir)
        cnt = 0
        with open(meta_p, encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if not line or line.startswith("audio_file|"):
                    continue
                parts = line.split("|")
                rel, txt, dur = parts[0], parts[1], float(parts[2])
                fp = wavs_dir / rel
                if fp.exists():
                    studio_rows.append((str(fp.resolve()), txt, dur))
                    cnt += 1
        source_summaries.append({"video_id": info["video_id"], "title": info["title"], "clips": cnt, "hours": info["clean_hours"]})

    studio_hours = sum(r[2] for r in studio_rows) / 3600.0
    print(f"Studio manbalar jami: {len(studio_rows):,} klip ({studio_hours:.2f} soat) — {len(source_summaries)} ta video", flush=True)

    # Anti-forgetting replay (20% of final mix from cleanest UzbekVoice 200K)
    replay_rows = []
    n_replay = int(len(studio_rows) * (replay_ratio / max(1e-6, 1.0 - replay_ratio)))
    uz200k_arrow = f5_dir / "data/uzbekvoice_200k_pinyin/raw.arrow"
    if n_replay > 0:
        if not uz200k_arrow.exists() and uz200k_tar.exists():
            print(f"Replay uchun 200K cache ochilmoqda ({uz200k_tar})...", flush=True)
            subprocess.run(["tar", "-xf", str(uz200k_tar), "-C", str(f5_dir / "data")], check=True)
        if uz200k_arrow.exists():
            ds200 = Dataset.from_file(str(uz200k_arrow))
            rng = random.Random(42)
            idxs = rng.sample(range(len(ds200)), min(n_replay, len(ds200)))
            for i in idxs:
                row = ds200[i]
                if os.path.exists(row["audio_path"]):
                    replay_rows.append((row["audio_path"], row["text"], float(row["duration"])))
            print(f"Anti-forgetting replay qo'shildi: {len(replay_rows):,} klip ({sum(r[2] for r in replay_rows)/3600:.2f} soat)", flush=True)

    all_rows = studio_rows + replay_rows
    random.Random(42).shuffle(all_rows)

    durations = []
    with ArrowWriter(path=str(arrow_dir / "raw.arrow")) as writer:
        for ap, txt, dur in all_rows:
            writer.write({"audio_path": ap, "text": txt, "duration": dur})
            durations.append(dur)
        writer.finalize()

    (arrow_dir / "duration.json").write_text(json.dumps({"duration": durations}), encoding="utf-8")
    vocab_src = Path("/content/drive/MyDrive/F5TTS_UzbekVoice_200K/vocab.txt")
    if not vocab_src.exists():
        vocab_src = f5_dir / "ckpts/F5TTS_v1_Base/vocab.txt"
    shutil.copy2(vocab_src, arrow_dir / "vocab.txt")
    shutil.copy2(vocab_src, stage3_drive_dir / "vocab.txt")

    summary = {
        "studio_clips": len(studio_rows),
        "studio_hours": round(studio_hours, 2),
        "replay_clips": len(replay_rows),
        "total_clips": len(all_rows),
        "total_hours": round(sum(durations) / 3600.0, 2),
        "sources": source_summaries,
    }
    (stage3_drive_dir / "stage3_mix_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 72, flush=True)
    print(f"🎉 STAGE 3 MIX TAYYOR: {len(all_rows):,} klip | {summary['total_hours']:.2f} soat (Studio: {summary['studio_hours']:.2f}h + Replay: {len(replay_rows):,})", flush=True)
    print("=" * 72, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Studio Dataset Builder")
    parser.add_argument("--urls-file", type=Path, help="Text file with one YouTube URL per line")
    parser.add_argument("--url", action="append", default=[], help="YouTube URL (repeatable)")
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/F5TTS_Uzbek_Stage3_Studio"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/stage3_work"))
    parser.add_argument("--f5-dir", type=Path, default=Path("/content/F5-TTS"))
    parser.add_argument("--cookies", type=Path, default=None, help="Optional YouTube cookies.txt path")
    parser.add_argument("--force", action="store_true", help="Re-process already finished videos")
    parser.add_argument("--build-mix", action="store_true", help="Also build F5-TTS Arrow mix (+20% replay)")
    args = parser.parse_args()

    urls = list(args.url)
    if args.urls_file and args.urls_file.exists():
        for line in args.urls_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)

    if urls:
        from silero_vad import get_speech_timestamps, load_silero_vad
        from transformers import pipeline

        print("Loading Silero VAD...", flush=True)
        vad_model = load_silero_vad()

        device_arg = 0 if torch.cuda.is_available() else -1
        dtype_arg = torch.float16 if torch.cuda.is_available() else torch.float32
        print(f"Loading Uzbek Whisper ASR ({ASR_MODEL}, device={device_arg})...", flush=True)
        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=ASR_MODEL,
            device=device_arg,
            torch_dtype=dtype_arg,
        )

        results = []
        failed = []
        for u in urls:
            try:
                info = process_single_video(
                    u,
                    stage3_drive_dir=args.drive_dir,
                    work_root=args.work_dir,
                    vad_model=vad_model,
                    get_speech_timestamps=get_speech_timestamps,
                    asr_pipe=asr_pipe,
                    cookies_path=args.cookies,
                    force=args.force,
                )
                results.append(info)
            except Exception as e:
                print(f"❌ ERROR on {u}: {e}", flush=True)
                failed.append({"url": u, "error": str(e)})

        print("\n" + "=" * 72, flush=True)
        tot_clips = sum(r.get("clean_clips", 0) for r in results)
        tot_hrs = sum(r.get("clean_hours", 0) for r in results)
        print(f"BATCH SUMMARY: {len(results)} ok, {len(failed)} failed | Jami toza: {tot_clips:,} klip ({tot_hrs:.2f} soat)", flush=True)
        if failed:
            print("Failed URLs:", json.dumps(failed, ensure_ascii=False, indent=2), flush=True)
        print("=" * 72, flush=True)

    if args.build_mix:
        build_stage3_training_mix(args.drive_dir, args.f5_dir)


if __name__ == "__main__":
    main()
