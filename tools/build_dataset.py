#!/usr/bin/env python3
"""
Uzbek Audio Dataset Builder for TTS Model Training (F5-TTS / CosyVoice)
======================================================================
Avtomatlashtirilgan o'zbek tili audio dataset tayyorlash konveyeri:
1. YouTube / Mutolaa audio kitoblarini yuklab olish (yt-dlp).
2. Fon musiqasini inson ovozidan tozalash (Demucs).
3. 3-10 soniyalik tabiiy frazalarga bo'lish (VAD).
4. O'zbek tiliga moslashtirilgan Whisper AI (rubaistt) orqali transkripsiya qilish.
5. 24kHz mono PCM WAV formatida saqlash va metadata.csv tayyorlash.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

# Atrof-muhit yo'llari
WORK_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = WORK_DIR / "dataset"
WAVS_DIR = DATASET_DIR / "wavs"
CACHE_DIR = DATASET_DIR / "cache"

DEFAULT_BOOKS = [
    {
        "id": "mrinmoyi",
        "url": "https://www.youtube.com/watch?v=2_f58qMbnfM",
        "title": "Mrinmoyi (Rabindranat Tagor)",
        "speaker": "female_muslima",
    },
    {
        "id": "bozor",
        "url": "https://www.youtube.com/watch?v=hGa1Oobjwoc",
        "title": "Bozor (Abduqayum Yoʻldosh)",
        "speaker": "male_elbek",
    },
]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_disk_space(min_gb: float = 1.0) -> bool:
    total, used, free = shutil.disk_usage(WORK_DIR)
    free_gb = free / (1024**3)
    if free_gb < min_gb:
        log(f"DIQQAT: Diskda joy kam qoldi ({free_gb:.2f} GB). Xavfsizlik uchun to'xtatildi!")
        return False
    return True


def normalize_uzbek_text(text: str) -> str:
    """O'zbek tili matnini tozalash va standartlashtirish."""
    if not text:
        return ""
    text = text.strip()
    # Tutuq va o'/g' belgilarini standartlashtirish
    text = re.sub(r"[\u2018\u2019\u02BC\u02BB\u2032`]", "'", text)
    # Ko'p bo'shliqlarni olib tashlash
    text = re.sub(r"\s+", " ", text)
    # Qavslar va keraksiz belgilarni tozalash
    text = re.sub(r"[\[\]\(\)\{\}\<\>\"«»“”]", "", text)
    # So'nggi nuqta/vergul tozalash
    text = text.strip()
    return text


def download_audio(url: str, out_path: Path, max_minutes: float = None) -> bool:
    """YouTube dan toza audio yuklab olish."""
    if out_path.exists():
        log(f"Yuklab olingan audio keshda mavjud: {out_path.name}")
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/homebrew/bin/yt-dlp",
        "--no-update",
        "--extractor-args", "youtube:player_client=android",
        "-f", "18",
        "-x",
        "--audio-format", "mp3",
        "-o", str(out_path.with_suffix(".%(ext)s")),
    ]
    if max_minutes:
        sec = int(max_minutes * 60)
        cmd.extend(["--download-sections", f"*00:00-{sec:02d}"])
        log(f"Yuklab olinmoqda (dastlabki {max_minutes} daqiqa): {url}")
    else:
        log(f"To'liq audio yuklab olinmoqda: {url}")

    cmd.append(url)
    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"

    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    target_mp3 = out_path.with_suffix(".mp3")
    if target_mp3.exists() and target_mp3 != out_path:
        shutil.move(target_mp3, out_path)

    if out_path.exists() and out_path.stat().st_size > 1000:
        log(f"Yuklab olindi: {out_path.name} ({out_path.stat().st_size / 1024**2:.1f} MB)")
        return True
    else:
        log(f"Yuklab olishda xatolik: {res.stderr[-300:] if res.stderr else 'fayl yaratilmadi'}")
        return False


def separate_vocals(audio_path: Path, out_dir: Path) -> Path:
    """Demucs yordamida fon musiqasini olib tashlash."""
    vocals_wav = out_dir / "htdemucs" / audio_path.stem / "vocals.wav"
    if vocals_wav.exists():
        log(f"Demucs vokali keshda mavjud: {vocals_wav.name}")
        return vocals_wav

    log(f"Demucs ishga tushmoqda: {audio_path.name} fon musiqasidan ajratilmoqda...")
    python_bin = WORK_DIR / "envs/core/bin/python"
    cmd = [
        str(python_bin),
        "-m", "demucs",
        "-d", "cpu",
        "--two-stems=vocals",
        "-o", str(out_dir),
        str(audio_path)
    ]
    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    res = subprocess.run(cmd, env=env)
    if res.returncode != 0 or not vocals_wav.exists():
        raise RuntimeError(f"Demucs xatolik bilan tugadi: {res.returncode}")

    log(f"Musiqadan tozalandi: {vocals_wav}")
    return vocals_wav


def vad_segments(y: np.ndarray, sr: int, rel_db: float = 30.0, min_len: float = 2.0, max_len: float = 10.0, margin: float = 0.4):
    """Audioni nutq energiyasi bo'yicha tabiiy frazalarga bo'lish."""
    import librosa
    hop = int(sr * 0.01)
    frame_len = int(sr * 0.025)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    # dB hisoblash
    rms_db = 20 * np.log10(np.maximum(rms, 1e-5))
    act = rms_db > (rms_db.max() - rel_db)

    segs, start = [], None
    for i, v in enumerate(np.append(act, False)):
        if v and start is None:
            start = i
        if not v and start is not None:
            segs.append([start, i])
            start = None

    # Yaqin segmentlarni birlashtirish (min_gap 0.35s)
    merged = []
    min_gap_frames = int(0.35 / 0.01)
    for s in segs:
        if merged and (s[0] - merged[-1][1]) < min_gap_frames:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))

    out = []
    def split_recursive(s_f, t_f):
        dur = (t_f - s_f) * 0.01
        if dur <= max_len:
            out.append((s_f * 0.01, t_f * 0.01))
            return
        # Uzun bo'lakni o'rtadagi eng past energiyali joyidan bo'lamiz
        lo = s_f + int(margin / 0.01)
        hi = t_f - int(margin / 0.01)
        if lo < hi:
            cut = lo + int(np.argmin(rms[lo:hi]))
            split_recursive(s_f, cut)
            split_recursive(cut, t_f)
        else:
            mid = (s_f + t_f) // 2
            split_recursive(s_f, mid)
            split_recursive(mid, t_f)

    for s, t in merged:
        if (t - s) * 0.01 >= min_len:
            split_recursive(s, t)

    return out


def build_dataset_for_book(book_meta: dict, max_minutes: float = None, asr_pipe = None):
    """Bitta kitobni to'liq qadamma-qadam qayta ishlash."""
    book_id = book_meta["id"]
    speaker = book_meta["speaker"]
    raw_audio = CACHE_DIR / f"{book_id}.mp3"
    demucs_dir = CACHE_DIR / "demucs"

    if not check_disk_space(min_gb=1.5):
        log("Jarayon to'xtatildi: disk bo'sh joyi yetarli emas!")
        return []

    # 1. Yuklab olish
    success = download_audio(book_meta["url"], raw_audio, max_minutes=max_minutes)
    if not success:
        return []

    # 2. Musiqadan tozalash
    vocals_wav = separate_vocals(raw_audio, demucs_dir)

    # 3. Yuklash va 24kHz ga aylantirish (F5-TTS standarti)
    import librosa
    import soundfile as sf
    log(f"Audioni tahlil qilish (24000 Hz): {vocals_wav.name}")
    y, sr = librosa.load(str(vocals_wav), sr=24000, mono=True)
    total_dur_sec = len(y) / sr
    log(f"Umumiy davomiylik: {total_dur_sec / 60:.1f} daqiqa")

    # 4. VAD segmentatsiya
    log("Nutq segmentatsiyasi (VAD) ishga tushmoqda...")
    segments = vad_segments(y, sr, rel_db=28.0, min_len=2.0, max_len=10.0)
    log(f"Aniqlangan jami frazalar: {len(segments)} ta")

    # 5. Har bir segmentni saqlash va ASR transkripsiya
    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_records = []

    for idx, (t0, t1) in enumerate(segments):
        seg_dur = t1 - t0
        if seg_dur < 1.5 or seg_dur > 12.0:
            continue

        s_sample = max(0, int((t0 - 0.1) * sr))
        e_sample = min(len(y), int((t1 + 0.1) * sr))
        chunk = y[s_sample:e_sample].copy()

        # Loudness normallashtirish (peak = 0.95)
        peak = np.abs(chunk).max()
        if peak < 0.02:  # Sukunat yoki juda past energiya
            continue
        chunk = chunk / peak * 0.95

        wav_name = f"{speaker}_{book_id}_{idx:04d}.wav"
        wav_path = WAVS_DIR / wav_name
        sf.write(str(wav_path), chunk, sr, subtype="PCM_16")

        # Whisper transkripsiya
        asr_input = librosa.resample(chunk, orig_sr=24000, target_sr=16000)
        try:
            res = asr_pipe({"raw": asr_input, "sampling_rate": 16000})
            raw_text = res.get("text", "")
            norm_text = normalize_uzbek_text(raw_text)
        except Exception as e:
            norm_text = ""

        # Sifat filtrlash: agar matn bo'sh yoki 3 harfdan kam bo'lsa qoldiriladi
        if len(norm_text) < 4:
            if wav_path.exists():
                wav_path.unlink()
            continue

        dataset_records.append({
            "audio_file": f"wavs/{wav_name}",
            "text": norm_text,
            "speaker": speaker,
            "duration": round(seg_dur, 2)
        })

        if (idx + 1) % 20 == 0 or idx == len(segments) - 1:
            log(f"[{book_id}] {idx+1}/{len(segments)} qayta ishlandi (yozildi: {len(dataset_records)} ta)")

    return dataset_records


def main():
    parser = argparse.ArgumentParser(description="O'zbek tili TTS Dataset yaratish")
    parser.add_argument("--max-minutes", type=float, default=None, help="Har bir kitobdan necha daqiqa olish (sinov uchun)")
    parser.add_argument("--book", type=str, default="all", help="Qaysi kitob: mrinmoyi, bozor yoki all")
    args = parser.parse_args()

    log("=" * 65)
    log("O'ZBEK TILI AUDIO DATASET KONVEYERI ISHGA TUSHDI")
    log("=" * 65)

    import torch
    from transformers import pipeline

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    log(f"Whisper ASR yuklanmoqda (model: islomov/rubaistt_v2_medium, qurilma: {dev})...")
    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model="islomov/rubaistt_v2_medium",
        torch_dtype=torch.float32,
        device=dev
    )
    log("Whisper ASR tayyor!")

    target_books = DEFAULT_BOOKS
    if args.book != "all":
        target_books = [b for b in DEFAULT_BOOKS if b["id"] == args.book]

    all_records = []
    metadata_csv = DATASET_DIR / "metadata.csv"

    # Mavjud metadata bo'lsa yuklaymiz
    existing_paths = set()
    if metadata_csv.exists():
        with open(metadata_csv, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                if row:
                    existing_paths.add(row[0])

    for book in target_books:
        log(f"\n--- Kitob boshlanmoqda: {book['title']} ({book['speaker']}) ---")
        recs = build_dataset_for_book(book, max_minutes=args.max_minutes, asr_pipe=asr_pipe)
        all_records.extend(recs)

    # metadata.csv ga yozish (LJSpeech / F5-TTS formati: audio_path|text)
    new_count = 0
    with open(metadata_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        for r in all_records:
            if r["audio_file"] not in existing_paths:
                writer.writerow([r["audio_file"], r["text"]])
                existing_paths.add(r["audio_file"])
                new_count += 1

    total_sec = sum(r["duration"] for r in all_records)
    log("=" * 65)
    log("DATASET TAYYORLASH YAKUNLANDI!")
    log(f"Yangi qo'shilgan namunalar: {new_count} ta")
    log(f"Jami yozilgan audio davomiyligi: {total_sec / 60:.1f} daqiqa ({total_sec / 3600:.2f} soat)")
    log(f"Dataset manzili: {DATASET_DIR}")
    log(f"Metadata fayli: {metadata_csv}")
    log("=" * 65)


if __name__ == "__main__":
    main()
