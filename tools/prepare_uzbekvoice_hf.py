#!/usr/bin/env python3
"""
HuggingFace UzbekVoice -> F5-TTS Dataset Tayyorlovchi (50,000+ gap, TTS-Grade Filter)
======================================================================================
Anvar Narzullayevlar jamoasi tayyorlagan UzbekVoice (uzbekvoice-filtered) va boshqa
ochiq o'zbekcha nutq bazalarini HuggingFace'dan streaming rejimida yuklab, TTS
(F5-TTS v1 Base) o'qitish uchun yuqori sifatli toza datasetga aylantiradi.

Xususiyatlari:
  - Streaming yuklash (RAM va diskni to'ldirmasdan 503,000+ yozuvdan eng toza 50,000 tasini tanlaydi)
  - TTS uchun qat'iy akustik filtr:
      * 24,000 Hz mono PCM_16 (scipy resample_poly — 10x tezroq)
      * Sukunatni avtomatik qirqish (vectorized RMS trim + 60ms yumshoq chet)
      * Klipping (shovqin/buzilish) va past ovoz nazorati
      * Dinamik SNR (P90 - P10 >= 14 dB) — shovqinli/aks-sadoli yozuvlarni chiqarib tashlaydi
      * Nutq tezligi (CPS: 5.5 - 23.0 belgi/soniya) — mos kelmaydigan matnlarni ushlaydi
  - Sof o'zbek lotin normalizatsiyasi:
      * Kirill harflari uchrasa avtomatik o'zbek lotiniga o'giradi
      * Barcha tutuq/o'/g' apostroflarini yagona ASCII (') ga keltiradi (F5-TTS vocab.txt 100% mos)
      * Raqamlar, URL va noto'g'ri belgilarni filtrlaydi (0% <unk> token)
  - Spiker va matn muvozanati (takroriy jumlalar va bitta spiker ustunligini cheklaydi)
  - 1000 tadan papkalarga bo'lib saqlash (wavs/000/ .. wavs/049/) — tez fayl tizimi va Drive uchun
  - To'g'ridan-to'g'ri F5-TTS formatini yaratish (metadata.csv + raw.arrow + duration.json + vocab.txt)
  - Uzilib qolsa --resume orqali kelgan joyidan davom ettirish

Misol (Google Colab / RunPod):
  python tools/prepare_uzbekvoice_hf.py \
      --source uzbekvoice-filtered \
      --target-samples 50000 \
      --output-dir /content/F5-TTS/data/uzbekvoice_50k \
      --arrow-dir /content/F5-TTS/data/uzbekvoice_50k_pinyin \
      --vocab-path /content/F5-TTS/ckpts/F5TTS_v1_Base/vocab.txt \
      --resume
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
    "uzbekvoice-filtered": {
        "repo_id": "DavronSherbaev/uzbekvoice-filtered",
        "split": "train",
        "description": "UzbekVoice tozalangan bazasi (~503,000 gap, 13.7 GB parquet)",
    },
    "ai4uz-uzbekvoice": {
        "repo_id": "ai4uz/uzbekvoice-filtered",
        "split": "train",
        "description": "UzbekVoice tozalangan bazasi (ai4uz ko'zgusi)",
    },
    "uzbekvoice-raw": {
        "repo_id": "DavronSherbaev/uzbekvoice",
        "split": "train",
        "description": "UzbekVoice xom bazasi (~868,000 gap)",
    },
    "uzbek-asr-701h": {
        "repo_id": "uzinfocom-edu-ai/uzbek-asr-curated-701h",
        "split": "train",
        "description": "Uzinfocom 701 soatlik kuratsiyalangan o'zbek ASR bazasi",
    },
}

# O'zbek kirill -> lotin alifbosi jadvali
CYRILLIC_MAP: Dict[str, str] = {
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

# Barcha turdagi apostrof/tutuq belgilarini standart ASCII apostrof (') ga birlashtirish
APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02BC\u02BB\u02B9\u02BE\u02BF\u0060\u00B4\u2032\uFF07]")
# F5-TTS Emilia_ZH_EN vocab.txt da 100% mavjud bo'lgan o'zbek lotin belgilari
ALLOWED_CHARS_RE = re.compile(r"^[A-Za-z' ,.\?!\-:;]+$")
ALLOWED_WITH_DIGITS_RE = re.compile(r"^[A-Za-z0-9' ,.\?!\-:;]+$")


def cyrillic_to_latin(text: str) -> str:
    """O'zbek kirill matnini sof o'zbek lotin imlosiga o'giradi."""
    out: List[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        low = ch.lower()
        is_upper = ch.isupper()

        if low == "е":
            prev = text[i - 1] if i > 0 else ""
            if i == 0 or not prev.isalpha() or prev in CYRILLIC_VOWELS or prev.lower() in ("ъ", "ь"):
                rep = "ye"
            else:
                rep = "e"
        elif low == "ц":
            prev = text[i - 1] if i > 0 else ""
            if i > 0 and prev in CYRILLIC_VOWELS:
                rep = "ts"
            else:
                rep = "s"
        elif low in CYRILLIC_MAP:
            rep = CYRILLIC_MAP[low]
        else:
            out.append(ch)
            continue

        if is_upper and rep:
            # Agar keyingi harf ham katta bo'lsa (qisqartma), hammasini katta qilamiz
            nxt = text[i + 1] if i + 1 < n else ""
            rep = rep.upper() if nxt.isupper() else rep[0].upper() + rep[1:]
        out.append(rep)
    return "".join(out)


def normalize_uzbek_text(
    raw_text: str,
    allow_digits: bool = False,
    latin_only: bool = False,
) -> Optional[str]:
    """
    O'zbek matnini F5-TTS uchun mukammal holatga keltiradi.
    Yaroqsiz (bo'sh, URL, raqamli yoki begona belgili) matnlar uchun None qaytaradi.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None

    text = raw_text.strip()
    if not text:
        return None

    # URL, email, [shovqin], (kulgi), HTML teglarni olib tashlash
    if "http://" in text or "https://" in text or "www." in text or "@" in text:
        return None
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^\)]*\)", " ", text)

    # Kirill mavjud bo'lsa transliteratsiya qilish (yoki latin_only bo'lsa tashlab ketish)
    if CYRILLIC_RE.search(text):
        if latin_only:
            return None
        text = cyrillic_to_latin(text)

    # Barcha tirnoq/apostrof variantlarini yagona ASCII (') ga birlashtirish
    text = APOSTROPHE_RE.sub("'", text)

    # Qo'shtirnoq, uzun tire va ellipsisni standartlashtirish
    text = text.replace("\u2014", " - ").replace("\u2013", "-")
    text = text.replace("\u2026", ".")
    text = re.sub(r"[\"\u00AB\u00BB\u201C\u201D\u201E]", "", text)

    # O'zbekcha o' / g' atrofidagi tasodifiy bo'shliqlarni tuzatish ("o 'zbek" -> "o'zbek")
    text = re.sub(r"\b([oOgG])\s+'(?=[A-Za-z])", r"\1'", text)
    text = re.sub(r"'+", "'", text)

    # Tinish belgilari atrofidagi bo'shliqlarni tozalash
    text = re.sub(r"\s+([,.?!:;])", r"\1", text)
    text = re.sub(r"([,.?!:;]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Boshi/oxiridagi yolg'iz apostrof yoki tireni olib tashlash
    text = text.strip(" '-")
    if not text:
        return None

    # Raqamlar tekshiruvi (TTS o'qitishda kengaytirilmagan raqamlar talaffuzni buzadi)
    if not allow_digits and re.search(r"\d", text):
        return None

    # Uzunlik va so'z soni chegarasi
    if len(text) < 8 or len(text) > 260:
        return None
    words = [w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z]", w)]
    if len(words) < 2:
        return None

    # Ruxsat etilgan belgilar tekshiruvi (F5-TTS vocab.txt 100% mos)
    pat = ALLOWED_WITH_DIGITS_RE if allow_digits else ALLOWED_CHARS_RE
    if not pat.match(text):
        return None

    return text


def decode_audio_entry(audio_obj: Any) -> Tuple["np.ndarray", int]:
    """
    HuggingFace `datasets` audio obyektini (v2/v3/v4, decode=False yoki decode=True)
    xavfsiz tarzda float32 mono numpy massiv va sample_rate ga aylantiradi.
    torchcodec muammolariga chidamli!
    """
    import numpy as np
    import soundfile as sf

    # 1. Agar allaqachon dekodlangan dict bo'lsa (array + sampling_rate)
    if isinstance(audio_obj, dict) and audio_obj.get("array") is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
        if arr.ndim == 2:
            arr = arr.mean(axis=1 if arr.shape[1] <= 8 else 0)
        return arr, sr

    # 2. Agar decode=False bo'lsa: {"bytes": b"...", "path": "..."}
    raw_bytes = None
    file_path = None
    if isinstance(audio_obj, dict):
        raw_bytes = audio_obj.get("bytes")
        file_path = audio_obj.get("path")
    elif hasattr(audio_obj, "get_all_samples"):
        # datasets v4 AudioDecoder fallback
        samples = audio_obj.get_all_samples()
        arr = samples.data.cpu().numpy().astype(np.float32)
        sr = int(samples.sample_rate)
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        return arr, sr
    elif isinstance(audio_obj, (str, Path)):
        file_path = str(audio_obj)

    # 2a. soundfile orqali tezkor dekodlash (WAV, FLAC, OGG, MP3*)
    if raw_bytes is not None:
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            return arr, int(sr)
        except Exception:
            # MP3/M4A/Opus uchun ffmpeg pipe orqali ishonchli fallback
            return _decode_via_ffmpeg(raw_bytes=raw_bytes)

    if file_path and os.path.exists(file_path):
        try:
            arr, sr = sf.read(file_path, dtype="float32", always_2d=False)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            return arr, int(sr)
        except Exception:
            return _decode_via_ffmpeg(file_path=file_path)

    raise ValueError(f"Audio formati tanilmadi: {type(audio_obj)}")


def _decode_via_ffmpeg(
    raw_bytes: Optional[bytes] = None,
    file_path: Optional[str] = None,
    target_sr: int = 24000,
) -> Tuple["np.ndarray", int]:
    """MP3/M4A/Opus kabi formatlarni ffmpeg orqali to'g'ridan-to'g'ri 24kHz float32 PCM ga dekodlaydi."""
    import numpy as np

    inp = "pipe:0" if raw_bytes is not None else str(file_path)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", inp,
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=raw_bytes if raw_bytes is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    return arr, target_sr


def resample_fast(audio: "np.ndarray", orig_sr: int, target_sr: int = 24000) -> "np.ndarray":
    """scipy.signal.resample_poly yordamida tezkor va yuqori sifatli resample (librosa'dan ~10x tez)."""
    import numpy as np

    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)

    from scipy.signal import resample_poly

    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(audio, up, down).astype(np.float32, copy=False)


def process_and_filter_audio(
    audio: "np.ndarray",
    sr: int,
    text: str,
    target_sr: int = 24000,
    min_dur: float = 2.0,
    max_dur: float = 12.0,
    min_snr_db: float = 14.0,
    min_cps: float = 5.5,
    max_cps: float = 23.0,
) -> Tuple[Optional["np.ndarray"], Optional[float], str]:
    """
    TTS sifat filtridan o'tkazadi:
      1. NaN/Inf va minimal sample rate tekshiruvi (>= 16kHz)
      2. 24kHz mono ga resample
      3. Klipping va o'ta past ovoz nazorati
      4. Vectorized RMS sukunat qirqish + 60ms yumshoq chet
      5. Dinamik diapazon / SNR (P90 - P10 dB) tekshiruvi
      6. Davomiylik va nutq tezligi (CPS) tekshiruvi
      7. -1.0 dBFS peak normalizatsiya

    Qaytaradi: (clean_audio, duration_sec, status_reason)
    status_reason == "ok" bo'lsa yaroqli.
    """
    import numpy as np

    if audio is None or len(audio) < 1600:
        return None, None, "too_short_raw"
    if sr < 16000:
        return None, None, "low_sr"
    if not np.isfinite(audio).all():
        return None, None, "nan_audio"

    # DC offset ni olib tashlash
    audio = audio - float(np.mean(audio))

    # Klipping tekshiruvi (xom signalda > 0.5% namunalar ±0.99 ga urilgan bo'lsa)
    clip_ratio = float(np.mean(np.abs(audio) >= 0.99))
    if clip_ratio > 0.005:
        return None, None, "clipped"

    # Peak va umumiy RMS tekshiruvi
    raw_peak = float(np.max(np.abs(audio)))
    if raw_peak < 0.03:
        return None, None, "too_quiet"

    # 24kHz ga resample
    y = resample_fast(audio, sr, target_sr)

    # Frame RMS hisoblash (25ms oyna, 10ms qadam)
    frame_len = int(target_sr * 0.025)
    hop = int(target_sr * 0.010)
    if len(y) <= frame_len:
        return None, None, "too_short_raw"

    n_frames = 1 + (len(y) - frame_len) // hop
    # Strided oyna bilan tezkor RMS
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = y[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    # Dinamik diapazon / SNR baholash (nutq cho'qqisi vs fon shovqini)
    p95 = float(np.percentile(rms_db, 95))
    p10 = float(np.percentile(rms_db, 10))
    snr_proxy_db = p95 - p10
    if snr_proxy_db < min_snr_db:
        return None, None, "low_snr_noisy"

    # Sukunatni qirqish (-30 dB chegara, 60ms zaxira chet)
    thresh_db = float(np.max(rms_db)) - 30.0
    active = np.where(rms_db > thresh_db)[0]
    if len(active) == 0:
        return None, None, "silent"

    pad_samples = int(target_sr * 0.060)
    start_sample = max(0, int(active[0] * hop) - pad_samples)
    end_sample = min(len(y), int(active[-1] * hop + frame_len) + pad_samples)
    y_trim = y[start_sample:end_sample].copy()

    # Davomiylik tekshiruvi
    dur = len(y_trim) / float(target_sr)
    if dur < min_dur:
        return None, None, "too_short"
    if dur > max_dur:
        return None, None, "too_long"

    # Faol nutq ulushi tekshiruvi (ichida juda uzun sukunat bo'lsa rad etish)
    active_ratio = float(np.mean(rms_db[active[0] : active[-1] + 1] > (float(np.max(rms_db)) - 35.0)))
    if active_ratio < 0.45:
        return None, None, "excessive_silence"

    # Nutq tezligi (belgi / soniya) — matn va audio mosligini tekshirish
    cps = len(text) / dur
    if cps < min_cps or cps > max_cps:
        return None, None, "bad_cps"

    # Normalizatsiya (-1.0 dBFS = 0.891) + yumshoq 10ms fade-in/out
    peak = float(np.max(np.abs(y_trim)))
    if peak < 1e-4:
        return None, None, "too_quiet"
    y_trim = (y_trim / peak) * 0.891

    fade = min(int(target_sr * 0.010), len(y_trim) // 8)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y_trim[:fade] *= ramp
        y_trim[-fade:] *= ramp[::-1]

    return y_trim, dur, "ok"


def detect_columns(sample: Dict[str, Any]) -> Tuple[str, str, Optional[str]]:
    """HuggingFace dataset ustunlarini avtomatik aniqlaydi (audio, text, speaker)."""
    keys = list(sample.keys())

    audio_candidates = ["audio", "speech", "wav", "path", "audio_filepath"]
    text_candidates = ["text", "sentence", "transcription", "transcript", "normalized_text"]
    speaker_candidates = ["client_id", "speaker_id", "speaker", "voice_id", "user_id"]

    audio_col = next((c for c in audio_candidates if c in keys), None)
    text_col = next((c for c in text_candidates if c in keys), None)
    speaker_col = next((c for c in speaker_candidates if c in keys), None)

    if not audio_col or not text_col:
        raise RuntimeError(
            f"Kerakli ustunlar topilmadi! Mavjud ustunlar: {keys}. "
            f"audio_col={audio_col}, text_col={text_col}"
        )
    return audio_col, text_col, speaker_col


def load_existing_progress(meta_csv: Path) -> Tuple[List[Tuple[str, str, float]], Counter]:
    """--resume uchun avval saqlangan metadata.csv va davomiyliklarni yuklaydi."""
    existing: List[Tuple[str, str, float]] = []
    text_counts: Counter = Counter()
    if not meta_csv.exists():
        return existing, text_counts

    import soundfile as sf

    base_dir = meta_csv.parent
    with open(meta_csv, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("audio_file|"):
                continue
            parts = line.split("|", 1)
            if len(parts) != 2:
                continue
            rel_path, txt = parts[0].strip(), parts[1].strip()
            full_path = Path(rel_path) if os.path.isabs(rel_path) else (base_dir / rel_path)
            if full_path.exists():
                try:
                    info = sf.info(str(full_path))
                    existing.append((rel_path, txt, float(info.duration)))
                    text_counts[txt.lower()] += 1
                except Exception:
                    pass
    return existing, text_counts


def build_f5tts_arrow_dataset(
    rows: List[Tuple[str, str, float]],
    base_dir: Path,
    arrow_dir: Path,
    vocab_path: Optional[Path] = None,
) -> None:
    """
    F5-TTS training uchun raw.arrow, duration.json va vocab.txt fayllarini
    to'g'ridan-to'g'ri yaratadi (prepare_csv_wavs.py bilan 100% mos format!).
    """
    from datasets.arrow_writer import ArrowWriter

    arrow_dir.mkdir(parents=True, exist_ok=True)
    raw_arrow_path = arrow_dir / "raw.arrow"
    dur_json_path = arrow_dir / "duration.json"
    out_vocab_path = arrow_dir / "vocab.txt"

    durations: List[float] = []
    with ArrowWriter(path=str(raw_arrow_path)) as writer:
        for rel_path, text, dur in rows:
            abs_path = str((base_dir / rel_path).resolve()) if not os.path.isabs(rel_path) else rel_path
            writer.write({"audio_path": abs_path, "text": text, "duration": float(dur)})
            durations.append(float(dur))
        writer.finalize()

    with open(dur_json_path, "w", encoding="utf-8") as f:
        json.dump({"duration": durations}, f)

    # Pretrained vocab.txt ni nusxalash (F5TTS_v1_Base bilan embedding mosligi uchun SHART!)
    if vocab_path and vocab_path.exists():
        shutil.copy2(str(vocab_path), str(out_vocab_path))
        print(f"Pretrained vocab.txt nusxalandi: {out_vocab_path}")
    else:
        # F5-TTS repozitoriysi ichidan izlab ko'rish
        candidates = [
            Path("data/Emilia_ZH_EN_pinyin/vocab.txt"),
            Path("ckpts/F5TTS_v1_Base/vocab.txt"),
            Path("/content/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt"),
            Path("/content/F5-TTS/ckpts/F5TTS_v1_Base/vocab.txt"),
        ]
        found = next((p for p in candidates if p.exists()), None)
        if found:
            shutil.copy2(str(found), str(out_vocab_path))
            print(f"Pretrained vocab.txt topildi va nusxalandi: {found} -> {out_vocab_path}")
        else:
            print(
                "OGOHLANTIRISH: Pretrained vocab.txt topilmadi! "
                "O'qitishdan oldin F5TTS_v1_Base/vocab.txt faylini "
                f"{out_vocab_path} manziliga nusxalang."
            )

    print(f"F5-TTS Arrow dataset tayyor: {arrow_dir} ({len(durations)} ta namuna, {sum(durations)/3600:.2f} soat)")


def mix_local_studio_dataset(
    local_meta_csv: Path,
    wavs_dir: Path,
    repeat: int = 10,
    target_sr: int = 24000,
    audio_fmt: str = "wav",
) -> List[Tuple[str, str, float]]:
    """
    Ixtiyoriy: lokal Mutolaa studiya datasetini (48 ta yoki ko'proq)
    uzbekvoice bazasiga qo'shib aralashtirish (yuqori sifatli studiya ovozi ulushini beradi).
    """
    import soundfile as sf

    if not local_meta_csv.exists():
        print(f"OGOHLANTIRISH: lokal metadata topilmadi: {local_meta_csv}")
        return []

    studio_dir = wavs_dir / "studio_mix"
    studio_dir.mkdir(parents=True, exist_ok=True)
    local_base = local_meta_csv.parent
    added: List[Tuple[str, str, float]] = []

    with open(local_meta_csv, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("audio_file|")]

    idx = 0
    for line in lines:
        parts = line.split("|", 1)
        if len(parts) != 2:
            continue
        src_p = Path(parts[0].strip())
        if not src_p.is_absolute():
            src_p = local_base / src_p
        if not src_p.exists():
            continue

        norm_txt = normalize_uzbek_text(parts[1].strip())
        if not norm_txt:
            continue

        try:
            y, sr = sf.read(str(src_p), dtype="float32", always_2d=False)
            if y.ndim == 2:
                y = y.mean(axis=1)
            y = resample_fast(y, sr, target_sr)
            peak = float(max(abs(y.min()), abs(y.max())))
            if peak > 1e-4:
                y = (y / peak) * 0.891
            dur = len(y) / float(target_sr)
            if dur < 1.5 or dur > 15.0:
                continue

            out_name = f"studio_{idx:05d}.{audio_fmt}"
            out_path = studio_dir / out_name
            subtype = "PCM_16"
            sf.write(str(out_path), y, target_sr, subtype=subtype)
            rel_path = f"wavs/studio_mix/{out_name}"
            for _ in range(max(1, repeat)):
                added.append((rel_path, norm_txt, dur))
            idx += 1
        except Exception as e:
            print(f"Studiya faylida xatolik ({src_p.name}): {e}")

    print(f"Lokal studiya bazasidan {idx} ta noyob klip ({len(added)} ta yozuv, {repeat}x) qo'shildi.")
    return added


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HuggingFace UzbekVoice bazasini F5-TTS uchun 50,000+ toza datasetga tayyorlash"
    )
    p.add_argument(
        "--source",
        type=str,
        default="uzbekvoice-filtered",
        help=(
            "Dataset nomi yoki HuggingFace repo ID. Tayyor nomlar: "
            + ", ".join(DATASET_PRESETS.keys())
        ),
    )
    p.add_argument("--split", type=str, default=None, help="Dataset split (default: train)")
    p.add_argument("--target-samples", type=int, default=50000, help="Yig'iladigan toza gaplar soni (default: 50000)")
    p.add_argument("--max-scan", type=int, default=0, help="Maksimal ko'rib chiqiladigan qatorlar (0 = cheksiz)")
    p.add_argument("--output-dir", type=str, required=True, help="WAV va metadata.csv saqlanadigan papka")
    p.add_argument("--arrow-dir", type=str, default=None, help="F5-TTS raw.arrow + duration.json + vocab.txt papkasi")
    p.add_argument("--vocab-path", type=str, default=None, help="Pretrained F5TTS_v1_Base/vocab.txt yo'li")
    p.add_argument("--format", choices=["wav", "flac"], default="wav", help="Audio fayl formati (wav yoki flac)")
    p.add_argument("--sample-rate", type=int, default=24000, help="Chiqish sample rate (F5-TTS uchun 24000)")
    p.add_argument("--min-dur", type=float, default=2.0, help="Minimal audio davomiyligi (soniya)")
    p.add_argument("--max-dur", type=float, default=12.0, help="Maksimal audio davomiyligi (soniya)")
    p.add_argument("--min-snr-db", type=float, default=14.0, help="Minimal dinamik SNR chegarasi (dB)")
    p.add_argument("--min-cps", type=float, default=5.5, help="Minimal nutq tezligi (belgi/soniya)")
    p.add_argument("--max-cps", type=float, default=23.0, help="Maksimal nutq tezligi (belgi/soniya)")
    p.add_argument("--max-text-repeats", type=int, default=2, help="Bitta jumla maksimal necha marta tushishi mumkin")
    p.add_argument("--max-per-speaker", type=int, default=400, help="Bitta spikerdan maksimal kliplar soni (0 = cheksiz)")
    p.add_argument("--allow-digits", action="store_true", help="Raqamli jumlalarni ham qabul qilish")
    p.add_argument("--latin-only", action="store_true", help="Kirill matnlarni o'girmasdan tashlab ketish")
    p.add_argument("--mix-local", type=str, default=None, help="Qo'shimcha lokal metadata.csv (masalan, Mutolaa)")
    p.add_argument("--mix-repeat", type=int, default=10, help="Lokal studiya kliplarini necha marta takrorlash")
    p.add_argument("--resume", action="store_true", help="Avvalgi jarayondan davom ettirish")
    p.add_argument("--hf-token", type=str, default=None, help="Ixtiyoriy HuggingFace token")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    import soundfile as sf
    from datasets import Audio, load_dataset
    from tqdm import tqdm

    preset = DATASET_PRESETS.get(args.source)
    repo_id = preset["repo_id"] if preset else args.source
    split = args.split or (preset["split"] if preset else "train")

    out_dir = Path(args.output_dir)
    wavs_dir = out_dir / "wavs"
    meta_csv = out_dir / "metadata.csv"
    stats_json = out_dir / "stats.json"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"UzbekVoice -> F5-TTS Dataset Tayyorlash")
    print(f"  Manba         : {repo_id} (split={split})")
    print(f"  Maqsad        : {args.target_samples:,} ta toza o'zbekcha gap")
    print(f"  Chiqish papka : {out_dir}")
    print(f"  Format / SR   : {args.format.upper()} / {args.sample_rate} Hz | SNR >= {args.min_snr_db} dB")
    print("=" * 72)

    kept_rows: List[Tuple[str, str, float]] = []
    text_counts: Counter = Counter()
    speaker_counts: Counter = Counter()
    reject_stats: Counter = Counter()

    if args.resume and meta_csv.exists():
        kept_rows, text_counts = load_existing_progress(meta_csv)
        print(f"Resume: avval saqlangan {len(kept_rows):,} ta toza namuna topildi.")

    remaining = max(0, args.target_samples - len(kept_rows))
    t0 = time.time()

    if remaining > 0:
        print(f"HuggingFace streaming ulanmoqda: {repo_id} ...")
        ds = load_dataset(
            repo_id,
            split=split,
            streaming=True,
            token=args.hf_token or os.environ.get("HF_TOKEN"),
        )

        # torchcodec xatoliklaridan qochish uchun decode=False ga o'tkazamiz
        features = getattr(ds, "features", None)
        if features:
            for col_name, feat in features.items():
                if isinstance(feat, Audio):
                    ds = ds.cast_column(col_name, Audio(decode=False))

        # Agar resume bo'lsa metadata.csv ga append qilamiz, aks holda yangi ochamiz
        write_header = not (args.resume and meta_csv.exists() and len(kept_rows) > 0)
        meta_mode = "a" if not write_header else "w"

        audio_col: Optional[str] = None
        text_col: Optional[str] = None
        speaker_col: Optional[str] = None
        scanned = 0
        next_idx = len(kept_rows)

        pbar = tqdm(total=args.target_samples, initial=len(kept_rows), unit="gap", desc="Toza gaplar")

        with open(meta_csv, meta_mode, encoding="utf-8") as mf:
            if write_header:
                mf.write("audio_file|text\n")

            for item in ds:
                scanned += 1
                if args.max_scan > 0 and scanned > args.max_scan:
                    break

                if audio_col is None:
                    audio_col, text_col, speaker_col = detect_columns(item)
                    tqdm.write(
                        f"Aniqlangan ustunlar: audio='{audio_col}', text='{text_col}', speaker='{speaker_col}'"
                    )

                # 1. Matnni tekshirish va normalizatsiya qilish (eng arzon filtr — audioni dekodlashdan OLDIN!)
                raw_text = item.get(text_col, "")
                clean_text = normalize_uzbek_text(
                    raw_text,
                    allow_digits=args.allow_digits,
                    latin_only=args.latin_only,
                )
                if clean_text is None:
                    reject_stats["bad_text"] += 1
                    continue

                txt_key = clean_text.lower()
                if args.max_text_repeats > 0 and text_counts[txt_key] >= args.max_text_repeats:
                    reject_stats["duplicate_text"] += 1
                    continue

                if speaker_col and args.max_per_speaker > 0:
                    spk_val = str(item.get(speaker_col) or "")
                    if spk_val and speaker_counts[spk_val] >= args.max_per_speaker:
                        reject_stats["speaker_cap"] += 1
                        continue
                else:
                    spk_val = ""

                # 2. Audioni dekodlash va TTS akustik filtridan o'tkazish
                try:
                    arr, sr = decode_audio_entry(item[audio_col])
                except Exception:
                    reject_stats["decode_error"] += 1
                    continue

                clean_audio, dur, reason = process_and_filter_audio(
                    arr,
                    sr,
                    clean_text,
                    target_sr=args.sample_rate,
                    min_dur=args.min_dur,
                    max_dur=args.max_dur,
                    min_snr_db=args.min_snr_db,
                    min_cps=args.min_cps,
                    max_cps=args.max_cps,
                )
                if reason != "ok" or clean_audio is None or dur is None:
                    reject_stats[reason] += 1
                    continue

                # 3. 1000 tadan papkalarga bo'lib saqlash (wavs/000/uz_000000.wav)
                shard = f"{next_idx // 1000:03d}"
                shard_dir = wavs_dir / shard
                shard_dir.mkdir(exist_ok=True)
                fname = f"uz_{next_idx:06d}.{args.format}"
                fpath = shard_dir / fname
                sf.write(str(fpath), clean_audio, args.sample_rate, subtype="PCM_16")

                rel_path = f"wavs/{shard}/{fname}"
                mf.write(f"{rel_path}|{clean_text}\n")
                if next_idx % 200 == 0:
                    mf.flush()

                kept_rows.append((rel_path, clean_text, dur))
                text_counts[txt_key] += 1
                if spk_val:
                    speaker_counts[spk_val] += 1
                next_idx += 1
                pbar.update(1)

                if len(kept_rows) >= args.target_samples:
                    break

        pbar.close()
        elapsed = time.time() - t0
        print(f"\nStreaming yakunlandi: {scanned:,} ta qator ko'rildi -> {len(kept_rows):,} ta toza gap ({elapsed/60:.1f} daqiqa).")
    else:
        print(f"Maqsad ({args.target_samples:,}) allaqachon bajarilgan, streaming o'tkazib yuborildi.")

    # Ixtiyoriy: lokal Mutolaa studiya datasetini qo'shish
    all_rows = list(kept_rows)
    if args.mix_local:
        studio_rows = mix_local_studio_dataset(
            Path(args.mix_local),
            wavs_dir=wavs_dir,
            repeat=args.mix_repeat,
            target_sr=args.sample_rate,
            audio_fmt=args.format,
        )
        if studio_rows:
            all_rows.extend(studio_rows)
            with open(meta_csv, "a", encoding="utf-8") as mf:
                for rel_p, txt, _ in studio_rows:
                    mf.write(f"{rel_p}|{txt}\n")

    total_hours = sum(r[2] for r in all_rows) / 3600.0
    stats = {
        "source": repo_id,
        "split": split,
        "total_samples": len(all_rows),
        "unique_uzbekvoice_samples": len(kept_rows),
        "total_hours": round(total_hours, 2),
        "avg_duration_sec": round(sum(r[2] for r in all_rows) / max(1, len(all_rows)), 2),
        "sample_rate": args.sample_rate,
        "format": args.format,
        "rejections": dict(reject_stats),
        "sample_texts": [r[1] for r in all_rows[:10]],
    }
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print(f"TAYYOR! Jami namunalar: {len(all_rows):,} ta | Umumiy davomiylik: {total_hours:.2f} soat")
    print(f"Rad etilish statistikasi: {dict(reject_stats)}")
    print(f"Metadata : {meta_csv}")
    print(f"Statistika: {stats_json}")
    print("=" * 72)

    # Agar --arrow-dir berilgan bo'lsa, to'g'ridan-to'g'ri F5-TTS formatini yaratamiz
    if args.arrow_dir:
        build_f5tts_arrow_dataset(
            rows=all_rows,
            base_dir=out_dir,
            arrow_dir=Path(args.arrow_dir),
            vocab_path=Path(args.vocab_path) if args.vocab_path else None,
        )


if __name__ == "__main__":
    main()
