#!/usr/bin/env python3
"""
Stage 3 Studio Audiobook + Book PDF Forced-Alignment Dataset Builder
====================================================================
Turns a long studio Uzbek audiobook (.mp3/.m4a/.wav) + optional book PDF (.pdf)
into gold-standard 24kHz FLAC TTS training pairs saved to:
  MyDrive/F5TTS_Uzbek_Stage3_Studio/sources/<source_id>/
    - clips.tar
    - metadata.csv
    - info.json

Key upgrade over ASR-only:
  - Uses Silero VAD + smart >11s quiet-pause splitting (recovers ~80-90% of audiobook speech!)
  - Strips any background music/nasheed with chunked Demucs (10-min chunks -> OOM-proof on T4)
  - Runs batched islomov/rubaistt_v2_medium (batch=4, GPU offloaded during Demucs -> zero OOM)
  - Monotonic rapidfuzz alignment against the book PDF text:
      When similarity >= 0.80, snaps the transcript to the EXACT literary Uzbek PDF text
      (fixing Whisper h/x, o'/o, g'/g, proper names, and punctuation!).
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

TARGET_SR = 24000
ASR_SR = 16000
CHUNK_SECONDS = 600
MIN_DUR = 2.0
MAX_DUR = 11.0
MIN_SNR_DB = 18.0
MIN_ACTIVE_RATIO = 0.50
MIN_CPS = 5.5
MAX_CPS = 22.0
ASR_MODEL = "islomov/rubaistt_v2_medium"
ASR_BATCH_SIZE = 4
PDF_SNAP_THRESHOLD = 0.80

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


def clean_uzbek_base(raw_text: str) -> str:
    t = raw_text.strip()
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
    return t


def normalize_uzbek_clip(raw_text: str):
    if not raw_text or not isinstance(raw_text, str):
        return None
    t = clean_uzbek_base(raw_text)
    if not t or re.search(r"\d", t) or len(t) < 8 or len(t) > 260:
        return None
    if len([w for w in t.split() if re.search(r"[A-Za-z]", w)]) < 2:
        return None
    if REPEAT_LOOP_RE.search(t):
        return None
    return t if ALLOWED_RE.match(t) else None


def norm_for_match(s: str) -> str:
    return re.sub(r"[^a-z' ]+", "", s.lower()).strip()


class BookPDFAligner:
    """Monotonic sliding-window fuzzy aligner against extracted book PDF words."""

    def __init__(self, pdf_path: Path | None):
        self.words_orig: list[str] = []
        self.words_norm: list[str] = []
        self.cursor: int = 0
        self.active: bool = False
        if not pdf_path or not pdf_path.exists():
            return
        try:
            import pymupdf
            doc = pymupdf.open(str(pdf_path))
            pages_txt = []
            for pg in doc:
                pt = pg.get_text("text") or ""
                if pt.strip():
                    # Join hyphenated line breaks
                    pt = re.sub(r"-\s*\n\s*", "", pt)
                    pages_txt.append(pt)
            full_raw = "\n".join(pages_txt)
            full_clean = clean_uzbek_base(full_raw)
            # Keep only valid Uzbek/punctuation tokens
            raw_tokens = full_clean.split()
            for tok in raw_tokens:
                if re.search(r"[A-Za-z]", tok) and not re.search(r"\d", tok):
                    clean_tok = re.sub(r"[^A-Za-z',.\?!\-:;]", "", tok)
                    if clean_tok:
                        self.words_orig.append(clean_tok)
                        self.words_norm.append(norm_for_match(clean_tok))
            print(f"  [PDF] {len(doc)} sahifa -> {len(self.words_orig):,} o'zbek so'zi ajratildi.", flush=True)
            if len(self.words_orig) >= 500:
                self.active = True
            else:
                print("  [PDF] Matn juda kam (skanerlangan PDF bo'lishi mumkin) -> faqat Whisper ishlatiladi.", flush=True)
        except Exception as e:
            print(f"  [PDF] O'qib bo'lmadi ({e}) -> faqat Whisper ishlatiladi.", flush=True)

    def _search_range(self, query_norm: str, n_words: int, lo: int, hi: int):
        from rapidfuzz import fuzz
        best_score = 0.0
        best_span = None
        max_i = min(hi, len(self.words_norm) - max(1, n_words - 2))
        lo = max(0, lo)
        if lo >= max_i:
            return 0.0, None

        # Coarse step=2 scan first for speed, then refine +-2 around top hit
        coarse_best_i = lo
        coarse_best_sc = 0.0
        for i in range(lo, max_i, 2):
            cand = " ".join(self.words_norm[i:i + n_words])
            sc = fuzz.ratio(query_norm, cand)
            if sc > coarse_best_sc:
                coarse_best_sc = sc
                coarse_best_i = i

        r_lo = max(lo, coarse_best_i - 3)
        r_hi = min(max_i, coarse_best_i + 4)
        for i in range(r_lo, r_hi):
            for ln in (max(2, n_words - 2), max(2, n_words - 1), n_words, n_words + 1, n_words + 2):
                if i + ln > len(self.words_norm):
                    continue
                cand = " ".join(self.words_norm[i:i + ln])
                sc = fuzz.ratio(query_norm, cand) / 100.0
                if sc > best_score:
                    best_score = sc
                    best_span = (i, i + ln)
        return best_score, best_span

    def align(self, whisper_text: str) -> tuple[str, float, bool]:
        if not self.active:
            return whisper_text, 0.0, False
        q_norm = norm_for_match(whisper_text)
        n_w = len(q_norm.split())
        if n_w < 3:
            return whisper_text, 0.0, False

        # 1. Local monotonic window around cursor
        sc, span = self._search_range(q_norm, n_w, self.cursor - 40, self.cursor + 320)
        # 2. Wider fallback if chapter jumped / intro skipped
        if sc < PDF_SNAP_THRESHOLD:
            sc2, span2 = self._search_range(q_norm, n_w, self.cursor - 150, self.cursor + 1800)
            if sc2 > sc:
                sc, span = sc2, span2
        # 3. Rare full-book resync if cursor still at 0 (first clips after long intro)
        if sc < PDF_SNAP_THRESHOLD and self.cursor < 500:
            sc3, span3 = self._search_range(q_norm, n_w, 0, min(len(self.words_norm), 8000))
            if sc3 > sc:
                sc, span = sc3, span3

        if sc >= PDF_SNAP_THRESHOLD and span is not None:
            st, en = span
            snapped = " ".join(self.words_orig[st:en]).strip(" '-")
            checked = normalize_uzbek_clip(snapped)
            if checked:
                self.cursor = en
                return checked, sc, True
        return whisper_text, sc, False


def separate_vocals_chunked(audio_path: Path, work_dir: Path, device: str = "cuda", skip_demucs: bool = False) -> Path:
    vocals_24k = work_dir / "vocals_24k.wav"
    if vocals_24k.exists():
        return vocals_24k

    if skip_demucs:
        print("  [Audio] Demucs o'tkazib yuborildi (toza studiya audio) -> 24kHz mono WAV...", flush=True)
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(audio_path),
             "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(vocals_24k)],
            check=True,
        )
        return vocals_24k

    # Probe duration via ffprobe
    dur_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)],
        text=True,
    ).strip()
    total_sec = float(dur_str)
    n_chunks = max(1, math.ceil(total_sec / CHUNK_SECONDS))
    chunks_dir = work_dir / "demucs_chunks"
    demucs_out = work_dir / "demucs_out"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    demucs_out.mkdir(parents=True, exist_ok=True)

    print(f"  [Demucs] {total_sec/60:.1f} min ({total_sec/3600:.2f} soat) -> {n_chunks} bo'lak ({device})...", flush=True)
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
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-ss", f"{st:.2f}", "-t", f"{dur:.2f}", "-i", str(audio_path),
                 "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(c_in)],
                check=True,
            )
            subprocess.run(
                ["demucs", "-d", device, "-n", "htdemucs", "--two-stems=vocals",
                 "-o", str(demucs_out), str(c_in)],
                check=True,
            )
            c_in.unlink(missing_ok=True)
        chunk_vocals.append(c_voc)
        if (ci + 1) % 5 == 0 or (ci + 1) == n_chunks:
            print(f"    Demucs progress: {ci+1}/{n_chunks} bo'lak tayyor.", flush=True)

    concat_list = work_dir / "concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for cv in chunk_vocals:
            f.write(f"file '{cv.resolve()}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(vocals_24k)],
        check=True,
    )
    shutil.rmtree(chunks_dir, ignore_errors=True)
    shutil.rmtree(demucs_out, ignore_errors=True)
    return vocals_24k


def split_long_span(y_24k: np.ndarray, st_i: int, en_i: int) -> list[tuple[int, int]]:
    max_s = int(MAX_DUR * TARGET_SR)
    min_s = int(MIN_DUR * TARGET_SR)
    out = []
    cur = st_i
    while en_i - cur > max_s:
        win_lo = cur + int(5.0 * TARGET_SR)
        win_hi = min(en_i - min_s, cur + int(10.0 * TARGET_SR))
        if win_hi <= win_lo:
            break
        seg = y_24k[win_lo:win_hi]
        step = int(0.05 * TARGET_SR)
        n_steps = len(seg) // step
        if n_steps <= 1:
            split_at = win_lo + (win_hi - win_lo) // 2
        else:
            frames = seg[:n_steps * step].reshape(n_steps, step)
            energies = np.mean(frames ** 2, axis=1)
            split_at = win_lo + int(np.argmin(energies)) * step + step // 2
        out.append((cur, split_at))
        cur = split_at
    if min_s <= (en_i - cur) <= max_s:
        out.append((cur, en_i))
    return out


def segment_with_silero_vad(y_24k: np.ndarray, vad_model, get_speech_timestamps) -> list[tuple[int, int]]:
    g = math.gcd(TARGET_SR, ASR_SR)
    # Process 15-min windows directly from 24k -> 16k to save RAM on 7-hour audiobooks!
    win_24k = 900 * TARGET_SR
    raw_segs_sec = []
    for offset_24k in range(0, len(y_24k), win_24k):
        chunk24 = y_24k[offset_24k:offset_24k + win_24k]
        if len(chunk24) < TARGET_SR:
            continue
        piece16 = resample_poly(chunk24, ASR_SR // g, TARGET_SR // g).astype(np.float32, copy=False)
        ts = get_speech_timestamps(
            torch.from_numpy(piece16), vad_model, sampling_rate=ASR_SR,
            threshold=0.45, min_speech_duration_ms=400,
            min_silence_duration_ms=280, speech_pad_ms=60,
        )
        base_sec = offset_24k / float(TARGET_SR)
        for seg in ts:
            raw_segs_sec.append((base_sec + seg["start"] / ASR_SR, base_sec + seg["end"] / ASR_SR))

    if not raw_segs_sec:
        return []
    merged = [list(raw_segs_sec[0])]
    for st, en in raw_segs_sec[1:]:
        prev_st, prev_en = merged[-1]
        if (st - prev_en) <= 0.35 and (en - prev_st) <= (MAX_DUR - 0.4):
            merged[-1][1] = en
        else:
            merged.append([st, en])

    out = []
    n_samples = len(y_24k)
    for st, en in merged:
        dur = en - st
        s_i = max(0, int((st - 0.06) * TARGET_SR))
        e_i = min(n_samples, int((en + 0.06) * TARGET_SR))
        if MIN_DUR <= dur <= MAX_DUR:
            out.append((s_i, e_i))
        elif dur > MAX_DUR:
            out.extend(split_long_span(y_24k, s_i, e_i))
    return out


def acoustic_filter_clip(chunk_24k: np.ndarray):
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
    y_trim = (y_trim / max(peak, 1e-4)) * 0.841
    fade = min(int(TARGET_SR * 0.010), len(y_trim) // 8)
    if fade > 1:
        r = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y_trim[:fade] *= r
        y_trim[-fade:] *= r[::-1]
    return y_trim, snr_db, "ok"


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Audiobook + PDF Aligner")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--source-id", type=str, required=True)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--drive-dir", type=Path, default=Path("/content/drive/MyDrive/F5TTS_Uzbek_Stage3_Studio"))
    parser.add_argument("--work-dir", type=Path, default=Path("/content/stage3_book_work"))
    parser.add_argument("--skip-demucs", action="store_true", help="Skip Demucs if audiobook has zero background music")
    args = parser.parse_args()

    t0 = time.time()
    sid = args.source_id
    title = args.title or args.audio.stem
    src_drive_dir = args.drive_dir / "sources" / sid
    src_drive_dir.mkdir(parents=True, exist_ok=True)
    v_work = args.work_dir / sid
    v_work.mkdir(parents=True, exist_ok=True)
    clips_dir = v_work / "clips"
    clips_dir.mkdir(exist_ok=True)

    print("=" * 72, flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] AUDIOBOOK: {sid} | {title}", flush=True)
    aligner = BookPDFAligner(args.pdf)

    # 1. Demucs (GPU) BEFORE loading Whisper so VRAM never overlaps!
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocals_24k = separate_vocals_chunked(args.audio, v_work, device=device, skip_demucs=args.skip_demucs)

    # 2. Silero VAD + smart >11s splitting
    from silero_vad import get_speech_timestamps, load_silero_vad
    print("  [Silero VAD] Audio kitob frazalarga bo'linmoqda...", flush=True)
    vad_model = load_silero_vad()
    y_24k, sr = sf.read(str(vocals_24k), dtype="float32", always_2d=False)
    if y_24k.ndim == 2:
        y_24k = y_24k.mean(axis=1)
    raw_hours = len(y_24k) / float(TARGET_SR) / 3600.0
    segments = segment_with_silero_vad(y_24k, vad_model, get_speech_timestamps)
    print(f"  [Silero VAD] {raw_hours:.2f} soat -> {len(segments):,} ta nomzod fraza (2-11s)", flush=True)

    # 3. Acoustic filter -> write clean FLACs immediately to disk so RAM stays tiny on 7h book!
    rejects = Counter()
    cand_meta = []  # (tmp_flac_path, dur, snr_db)
    for idx_s, (st, en) in enumerate(segments):
        y_clean, snr_db, status = acoustic_filter_clip(y_24k[st:en])
        if status != "ok":
            rejects[status] += 1
            continue
        dur = len(y_clean) / float(TARGET_SR)
        fp = clips_dir / f"cand_{idx_s:06d}.flac"
        sf.write(str(fp), y_clean, TARGET_SR, subtype="PCM_16")
        cand_meta.append((fp, dur, snr_db))

    del y_24k
    vocals_24k.unlink(missing_ok=True)
    gc.collect()
    print(f"  [Acoustic Filter] O'tdi: {len(cand_meta):,} / {len(segments):,} (rad: {dict(rejects)})", flush=True)

    # 4. Batched Uzbek Whisper ASR + Monotonic PDF Alignment
    from transformers import pipeline
    print(f"  [Whisper ASR] {len(cand_meta):,} klip transkripsiya qilinmoqda (batch={ASR_BATCH_SIZE})...", flush=True)
    asr_pipe = pipeline(
        "automatic-speech-recognition",
        model=ASR_MODEL,
        device=0 if torch.cuda.is_available() else -1,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    g = math.gcd(TARGET_SR, ASR_SR)
    kept_rows = []
    seen_texts = Counter()
    pdf_snapped = 0
    sim_sum = 0.0

    with torch.inference_mode():
        for bi in range(0, len(cand_meta), ASR_BATCH_SIZE):
            batch_meta = cand_meta[bi:bi + ASR_BATCH_SIZE]
            asr_inputs = []
            for fp, _, _ in batch_meta:
                y24, _ = sf.read(str(fp), dtype="float32", always_2d=False)
                y16 = resample_poly(y24, ASR_SR // g, TARGET_SR // g).astype(np.float32, copy=False)
                asr_inputs.append({"raw": y16, "sampling_rate": ASR_SR})

            out_b = asr_pipe(asr_inputs, batch_size=len(asr_inputs))
            for (fp, dur, snr_db), res in zip(batch_meta, out_b):
                raw_txt = res.get("text", "") if isinstance(res, dict) else ""
                txt = normalize_uzbek_clip(raw_txt)
                if not txt:
                    rejects["bad_text"] += 1
                    fp.unlink(missing_ok=True)
                    continue

                final_txt, sim, snapped = aligner.align(txt)
                if snapped:
                    pdf_snapped += 1
                    sim_sum += sim

                cps = len(final_txt) / dur
                if cps < MIN_CPS or cps > MAX_CPS:
                    rejects["bad_cps"] += 1
                    fp.unlink(missing_ok=True)
                    continue
                if seen_texts[final_txt.lower()] >= 2:
                    rejects["duplicate"] += 1
                    fp.unlink(missing_ok=True)
                    continue

                final_name = f"s3_{sid}_{len(kept_rows):05d}.flac"
                fp.rename(clips_dir / final_name)
                kept_rows.append((final_name, final_txt, dur, snr_db, snapped))
                seen_texts[final_txt.lower()] += 1

            if (bi // ASR_BATCH_SIZE) % 50 == 0:
                print(
                    f"    ASR+PDF progress: {min(bi + len(batch_meta), len(cand_meta)):,}/{len(cand_meta):,} "
                    f"| Kept: {len(kept_rows):,} | PDF-snapped: {pdf_snapped:,}",
                    flush=True,
                )
            if torch.cuda.is_available() and (bi // ASR_BATCH_SIZE) % 20 == 0:
                torch.cuda.empty_cache()

    # 5. Save tar + metadata + info into Google Drive
    with open(src_drive_dir / "metadata.csv", "w", encoding="utf-8") as mf:
        mf.write("audio_file|text|duration|snr_db\n")
        for fname, txt, dur, snr_db, _ in kept_rows:
            mf.write(f"{sid}/{fname}|{txt}|{dur:.3f}|{snr_db:.1f}\n")

    tar_path = src_drive_dir / "clips.tar"
    tmp_tar = v_work / "clips.tar"
    with tarfile.open(tmp_tar, "w") as tf:
        for fname, _, _, _, _ in kept_rows:
            tf.add(clips_dir / fname, arcname=f"{sid}/{fname}")
    shutil.move(str(tmp_tar), str(tar_path))

    total_sec = sum(r[2] for r in kept_rows)
    info = {
        "video_id": sid,
        "url": f"local_book:{args.audio.name}",
        "title": title,
        "raw_duration_min": round(raw_hours * 60.0, 2),
        "vad_candidates": len(segments),
        "acoustic_passed": len(cand_meta),
        "clean_clips": len(kept_rows),
        "clean_hours": round(total_sec / 3600.0, 3),
        "avg_sec": round(total_sec / max(1, len(kept_rows)), 2),
        "avg_snr_db": round(sum(r[3] for r in kept_rows) / max(1, len(kept_rows)), 1),
        "pdf_active": aligner.active,
        "pdf_snapped_clips": pdf_snapped,
        "pdf_snap_pct": round(100.0 * pdf_snapped / max(1, len(kept_rows)), 1),
        "pdf_avg_sim": round(sim_sum / max(1, pdf_snapped), 3),
        "rejections": dict(rejects),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sample_texts": [r[1] for r in kept_rows[:8]],
    }
    (src_drive_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(v_work, ignore_errors=True)

    print("=" * 72, flush=True)
    print(
        f"🎉 AUDIOBOOK TAYYOR [{sid}]: {info['clean_clips']:,} klip | {info['clean_hours']:.2f} soat "
        f"| avg SNR={info['avg_snr_db']} dB | PDF-snapped={info['pdf_snap_pct']}% | {info['elapsed_min']} min",
        flush=True,
    )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
