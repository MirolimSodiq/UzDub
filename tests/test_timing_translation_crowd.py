"""Offline regression tests for timing budget, safe honorific ASR merge,
translation/auto-shorten QA & guards, bounded mix fitting, and dialog-aware
dynamic crowd ducking (0 network, 0 paid APIs, temporary fixtures only)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

os.environ["DUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import dub
import pipeline_state as ps
from asr_dialogue import (
    clean_and_merge_utts_v2,
    compute_line_timing_budget,
    count_uz_syllables,
)
from qa_dub import run_director_qa
from reaction_layers import extract_layered_reactions
from studio import server
from translation_qa import (
    build_auto_shorten_prompt,
    check_uz_spelling_and_style,
    extract_numeric_tokens,
    has_negation,
    validate_shorten_candidates,
    validate_translation_batch_items,
)

ps.activate_offline()


def _make_tone(dur_s: float, sr: int = 44100, freq: float = 220.0, amp: float = 0.25) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Modulated harmonic tone so voice_fx / active_rms_db treats it like speech
    y = amp * (0.65 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2.0 * t))
    env = np.ones(n, dtype=np.float64)
    f = min(int(0.015 * sr), n // 4)
    if f > 1:
        env[:f] = np.linspace(0, 1, f)
        env[-f:] = np.linspace(1, 0, f)
    return (y * env).astype(np.float32)


def _make_diffuse_crowd(n: int, sr: int, seed: int = 42, rms: float = 0.04) -> np.ndarray:
    """Generates stationary band-limited diffuse noise matching crowd_features criteria."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float64)
    # Band-pass 350..3200 Hz via FFT so spectral centroid, entropy, and diffuse score match real crowd
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs >= 350.0) & (freqs <= 3200.0)
    spec *= mask
    y = np.fft.irfft(spec, n=n)
    y = y / max(float(np.sqrt(np.mean(y ** 2))), 1e-9) * rms
    # Slight stereo decorrelation
    x2 = rng.standard_normal(n).astype(np.float64)
    spec2 = np.fft.rfft(x2) * mask
    y2 = np.fft.irfft(spec2, n=n)
    y2 = y2 / max(float(np.sqrt(np.mean(y2 ** 2))), 1e-9) * rms
    return np.stack([y, y2], axis=1).astype(np.float32)


def _make_dummy_video(path: Path, dur_s: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s=160x90:r=24:d={dur_s:.2f}",
            "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={dur_s:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
    )


class TestHonorificAsrMerge(unittest.TestCase):
    def test_clean_and_merge_utts_v2_merges_same_speaker_honorifics(self):
        utts = [
            {"speaker": "speaker_0", "start": 1.00, "end": 1.70, "text": "My name is Mr."},
            {"speaker": "speaker_0", "start": 1.78, "end": 2.40, "text": "Carter."},
            {"speaker": "speaker_1", "start": 5.00, "end": 5.20, "text": "Mr."},
            {"speaker": "speaker_1", "start": 5.24, "end": 5.60, "text": "and Mrs."},
            {"speaker": "speaker_1", "start": 5.66, "end": 8.40, "text": "Carter, please listen closely."},
            {"speaker": "speaker_2", "start": 10.00, "end": 10.22, "text": "Mrs."},
            {"speaker": "speaker_2", "start": 10.26, "end": 13.00, "text": "Lee, I have a note today."},
        ]
        cleaned, alts = clean_and_merge_utts_v2(utts, total_dur=15.0)
        self.assertEqual(alts, [])
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned[0]["text"], "My name is Mr. Carter.")
        self.assertEqual(cleaned[0].get("merged_reason"), "split_honorific_address")
        self.assertEqual(cleaned[1]["text"], "Mr. and Mrs. Carter, please listen closely.")
        self.assertEqual(cleaned[2]["text"], "Mrs. Lee, I have a note today.")

    def test_honorific_merge_safety_guards(self):
        utts = [
            # Different speakers -> MUST NOT merge
            {"speaker": "speaker_0", "start": 1.00, "end": 1.25, "text": "Dr."},
            {"speaker": "speaker_1", "start": 1.30, "end": 1.90, "text": "Miller."},
            # Across scene cut -> MUST NOT merge
            {"speaker": "speaker_2", "start": 4.00, "end": 4.25, "text": "Mrs."},
            {"speaker": "speaker_2", "start": 4.45, "end": 5.10, "text": "Stone."},
            # Gap > 0.65s -> MUST NOT merge
            {"speaker": "speaker_3", "start": 7.00, "end": 7.25, "text": "Mr."},
            {"speaker": "speaker_3", "start": 8.20, "end": 8.80, "text": "Blake."},
            # Standalone short replies -> MUST NOT merge
            {"speaker": "speaker_4", "start": 10.00, "end": 10.40, "text": "No."},
            {"speaker": "speaker_4", "start": 10.50, "end": 10.90, "text": "Stop."},
        ]
        cleaned, _ = clean_and_merge_utts_v2(utts, total_dur=15.0, scene_cuts=[4.35])
        self.assertEqual(len(cleaned), 8)
        self.assertEqual([u["text"] for u in cleaned], [u["text"] for u in utts])

    def test_prepare_from_asr_word_level_honorific_and_scene_cut_guard(self):
        with tempfile.TemporaryDirectory() as td:
            voc = Path(td) / "vocals.wav"
            sf.write(voc, np.zeros((44100 * 8, 2), dtype=np.float32), 44100)
            asr_data = {
                "scene_cuts": [4.35],
                "words": [
                    {"type": "word", "speaker_id": "speaker_0", "start": 1.00, "end": 1.20, "text": "Hello"},
                    {"type": "word", "speaker_id": "speaker_0", "start": 1.22, "end": 1.40, "text": "Mr."},
                    {"type": "word", "speaker_id": "speaker_0", "start": 1.45, "end": 1.85, "text": "Adams."},
                    # Scene cut at 4.35 splits Mrs. and Grant
                    {"type": "word", "speaker_id": "speaker_1", "start": 4.00, "end": 4.25, "text": "Mrs."},
                    {"type": "word", "speaker_id": "speaker_1", "start": 4.42, "end": 4.95, "text": "Grant."},
                ],
            }
            utts, _ = server.prepare_from_asr(asr_data, voc, 8.0)
            self.assertEqual([u["text"] for u in utts], ["Hello Mr. Adams.", "Mrs.", "Grant."])


class TestTimingBudgetAndMixFitting(unittest.TestCase):
    def test_compute_line_timing_budget_respects_cap_neighbors_and_calibration(self):
        self.assertEqual(count_uz_syllables("O'qituvchi"), 4)
        self.assertEqual(count_uz_syllables("G'alaba"), 3)

        lines = [
            {"id": "1", "speaker": "s0", "start": 0.50, "end": 1.90, "max_end": 1.96, "uz": "Salom do'stim."},
            {"id": "2", "speaker": "s0", "start": 2.00, "end": 3.00, "max_end": 3.10, "uz": "Bugun bizda juda uzun gap bor edi."},
            {"id": "3", "speaker": "s1", "start": 5.00, "end": 6.20, "max_end": 6.80, "uz": "Yaxshi."},
        ]
        # Line 2 has prev_same_end=1.90 so pre_shift_avail <= 0.06s
        b2 = compute_line_timing_budget(lines, 1, max_total_speed=1.25)
        self.assertEqual(b2["max_total_speed"], 1.25)
        self.assertLessEqual(b2["pre_shift_avail_s"], 0.07)

        # With a slow-speaking observed fit_row, target_max_chars tightens realistically
        b2_slow = compute_line_timing_budget(
            lines, 1, max_total_speed=1.25,
            fit_row={"tts_s": 4.0, "avail_s": 1.10},
        )
        self.assertLess(b2_slow["calibrated_cps"], 11.0)
        self.assertLess(b2_slow["target_max_chars"], b2["target_max_chars"])

        # Line 3 has ample space before it -> full 0.25s pre_shift_avail
        b3 = compute_line_timing_budget(lines, 2, max_total_speed=1.25)
        self.assertAlmostEqual(b3["pre_shift_avail_s"], 0.25, places=2)

    def test_stage_mix_safe_floor_never_creates_overlap_with_other_voice_under_025(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            work = tdp / "work"
            out_dir = tdp / "out"
            (work / "01_separate").mkdir(parents=True)
            (work / "tts/elevenlabs").mkdir(parents=True)
            sr = 44100
            dur_s = 7.0
            n = int(dur_s * sr)
            voc = np.zeros((n, 2), dtype=np.float32)
            bg = np.zeros((n, 2), dtype=np.float32)
            tref = _make_tone(1.0, sr, 240.0, 0.15)
            voc[int(1.0 * sr) : int(2.0 * sr), 0] = tref
            voc[int(1.0 * sr) : int(2.0 * sr), 1] = tref
            sf.write(work / "01_separate/vocals.wav", voc, sr)
            sf.write(work / "01_separate/no_vocals.wav", bg, sr)
            video = tdp / "src.mp4"
            _make_dummy_video(video, dur_s)

            # L1 (s_a, V_A) ends at 2.50s. L2 (s_b, V_B — DIFFERENT speaker & voice!) starts at 2.58s,
            # with a 1.75s WAV in 1.25s avail (needs 0.17s <= 0.25s pre-shift!).
            # L2 MUST shift ONLY into true free silence (<= 0.04s, placed[0] >= 2.54s) and NEVER overlap V_A!
            wav_specs = {
                "1": (1.50, 1.00, 2.50, 2.50, "s_a", "V_A"),
                "2": (1.75, 2.58, 3.38, 3.38, "s_b", "V_B"),
                "3": (0.80, 3.45, 4.30, 4.30, "s_c", "V_C"),
            }
            lines, manifest = [], {}
            voices = {"elevenlabs": {"model_id": "eleven_v4", "language_code": "uz"}}
            for lid, (wd, st, en, mx, spk, vid) in wav_specs.items():
                wp = work / "tts/elevenlabs" / f"L{lid}.wav"
                sf.write(wp, _make_tone(wd, sr, 240.0 + int(lid) * 20, 0.22), sr)
                manifest[lid] = {"wav": str(wp), "voice_id": vid, "speed": 1.0, "hash": f"h{lid}"}
                voices["elevenlabs"][spk] = {"voice_id": vid}
                lines.append({
                    "id": lid, "speaker": spk, "start": st, "end": en,
                    "orig_start": st, "orig_end": en, "max_end": mx,
                    "src": f"Line {lid}", "uz": f"Gap {lid}", "tts_text": f"Gap {lid}", "fx": "none",
                })
            script = {"meta": {"source": str(video), "duration": dur_s}, "lines": lines, "nonverbal": []}
            sp, vp = work / "script.json", work / "voices.json"
            sp.write_text(json.dumps(script), encoding="utf-8")
            vp.write_text(json.dumps(voices), encoding="utf-8")
            (work / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            args = types.SimpleNamespace(
                video=video, work=work, script=sp, voices=vp,
                engine="elevenlabs", out_dir=out_dir, max_tempo=1.25,
                dialog_db=-20.0, match_orig_level=False, dialog_offset_db=0.0,
                mix_preset="balanced", dynamics=0.0, duck_db=2.0, lufs=-16.0,
                keep_nonverbal=False, auto_keep_reactions=False,
                dynamic_crowd_duck=True, studio_fx=False, nonverbal_db=0.0,
                allow_stale_audio=True,
            )
            dub.stage_mix(args)
            fit = json.loads((work / "mix/elevenlabs/fit.json").read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in fit["lines"]}
            # L2 actively tried to pre-shift, took ONLY the 0.04s free space, and stayed strictly clear of L1 (2.50s)!
            self.assertGreater(by_id["2"]["start_shift_s"], 0.01)
            self.assertLessEqual(by_id["2"]["start_shift_s"], 0.05)
            self.assertGreaterEqual(by_id["2"]["placed"][0], by_id["1"]["placed"][1] + 0.03)

    def test_stage_mix_bounded_fit_no_new_voice_collision_and_honest_breakdown(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            work = tdp / "work"
            out_dir = tdp / "out"
            (work / "01_separate").mkdir(parents=True)
            (work / "tts/elevenlabs").mkdir(parents=True)
            sr = 44100
            dur_s = 14.0
            n = int(dur_s * sr)
            # Stereo background + vocals with steady energy
            voc = np.zeros((n, 2), dtype=np.float32)
            bg = np.zeros((n, 2), dtype=np.float32)
            tone_ref = _make_tone(1.0, sr, 240.0, 0.12)
            for t0 in (1.0, 2.2, 5.0, 9.0, 10.2):
                i0 = int(t0 * sr)
                voc[i0 : i0 + len(tone_ref), 0] += tone_ref
                voc[i0 : i0 + len(tone_ref), 1] += tone_ref
            sf.write(work / "01_separate/vocals.wav", voc, sr)
            sf.write(work / "01_separate/no_vocals.wav", bg, sr)
            video = tdp / "src.mp4"
            _make_dummy_video(video, dur_s)

            # Create TTS WAVs
            wav_specs = {
                # L1 & L2 share same voice_id V_SHARED! L2 (1.85s in ~1.34s avail) WANTS to pre-shift earlier,
                # but MUST NOT cross L1's end + 0.04 (2.04s) -> zero new cross-voice collision!
                "1": (1.00, 1.00, 2.00, 2.00, "s0", "V_SHARED"),
                "2": (1.85, 2.06, 2.85, 2.95, "s1", "V_SHARED"),
                # L3 isolated with free silence before (2.0s) and after (2.5s): 2.05s WAV in 1.00s window
                # (next line is same speaker s2 at 8.5s? No, L4 is s3 at 9.0s -> soft_end=6.45, need=2.05/1.25=1.64s,
                # so L3 MUST pre-shift ~0.21s! And make 2.35s WAV -> needs 1.88s > 1.45+0.40=1.85 -> exercises BOTH pre-shift AND tail_borrow!)
                "3": (2.35, 5.00, 6.00, 6.00, "s2", "V_SOLO"),
                # L4 real_overrun: 2.60s WAV in tight 0.70s window before L5 (same speaker s3)
                "4": (2.60, 9.00, 9.70, 9.75, "s3", "V_CHAIN"),
                # L5 pushed_by_prev: immediately after L4 (same speaker s3), pushed forward!
                "5": (1.40, 9.85, 10.75, 10.80, "s3", "V_CHAIN"),
            }
            lines = []
            manifest = {}
            voices = {"elevenlabs": {"model_id": "eleven_v4", "language_code": "uz"}}
            for lid, (wav_d, st, en, mx, spk, vid) in wav_specs.items():
                wp = work / "tts/elevenlabs" / f"L{lid}.wav"
                sf.write(wp, _make_tone(wav_d, sr, 260.0 + int(lid) * 20, 0.25), sr)
                manifest[lid] = {"wav": str(wp), "voice_id": vid, "speed": 1.0, "hash": f"h{lid}"}
                voices["elevenlabs"][spk] = {"voice_id": vid}
                lines.append({
                    "id": lid, "speaker": spk, "start": st, "end": en,
                    "orig_start": st, "orig_end": en, "max_end": mx,
                    "src": f"Line {lid}", "uz": f"Gap {lid}", "tts_text": f"Gap {lid}",
                    "fx": "none",
                })
            script = {"meta": {"source": str(video), "duration": dur_s}, "lines": lines, "nonverbal": []}
            script_p = work / "script.json"
            voices_p = work / "voices.json"
            script_p.write_text(json.dumps(script), encoding="utf-8")
            voices_p.write_text(json.dumps(voices), encoding="utf-8")
            (work / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            args = types.SimpleNamespace(
                video=video, work=work, script=script_p, voices=voices_p,
                engine="elevenlabs", out_dir=out_dir, max_tempo=1.25,
                dialog_db=-20.0, match_orig_level=False, dialog_offset_db=0.0,
                mix_preset="balanced", dynamics=0.0, duck_db=2.0, lufs=-16.0,
                keep_nonverbal=False, auto_keep_reactions=False,
                dynamic_crowd_duck=True, studio_fx=False, nonverbal_db=0.0,
                allow_stale_audio=True,
            )
            dub.stage_mix(args)
            check = dub.stage_check(args)
            fit = json.loads((work / "mix/elevenlabs/fit.json").read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in fit["lines"]}

            # 1) Line 2 wanted to pre-shift earlier, but did NOT cross Line 1 (same voice_id) -> 0 cross voice overlap!
            self.assertEqual(fit["voice_overlaps"]["cross_pairs"], 0)
            self.assertGreaterEqual(by_id["2"]["placed"][0], by_id["1"]["placed"][1] + 0.03)

            # 2) Line 3 actively used BOTH bounded pre-shift (<=0.40s) AND tail borrow (<=0.35s) to fit at <=1.25x!
            self.assertEqual(by_id["3"]["status"], "atempo")
            self.assertLessEqual(by_id["3"]["total_speed"], 1.25 + 1e-6)
            self.assertGreater(by_id["3"]["start_shift_s"], 0.25)
            self.assertLessEqual(by_id["3"]["start_shift_s"], 0.40 + 1e-6)
            self.assertGreater(by_id["3"]["tail_borrowed_s"], 0.01)
            self.assertLessEqual(by_id["3"]["tail_borrowed_s"], 0.35 + 1e-6)
            self.assertEqual(by_id["3"]["overrun_category"], "none")

            # 3) Line 4 (real_overrun) & Line 5 (pushed_by_prev) reported honestly, never hidden
            self.assertEqual(by_id["4"]["status"], "SIG'MADI")
            self.assertEqual(by_id["4"]["overrun_category"], "real_overrun")
            self.assertLessEqual(by_id["4"]["total_speed"], 1.25 + 1e-6)

            self.assertEqual(by_id["5"]["status"], "SIG'MADI")
            self.assertEqual(by_id["5"]["overrun_category"], "pushed_by_prev")
            self.assertGreater(by_id["5"]["pushed_by_prev_s"], 0.02)

            # 4) fit.json, check.json, and qa_dub overrun_breakdown all agree
            qa = run_director_qa(work, script, engine="elevenlabs")
            self.assertEqual(fit["overrun_breakdown"], check["overrun_breakdown"])
            self.assertEqual(qa["overrun_breakdown"], fit["overrun_breakdown"])
            self.assertIn("4", qa["overrun_breakdown"]["real_overrun"])
            self.assertIn("5", qa["overrun_breakdown"]["pushed_by_prev"])

    def test_overrun_breakdown_classifies_exact_20ms_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "mix/elevenlabs").mkdir(parents=True)
            script = {
                "lines": [
                    {"id": "1", "speaker": "s0", "start": 0.0, "end": 1.0, "src": "A", "uz": "A"},
                    {"id": "2", "speaker": "s0", "start": 2.0, "end": 3.0, "src": "B", "uz": "B"},
                    {"id": "3", "speaker": "s0", "start": 4.0, "end": 5.0, "src": "C", "uz": "C"},
                    {"id": "4", "speaker": "s0", "start": 5.1, "end": 6.0, "src": "D", "uz": "D"},
                ]
            }
            fit_data = {
                "lines": [
                    {"id": "1", "speaker": "s0", "tts_s": 1.2, "avail_s": 1.0, "overrun_s": 0.00, "start_shift_s": 0.0, "placed": [0.0, 1.0], "status": "SIG'MADI"},
                    {"id": "2", "speaker": "s0", "tts_s": 1.3, "avail_s": 1.0, "overrun_s": 0.02, "start_shift_s": 0.0, "placed": [2.0, 3.02], "status": "SIG'MADI"},
                    {"id": "3", "speaker": "s0", "tts_s": 1.3, "avail_s": 1.0, "overrun_s": 0.021, "start_shift_s": 0.0, "placed": [4.0, 5.021], "status": "SIG'MADI"},
                    {"id": "4", "speaker": "s0", "tts_s": 1.2, "avail_s": 0.9, "overrun_s": 0.30, "start_shift_s": -0.25, "placed": [5.35, 6.30], "status": "SIG'MADI"},
                ]
            }
            (work / "mix/elevenlabs/fit.json").write_text(json.dumps(fit_data), encoding="utf-8")
            qa = run_director_qa(work, script, engine="elevenlabs")
            ob = qa["overrun_breakdown"]
            self.assertEqual(ob["total_sigmadi"], 4)
            self.assertEqual(ob["zero_or_20ms"], ["1", "2"])
            self.assertEqual(ob["real_overrun"], ["3"])
            self.assertEqual(ob["pushed_by_prev"], ["4"])


class TestTranslationPromptAndShortenGuards(unittest.TestCase):
    def test_translation_prompt_has_real_budget_and_no_film_hardcoding(self):
        utts = [
            {"speaker": "s0", "start": 1.0, "end": 2.2, "text": "I have five books.", "delivery": "NATURAL"},
            {"speaker": "s1", "start": 2.3, "end": 3.0, "text": "Don't touch them!", "delivery": "RUSHED/URGENT"},
        ]
        prompt = server._build_translation_prompt(utts, "en", start_id=1)
        for token in ("available_seconds", "max_chars", "max_syllables", "max_total_speed", "1.25", "o'", "g'", "sen", "siz"):
            self.assertIn(token, prompt)
        for forbidden in ("Abagnale", "Davenport", "Glasser", "Catch Me", "Frank"):
            self.assertNotIn(forbidden.lower(), prompt.lower())

    def test_parse_translation_llm_payload_rejects_foreign_and_duplicate_ids(self):
        raw = json.dumps({
            "glossary": {"Doctor": "Shifokor"},
            "lines": [
                {"id": "1", "uz": "Salom.", "tts_text": "Salom."},
                {"id": "2", "uz": "Birinchi nusxa.", "tts_text": "Birinchi nusxa."},
                {"id": "2", "uz": "Dublikat nusxa.", "tts_text": "Dublikat nusxa."},
                {"id": "3", "uz": "Ketdik.", "tts_text": "Ketdik."},
                {"id": "999", "uz": "Begona qator.", "tts_text": "Begona qator."},
            ],
        })
        res = server._parse_translation_llm_payload(raw, ["1", "2", "3"], start_id=1)
        self.assertIsNotNone(res)
        mapped, gloss = res
        self.assertEqual(set(mapped.keys()), {"1", "3"})
        self.assertNotIn("2", mapped)
        self.assertNotIn("999", mapped)
        self.assertEqual(gloss, {"Doctor": "Shifokor"})

    def test_prepare_auto_shorten_protects_manual_locked_overrides_and_override_wav(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            lines = [
                {"id": "1", "uid": "u1", "speaker": "s0", "start": 0.0, "end": 1.0, "src": "Long line one", "uz": "Bu juda ham uzun birinchi gap edi.", "tts_text": "Bu juda ham uzun birinchi gap edi."},
                {"id": "2", "uid": "u2", "speaker": "s0", "start": 1.5, "end": 2.5, "src": "Manual line", "uz": "Qo'lda yozilgan matn.", "manual_translation": True},
                {"id": "3", "uid": "u3", "speaker": "s0", "start": 3.0, "end": 4.0, "src": "Locked line", "uz": "Qulflangan matn.", "locked": True},
                {"id": "4", "uid": "u4", "speaker": "s0", "start": 4.5, "end": 5.5, "src": "Override meta", "uz": "Override sozlamali matn.", "overrides": {"voice_id": "v_custom"}},
                {"id": "5", "uid": "u5", "speaker": "s0", "start": 6.0, "end": 7.0, "src": "Override wav", "uz": "Override wav bor matn."},
            ]
            ov_p = ps.override_path(work, "elevenlabs", lines[4])
            ov_p.parent.mkdir(parents=True, exist_ok=True)
            ov_p.write_bytes(b"RIFF....WAVE")

            script = {"lines": lines}
            fit_data = {
                "lines": [
                    {"id": str(i), "status": "SIG'MADI", "tts_s": 2.4, "avail_s": 1.0, "overrun_s": 0.8, "start_shift_s": 0.0}
                    for i in range(1, 6)
                ]
            }
            payload, targets, budgets, skipped, ov_ids = server.prepare_auto_shorten_payload(script, fit_data, work)
            self.assertEqual([x["id"] for x in payload], ["1"])
            self.assertIn("next_context", payload[0])
            self.assertIn("target_max_syllables", payload[0])
            self.assertEqual(payload[0]["max_total_speed"], 1.25)
            self.assertEqual({s["id"]: s["reason"] for s in skipped}, {
                "2": "manual_translation", "3": "locked", "4": "line_override", "5": "override_wav",
            })
            self.assertEqual(ov_ids, {"5"})
            self.assertIn("1", targets)
            self.assertIn("1", budgets)

    def test_validate_shorten_candidates_rejects_every_bad_response(self):
        lines = [
            {"id": "1", "speaker": "s0", "src": "I have five and six apples today.", "uz": "Menda bugun besh va olti dona olma bor edi.", "tts_text": "Menda bugun besh va olti dona olma bor edi."},
            {"id": "2", "speaker": "s0", "src": "I don't want to go.", "uz": "Men u yerga borishni xohlamayman.", "tts_text": "Men u yerga borishni xohlamayman."},
            {"id": "3", "speaker": "s0", "src": "Please wait right here.", "uz": "Iltimos shu yerda kuting.", "tts_text": "Iltimos shu yerda kuting."},
            {"id": "4", "speaker": "s0", "src": "Please close the door now.", "uz": "Iltimos eshikni hozir yopib qo'ying.", "tts_text": "Iltimos eshikni hozir yopib qo'ying."},
            {"id": "5", "speaker": "s0", "src": "We must leave before noon.", "uz": "Biz tushdan oldin chiqib ketishimiz shart edi.", "tts_text": "Biz tushdan oldin chiqib ketishimiz shart edi."},
            {"id": "6", "speaker": "s0", "src": "Do not open this box.", "uz": "Bu qutini aslo ochmanglar.", "tts_text": "Bu qutini aslo ochmanglar."},
            {"id": "7", "speaker": "s0", "src": "She is waiting outside for us right now.", "uz": "U hozir tashqarida bizni kutib turibdi.", "tts_text": "U hozir tashqarida bizni kutib turibdi."},
            {"id": "8", "speaker": "s0", "src": "Protected line.", "uz": "Himoyalangan uzun gap.", "manual_translation": True},
            {"id": "9", "speaker": "s0", "src": "I don't want three tickets.", "uz": "Menga uchta chipta kerak emas edi.", "tts_text": "Menga uchta chipta kerak emas edi."},
        ]
        script = {"lines": lines}
        targets = {l["id"]: {"id": l["id"]} for l in lines}
        budgets = {l["id"]: {"max_cap_tts_s": 2.5} for l in lines}

        rewritten = [
            # Foreign ID
            {"id": "999", "uz": "Begona.", "tts_text": "Begona."},
            # #1 drops numbers 5 & 6
            {"id": "1", "uz": "Menda bugun olma bor.", "tts_text": "Menda bugun olma bor."},
            # #2 drops negation
            {"id": "2", "uz": "Borishni xohlayman.", "tts_text": "Borishni xohlayman."},
            # #3 empty
            {"id": "3", "uz": "", "tts_text": ""},
            # #4 longer than original
            {"id": "4", "uz": "Iltimos mana shu katta eshikni hoziroq yopib qo'ysangiz yaxshi bo'lardi.", "tts_text": "Iltimos mana shu katta eshikni hoziroq yopib qo'ysangiz yaxshi bo'lardi."},
            # #5 duplicate ID -> neither applied!
            {"id": "5", "uz": "Tushdan oldin ketamiz.", "tts_text": "Tushdan oldin ketamiz."},
            {"id": "5", "uz": "Tezroq ketaylik.", "tts_text": "Tezroq ketaylik."},
            # #6 spelling error ('hohlamang')
            {"id": "6", "uz": "Ochishni hohlamang.", "tts_text": "Ochishni hohlamang."},
            # #7 over-truncated (7 words -> 1 word)
            {"id": "7", "uz": "Kutmoqda.", "tts_text": "Kutmoqda."},
            # #8 protected manual_translation
            {"id": "8", "uz": "Qisqa.", "tts_text": "Qisqa."},
            # #9 VALID: shorter, keeps number 3 + negation + spelling clean!
            {"id": "9", "uz": "Uchta chipta kerakmas.", "tts_text": "Uchta chipta kerakmas."},
        ]

        changed, _log, val = server.apply_auto_shorten_results(script, rewritten, targets, budgets)
        self.assertEqual(changed, ["9"])
        rej_reasons = {r["id"]: r["reason"] for r in val["rejected"]}
        self.assertEqual(rej_reasons["999"], "foreign_id")
        self.assertEqual(rej_reasons["1"], "number_lost")
        self.assertEqual(rej_reasons["2"], "negation_lost")
        self.assertEqual(rej_reasons["3"], "empty_text")
        self.assertEqual(rej_reasons["4"], "not_shorter")
        self.assertEqual(rej_reasons["5"], "duplicate_id")
        self.assertEqual(rej_reasons["6"], "uz_spelling_error")
        self.assertEqual(rej_reasons["7"], "meaning_over_truncated")
        self.assertEqual(rej_reasons["8"], "protected_line")

        by_id = {l["id"]: l for l in script["lines"]}
        # Protected #8 untouched and valid #9 updated
        self.assertEqual(by_id["8"]["uz"], "Himoyalangan uzun gap.")
        self.assertEqual(by_id["9"]["uz"], "Uchta chipta kerakmas.")
        # Bad responses flagged needs_review without overwriting original text
        for bad_id in ("1", "2", "3", "4", "5", "6", "7"):
            self.assertTrue(by_id[bad_id].get("needs_review"), f"Line {bad_id} must be flagged needs_review")

        # Auto-shorten prompt sanity check
        p_txt = build_auto_shorten_prompt([{"id": "9", "current_uz": "Menga uchta chipta kerak emas edi."}])
        self.assertIn("1.25x", p_txt)
        self.assertIn("target_max_syllables", p_txt)

    def test_check_uz_spelling_and_style_and_batch_validation(self):
        self.assertEqual(extract_numeric_tokens("fifth and sixth period"), {5, 6})
        self.assertEqual(extract_numeric_tokens("beshinchi-oltinchi dars"), {5, 6})
        self.assertEqual(extract_numeric_tokens("besh yuzda"), {500})
        self.assertEqual(extract_numeric_tokens("Beshlik kabi"), {5})
        self.assertEqual(extract_numeric_tokens("Just give me a second."), set())
        self.assertTrue(has_negation("I don't want it."))
        self.assertTrue(has_negation("Bunday qilolmaysan."))
        self.assertTrue(has_negation("Ko'zoynaksiz payqamabman."))
        self.assertFalse(has_negation("Men boraman."))

        codes = {i["code"] for i in check_uz_spelling_and_style("Uh, men 5 ta olma hohlamayman.", "Uh, men 5 ta olma hohlamayman.", src="I don't want 5 apples.")}
        self.assertTrue({"UZ_SPELLING", "LEAKED_FILLER", "UNSPELLED_DIGIT_TTS"}.issubset(codes))

        codes2 = {i["code"] for i in check_uz_spelling_and_style("Menda xat bor.", "Menda xat bor.", src="I don't have five notes.")}
        self.assertTrue({"NUMBER_LOST", "NEGATION_LOST"}.issubset(codes2))

        batch_val = validate_translation_batch_items(
            {"1": {"uz": "Hohlamayman.", "tts_text": "Hohlamayman."}},
            ["1"],
            {"1": {"text": "I don't want you.", "delivery": "NATURAL"}},
            {"1": {"max_cap_tts_s": 2.0}},
        )
        self.assertTrue(batch_val["1"]["needs_review"])
        self.assertTrue(batch_val["1"]["review_blocking"])

    def test_validate_shorten_rejects_uz_tts_contradiction_and_type_errors(self):
        lines = [
            {"id": "1", "speaker": "s0", "src": "I won't go for five days.", "uz": "Men besh kun davomida u yerga bormayman.", "tts_text": "Men besh kun davomida u yerga bormayman."},
            {"id": "2", "speaker": "s0", "src": "I won't go for five days.", "uz": "Men besh kun davomida u yerga bormayman.", "tts_text": "Men besh kun davomida u yerga bormayman."},
            {"id": "3", "speaker": "s0", "src": "I won't go.", "uz": "Men u yerga bormayman.", "tts_text": "Men u yerga bormayman."},
            {"id": "4", "speaker": "s0", "src": "I won't go for five days.", "uz": "Men besh kun davomida u yerga bormayman.", "tts_text": "Men besh kun davomida u yerga bormayman."},
            {"id": "5", "speaker": "s0", "src": "Go home right now.", "uz": "Hoziroq uyingga borib kel.", "tts_text": "Hoziroq uyingga borib kel."},
            {"id": "6", "speaker": "s0", "src": "I won't go for five days.", "uz": "Men besh kun davomida u yerga bormayman.", "tts_text": "Men besh kun davomida u yerga bormayman."},
        ]
        script = {"lines": lines}
        targets = {l["id"]: {"id": l["id"]} for l in lines}
        budgets = {l["id"]: {"max_cap_tts_s": 2.5} for l in lines}

        bad_items = [
            # Exact audit case 1: uz keeps 'besh' + negation, tts_text flips to affirmative 'Boraman.' and drops 'besh'
            {"id": "1", "uz": "Besh kun bormayman.", "tts_text": "Boraman."},
            # Exact audit case 2: non-string tts_text=123
            {"id": "2", "uz": "Besh kun bormayman.", "tts_text": 123},
            # Pure negation contradiction between uz and tts_text (no numbers)
            {"id": "3", "uz": "Bormayman.", "tts_text": "Boraman."},
            # Non-string uz=123
            {"id": "4", "uz": 123, "tts_text": "Besh kun bormayman."},
            # Completely divergent uz vs tts_text
            {"id": "5", "uz": "Uyga bor.", "tts_text": "Uxlab qol."},
            # Unspelled digit in tts_text
            {"id": "6", "uz": "5 kun bormayman.", "tts_text": "5 kun bormayman."},
        ]
        changed, _log, val = server.apply_auto_shorten_results(script, bad_items, targets, budgets)
        self.assertEqual(changed, [])
        reasons = {r["id"]: r["reason"] for r in val["rejected"]}
        self.assertIn(reasons["1"], ("number_lost", "uz_tts_contradiction"))
        self.assertEqual(reasons["2"], "invalid_type")
        self.assertEqual(reasons["3"], "uz_tts_contradiction")
        self.assertEqual(reasons["4"], "invalid_type")
        self.assertEqual(reasons["5"], "uz_tts_mismatch")
        self.assertEqual(reasons["6"], "uz_spelling_error")
        for l in script["lines"]:
            self.assertTrue(l.get("needs_review"), f"Dangerous line #{l['id']} must be flagged needs_review")

        # Direct check_uz_spelling_and_style catches type error & uz/tts contradiction
        self.assertEqual(check_uz_spelling_and_style("Besh kun bormayman.", 123)[0]["code"], "INVALID_TYPE")
        c_codes = {x["code"] for x in check_uz_spelling_and_style("Besh kun bormayman.", "Boraman.", src="I won't go for five days.")}
        self.assertTrue({"UZ_TTS_CONTRADICTION", "UZ_TTS_NUMBER_MISMATCH", "NUMBER_LOST"}.issubset(c_codes))

    def test_batch_and_shorten_gates_prevent_dangerous_review_items_from_paid_tts(self):
        # 1) Batch TTS blocker stops paid TTS when dangerous/contradictory translation exists
        voices_ok = {"elevenlabs": {"s0": {"voice_id": "v_ok"}}}
        bad_lines = [
            {"id": "1", "speaker": "s0", "src": "I won't go for five days.", "uz": "Besh kun bormayman.", "tts_text": "Boraman."},
        ]
        blk = server.collect_batch_tts_review_blockers(bad_lines, voices_ok, ["s0"])
        self.assertTrue(blk["blocked"])
        self.assertEqual(blk["translation_review_ids"], ["1"])
        self.assertTrue(bad_lines[0].get("needs_review"))

        # Clean batch passes without blocking
        clean_lines = [
            {"id": "1", "speaker": "s0", "src": "I won't go for five days.", "uz": "Besh kun bormayman.", "tts_text": "Besh kun bormayman."},
        ]
        blk_ok = server.collect_batch_tts_review_blockers(clean_lines, voices_ok, ["s0"])
        self.assertFalse(blk_ok["blocked"])

        # 2) Shorten TTS selector excludes rejected AND still_tight/needs_review lines from paid TTS
        script = {
            "lines": [
                {"id": "1", "speaker": "s0", "src": "Please wait right here.", "uz": "Iltimos mana shu yerda kutib turing.", "tts_text": "Iltimos mana shu yerda kutib turing."},
                {"id": "2", "speaker": "s0", "src": "Very long urgent warning sentence.", "uz": "Bu juda uzun ogohlantirish gapi edi, tezroq eshiting.", "tts_text": "Bu juda uzun ogohlantirish gapi edi, tezroq eshiting."},
                {"id": "3", "speaker": "s0", "src": "I won't go for five days.", "uz": "Men besh kun davomida u yerga bormayman.", "tts_text": "Men besh kun davomida u yerga bormayman."},
            ]
        }
        targets = {l["id"]: {"id": l["id"]} for l in script["lines"]}
        budgets = {
            "1": {"max_cap_tts_s": 2.5},
            "2": {"max_cap_tts_s": 0.45},  # Tight budget -> triggers still_tight + needs_review!
            "3": {"max_cap_tts_s": 2.5},
        }
        rewritten = [
            {"id": "1", "uz": "Shu yerda kuting.", "tts_text": "Shu yerda kuting."},
            {"id": "2", "uz": "Juda uzun ogohlantirish, tez eshiting.", "tts_text": "Juda uzun ogohlantirish, tez eshiting."},
            {"id": "3", "uz": "Besh kun bormayman.", "tts_text": "Boraman."},
        ]
        changed, _log, val = server.apply_auto_shorten_results(script, rewritten, targets, budgets)
        safe_tts, held_review = server.select_safe_shorten_tts_ids(script, changed, val)
        self.assertEqual(safe_tts, ["1"])
        self.assertEqual(held_review, ["2"])
        self.assertNotIn("3", changed)
        self.assertNotIn("3", safe_tts)


class TestDynamicCrowdDucking(unittest.TestCase):
    def test_dynamic_crowd_ducking_protects_source_manual_pauses_and_ducks_shifted_dialog(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "02_asr").mkdir(parents=True)
            (work / "mix/elevenlabs").mkdir(parents=True)
            sr = 44100
            dur_s = 10.0
            n = int(dur_s * sr)

            # Diffuse crowd across [0.4..9.6s], plus strong source speech tone at [1.0..2.0s]
            voc = np.zeros((n, 2), dtype=np.float32)
            sc, ec = int(0.4 * sr), int(9.6 * sr)
            voc[sc:ec] = _make_diffuse_crowd(ec - sc, sr, seed=7, rms=0.05)
            src_tone = _make_tone(1.0, sr, 310.0, 0.35)
            voc[int(1.0 * sr) : int(2.0 * sr), 0] = src_tone
            voc[int(1.0 * sr) : int(2.0 * sr), 1] = src_tone

            # Low uncorrelated background music
            bg = _make_diffuse_crowd(n, sr, seed=99, rms=0.005)

            # Active rendered dialog at [4.0..5.2s] (SHIFTED away from orig_start=1.0..2.0!)
            dialog = np.zeros((n, 2), dtype=np.float32)
            dlg_tone = _make_tone(1.2, sr, 210.0, 0.16)
            dialog[int(4.0 * sr) : int(5.2 * sr), 0] = dlg_tone
            dialog[int(4.0 * sr) : int(5.2 * sr), 1] = dlg_tone

            # ASR words covering [1.0..2.0s] -> strict source speech block!
            asr = {
                "words": [
                    {"type": "word", "start": 1.00, "end": 1.45, "text": "Hello"},
                    {"type": "word", "start": 1.50, "end": 2.00, "text": "everyone"},
                ]
            }
            (work / "02_asr/scribe.json").write_text(json.dumps(asr), encoding="utf-8")

            # Manual edits: keep [0.45..0.85s] at +0 dB, mute [8.8..9.3s]
            edits = {
                "m1": {"start": 0.45, "end": 0.85, "gain_db": 0.0, "mute": False},
                "m2": {"start": 8.80, "end": 9.30, "mute": True},
            }
            (work / "reaction_edits.json").write_text(json.dumps(edits), encoding="utf-8")

            lines = [
                {"id": "1", "speaker": "s0", "start": 1.0, "end": 2.0, "orig_start": 1.0, "orig_end": 2.0, "src": "Hello everyone", "uz": "Salom hamma"},
            ]
            # Shifted fit.placed = [4.0, 5.2] (far from orig [1.0, 2.0]!)
            fit_lines = [
                {"id": "1", "speaker": "s0", "placed": [4.0, 5.2], "status": "sig'di", "tts_s": 1.2, "avail_s": 1.4},
            ]

            nv_on, rep_on = extract_layered_reactions(
                voc, bg, sr, lines, [], work,
                nonverbal_db=0.0, duck_under_dialog_db=-9.0,
                fit_lines=fit_lines, dialog=dialog, dialog_base_db=-20.0,
                dynamic_crowd_duck=True,
            )
            nv_off, rep_off = extract_layered_reactions(
                voc, bg, sr, lines, [], work,
                nonverbal_db=0.0, duck_under_dialog_db=-9.0,
                fit_lines=fit_lines, dialog=dialog, dialog_base_db=-20.0,
                dynamic_crowd_duck=False,
            )

            # 1) Source English speech [1.0..2.0s] is strictly blocked (<1e-5) in BOTH modes
            self.assertLess(float(np.max(np.abs(nv_on[int(1.0 * sr) : int(2.0 * sr)]))), 1e-5)
            self.assertLess(float(np.max(np.abs(nv_off[int(1.0 * sr) : int(2.0 * sr)]))), 1e-5)

            # 2) Manual keep [0.45..0.85s] is bit-identical and manual mute [8.8..9.3s] is strictly 0.0!
            np.testing.assert_allclose(
                nv_on[int(0.45 * sr) : int(0.85 * sr)],
                nv_off[int(0.45 * sr) : int(0.85 * sr)],
                atol=1e-7,
            )
            self.assertEqual(float(np.max(np.abs(nv_on[int(8.8 * sr) : int(9.3 * sr)]))), 0.0)

            # 3) Shifted dialog [4.2..5.0s] IS dynamically ducked without double-ducking or pumping
            def _rms_db(arr: np.ndarray) -> float:
                return 20.0 * math.log10(max(float(np.sqrt(np.mean(arr ** 2))), 1e-9))

            dlg_on_db = _rms_db(nv_on[int(4.2 * sr) : int(5.0 * sr)])
            dlg_pause_on_db = _rms_db(nv_on[int(6.8 * sr) : int(8.2 * sr)])
            dlg_pause_off_db = _rms_db(nv_off[int(6.8 * sr) : int(8.2 * sr)])
            # Crowd under dialog drops meaningfully vs pause ambience (~6..9 dB, never double-ducked >9.5 dB!)
            drop_db = dlg_pause_on_db - dlg_on_db
            self.assertGreaterEqual(drop_db, 4.0)
            self.assertLessEqual(drop_db, 9.6)

            # 4) Pure dialog pause [6.8..8.2s] preserves ambience (within 0.5 dB of un-ducked!)
            self.assertAlmostEqual(dlg_pause_on_db, dlg_pause_off_db, delta=0.5)

            # Smoothness / no pumping: adjacent 20ms frame ratio difference in [3.9..5.6s] is bounded
            hop = int(0.02 * sr)
            seg_on = nv_on[int(3.9 * sr) : int(5.6 * sr)]
            seg_base = voc[int(3.9 * sr) : int(5.6 * sr)]
            nf = len(seg_on) // hop
            gains_db = []
            for k in range(nf):
                r_on = float(np.sqrt(np.mean(seg_on[k * hop : (k + 1) * hop] ** 2)) + 1e-9)
                r_bs = float(np.sqrt(np.mean(seg_base[k * hop : (k + 1) * hop] ** 2)) + 1e-9)
                gains_db.append(20.0 * math.log10(r_on / r_bs))
            max_step_db = max(abs(gains_db[i + 1] - gains_db[i]) for i in range(len(gains_db) - 1))
            self.assertLess(max_step_db, 3.5)

            # 5) Report metadata + QA CROWD_OVER_DIALOG check
            crowd_on = [c for c in rep_on if c.get("kind") == "possible_crowd"]
            crowd_off = [c for c in rep_off if c.get("kind") == "possible_crowd"]
            self.assertTrue(any(c["decision"] == "ducked" and c["dynamic_duck"] for c in crowd_on))
            self.assertTrue(any(c["decision"] == "kept" and c.get("pause_preserved") for c in crowd_on))
            self.assertTrue(all(not c["dynamic_duck"] for c in crowd_off))

            # QA flags CROWD_OVER_DIALOG if a 'kept' window touches fit.placed, and 0 when dynamically ducked!
            (work / "mix/elevenlabs/fit.json").write_text(json.dumps({"lines": fit_lines}), encoding="utf-8")
            (work / "mix/elevenlabs/reactions_report.json").write_text(json.dumps({"candidates": rep_on}), encoding="utf-8")
            qa_on = run_director_qa(work, {"lines": lines}, engine="elevenlabs")
            self.assertEqual(qa_on["by_code"].get("CROWD_OVER_DIALOG", 0), 0)

            # Simulate legacy un-ducked 'kept' window touching placed [4.0, 5.2]
            legacy_rep = [{"start": 3.8, "end": 4.5, "kind": "possible_crowd", "decision": "kept", "gain_db": -4.0}]
            (work / "mix/elevenlabs/reactions_report.json").write_text(json.dumps({"candidates": legacy_rep}), encoding="utf-8")
            qa_leg = run_director_qa(work, {"lines": lines}, engine="elevenlabs")
            self.assertEqual(qa_leg["by_code"].get("CROWD_OVER_DIALOG", 0), 1)

    def test_silent_tail_not_overducked_while_active_speech_is_ducked(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "02_asr").mkdir(parents=True)
            (work / "mix/elevenlabs").mkdir(parents=True)
            sr = 44100
            dur_s = 7.0
            n = int(dur_s * sr)

            voc = np.zeros((n, 2), dtype=np.float32)
            sc, ec = int(0.4 * sr), int(6.6 * sr)
            voc[sc:ec] = _make_diffuse_crowd(ec - sc, sr, seed=19, rms=0.05)
            bg = _make_diffuse_crowd(n, sr, seed=29, rms=0.004)

            # Dialog placed [2.0..5.2], but ONLY [2.0..2.22] is active speech (-20 dB);
            # [2.25..5.2] is a quiet/silent tail (-55 dB, below dialog_base_db - 16 dB)!
            dialog = np.zeros((n, 2), dtype=np.float32)
            act_tone = _make_tone(0.22, sr, 240.0, 0.16)
            dialog[int(2.0 * sr) : int(2.0 * sr) + len(act_tone), 0] = act_tone
            dialog[int(2.0 * sr) : int(2.0 * sr) + len(act_tone), 1] = act_tone
            tail_s, tail_e = int(2.25 * sr), int(5.2 * sr)
            tail_tone = _make_tone((tail_e - tail_s) / sr, sr, 240.0, 0.0015)
            dialog[tail_s : tail_s + len(tail_tone), 0] = tail_tone
            dialog[tail_s : tail_s + len(tail_tone), 1] = tail_tone

            # Source speech ASR block at [0.5..0.9] only
            (work / "02_asr/scribe.json").write_text(
                json.dumps({"words": [{"type": "word", "start": 0.5, "end": 0.9, "text": "Hi"}]}),
                encoding="utf-8",
            )
            lines = [{"id": "1", "speaker": "s0", "start": 0.5, "end": 0.9, "orig_start": 0.5, "orig_end": 0.9, "src": "Hi", "uz": "Salom"}]
            fit_lines = [{"id": "1", "speaker": "s0", "placed": [2.0, 5.2], "status": "sig'di", "tts_s": 3.2, "avail_s": 3.4}]

            _nv, rep = extract_layered_reactions(
                voc, bg, sr, lines, [], work,
                nonverbal_db=0.0, duck_under_dialog_db=-9.0,
                fit_lines=fit_lines, dialog=dialog, dialog_base_db=-20.0,
                dynamic_crowd_duck=True,
            )
            crowd = [c for c in rep if c.get("kind") == "possible_crowd"]
            active_wins = [c for c in crowd if c["start"] <= 2.15 < c["end"]]
            silent_tail_wins = [c for c in crowd if c["start"] >= 3.0 and c["end"] <= 5.2]
            self.assertTrue(active_wins, "Expected crowd window over active speech")
            self.assertTrue(silent_tail_wins, "Expected crowd window over silent dialog tail")

            # Active speech window IS dynamically ducked
            self.assertEqual(active_wins[0]["decision"], "ducked")
            self.assertGreaterEqual(active_wins[0]["active_dialog_overlap_s"], 0.15)
            self.assertLessEqual(active_wins[0]["max_duck_db"], -3.0)

            # Silent tail window is NOT over-ducked!
            for stw in silent_tail_wins:
                self.assertEqual(stw["decision"], "kept")
                self.assertEqual(stw["active_dialog_overlap_s"], 0.0)
                self.assertGreater(stw["mean_duck_db"], -0.3)
                self.assertGreater(stw["max_duck_db"], -0.5)

            # QA reports 0 CROWD_OVER_DIALOG and records silent_tail_kept cleanly
            (work / "mix/elevenlabs/fit.json").write_text(json.dumps({"dialog_db": -20.0, "lines": fit_lines}), encoding="utf-8")
            (work / "mix/elevenlabs/reactions_report.json").write_text(json.dumps({"candidates": rep}), encoding="utf-8")
            sf.write(work / "mix/elevenlabs/dialog_stem.wav", dialog, sr)
            qa = run_director_qa(work, {"lines": lines}, engine="elevenlabs")
            self.assertEqual(qa["by_code"].get("CROWD_OVER_DIALOG", 0), 0)
            self.assertTrue(len(qa["crowd_ducking_summary"]["silent_tail_kept"]) >= 1)


class TestFarBackgroundLevelPreservation(unittest.TestCase):
    def test_compute_far_bg_attenuation_db_rules_and_strict_protections(self):
        # 1) Eligible distant quiet background line (no overlap): moderate preservation, strictly <= 3 dB
        att_bg = dub.compute_far_bg_attenuation_db(
            fx_mode="cinema_far", orig_rel=-11.0, base_rel=-6.0, eff_dynamics=0.62,
            is_whisper=False, is_shout=False, is_manual=False,
            is_foreground_speaker=False, has_loud_context=True, overlaps_loud_foreground=False,
        )
        self.assertLess(att_bg, -1.0)
        self.assertGreaterEqual(att_bg, -3.0)

        # 2) Eligible distant quiet background overlapping loud foreground: stronger, still strictly <= 3 dB
        att_ov = dub.compute_far_bg_attenuation_db(
            fx_mode="cinema_far", orig_rel=-11.3, base_rel=-6.0, eff_dynamics=0.62,
            is_whisper=False, is_shout=False, is_manual=False,
            is_foreground_speaker=False, has_loud_context=True, overlaps_loud_foreground=True,
        )
        self.assertLess(att_ov, att_bg)
        self.assertGreaterEqual(att_ov, -3.0)

        # 3) Very quiet distant line capped strictly at -3.0 dB
        att_cap = dub.compute_far_bg_attenuation_db(
            fx_mode="cinema_far", orig_rel=-22.0, base_rel=-6.0, eff_dynamics=0.62,
            is_whisper=False, is_shout=False, is_manual=False,
            is_foreground_speaker=False, has_loud_context=True, overlaps_loud_foreground=True,
        )
        self.assertEqual(att_cap, -3.0)

        # 4) Strict exclusions: close/room, foreground speaker, shout, whisper, manual, moderate orig_rel, solo quiet scene
        protected_cases = [
            dict(fx_mode="cinema_close", orig_rel=-12.0, is_whisper=False, is_shout=False, is_manual=False, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_room", orig_rel=-12.0, is_whisper=False, is_shout=False, is_manual=False, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-12.0, is_whisper=False, is_shout=False, is_manual=False, is_foreground_speaker=True, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-12.0, is_whisper=False, is_shout=True, is_manual=False, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-12.0, is_whisper=True, is_shout=False, is_manual=False, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-12.0, is_whisper=False, is_shout=False, is_manual=True, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-7.0, is_whisper=False, is_shout=False, is_manual=False, is_foreground_speaker=False, has_loud_context=True),
            dict(fx_mode="cinema_far", orig_rel=-14.0, is_whisper=False, is_shout=False, is_manual=False, is_foreground_speaker=False, has_loud_context=False),
        ]
        for kw in protected_cases:
            val = dub.compute_far_bg_attenuation_db(
                base_rel=-6.0, eff_dynamics=0.62, overlaps_loud_foreground=True, **kw
            )
            self.assertEqual(val, 0.0, f"Protected case must stay 0.0 dB: {kw}")

    def test_stage_mix_applies_bounded_far_bg_only_to_quiet_distant_background(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            work = tdp / "work"
            out_dir = tdp / "out"
            (work / "01_separate").mkdir(parents=True)
            (work / "tts/elevenlabs").mkdir(parents=True)
            sr = 44100
            dur_s = 16.5
            n = int(dur_s * sr)
            voc = np.zeros((n, 2), dtype=np.float32)
            bg = np.zeros((n, 2), dtype=np.float32)

            # Build vocals with foreground median (~-18 dB, 6 loud vs 5 quiet) vs very quiet distant (~-32 dB -> orig_rel ~ -14 dB)
            # Note: #4 [6.0..6.7] has clean quiet vocals, while its 1.3s TTS overlaps loud #5 [6.9..8.2] (just like real shifted overrun!)
            specs = [
                # id, spk, st, en, tts_d, fx, voc_amp, tags, extra_fields
                ("1", "s_lead", 0.5, 2.0, 1.4, "cinema_close", 0.25, "[casual]", {}),
                ("2", "s_lead", 2.5, 4.0, 1.4, "cinema_close", 0.25, "[casual]", {}),
                ("3", "s_lead", 4.5, 5.5, 0.9, "cinema_far",   0.05, "[casual]", {}),      # Lead speaker quiet far -> PROTECTED
                ("4", "s_bg",   6.0, 6.7, 1.3, "cinema_far",   0.05, "[calm]", {}),        # Distant quiet bg overlapping loud #5 -> ATTENUATED (<=3dB)
                ("5", "s_lead", 6.9, 8.2, 1.2, "cinema_room",  0.35, "[serious]", {}),     # Loud foreground speech
                ("6", "s_bg2",  8.6, 9.4, 0.8, "cinema_far",   0.05, "[whispers]", {}),    # Whisper -> PROTECTED
                ("7", "s_bg3", 10.0, 10.8, 0.8, "cinema_far",  0.05, "[calm]", {"manual_delivery_override": True}),  # Manual -> PROTECTED
                ("8", "s_bg4", 11.1, 11.8, 0.7, "cinema_far",  0.05, "[shouting]", {}),    # Shout -> PROTECTED
                ("9", "s_lead", 12.1, 13.0, 0.9, "cinema_close", 0.25, "[casual]", {}),
                ("10", "s_lead", 13.3, 14.2, 0.9, "cinema_close", 0.25, "[casual]", {}),
                ("11", "s_lead", 14.5, 15.4, 0.9, "cinema_close", 0.25, "[casual]", {}),
            ]
            lines = []
            manifest = {}
            voices = {"elevenlabs": {"model_id": "eleven_v4", "language_code": "uz"}}
            for lid, spk, st, en, tts_d, fx, amp, tags, extra in specs:
                d_s = en - st
                t_voc = _make_tone(d_s, sr, 240.0, amp)
                i0 = int(st * sr)
                voc[i0 : i0 + len(t_voc), 0] += t_voc
                voc[i0 : i0 + len(t_voc), 1] += t_voc
                wp = work / "tts/elevenlabs" / f"L{lid}.wav"
                sf.write(wp, _make_tone(tts_d, sr, 260.0 + int(lid) * 15, 0.22), sr)
                manifest[lid] = {"wav": str(wp), "voice_id": f"V_{spk}", "speed": 1.0, "hash": f"h{lid}"}
                voices["elevenlabs"][spk] = {"voice_id": f"V_{spk}"}
                lines.append({
                    "id": lid, "speaker": spk, "start": st, "end": en,
                    "orig_start": st, "orig_end": en, "max_end": en + 0.15,
                    "src": f"Line {lid}", "uz": f"Gap {lid}", "tts_text": f"Gap {lid}",
                    "fx": fx, "emotion": {"el_tags": tags}, **extra,
                })
            sf.write(work / "01_separate/vocals.wav", voc, sr)
            sf.write(work / "01_separate/no_vocals.wav", bg, sr)
            video = tdp / "src.mp4"
            _make_dummy_video(video, dur_s)

            script = {"meta": {"source": str(video), "duration": dur_s}, "lines": lines, "nonverbal": []}
            script_p = work / "script.json"
            voices_p = work / "voices.json"
            script_p.write_text(json.dumps(script), encoding="utf-8")
            voices_p.write_text(json.dumps(voices), encoding="utf-8")
            (work / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            args = types.SimpleNamespace(
                video=video, work=work, script=script_p, voices=voices_p,
                engine="elevenlabs", out_dir=out_dir, max_tempo=1.25,
                dialog_db=-20.0, match_orig_level=True, dialog_offset_db=1.5,
                mix_preset="balanced", dynamics=None, duck_db=2.0, lufs=-16.0,
                keep_nonverbal=False, auto_keep_reactions=False,
                dynamic_crowd_duck=True, studio_fx=True, nonverbal_db=0.0,
                allow_stale_audio=True,
            )
            dub.stage_mix(args)
            fit = json.loads((work / "mix/elevenlabs/fit.json").read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in fit["lines"]}

            # #4 (quiet distant bg overlapping loud foreground #5) gets extra preservation (-0.5..-3.0 dB)
            self.assertLess(by_id["4"]["far_bg_extra_db"], -0.5)
            self.assertGreaterEqual(by_id["4"]["far_bg_extra_db"], -3.0)
            self.assertLess(by_id["4"]["gain_rel_db"], -6.5)

            # #1, #2, #5, #9..#11 (close/room main), #3 (lead speaker), #6 (whisper), #7 (manual), #8 (shout) -> 0.0 dB extra!
            for pid in ("1", "2", "3", "5", "6", "7", "8", "9", "10", "11"):
                self.assertEqual(by_id[pid]["far_bg_extra_db"], 0.0, f"Protected line #{pid} must stay untouched")

            # QA does NOT raise false TOO_QUIET on controlled #4
            qa = run_director_qa(work, script, engine="elevenlabs")
            too_quiet_ids = [x["id"] for x in qa["issues"] if x["code"] == "TOO_QUIET"]
            self.assertNotIn("4", too_quiet_ids)


class TestCatchMeRevisionsArtifact(unittest.TestCase):
    def test_revisions_json_complete_consistent_and_passes_qa(self):
        rev_p = ROOT / "CATCH_ME_REVISIONS.json"
        self.assertTrue(rev_p.is_file())
        data = json.loads(rev_p.read_text(encoding="utf-8"))
        self.assertEqual(data["counts"]["sigmadi_total"], 18)
        self.assertEqual(data["counts"]["extra_translation_fixes"], 3)
        self.assertEqual(data["counts"]["dropped_lines"], 0)
        for grp in ("25-26", "51-53", "64-66"):
            self.assertIn(grp, data["groups"])

        revs = data["revisions"]
        ids = [str(r["id"]) for r in revs]
        self.assertEqual(len(ids), len(set(ids)))
        expected_ids = {
            "2", "5", "9", "13", "14", "15", "20", "21", "22", "23",
            "25", "30", "44", "49", "50", "51", "52", "64", "65", "66", "78",
        }
        self.assertEqual(set(ids), expected_ids)

        by_id = {str(r["id"]): r for r in revs}
        self.assertEqual(by_id["5"]["new_uz"], "Voy Xudoyim!")
        self.assertIn("o'rinbosar", by_id["9"]["new_uz"].lower())
        self.assertEqual(by_id["15"]["new_uz"], "Xohlamayman.")
        # #25-26: natural 'Men janob Abanyalman.' (not g'aliz 'Ismim janob')
        self.assertNotIn("ismim janob", by_id["25"]["new_uz"].lower())
        self.assertEqual(by_id["25"]["new_uz"], "Men janob")
        self.assertEqual(data["groups"]["25-26"]["fresh_asr_merged_preview"]["uz"], "Men janob Abanyalman.")
        # #30: write up = butun sinf ustidan shikoyat qilish
        self.assertIn("shikoyat", by_id["30"]["new_uz"].lower())
        # #44: preserves 'siz' register
        self.assertIn("o'qimayapsiz", by_id["44"]["new_uz"].lower())
        # #64-66: natural Uzbek address & content preserved
        self.assertEqual(by_id["64"]["new_uz"], "Devenport xonim,")
        l65 = by_id["65"]["new_uz"].lower()
        for kw in ("xat", "bugun", "beshinchi", "oltinchi", "dars"):
            self.assertIn(kw, l65)
        self.assertEqual(by_id["66"]["new_uz"], "Shifokorga boraman.")

        # Every single revision passes strict offline spelling/number/negation/contradiction/TTS QA cleanly!
        for r in revs:
            for field in ("id", "old_uz", "old_tts_text", "new_uz", "new_tts_text", "reason", "expected", "needs_review"):
                self.assertIn(field, r)
            issues = check_uz_spelling_and_style(r["new_uz"], r["new_tts_text"], src=r["src"])
            self.assertEqual(issues, [], f"Line #{r['id']} failed QA: {issues}")


if __name__ == "__main__":
    unittest.main()
