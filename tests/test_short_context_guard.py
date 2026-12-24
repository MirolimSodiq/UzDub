#!/usr/bin/env python3
"""Focused offline tests for short-response scene_editor guard and vocal content QA."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from delivery_engine import detect_missing_vocal_content
from scene_editor import (
    apply_scene_editor_chunk_results,
    build_scene_chunks,
    estimate_tts_duration_nnls,
    parse_scene_editor_response,
)
from translation_qa import evaluate_short_response_line


def _make_clear_fricative_word_wav(sr: int = 24000) -> np.ndarray:
    """Synthesizes a ~0.58s multi-syllable word with ~0.14s clear low-freq voicing
    and ~0.44s high-ZCR fricative/unvoiced consonants (like 'Kechirasiz.')."""
    rng = np.random.default_rng(42)

    def _fric(dur_s: float, amp: float = 0.06) -> np.ndarray:
        n = int(sr * dur_s)
        x = rng.standard_normal(n).astype(np.float32)
        # High-pass via first difference -> high ZCR frication, low overall breathiness vs strong vowels
        hp = np.diff(x, prepend=x[0])
        return (hp / (np.max(np.abs(hp)) + 1e-6)) * amp

    def _vowel(dur_s: float, f0: float = 180.0, amp: float = 0.35) -> np.ndarray:
        t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
        sig = (
            0.70 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        return (sig * amp).astype(np.float32)

    # 3 short voiced vowels totaling ~0.14s surrounded by fricatives totaling ~0.44s
    return np.concatenate([
        _fric(0.11),
        _vowel(0.05, 185.0),
        _fric(0.12),
        _vowel(0.05, 175.0),
        _fric(0.11),
        _vowel(0.04, 165.0),
        _fric(0.10),
    ])


def _make_breath_only_wav(sr: int = 24000, dur_s: float = 0.28) -> np.ndarray:
    """Synthesizes a genuine breath-only ('hhh') high-frequency unvoiced puff."""
    rng = np.random.default_rng(7)
    n = int(sr * dur_s)
    x = rng.standard_normal(n).astype(np.float32)
    hp = np.diff(x, prepend=x[0])
    win = np.hanning(n).astype(np.float32)
    return (hp / (np.max(np.abs(hp)) + 1e-6)) * 0.18 * win


class ShortContextGuardTests(unittest.TestCase):
    def test_addressed_ha_upgraded_to_labbay_when_fits_with_preshift(self) -> None:
        lines = [
            {"id": "10", "speaker": "spkA", "start": 1.60, "end": 2.12, "text": "Excuse me."},
            {"id": "11", "speaker": "spkB", "start": 2.52, "end": 2.84, "text": "Oh, yeah?"},
            {"id": "12", "speaker": "spkA", "start": 3.04, "end": 4.00, "text": "Is this seat taken?"},
        ]
        chunks = build_scene_chunks(lines)
        self.assertEqual(len(chunks), 1)
        raw_resp = {
            "lines": [
                {"id": "10", "uz": "Kechirasiz.", "tts_text": "Kechirasiz.", "el_tags": "[casual]"},
                {"id": "11", "uz": "Ha?", "tts_text": "Ha?", "el_tags": "[curious]"},
                {"id": "12", "uz": "Bu joy bandmi?", "tts_text": "Bu joy bandmi?", "el_tags": "[casual]"},
            ]
        }
        parsed = parse_scene_editor_response(raw_resp, chunks[0]["editable_ids"])
        out = apply_scene_editor_chunk_results(chunks[0], parsed)
        rec = out["decisions"]["11"]["selected"]

        self.assertEqual(rec["uz"], "Labbay?")
        self.assertEqual(rec["tts_text"], "Labbay?")
        self.assertEqual(rec["el_tags"], "[casual]")
        expected_est = round(estimate_tts_duration_nnls("Labbay?", el_tags="[casual]"), 4)
        self.assertAlmostEqual(rec["estimated_sec_nnls"], expected_est, places=4)
        self.assertTrue(rec["short_response_guard"]["applied"])
        self.assertEqual(rec["short_response_guard"]["from_uz"], "Ha?")

    def test_too_tight_for_labbay_leaves_review_without_implying_fit(self) -> None:
        lines = [
            {"id": "1", "speaker": "spkA", "start": 2.00, "end": 2.48, "text": "Excuse me."},
            {"id": "2", "speaker": "spkB", "start": 2.52, "end": 2.70, "text": "Oh, yeah?"},
            {"id": "3", "speaker": "spkA", "start": 2.80, "end": 3.50, "text": "Wait a second."},
        ]
        chunks = build_scene_chunks(lines)
        raw_resp = {
            "lines": [
                {"id": "1", "uz": "Kechirasiz.", "tts_text": "Kechirasiz.", "el_tags": "[casual]"},
                {"id": "2", "uz": "Ha?", "tts_text": "Ha?", "el_tags": "[curious]"},
                {"id": "3", "uz": "Bir soniya.", "tts_text": "Bir soniya.", "el_tags": "[casual]"},
            ]
        }
        parsed = parse_scene_editor_response(raw_resp, chunks[0]["editable_ids"])
        out = apply_scene_editor_chunk_results(chunks[0], parsed)
        dec = out["decisions"]["2"]
        rec = dec["selected"]

        self.assertEqual(rec["uz"], "Ha?")
        self.assertTrue(dec["needs_review"])
        self.assertFalse(rec["short_response_guard"]["applied"])
        self.assertEqual(rec["short_response_guard"]["reason"], "too_tight_for_labbay")

        # translation_qa itself should not suggest Labbay? when slot & cap are too tight
        qa = evaluate_short_response_line(
            {"id": "2", "speaker": "spkB", "start": 2.52, "end": 2.70, "text": "Oh, yeah?", "uz": "Ha?", "el_tags": "[curious]"},
            prev_line={"id": "1", "speaker": "spkA", "start": 2.00, "end": 2.48, "text": "Excuse me."},
            avail_s=0.22,
            max_cap_tts_s=0.30,
        )
        self.assertIsNone(qa["suggested_uz"])

    def test_cross_chunk_prev_context_and_no_cross_scene_cut(self) -> None:
        # Same scene across prev_context boundary -> upgrades
        chunk_same = {
            "chunk_id": "scene_001_p2",
            "scene_id": "scene_001",
            "editable_ids": ["20"],
            "editable_lines": [
                {"id": "20", "scene_id": "scene_001", "speaker": "spkB", "start": 2.52, "end": 2.84, "text": "Oh, yeah?"},
            ],
            "prev_context": [
                {"id": "19", "scene_id": "scene_001", "speaker": "spkA", "start": 1.60, "end": 2.12, "text": "Excuse me."},
            ],
            "next_context": [],
            "budgets": {
                "20": {
                    "id": "20", "start": 2.52, "end": 2.84, "safe_window_s": 0.46,
                    "pre_shift_avail_s": 0.25, "natural_budget_s": 0.50, "max_budget_s": 0.888,
                    "next_diff_protected_limit": 2.98, "intentional_source_overlap": False,
                }
            },
        }
        parsed = parse_scene_editor_response(
            {"lines": [{"id": "20", "uz": "Ha?", "tts_text": "Ha?", "el_tags": "[curious]"}]},
            ["20"],
        )
        out_same = apply_scene_editor_chunk_results(chunk_same, parsed)
        self.assertEqual(out_same["decisions"]["20"]["selected"]["uz"], "Labbay?")

        # Explicit scene cut between prev_context (scene_001) and line (scene_002) -> must NOT upgrade
        chunk_cut = {**chunk_same, "scene_id": "scene_002"}
        chunk_cut["editable_lines"] = [
            {"id": "20", "scene_id": "scene_002", "speaker": "spkB", "start": 2.52, "end": 2.84, "text": "Oh, yeah?"},
        ]
        out_cut = apply_scene_editor_chunk_results(chunk_cut, parsed)
        self.assertEqual(out_cut["decisions"]["20"]["selected"]["uz"], "Ha?")

    def test_does_not_convert_non_summons_or_protected_lines(self) -> None:
        lines = [
            {"id": "1", "speaker": "spkA", "start": 1.0, "end": 1.5, "text": "Did you see him?"},
            {"id": "2", "speaker": "spkB", "start": 1.8, "end": 2.2, "text": "Yes."},
            {"id": "3", "speaker": "spkA", "start": 2.5, "end": 3.0, "text": "Excuse me."},
            {"id": "4", "speaker": "spkB", "start": 3.3, "end": 3.7, "text": "No."},
            {"id": "5", "speaker": "spkA", "start": 4.0, "end": 4.5, "text": "Excuse me."},
            {"id": "6", "speaker": "spkB", "start": 4.8, "end": 5.2, "text": "Oh, yeah?", "locked": True, "uz": "Ha?"},
        ]
        chunks = build_scene_chunks(lines)
        raw_resp = {
            "lines": [
                {"id": "1", "uz": "Uni ko'rdingmi?", "tts_text": "Uni ko'rdingmi?"},
                {"id": "2", "uz": "Ha.", "tts_text": "Ha."},
                {"id": "3", "uz": "Kechirasiz.", "tts_text": "Kechirasiz."},
                {"id": "4", "uz": "Yo'q.", "tts_text": "Yo'q."},
                {"id": "5", "uz": "Kechirasiz.", "tts_text": "Kechirasiz."},
                {"id": "6", "uz": "Ha?", "tts_text": "Ha?", "el_tags": "[curious]"},
            ]
        }
        parsed = parse_scene_editor_response(raw_resp, chunks[0]["editable_ids"])
        out = apply_scene_editor_chunk_results(chunks[0], parsed)
        self.assertEqual(out["decisions"]["2"]["selected"]["uz"], "Ha.")
        self.assertEqual(out["decisions"]["4"]["selected"]["uz"], "Yo'q.")
        self.assertEqual(out["decisions"]["6"]["status"], "protected")
        self.assertEqual(out["decisions"]["6"]["selected"]["uz"], "Ha?")


class VocalContentDetectionTests(unittest.TestCase):
    def test_clear_multisyllable_fricative_word_not_flagged_as_breath_only(self) -> None:
        sr = 24000
        y = _make_clear_fricative_word_wav(sr)
        res = detect_missing_vocal_content(y, sr, expected_text="Kechirasiz.", delivery_style="normal")
        self.assertTrue(res["ok"], f"Unexpected failure: {res}")
        self.assertIsNone(res["code"])

    def test_genuine_breath_only_reply_still_flagged(self) -> None:
        sr = 24000
        y = _make_breath_only_wav(sr)
        res = detect_missing_vocal_content(y, sr, expected_text="Ha?", delivery_style="normal")
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "BREATH_ONLY_REPLY")

    def test_silent_audio_still_flagged(self) -> None:
        sr = 24000
        y = np.zeros(int(sr * 0.30), dtype=np.float32)
        res = detect_missing_vocal_content(y, sr, expected_text="Ha?", delivery_style="normal")
        self.assertFalse(res["ok"])
        self.assertEqual(res["code"], "SILENT_OR_EMPTY")


if __name__ == "__main__":
    unittest.main()
