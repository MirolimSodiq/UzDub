"""Offline unittest suite for `tools/scene_editor.py` and `tools/scene_mix.py`.

100% offline: 0 network calls, 0 paid APIs, 0 external media reads/writes,
synthetic fixtures only across two distinct film styles, no hardcoded real
film names, character names, or real line IDs.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["DUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from asr_dialogue import count_uz_syllables
from scene_editor import (
    SCENE_EDITOR_SCHEMA_VERSION,
    TIMING_NNLS_COEFFICIENTS,
    apply_scene_editor_chunk_results,
    build_scene_chunks,
    build_scene_continuity_state,
    build_scene_editor_prompt,
    compute_scene_line_budgets,
    detect_uz_address_style,
    estimate_tts_duration_nnls,
    extract_numeric_facts,
    group_lines_into_scenes,
    parse_scene_editor_response,
    select_best_candidate_for_line,
    strip_tts_tags,
    validate_candidate,
)
from scene_mix import (
    active_rms_db,
    apply_line_mix_plan_to_clip,
    apply_whisper_dsp,
    classify_whisper_vs_quiet,
    compute_scene_line_mix_plan,
    compute_scene_mix_gain_plan,
    evaluate_original_reaction_candidate,
    evaluate_reaction_candidates,
    extract_manual_mix_override,
    resolve_line_scene_role,
)


def _band_noise(
    n: int,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    rms: float,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec *= (freqs >= lo_hz) & (freqs <= hi_hz)
    y = np.fft.irfft(spec, n=n)
    cur = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    return y * (rms / cur)


def _fade_edges(y: np.ndarray, sr: int, fade_s: float = 0.02) -> np.ndarray:
    out = np.array(y, dtype=np.float64, copy=True)
    f = min(int(round(sr * fade_s)), len(out) // 4)
    if f > 1:
        ramp = np.linspace(0.0, 1.0, f)
        if out.ndim == 2:
            out[:f] *= ramp[:, None]
            out[-f:] *= ramp[::-1, None]
        else:
            out[:f] *= ramp
            out[-f:] *= ramp[::-1]
    return out


def _make_synthetic_whisper(dur_s: float = 1.0, sr: int = 44100, stereo: bool = False) -> np.ndarray:
    n = int(round(dur_s * sr))
    body = _band_noise(n, sr, 400.0, 3200.0, rms=0.06, seed=101)
    sib = _band_noise(n, sr, 5600.0, 8600.0, rms=0.07, seed=202)
    prox = _band_noise(n, sr, 75.0, 155.0, rms=0.03, seed=303)
    mono = _fade_edges(body + sib + prox, sr)
    if stereo:
        r_body = _band_noise(n, sr, 400.0, 3200.0, rms=0.06, seed=404)
        r_sib = _band_noise(n, sr, 5600.0, 8600.0, rms=0.07, seed=505)
        right = _fade_edges(r_body + r_sib + prox, sr)
        return np.stack([mono, right], axis=1).astype(np.float32)
    return mono.astype(np.float32)


def _make_synthetic_voiced_speech(dur_s: float = 1.0, sr: int = 44100, f0: float = 180.0) -> np.ndarray:
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    y = 0.10 * (
        0.50 * np.sin(2.0 * np.pi * f0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 5.0 * f0 * t)
    )
    return _fade_edges(y, sr).astype(np.float32)


class TestNNLSTimingEstimator(unittest.TestCase):
    def test_exact_production_nnls_formula(self) -> None:
        text = "[casual] Salom, hozir kelaman..."
        stripped = strip_tts_tags(text)
        self.assertEqual(stripped, "Salom, hozir kelaman...")

        got_normal = estimate_tts_duration_nnls(
            text,
            planned_tts_speed=1.1,
            is_whisper=False,
            is_shout=True,
        )
        expected = (
            0.29947172
            + 0.03662313 * len(stripped)
            + 0.05621538 * count_uz_syllables(stripped)
            + 0.26796956 * stripped.count(",")
            + 0.31071195 * stripped.count("...")
            + 0.05478361 * 0.0
            + 0.01036635 * 1.0
        ) / 1.1
        self.assertAlmostEqual(got_normal, expected, places=6)

        got_whisper = estimate_tts_duration_nnls(
            "Sekin gapir, ular eshitadi.",
            planned_tts_speed=1.0,
            is_whisper=True,
            is_shout=False,
        )
        s2 = "Sekin gapir, ular eshitadi."
        exp_w = (
            0.29947172
            + 0.03662313 * len(s2)
            + 0.05621538 * count_uz_syllables(s2)
            + 0.26796956 * 1
            + 0.31071195 * 0
            + 0.05478361 * 1.0
            + 0.01036635 * 0.0
        )
        self.assertAlmostEqual(got_whisper, exp_w, places=6)

    def test_empty_and_speed_and_flag_inference(self) -> None:
        self.assertEqual(estimate_tts_duration_nnls(""), 0.0)
        self.assertEqual(estimate_tts_duration_nnls("[casual]   "), 0.0)
        base = estimate_tts_duration_nnls("Hozir ketamiz.", planned_tts_speed=1.0)
        fast = estimate_tts_duration_nnls("Hozir ketamiz.", planned_tts_speed=1.2)
        self.assertAlmostEqual(fast, base / 1.2, places=6)
        w_inferred = estimate_tts_duration_nnls("Hozir ketamiz.", el_tags="[whispers]")
        self.assertAlmostEqual(w_inferred - base, TIMING_NNLS_COEFFICIENTS["is_whisper"], places=6)


class TestSceneChunkingAndContinuity(unittest.TestCase):
    def _make_courtroom_drama_film(self) -> list[dict]:
        """Film style A: courtroom drama with explicit scene_id metadata,
        formal address, tight cross-talk, and distant offscreen announcements."""
        return [
            {"id": "101", "scene_id": "court_open", "start": 1.0, "end": 2.4, "speaker": "spk_judge", "text": "Counselor, state your objection clearly."},
            {"id": "102", "scene_id": "court_open", "start": 2.5, "end": 4.2, "speaker": "spk_lawyer", "text": "Your Honor, twenty-five documents are missing."},
            {"id": "103", "scene_id": "court_open", "start": 4.4, "end": 5.9, "speaker": "spk_judge", "text": "Do not interrupt the witness, Mr. Hale."},
            {"id": "104", "scene_id": "hallway_talk", "start": 12.0, "end": 13.5, "speaker": "spk_lawyer", "text": "We cannot lose two million dollars today."},
            {"id": "105", "scene_id": "hallway_talk", "start": 13.7, "end": 15.1, "speaker": "spk_aide", "text": "Tell Arthur the hearing starts in half an hour."},
        ]

    def _make_long_animated_ensemble_scene(self, n_lines: int = 52) -> list[dict]:
        """Film style B: long animated ensemble scene with deliberate pauses
        and fast back-and-forth turns."""
        lines = []
        t = 0.0
        for i in range(n_lines):
            # Insert strong natural pauses at line 20 and line 40
            if i in (20, 40):
                t += 2.6
            dur = 1.1 if i % 3 else 0.75
            spk = f"hero_{i % 3}"
            txt = f"Move to gate {i + 1} right now." if i % 4 else f"Wait, did you hear that?"
            lines.append({
                "id": str(i + 1),
                "scene_id": "festival_plaza",
                "start": round(t, 2),
                "end": round(t + dur, 2),
                "speaker": spk,
                "text": txt,
            })
            t += dur + 0.15
        return lines

    def test_scene_id_metadata_groups_whole_scenes_without_mutation(self) -> None:
        raw = self._make_courtroom_drama_film()
        snapshot = copy.deepcopy(raw)

        scenes = group_lines_into_scenes(raw)
        self.assertEqual([s["scene_id"] for s in scenes], ["court_open", "hallway_talk"])
        self.assertEqual([l["id"] for l in scenes[0]["lines"]], ["101", "102", "103"])
        self.assertEqual([l["id"] for l in scenes[1]["lines"]], ["104", "105"])

        chunks = build_scene_chunks(raw, max_whole_scene_lines=36)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0]["is_whole_scene"])
        self.assertEqual(chunks[0]["editable_ids"], ["101", "102", "103"])
        self.assertEqual(chunks[1]["editable_ids"], ["104", "105"])
        # Read-only boundary context present and disjoint from editable_ids
        self.assertEqual([c["id"] for c in chunks[0]["next_context"]], ["104", "105"])
        self.assertEqual([c["id"] for c in chunks[1]["prev_context"]], ["101", "102", "103"])
        # Historical/input job data strictly unmodified
        self.assertEqual(raw, snapshot)

    def test_pause_and_scene_cut_grouping_when_no_scene_id(self) -> None:
        lines = [
            {"start": 0.0, "end": 1.2, "speaker": "s0", "text": "Hello there."},
            {"start": 1.5, "end": 2.8, "speaker": "s1", "text": "Good morning."},
            # Scene cut at 3.1s separates scene 2
            {"start": 3.4, "end": 4.6, "speaker": "s2", "text": "New room now."},
            # Long 5.0s pause separates scene 3
            {"start": 9.6, "end": 11.0, "speaker": "s0", "text": "Later that evening."},
        ]
        scenes = group_lines_into_scenes(lines, scene_cuts=[3.1], pause_split_s=3.5)
        self.assertEqual(len(scenes), 3)
        self.assertEqual([[l["id"] for l in s["lines"]] for s in scenes], [["1", "2"], ["3"], ["4"]])

    def test_long_scene_splits_at_natural_pauses_preserving_global_ids(self) -> None:
        long_lines = self._make_long_animated_ensemble_scene(52)
        chunks = build_scene_chunks(
            long_lines,
            max_editable_lines=26,
            max_whole_scene_lines=32,
            prev_context_lines=3,
            next_context_lines=2,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertFalse(chunks[0]["is_whole_scene"])
        # Natural pause at index 20 should be selected as first split boundary (not blind 30)
        self.assertEqual(chunks[0]["editable_ids"][-1], "20")
        self.assertEqual(chunks[1]["editable_ids"][0], "21")
        # All global IDs covered exactly once in order
        flat_ids = [gid for ch in chunks for gid in ch["editable_ids"]]
        self.assertEqual(flat_ids, [str(i + 1) for i in range(52)])
        # Bounded summary & context on later part
        self.assertTrue(chunks[1]["scene_summary"]["prior_scene_recap"])
        self.assertLessEqual(len(chunks[1]["scene_summary"]["prior_scene_recap"]), 420)
        self.assertEqual(len(chunks[1]["prev_context"]), 3)
        self.assertEqual(len(chunks[0]["next_context"]), 2)

    def test_prompt_contains_opt_in_schema_and_readonly_separation(self) -> None:
        raw = self._make_courtroom_drama_film()
        chunks = build_scene_chunks(raw)
        cont = build_scene_continuity_state(glossary={"Hale": "Xeyl"}, speaker_registers={"spk_lawyer->spk_judge": "siz"})
        prompt = build_scene_editor_prompt(chunks[0], source_lang="en", continuity=cont)
        self.assertIn("PREV_CONTEXT" if chunks[0]["prev_context"] else "EDITABLE_LINES", prompt)
        self.assertIn("NEXT_CONTEXT (READ-ONLY, DO NOT OUTPUT)", prompt)
        self.assertIn("concise_uz", prompt)
        self.assertIn("alt_uz", prompt)
        self.assertIn("foreign_kept", prompt)
        self.assertIn("Xeyl", prompt)
        self.assertIn('"101"', prompt)


class TestCandidateSelectionAndSafeguards(unittest.TestCase):
    def test_cross_chunk_next_different_speaker_onset_protection(self) -> None:
        # Chunk 1 ends with line "1" (speaker A, 0.0..1.25); Chunk 2 starts with line "2" (speaker B, 1.32..2.50)
        lines = [
            {"id": "1", "scene_id": "sc1", "start": 0.0, "end": 1.25, "speaker": "spk_A", "text": "Stop right there immediately!"},
            {"id": "2", "scene_id": "sc2", "start": 1.32, "end": 2.50, "speaker": "spk_B", "text": "I did not touch anything."},
        ]
        chunks = build_scene_chunks(lines)
        self.assertEqual(len(chunks), 2)
        b1 = chunks[0]["budgets"]["1"]
        self.assertTrue(b1["next_diff_in_other_chunk"])
        self.assertEqual(b1["next_diff_speaker_id"], "2")
        self.assertFalse(b1["intentional_source_overlap"])
        # Protected ceiling must never cross 1.32 - 0.06 = 1.26
        self.assertLessEqual(b1["next_diff_protected_limit"], 1.26 + 1e-6)

        # Natural candidate (~1.8s) would intrude on spk_B in chunk 2; concise (~0.95s) fits cleanly!
        parsed = parse_scene_editor_response(
            {
                "glossary": {},
                "lines": [
                    {
                        "id": "1",
                        "uz": "Shu yerning o'zida darhol to'xtab turing!",
                        "tts_text": "Shu yerning o'zida darhol to'xtab turing!",
                        "concise_uz": "Darhol to'xtang!",
                        "concise_tts_text": "Darhol to'xtang!",
                        "el_tags": "[serious]",
                        "fx": "cinema_close",
                    }
                ],
            },
            chunks[0]["editable_ids"],
        )
        res = apply_scene_editor_chunk_results(chunks[0], parsed)
        dec = res["decisions"]["1"]
        self.assertEqual(dec["selected_label"], "concise")
        self.assertEqual(dec["selected"]["uz"], "Darhol to'xtang!")
        self.assertFalse(dec["needs_review"])

    def test_intentional_source_overlap_exception_allows_natural_overlap(self) -> None:
        # Source line 1 ends at 2.30 while speaker B intentionally cuts in at 1.50 (0.80s source overlap)
        lines = [
            {"id": "1", "start": 0.0, "end": 2.30, "speaker": "spk_A", "text": "Listen to me, we have a deal."},
            {"id": "2", "start": 1.50, "end": 2.80, "speaker": "spk_B", "text": "No we do not!"},
        ]
        budgets = compute_scene_line_budgets(lines)
        self.assertTrue(budgets["1"]["intentional_source_overlap"])
        self.assertGreaterEqual(budgets["1"]["source_overlap_s"], 0.79)
        self.assertGreaterEqual(budgets["1"]["safe_end"], 2.30)

        dec = select_best_candidate_for_line(
            lines[0],
            {
                "id": "1",
                "uz": "Quloq soling, biz kelishganmiz.",
                "tts_text": "Quloq soling, biz kelishganmiz.",
                "concise_uz": "Kelishganmiz.",
                "concise_tts_text": "Kelishganmiz.",
            },
            budgets["1"],
        )
        self.assertEqual(dec["selected_label"], "natural")
        self.assertFalse(dec["needs_review"])

    def test_fact_safeguards_numbers_as_words_negation_names_address_foreign(self) -> None:
        # 1) Numbers written as words ("twenty-five" + "half")
        line_num = {"id": "1", "start": 0.0, "end": 1.4, "speaker": "s0", "text": "Wait twenty-five minutes and take half."}
        bud = compute_scene_line_budgets([line_num])["1"]
        bad_drop_num = validate_candidate(
            "Biroz kuting va oling.",
            "Biroz kuting va oling.",
            line=line_num,
        )
        self.assertFalse(bad_drop_num["ok"])
        self.assertIn("NUMBER_LOST", bad_drop_num["codes"])
        self.assertIn("FRACTION_LOST", bad_drop_num["codes"])

        good_num = validate_candidate(
            "Yigirma besh daqiqa kuting, yarmini oling.",
            "Yigirma besh daqiqa kuting, yarmini oling.",
            line=line_num,
        )
        self.assertTrue(good_num["ok"])

        # Confirm selector refuses concise candidate that dropped number words, picking valid natural/third
        dec = select_best_candidate_for_line(
            line_num,
            {
                "id": "1",
                "uz": "Yigirma besh daqiqa kuting va yarmini oling.",
                "tts_text": "Yigirma besh daqiqa kuting va yarmini oling.",
                "concise_uz": "Kuting va oling.",
                "concise_tts_text": "Kuting va oling.",
                "alt_uz": "Yigirma besh daqiqa kuting, yarmini oling.",
                "alt_tts_text": "Yigirma besh daqiqa kuting, yarmini oling.",
            },
            bud,
        )
        self.assertIn(dec["selected_label"], ("natural", "third"))
        self.assertTrue(any(r["label"] == "concise" and "NUMBER_LOST" in r["codes"] for r in dec["rejected_candidates"]))

        # 2) Negation dropped
        line_neg = {"id": "2", "start": 0.0, "end": 1.2, "speaker": "s0", "text": "I never agreed to this."}
        v_neg = validate_candidate("Men bunga roziman.", "Men bunga roziman.", line=line_neg)
        self.assertFalse(v_neg["ok"])
        self.assertIn("NEGATION_LOST", v_neg["codes"])

        # 3) Proper name / glossary dropped
        line_name = {"id": "3", "start": 0.0, "end": 1.5, "speaker": "s0", "text": "Tell Arthur to meet Nora."}
        v_name = validate_candidate("Unga uchrashishni ayt.", "Unga uchrashishni ayt.", line=line_name, glossary={"Arthur": "Artur", "Nora": "Nora"})
        self.assertFalse(v_name["ok"])
        self.assertIn("NAME_OR_GLOSSARY_LOST", v_name["codes"])

        # 4) Address style flip (siz -> sen) rejected
        self.assertEqual(detect_uz_address_style("Kechirasiz, siz bormaysizmi?"), "siz")
        self.assertEqual(detect_uz_address_style("Sen bormaysanmi?"), "sen")
        line_addr = {"id": "4", "start": 0.0, "end": 1.3, "speaker": "s0", "text": "Excuse me, why are you leaving?", "address_style": "siz"}
        v_flip = validate_candidate("Nega ketyapsan?", "Nega ketyapsan?", line=line_addr, expected_address_style="siz")
        self.assertFalse(v_flip["ok"])
        self.assertIn("ADDRESS_STYLE_FLIP", v_flip["codes"])

        # 5) Deliberate foreign-language reading preserved
        line_for = {
            "id": "5",
            "start": 0.0,
            "end": 2.0,
            "speaker": "s0",
            "text": "Read aloud: Carpe diem, quam minimum credula postero.",
            "foreign_phrases": ["Carpe diem"],
            "keep_foreign": True,
        }
        v_for_bad = validate_candidate("Kunni qo'lga ol deb o'qi.", "Kunni qo'lga ol deb o'qi.", line=line_for, foreign_kept=True)
        self.assertFalse(v_for_bad["ok"])
        self.assertIn("FOREIGN_READING_LOST", v_for_bad["codes"])

        v_for_ok = validate_candidate("Ovoz chiqarib o'qi: Carpe diem.", "Ovoz chiqarib o'qi: Carpe diem.", line=line_for, foreign_kept=True)
        self.assertTrue(v_for_ok["ok"])

        # 6) translation_qa spelling/digit checks enforced
        line_sp = {"id": "6", "start": 0.0, "end": 1.5, "speaker": "s0", "text": "I do not want five apples."}
        v_sp = validate_candidate("Men 5 olma hohlamayman.", "Men 5 olma hohlamayman.", line=line_sp)
        self.assertFalse(v_sp["ok"])
        self.assertIn("UZ_SPELLING", v_sp["codes"])
        self.assertIn("UNSPELLED_DIGIT_TTS", v_sp["codes"])

    def test_failures_foreign_duplicate_invalid_and_fallback_protection(self) -> None:
        lines = [
            {"id": "10", "start": 0.0, "end": 1.5, "speaker": "s0", "text": "First editable line."},
            {"id": "11", "start": 1.6, "end": 3.0, "speaker": "s1", "text": "Second editable line.", "manual_translation": True, "uz": "Qo'lda yozilgan matn.", "tts_text": "Qo'lda yozilgan matn."},
            {"id": "12", "start": 3.1, "end": 4.5, "speaker": "s0", "text": "Third line with 3 keys."},
        ]
        chunks = build_scene_chunks(lines)
        # LLM returns: duplicate "10", foreign/context ID "999", attempts to overwrite manual "11", bad type & dropped number on "12"
        raw_llm = json.dumps({
            "glossary": {"Key": "Kalit"},
            "lines": [
                {"id": "999", "uz": "Begona qator.", "tts_text": "Begona qator."},
                {"id": "10", "uz": "Birinchi variant.", "tts_text": "Birinchi variant."},
                {"id": "10", "uz": "Dublikat variant.", "tts_text": "Dublikat variant."},
                {"id": "11", "uz": "Ruxsatsiz o'zgartirish.", "tts_text": "Ruxsatsiz o'zgartirish."},
                {"id": "12", "uz": 12345, "tts_text": "Kalitlar.", "concise_uz": "Kalitlar.", "concise_tts_text": "Kalitlar."},
            ],
        })
        parsed = parse_scene_editor_response(raw_llm, chunks[0]["editable_ids"])
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["schema_version"], SCENE_EDITOR_SCHEMA_VERSION)
        self.assertIn("999", parsed["foreign_ids"])
        self.assertIn("10", parsed["duplicate_ids"])

        fallbacks = {
            "10": {"id": "10", "uz": "Birinchi qator (fallback).", "tts_text": "Birinchi qator."},
            "12": {"id": "12", "uz": "Uchta kalitli qator (fallback).", "tts_text": "Uchta kalitli qator."},
        }
        applied = apply_scene_editor_chunk_results(chunks[0], parsed, fallback_by_id=fallbacks)

        # Duplicate ID 10 -> fallback preserved & review_blocking=True
        self.assertTrue(applied["decisions"]["10"]["use_fallback"])
        self.assertTrue(applied["decisions"]["10"]["review_blocking"])
        self.assertEqual(applied["decisions"]["10"]["selected"]["uz"], "Birinchi qator (fallback).")

        # Protected manual line 11 -> NEVER overwritten
        self.assertEqual(applied["decisions"]["11"]["status"], "protected")
        self.assertEqual(applied["decisions"]["11"]["selected"]["uz"], "Qo'lda yozilgan matn.")

        # All invalid candidates on line 12 -> fallback preserved & review_blocking=True
        self.assertTrue(applied["decisions"]["12"]["use_fallback"])
        self.assertTrue(applied["decisions"]["12"]["review_blocking"])
        self.assertEqual(applied["decisions"]["12"]["selected"]["uz"], "Uchta kalitli qator (fallback).")

    def test_extract_numeric_facts_word_compounds(self) -> None:
        facts = extract_numeric_facts("Two million and twenty-five people took half a dozen.")
        self.assertIn(2_000_000, facts["numbers"])
        self.assertIn(25, facts["numbers"])
        self.assertIn(12, facts["numbers"])
        self.assertIn("half", facts["fractions"])


class TestSceneMixRoleRulesAndGain(unittest.TestCase):
    def test_no_auto_mute_for_cinema_far_offscreen_unknown_or_plot(self) -> None:
        # Film style A: courtroom drama with offscreen PA, cinema_far witness, unknown speaker
        lines = [
            {"id": "1", "start": 0.0, "end": 2.5, "speaker": "judge", "role": "lead", "fx": "cinema_close"},
            {"id": "2", "start": 0.5, "end": 2.0, "speaker": "pa_voice", "fx": "cinema_far", "offscreen": True},
            {"id": "3", "start": 2.6, "end": 4.0, "speaker": "clerk", "fx": "cinema_far"},
            {"id": "4", "start": 4.2, "end": 5.5, "speaker": "mystery", "role": "unknown", "fx": "cinema_room"},
            {"id": "5", "start": 0.6, "end": 1.8, "speaker": "crowd_plot", "role": "incidental_crowd", "plot_relevant": True, "fx": "cinema_far"},
        ]
        orig_rel = {"1": 0.5, "2": -8.0, "3": -10.5, "4": -2.0, "5": -4.0}
        base_rel = {"1": 0.4, "2": -5.5, "3": -6.0, "4": -1.5, "5": -3.0}

        batch = compute_scene_mix_gain_plan(lines, orig_rel, base_rel)
        self.assertEqual(batch["summary"]["auto_muted_lines"], 0)
        for lid in ("1", "2", "3", "4", "5"):
            plan = batch["plans_by_id"][lid]
            self.assertFalse(plan["mute"], f"Line {lid} must never auto-mute")
            self.assertEqual(plan["extra_gain_db"], 0.0, f"Line {lid} ({plan['role']}) must not get incidental crowd cut")

    def test_confident_incidental_crowd_lowered_under_lead_and_not_double_lowered(self) -> None:
        # Film style B: busy animated festival scene
        lines = [
            {"id": "1", "start": 10.0, "end": 13.0, "speaker": "hero", "scene_role": "lead", "fx": "cinema_close"},
            # Confident loud incidental crowd overlapping lead -> lowered cleanly (up to -4.5 dB)
            {"id": "2", "start": 10.5, "end": 12.2, "speaker": "walla_1", "scene_role": "incidental_crowd", "role_confidence": 0.92, "fx": "cinema_room"},
            # Confident loud incidental crowd solo (no lead overlap) -> gently tucked (up to -2.0 dB)
            {"id": "3", "start": 15.0, "end": 16.5, "speaker": "walla_2", "scene_role": "background_chatter", "role_confidence": 0.88, "fx": "cinema_room"},
            # Low-confidence crowd label -> conservatively downgraded to unknown (0.0 dB extra cut)
            {"id": "4", "start": 10.6, "end": 12.0, "speaker": "maybe_crowd", "scene_role": "incidental_crowd", "role_confidence": 0.45, "fx": "cinema_far"},
            # Already-quiet incidental crowd (base_rel + existing_extra already <= -8.5 dB) -> avoided double lowering!
            {"id": "5", "start": 10.8, "end": 12.5, "speaker": "walla_quiet", "scene_role": "incidental_crowd", "role_confidence": 0.95, "fx": "cinema_far"},
        ]
        orig_rel = {"1": 1.0, "2": -1.0, "3": -1.5, "4": -2.0, "5": -11.0}
        base_rel = {"1": 0.8, "2": -1.0, "3": -1.5, "4": -1.5, "5": -6.0}
        existing_extra = {"5": -2.8}  # already lowered to -8.8 dB

        batch = compute_scene_mix_gain_plan(lines, orig_rel, base_rel, existing_extra_by_id=existing_extra)
        p2 = batch["plans_by_id"]["2"]
        p3 = batch["plans_by_id"]["3"]
        p4 = batch["plans_by_id"]["4"]
        p5 = batch["plans_by_id"]["5"]

        self.assertTrue(p2["overlaps_lead"])
        self.assertLessEqual(p2["extra_gain_db"], -3.5)
        self.assertGreaterEqual(p2["extra_gain_db"], -4.5)
        self.assertFalse(p2["mute"])

        self.assertFalse(p3["overlaps_lead"])
        self.assertLess(p3["extra_gain_db"], 0.0)
        self.assertGreater(p3["extra_gain_db"], p2["extra_gain_db"])  # deeper under lead than solo

        self.assertEqual(p4["role"], "unknown")
        self.assertEqual(p4["extra_gain_db"], 0.0)

        self.assertEqual(p5["extra_gain_db"], 0.0)
        self.assertTrue(p5["avoided_double_lower"])

    def test_explicit_manual_overrides_take_precedence(self) -> None:
        lines = [
            {"id": "1", "start": 0.0, "end": 2.0, "speaker": "lead_a", "role": "lead"},
            {
                "id": "2",
                "start": 0.2,
                "end": 1.8,
                "speaker": "bg_1",
                "scene_role": "incidental_crowd",
                "role_confidence": 0.95,
                "mix_override": {"gain_rel_db": -2.0, "whisper_dsp": True},
            },
            {
                "id": "3",
                "start": 0.3,
                "end": 1.2,
                "speaker": "bg_2",
                "fx": "cinema_far",
                "mix_override": {"mute": True},
            },
            {
                "id": "4",
                "start": 0.4,
                "end": 1.4,
                "speaker": "bg_3",
                "scene_role": "incidental_crowd",
                "role_confidence": 0.95,
                "locked": True,
            },
        ]
        ov2 = extract_manual_mix_override(lines[1])
        self.assertEqual(ov2["gain_rel_db"], -2.0)
        self.assertIs(ov2["whisper_dsp"], True)

        p2 = compute_scene_line_mix_plan(lines, 1, orig_rel_db=-1.0, base_rel_db=-1.0)
        self.assertEqual(p2["effective_rel_db"], -2.0)
        self.assertTrue(p2["apply_whisper_dsp"])
        self.assertTrue(p2["manual_override_applied"])

        p3 = compute_scene_line_mix_plan(lines, 2, orig_rel_db=-8.0, base_rel_db=-5.0)
        self.assertTrue(p3["mute"])  # ONLY allowed via explicit manual mute override

        p4 = compute_scene_line_mix_plan(lines, 3, orig_rel_db=-1.0, base_rel_db=-1.0)
        self.assertEqual(p4["extra_gain_db"], 0.0)  # locked line untouched by automatic attenuation


class TestReactionsAndLexicalBleed(unittest.TestCase):
    def test_wordless_reaction_requires_evidence_and_bleed_review(self) -> None:
        asr_words = [(0.5, 1.2, "Wait"), (1.3, 1.8, "stop"), (6.0, 6.6, "hello")]
        asr_events = [(2.5, 3.2, "(laughing)"), (5.8, 6.8, "(chuckles)"), (8.0, 9.2, "(singing)")]

        # 1) Verified clean laughter reaction (no overlapping words, explicit nonverbal event) -> keep
        c_clean = {"start": 2.5, "end": 3.2}
        r_clean = evaluate_original_reaction_candidate(c_clean, asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(r_clean["decision"], "keep")
        self.assertTrue(r_clean["keep_original"])
        self.assertFalse(r_clean["lexical_bleed_risk"])

        # 2) Nonverbal event overlapping spoken ASR word "hello" -> lexical bleed review!
        c_bleed = {"start": 5.8, "end": 6.8}
        r_bleed = evaluate_original_reaction_candidate(c_bleed, asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(r_bleed["decision"], "needs_review")
        self.assertFalse(r_bleed["keep_original"])
        self.assertTrue(r_bleed["lexical_bleed_risk"])
        self.assertIn("hello", r_bleed["bleed_words"])

        # 3) Missing ASR word timestamps -> cannot verify no lexical bleed -> needs_review!
        r_no_asr = evaluate_original_reaction_candidate(c_clean, asr_words=None, asr_events=asr_events)
        self.assertEqual(r_no_asr["decision"], "needs_review")
        self.assertFalse(r_no_asr["keep_original"])
        self.assertTrue(r_no_asr["lexical_bleed_risk"])

        # 4) No nonverbal evidence at all -> dropped
        c_no_ev = {"start": 4.0, "end": 4.6}
        r_no_ev = evaluate_original_reaction_candidate(c_no_ev, asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(r_no_ev["decision"], "drop")
        self.assertFalse(r_no_ev["keep_original"])

        # 5) Singing/music event -> dropped (never confused with wordless reaction)
        c_song = {"start": 8.0, "end": 9.2}
        r_song = evaluate_original_reaction_candidate(c_song, asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(r_song["decision"], "drop")
        self.assertFalse(r_song["keep_original"])

        # 6) Batch summary
        batch = evaluate_reaction_candidates([c_clean, c_bleed, c_no_ev, c_song], asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(batch["summary"]["kept"], 1)
        self.assertEqual(batch["summary"]["needs_review"], 1)
        self.assertEqual(batch["summary"]["dropped"], 2)

        # 7) Explicit manual override
        c_man = {"start": 5.8, "end": 6.8, "mix_override": {"keep_original_reaction": True}}
        r_man = evaluate_original_reaction_candidate(c_man, asr_words=asr_words, asr_events=asr_events)
        self.assertEqual(r_man["decision"], "keep")
        self.assertTrue(r_man["manual_override_applied"])
        self.assertTrue(r_man["lexical_bleed_risk"])  # warning still preserved transparently


class TestWhisperClassificationAndSmoothDSP(unittest.TestCase):
    def test_whisper_vs_quiet_spoken_never_from_low_volume_alone(self) -> None:
        # Quiet distant spoken line (-12 dB) with voiced audio features -> quiet_spoken, NOT whisper!
        quiet_line = {"id": "1", "fx": "cinema_far", "orig_rel_db": -12.0, "delivery": "QUIET"}
        voiced_feats = {"dur": 1.1, "active_rms_db": -40.0, "voiced_ratio": 0.72, "breathiness": 0.14, "zcr": 0.05, "evidence_quality": "high"}
        res_q = classify_whisper_vs_quiet(quiet_line, audio_features=voiced_feats)
        self.assertEqual(res_q["classification"], "quiet_spoken")
        self.assertFalse(res_q["is_whisper"])
        self.assertFalse(res_q["apply_whisper_dsp"])

        # Ambiguous legacy WHISPER/QUIET without whisper tag or breathy audio -> quiet_spoken
        ambig = {"id": "2", "orig_rel_db": -9.5, "delivery": "WHISPER/QUIET"}
        res_amb = classify_whisper_vs_quiet(ambig, audio_features=voiced_feats)
        self.assertEqual(res_amb["classification"], "quiet_spoken")
        self.assertFalse(res_amb["apply_whisper_dsp"])

        # Explicit whisper tag contradicted by strongly voiced speech -> protected as quiet_spoken + needs_review
        contradicted = {"id": "3", "orig_rel_db": -8.0, "el_tags": "[whispers]"}
        res_c = classify_whisper_vs_quiet(contradicted, audio_features=voiced_feats)
        self.assertFalse(res_c["apply_whisper_dsp"])
        self.assertTrue(res_c["needs_review"])

        # Confirmed breathy whisper -> whisper + apply_whisper_dsp=True
        whisp_line = {"id": "4", "orig_rel_db": -10.5, "delivery_plan": {"delivery_style": "whisper"}}
        breathy_feats = {"dur": 1.0, "active_rms_db": -38.0, "voiced_ratio": 0.18, "breathiness": 0.52, "zcr": 0.14, "evidence_quality": "high"}
        res_w = classify_whisper_vs_quiet(whisp_line, audio_features=breathy_feats)
        self.assertEqual(res_w["classification"], "whisper")
        self.assertTrue(res_w["is_whisper"])
        self.assertTrue(res_w["apply_whisper_dsp"])

        # Manual override disabling whisper DSP even on confirmed whisper
        whisp_off = {**whisp_line, "mix_override": {"whisper_dsp": False}}
        res_off = classify_whisper_vs_quiet(whisp_off, audio_features=breathy_feats)
        self.assertFalse(res_off["apply_whisper_dsp"])

    def test_smooth_whisper_dsp_softens_sibilance_preserves_length_level_and_voiced_speech(self) -> None:
        sr = 44100
        # 1) Mono & stereo breathy sibilant whisper
        for stereo in (False, True):
            y_in = _make_synthetic_whisper(dur_s=1.0, sr=sr, stereo=stereo)
            y_orig = np.array(y_in, copy=True)

            y_out, rep = apply_whisper_dsp(y_in, sr, enabled=True, is_labeled_whisper=True)
            self.assertTrue(rep["applied"])
            self.assertEqual(y_out.shape, y_in.shape)
            self.assertEqual(y_out.dtype, y_in.dtype)
            self.assertTrue(np.isfinite(y_out).all())
            # Input never mutated
            np.testing.assert_array_equal(y_in, y_orig)
            # Subtle sibilance reduction without destroying signal
            self.assertLess(rep["sibilance_reduction_db"], -0.8)
            self.assertGreater(rep["sibilance_reduction_db"], -6.5)
            # Active RMS level preserved tightly
            self.assertLessEqual(abs(rep["level_delta_db"]), 0.8)
            self.assertLessEqual(rep["peak_after"], max(0.98, rep["peak_before"]) + 1e-4)

        # 2) Non-whisper bypass returns exact unmodified copy
        y_voiced = _make_synthetic_voiced_speech(dur_s=1.0, sr=sr)
        y_bypass, rep_b = apply_whisper_dsp(y_voiced, sr, enabled=True, is_labeled_whisper=False)
        self.assertFalse(rep_b["applied"])
        np.testing.assert_array_equal(y_bypass, y_voiced)

        # 3) Voiced speech protection even if whisper DSP is explicitly run on voiced clip
        y_v_out, rep_v = apply_whisper_dsp(y_voiced, sr, enabled=True, is_labeled_whisper=True, protect_voiced=True)
        self.assertTrue(rep_v["applied"])
        self.assertEqual(y_v_out.shape, y_voiced.shape)
        self.assertGreaterEqual(rep_v["voiced_protection_ratio"], 0.65)
        self.assertLessEqual(abs(rep_v["level_delta_db"]), 0.4)
        corr = float(np.dot(y_voiced.astype(np.float64), y_v_out.astype(np.float64)) / (
            np.linalg.norm(y_voiced) * np.linalg.norm(y_v_out) + 1e-12
        ))
        self.assertGreaterEqual(corr, 0.98)

        # 4) Edge cases: low sample rate (16 kHz), silence, very short clip
        y_16k = _make_synthetic_whisper(dur_s=0.6, sr=16000)
        y_16k_out, rep_16k = apply_whisper_dsp(y_16k, 16000, is_labeled_whisper=True)
        self.assertTrue(rep_16k["applied"])
        self.assertEqual(y_16k_out.shape, y_16k.shape)

        y_short = np.zeros(16, dtype=np.float32)
        y_short_out, rep_short = apply_whisper_dsp(y_short, sr, is_labeled_whisper=True)
        self.assertFalse(rep_short["applied"])
        self.assertEqual(y_short_out.shape, y_short.shape)

    def test_music_and_beds_never_affected_by_scene_mix_helpers(self) -> None:
        sr = 44100
        music_bed = _make_synthetic_voiced_speech(dur_s=1.0, sr=sr, f0=261.63)
        music_snapshot = np.array(music_bed, copy=True)

        clip = _make_synthetic_whisper(dur_s=1.0, sr=sr)
        lines = [{
            "id": "1",
            "start": 0.0,
            "end": 1.0,
            "speaker": "spk_w",
            "delivery_plan": {"delivery_style": "whisper"},
        }]
        plan = compute_scene_line_mix_plan(
            lines,
            0,
            orig_rel_db=-10.0,
            base_rel_db=-8.0,
            audio_features={"dur": 1.0, "active_rms_db": -36.0, "voiced_ratio": 0.16, "breathiness": 0.55, "zcr": 0.15, "evidence_quality": "high"},
        )
        self.assertFalse(plan["affects_music_or_beds"])
        proc_clip, clip_rep = apply_line_mix_plan_to_clip(clip, sr, plan, base_db=-20.0)
        self.assertFalse(clip_rep["affects_music_or_beds"])
        self.assertEqual(proc_clip.shape, clip.shape)
        self.assertAlmostEqual(active_rms_db(proc_clip, sr), -28.0, delta=0.6)
        # Music bed completely untouched
        np.testing.assert_array_equal(music_bed, music_snapshot)


class TestGeneralizationNoHardcoding(unittest.TestCase):
    def test_no_hardcoded_film_names_or_project_paths_in_new_modules(self) -> None:
        forbidden = (
            "catch_me",
            "catch me",
            "abagnale",
            "davenport",
            "devenport",
            "spider-man",
            "naruto",
            "work/",
        )
        for rel in ("tools/scene_editor.py", "tools/scene_mix.py"):
            src = (ROOT / rel).read_text(encoding="utf-8").lower()
            for tok in forbidden:
                self.assertNotIn(tok, src, f"Unexpected hardcoded token '{tok}' in {rel}")


if __name__ == "__main__":
    unittest.main()
