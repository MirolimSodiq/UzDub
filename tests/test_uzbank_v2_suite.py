#!/usr/bin/env python3
"""
test_uzbank_v2_suite.py — 100% oflayn, 0 kreditli unit, integratsiya va qarshi-misol testlari.
Barcha testlar DUB_OFFLINE=1 rejimida va alohida /tmp katalogida ishlaydi (asl loyihaga tegmaydi!).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ["DUB_OFFLINE"] = "1"

WORK_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK_CODE))
sys.path.insert(0, str(WORK_CODE / "tools"))

import dub  # noqa: E402
from asr_dialogue import (  # noqa: E402
    clean_and_merge_utts_v2,
    estimate_uz_duration_sec,
    evaluate_speed_budget,
    normalize_uz_display_and_tts,
)
from audit_uzbank import audit_single_sample  # noqa: E402
from casting_policy import (  # noqa: E402
    assign_voices_scene_aware,
    fuse_audio_and_vision_evidence,
)
from delivery_engine import (  # noqa: E402
    analyze_dialogue_delivery,
    resolve_delivery_plan,
    verify_tts_delivery,
)
from pipeline_state import (  # noqa: E402
    OfflineModeError,
    atomic_write_json,
    ensure_line_uids,
    guard_network_call,
    match_segment_lineage,
    plan_pipeline_run,
    project_lock,
    record_stage_state,
    stable_line_uid,
    verify_manifest_integrity,
)
from qa_dub import run_director_qa  # noqa: E402
from reaction_layers import extract_layered_reactions  # noqa: E402


def _make_tone(sr: int, dur: float, freq: float = 160.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    return (amp * (0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t))).astype(np.float32)


def _make_whisper_noise(sr: int, dur: float, amp: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(42)
    x = rng.standard_normal(int(sr * dur)).astype(np.float32)
    # High-pass breathy noise
    x = np.diff(x, prepend=0.0).astype(np.float32)
    x /= max(float(np.max(np.abs(x))), 1e-6)
    return (x * amp).astype(np.float32)


class TestPipelineStateAndOffline(unittest.TestCase):
    def test_offline_blocks_paid_api(self):
        with self.assertRaises(OfflineModeError):
            guard_network_call("elevenlabs", allow_paid=True)

    def test_stable_line_uid_and_seed_invariance(self):
        l_a = {"id": "5", "speaker": "spk_1", "start": 10.0, "end": 12.0, "src": "Hello there."}
        l_b = {"id": "6", "speaker": "spk_2", "start": 13.0, "end": 15.0, "src": "General Kenobi."}
        ensure_line_uids([l_a, l_b])
        uid_b = l_b["line_uid"]
        seed_before = dub._line_seed(1986, l_b["id"], l_b["line_uid"])
        # Simulate inserting a split line before l_b so its numeric id shifts 6 -> 7
        l_b["id"] = "7"
        seed_after = dub._line_seed(1986, l_b["id"], l_b["line_uid"])
        self.assertEqual(uid_b, stable_line_uid(l_b))
        self.assertEqual(seed_before, seed_after)

    def test_lineage_protects_manual_edits(self):
        old_lines = [
            {"id": "1", "speaker": "s1", "start": 1.0, "end": 2.0, "src": "Did you", "manual_translation": True},
            {"id": "2", "speaker": "s1", "start": 2.1, "end": 3.0, "src": "see that?"},
        ]
        new_lines = [
            {"id": "1", "speaker": "s1", "start": 1.0, "end": 3.0, "src": "Did you see that?"},
        ]
        res = match_segment_lineage(old_lines, new_lines)
        self.assertEqual(len(res["conflicts"]), 1)
        self.assertEqual(res["conflicts"][0]["type"], "manual_edit_merged")

    def test_dry_run_planner_and_manifest_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "tts" / "elevenlabs" / "cache").mkdir(parents=True)
            wav_p = wd / "tts" / "elevenlabs" / "cache" / "fake.wav"
            sf.write(str(wav_p), _make_tone(24000, 1.0), 24000)
            script = {"lines": [{"id": "1", "speaker": "s0", "start": 0.0, "end": 1.5, "max_end": 1.8, "uz": "Salom!", "emotion": {"el_tags": "[casual]"}}]}
            voices = {"elevenlabs": {"model_id": "eleven_v4", "language_code": "uz", "use_context": False, "s0": {"voice_id": "V_NEW", "stability": 0.48, "seed": 1986}}}
            (wd / "script.json").write_text(json.dumps(script), encoding="utf-8")
            (wd / "voices.json").write_text(json.dumps(voices), encoding="utf-8")
            # Manifest has OLD voice_id
            man = {"1": {"hash": "oldhash", "wav": str(wav_p), "text": "[casual] Salom!", "voice_id": "V_OLD"}}
            (wd / "tts" / "elevenlabs" / "manifest.json").write_text(json.dumps(man), encoding="utf-8")

            plan = plan_pipeline_run(wd, mode="mix_only", engine="elevenlabs", job_builder=dub.job_for, job_hasher=dub.job_hash, root_dir=wd)
            self.assertTrue(plan["is_legacy_unknown"])
            self.assertFalse(plan["allows_paid_api"])
            self.assertEqual(plan["estimated_credits"], 0)
            self.assertEqual(plan["manifest_check"]["stale_count"], 1)
            # Dry-run MUST NOT create pipeline_state.json
            self.assertFalse((wd / "pipeline_state.json").exists())

            # Atomic write + lock check
            with project_lock(wd):
                atomic_write_json(wd / "test_atomic.json", {"ok": True})
            record_stage_state(wd, "mix", {"a": "1"}, {"b": 2}, {"c": "3"})
            self.assertTrue((wd / "pipeline_state.json").exists())


class TestAsrAndDialogue(unittest.TestCase):
    def test_crowd_distinct_preserved_duplicates_merged(self):
        utts = [
            {"speaker": "s1", "start": 96.08, "end": 96.08, "text": "Get him!"},
            {"speaker": "s1", "start": 96.08, "end": 96.08, "text": "Get him!"},  # duplicate
            {"speaker": "s2", "start": 96.08, "end": 96.08, "text": "Kick his butt!"},  # distinct speaker/content
        ]
        cleaned, alts = clean_and_merge_utts_v2(utts, total_dur=120.0)
        texts = [u["text"] for u in cleaned]
        self.assertIn("Get him!", texts)
        self.assertIn("Kick his butt!", texts)
        self.assertEqual(len(cleaned), 2)

    def test_fragment_merge_and_counter_examples(self):
        utts = [
            {"speaker": "s1", "start": 10.0, "end": 10.4, "text": "Did you"},
            {"speaker": "s1", "start": 10.7, "end": 11.0, "text": "see"},
            {"speaker": "s1", "start": 11.3, "end": 11.8, "text": "that?"},
            # Standalone short replies must NOT merge
            {"speaker": "s2", "start": 15.0, "end": 15.3, "text": "No!"},
            {"speaker": "s2", "start": 16.0, "end": 16.4, "text": "Stop!"},
        ]
        cleaned, _ = clean_and_merge_utts_v2(utts, total_dur=30.0, scene_cuts=[15.5])
        self.assertEqual(cleaned[0]["text"], "Did you see that?")
        self.assertEqual(len(cleaned), 3)  # merged + No! + Stop!

    def test_zero_duration_vad_reanchor(self):
        with tempfile.TemporaryDirectory() as td:
            voc = Path(td) / "voc.wav"
            sr = 16000
            y = np.zeros(sr * 6, dtype=np.float32)
            # Real speech is at 2.4s..3.2s, while ASR gave 0.00s at 2.9s
            y[int(2.4 * sr) : int(3.2 * sr)] = _make_tone(sr, 0.8, 170.0, 0.3)
            sf.write(str(voc), y, sr, subtype="PCM_16")
            utts = [{"speaker": "s1", "start": 2.90, "end": 2.90, "text": "How did he do that?"}]
            cleaned, _ = clean_and_merge_utts_v2(utts, total_dur=6.0, voc_path=voc)
            self.assertLess(cleaned[0]["start"], 2.55)
            self.assertGreater(cleaned[0]["end"], 3.10)
            self.assertEqual(cleaned[0]["timing_source"], "vad_reanchor")

    def test_display_vs_tts_and_speed_budget(self):
        res = normalize_uz_display_and_tts("O‘rmon yo‘lida Flash turibdi.", aliases=[{"match": "Flash", "replace": "Flesh"}])
        self.assertIn("O'rmon", res["uz"])
        self.assertIn("Flash", res["uz"])  # display subtitle NOT mutated by alias!
        self.assertIn("Flesh", res["tts_text"])  # spoken text HAS alias!
        self.assertEqual(evaluate_speed_budget(1.0, 1.14)["status"], "ok")
        self.assertEqual(evaluate_speed_budget(1.0, 1.18)["status"], "warn")
        self.assertEqual(evaluate_speed_budget(1.10, 1.12)["status"], "needs_review")
        self.assertGreater(estimate_uz_duration_sec("Salom do'stim, bugun qandaysan?"), 1.0)


class TestDeliveryAndDistance(unittest.TestCase):
    def test_far_distance_does_not_become_whisper(self):
        line = {"id": "1", "src": "Flash, get up!", "fx": "cinema_far", "orig_rel_db": -5.0, "emotion": {"el_tags": "[softly]"}}
        plan = resolve_delivery_plan(line, analysis={"delivery_style": "projecting", "orig_rel_db": -5.0, "acoustics": "cinema_far"})
        self.assertNotIn("softly", plan["el_tags"])
        self.assertNotIn("whisper", plan["el_tags"])
        self.assertFalse(plan["is_whisper"])

    def test_true_whisper_preserved_even_far(self):
        with tempfile.TemporaryDirectory() as td:
            voc = Path(td) / "voc.wav"
            sr = 16000
            y = np.zeros(sr * 8, dtype=np.float32)
            # Normal speech lines to set baseline
            for t0 in (0.5, 2.0, 3.5):
                y[int(t0 * sr) : int((t0 + 1.0) * sr)] = _make_tone(sr, 1.0, 150.0, 0.30)
            # True quiet breathy whisper at 5.5..6.8s
            y[int(5.5 * sr) : int(6.8 * sr)] = _make_whisper_noise(sr, 1.3, 0.015)
            sf.write(str(voc), y, sr, subtype="PCM_16")
            lines = [
                {"id": "1", "speaker": "s1", "start": 0.5, "end": 1.5, "src": "Normal one.", "fx": "cinema_close"},
                {"id": "2", "speaker": "s1", "start": 2.0, "end": 3.0, "src": "Normal two.", "fx": "cinema_close"},
                {"id": "3", "speaker": "s1", "start": 3.5, "end": 4.5, "src": "Normal three.", "fx": "cinema_close"},
                {"id": "4", "speaker": "s1", "start": 5.5, "end": 6.8, "src": "Don't move.", "fx": "cinema_far"},
            ]
            plans = analyze_dialogue_delivery(voc, lines)
            self.assertEqual(plans["4"]["delivery_style"], "whisper")
            resolved = resolve_delivery_plan(lines[3], analysis=plans["4"])
            self.assertTrue(resolved["is_whisper"])

    def test_plain_question_not_forced_curious_and_shouted_question_kept(self):
        q_normal = resolve_delivery_plan(
            {"id": "1", "src": "Which one?", "fx": "cinema_close", "emotion": {"el_tags": "[shouting]"}},
            analysis={"delivery_style": "normal", "orig_rel_db": 0.5},
        )
        self.assertNotIn("shouting", q_normal["el_tags"])
        self.assertNotIn("curious", q_normal["el_tags"])  # NOT forced [curious]!

        q_shout = resolve_delivery_plan(
            {"id": "2", "src": "WHAT DID YOU DO?!", "fx": "cinema_close", "emotion": {"el_tags": "[shouting]"}},
            analysis={"delivery_style": "shouting", "orig_rel_db": 9.0},
        )
        self.assertIn("shouting", q_shout["el_tags"])

    def test_post_tts_delivery_verification(self):
        with tempfile.TemporaryDirectory() as td:
            sr = 24000
            w_path = Path(td) / "whisp.wav"
            sf.write(str(w_path), _make_whisper_noise(sr, 1.2, 0.08), sr)
            ver = verify_tts_delivery(w_path, {"delivery_style": "projecting"})
            self.assertEqual(ver["status"], "mismatch")


class TestReactionsAndCasting(unittest.TestCase):
    def test_long_laugh_rescued_and_source_speech_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "02_asr").mkdir(parents=True)
            # ASR has a 2.2s laugh event at 2.0..4.2s and English words at 5.0..6.5s
            asr = {
                "words": [
                    {"start": 2.0, "end": 4.2, "text": "(laughter)", "type": "audio_event"},
                    {"start": 5.0, "end": 5.7, "text": "hello", "type": "word"},
                    {"start": 5.8, "end": 6.5, "text": "world", "type": "word"},
                ]
            }
            (wd / "02_asr" / "scribe.json").write_text(json.dumps(asr), encoding="utf-8")
            sr = 16000
            n = sr * 8
            voc = np.zeros((n, 2), dtype=np.float32)
            bg = np.zeros((n, 2), dtype=np.float32)
            laugh_sig = _make_whisper_noise(sr, 2.2, 0.20)
            voc[int(2.0 * sr) : int(4.2 * sr), 0] = laugh_sig
            voc[int(2.0 * sr) : int(4.2 * sr), 1] = laugh_sig
            eng_sig = _make_tone(sr, 1.5, 180.0, 0.25)
            voc[int(5.0 * sr) : int(6.5 * sr), 0] = eng_sig
            voc[int(5.0 * sr) : int(6.5 * sr), 1] = eng_sig

            nv, rep = extract_layered_reactions(voc, bg, sr, lines=[], manual_nonverbal=[], work_dir=wd)
            kept_events = [r for r in rep if r.get("event") == "(laughter)" and r.get("decision") == "kept"]
            self.assertEqual(len(kept_events), 1)
            # Source English speech at 5.0..6.5s MUST remain silent in nv!
            leak_rms = float(np.sqrt(np.mean(nv[int(5.1 * sr) : int(6.4 * sr)] ** 2)))
            self.assertLess(leak_rms, 1e-5)

    def test_audio_vision_conflict_and_scene_aware_casting(self):
        # Male voice 145Hz vs female listener in frame with vision='high'
        fused = fuse_audio_and_vision_evidence(
            audio_gender="male", audio_f0=145.0, audio_voiced_sec=2.5,
            vision_gender="female", vision_confidence="high",
            vision_context={"listener_only": True},
        )
        self.assertTrue(fused["needs_review"])
        self.assertTrue(fused["conflict"])
        self.assertEqual(fused["resolved_gender"], "male")
        self.assertEqual(len(fused["candidates"]), 2)

        # Scene-aware voice assignment: two young males in same scene get distinct voices, never male_deep
        bank = {
            "archetypes": {
                "male_deep": {"voices": [{"voice_id": "V_DEEP", "voice_name": "UzBank_dub_deep_1"}]},
                "male_young": {"voices": [
                    {"voice_id": "V_Y1", "voice_name": "UzBank_dub_mid_2"},
                    {"voice_id": "V_Y2", "voice_name": "UzBank_dub_young_1"},
                ]},
            }
        }
        lines = [
            {"id": "1", "speaker": "s1", "start": 1.0, "end": 3.0},
            {"id": "2", "speaker": "s2", "start": 3.5, "end": 5.0},
        ]
        meta = [
            {"speaker_id": "s1", "archetype": "male_young", "total_dur": 10.0},
            {"speaker_id": "s2", "archetype": "male_young", "total_dur": 8.0},
        ]
        res = assign_voices_scene_aware(
            meta, lines, bank,
            lambda a, c: [(v["voice_id"], v["voice_name"]) for v in (c or {}).get("voices", [])],
            lambda a: "male",
        )
        self.assertNotEqual(res["s1"]["voice_id"], res["s2"]["voice_id"])
        self.assertNotIn("V_DEEP", {res["s1"]["voice_id"], res["s2"]["voice_id"]})

    def test_audit_uzbank_and_director_qa_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.wav"
            sf.write(str(p), _make_tone(44100, 3.0, 120.0, 0.25), 44100)
            aud = audit_single_sample(p, source_type="studio")
            self.assertTrue(aud["exists"])
            self.assertAlmostEqual(aud["duration_sec"], 3.0, delta=0.1)
            # Empty script QA must not crash
            qa = run_director_qa(Path(td), {"lines": []}, engine="elevenlabs")
            self.assertIn("confirmed_errors", qa)
            self.assertIn("unverifiable", qa)


if __name__ == "__main__":
    unittest.main(verbosity=2)
