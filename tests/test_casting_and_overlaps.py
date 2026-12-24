#!/usr/bin/env python3
"""Offline regression tests for scene-aware batch casting, gender-conflict guards,
ASD_DISAGREE casting review, and exact fit.placed overlap reporting.

Uses temporary fixtures only; never touches real projects, media, or remote APIs.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

os.environ["DUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import auto_cast as ac  # noqa: E402
import dub  # noqa: E402
import pipeline_state as ps  # noqa: E402
import qa_dub  # noqa: E402
import workflow  # noqa: E402
from casting_policy import (  # noqa: E402
    compute_placed_voice_overlaps,
    resolve_final_scene_collisions,
    select_batch_speaker_voice,
)


FAKE_BANK = {
    "min_clone_sec": 18.0,
    "archetypes": {
        "male_deep": {
            "gender": "male",
            "voice_id": "V_M_DEEP",
            "voice_name": "Bank_male_deep",
            "voices": [{"voice_id": "V_M_DEEP", "voice_name": "Bank_male_deep"}],
        },
        "male_young": {
            "gender": "male",
            "voice_id": "V_M_Y1",
            "voice_name": "Bank_male_y1",
            "voices": [
                {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1"},
                {"voice_id": "V_M_Y2", "voice_name": "Bank_male_y2"},
                {"voice_id": "V_M_UNAVAIL", "voice_name": "Bank_male_unavail"},
            ],
        },
        "male_mid": {
            "gender": "male",
            "voice_id": "V_M_M1",
            "voice_name": "Bank_male_m1",
            "voices": [
                {"voice_id": "V_M_M1", "voice_name": "Bank_male_m1"},
                {"voice_id": "V_M_M2", "voice_name": "Bank_male_m2"},
            ],
        },
        "female_mid": {
            "gender": "female",
            "voice_id": "V_F_M1",
            "voice_name": "Bank_female_m1",
            "voices": [
                {"voice_id": "V_F_M1", "voice_name": "Bank_female_m1"},
                {"voice_id": "V_F_M2", "voice_name": "Bank_female_m2"},
            ],
        },
        "female_young": {
            "gender": "female",
            "voice_id": "V_F_Y1",
            "voice_name": "Bank_female_y1",
            "voices": [
                {"voice_id": "V_F_Y1", "voice_name": "Bank_female_y1"},
            ],
        },
        "child": {
            "gender": "child",
            "voice_id": "V_CHILD",
            "voice_name": "Bank_child",
            "voices": [{"voice_id": "V_CHILD", "voice_name": "Bank_child"}],
        },
    },
}


def _tone(sr: int, dur: float, freq: float = 200.0) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    return (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


class TestCastingPolicyFollowup(unittest.TestCase):
    def test_fresh_batch_collision_resolved_while_preserving_old_review_guard(self):
        script = {
            "lines": [
                {"id": "1", "speaker": "spk_a", "start": 10.0, "end": 12.0, "src": "Hey."},
                {"id": "2", "speaker": "spk_b", "start": 12.2, "end": 13.0, "src": "What?"},
                {"id": "3", "speaker": "spk_a", "start": 13.2, "end": 15.0, "src": "Look out!"},
                {"id": "4", "speaker": "spk_b", "start": 15.1, "end": 16.0, "src": "Got it."},
                {"id": "5", "speaker": "spk_a", "start": 16.2, "end": 18.0, "src": "Run."},
            ]
        }
        report_base = {
            "casting": {
                "speakers": {
                    "spk_a": {
                        "archetype": "male_young", "gender": "male", "acoustic_gender": "male",
                        "f0_med_hz": 165.0, "voiced_sec": 5.5, "cast_source": "gemini_vision",
                        "visual_confidence": "high", "is_lead": True, "active_speaker_verified": True,
                    },
                    "spk_b": {
                        "archetype": "male_young", "gender": "male", "acoustic_gender": "male",
                        "f0_med_hz": 170.0, "voiced_sec": 1.6, "cast_source": "gemini_vision",
                        "visual_confidence": "high", "is_lead": False, "active_speaker_verified": False,
                    },
                }
            }
        }
        # Pre-assigned colliding voices; spk_b has <=2 unverified lines -> review=True!
        voices_init = {
            "elevenlabs": {
                "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
                "spk_b": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
            }
        }
        avail = {"V_M_Y1", "V_M_Y2", "V_M_M1", "V_M_M2", "V_M_DEEP", "V_F_M1", "V_CHILD"}

        with patch.object(ac, "load_voice_bank", return_value=FAKE_BANK):
            # 1) Non-batch (resolve_batch_collisions=False): preserves existing review protection!
            v_old = copy.deepcopy(voices_init)
            r_old = copy.deepcopy(report_base)
            workflow.cast(script, v_old, r_old, assign=True, resolve_batch_collisions=False, available_voice_ids=avail)
            self.assertEqual(v_old["elevenlabs"]["spk_b"]["voice_id"], "V_M_Y1")
            self.assertEqual(r_old["scene_collision_audit"]["unresolved_count"], 1)
            self.assertEqual(r_old["scene_collision_audit"]["unresolved"][0]["reason"], "not_applied_audit_only")

            # 2) Fresh batch (resolve_batch_collisions=True): resolves collision with available compatible voice!
            v_new = copy.deepcopy(voices_init)
            r_new = copy.deepcopy(report_base)
            # Exclude V_M_Y2 and V_M_UNAVAIL from available_voice_ids to prove availability + age checks work!
            avail_limited = {"V_M_Y1", "V_M_M1", "V_M_DEEP", "V_F_M1", "V_CHILD"}
            res = workflow.cast(
                script, v_new, r_new, assign=True,
                resolve_batch_collisions=True, available_voice_ids=avail_limited,
            )
            self.assertEqual(v_new["elevenlabs"]["spk_a"]["voice_id"], "V_M_Y1")
            self.assertEqual(v_new["elevenlabs"]["spk_b"]["voice_id"], "V_M_M1")
            self.assertNotIn(v_new["elevenlabs"]["spk_b"]["voice_id"], {"V_M_DEEP", "V_CHILD", "V_M_UNAVAIL", "V_F_M1"})
            self.assertEqual(r_new["scene_collision_audit"]["resolved_count"], 1)
            self.assertEqual(r_new["scene_collision_audit"]["unresolved_count"], 0)
            self.assertEqual(res["spk_b"]["current_id"], "V_M_M1")

    def test_protected_speakers_overrides_and_shared_character_id_preserved(self):
        base_lines = [
            {"id": "1", "speaker": "spk_a", "start": 1.0, "end": 2.5, "src": "Hi."},
            {"id": "2", "speaker": "spk_b", "start": 2.6, "end": 4.0, "src": "Hi back."},
        ]
        base_report = {
            "casting": {
                "speakers": {
                    "spk_a": {"archetype": "male_young", "gender": "male", "acoustic_gender": "male", "voiced_sec": 3.0, "is_lead": True},
                    "spk_b": {"archetype": "male_young", "gender": "male", "acoustic_gender": "male", "voiced_sec": 2.0, "is_lead": False},
                }
            }
        }
        protected_cases = [
            ("locked", {"locked": True}),
            ("confirmed", {"confirmed": True}),
            ("manual", {"manual": True}),
            ("Tmp_", {"voice_name": "Tmp_proj_spk_b"}),
        ]
        with patch.object(ac, "load_voice_bank", return_value=FAKE_BANK):
            for label, extra_b in protected_cases:
                with self.subTest(case=label):
                    voices = {
                        "elevenlabs": {
                            "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young", "locked": True},
                            "spk_b": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young", **extra_b},
                        }
                    }
                    rep = copy.deepcopy(base_report)
                    workflow.cast({"lines": copy.deepcopy(base_lines)}, voices, rep, assign=True, resolve_batch_collisions=True)
                    self.assertEqual(voices["elevenlabs"]["spk_b"]["voice_id"], "V_M_Y1")
                    self.assertEqual(rep["scene_collision_audit"]["resolved_count"], 0)
                    self.assertEqual(rep["scene_collision_audit"]["unresolved"][0]["reason"], "both_protected")

            # bank_* speaker is protected from auto-reassignment
            bank_lines = [
                {"id": "1", "speaker": "spk_a", "start": 1.0, "end": 2.5, "src": "Hi."},
                {"id": "2", "speaker": "bank_hero", "start": 2.6, "end": 4.0, "src": "Hi back."},
            ]
            bank_voices = {
                "elevenlabs": {
                    "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young", "locked": True},
                    "bank_hero": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
                }
            }
            bank_rep = {
                "casting": {
                    "speakers": {
                        "spk_a": {"archetype": "male_young", "gender": "male", "acoustic_gender": "male", "voiced_sec": 3.0},
                        "bank_hero": {"archetype": "male_young", "gender": "male", "acoustic_gender": "male", "voiced_sec": 2.0},
                    }
                }
            }
            workflow.cast({"lines": bank_lines}, bank_voices, bank_rep, assign=True, resolve_batch_collisions=True)
            self.assertEqual(bank_voices["elevenlabs"]["bank_hero"]["voice_id"], "V_M_Y1")
            self.assertEqual(bank_rep["scene_collision_audit"]["resolved_count"], 0)

            # Child archetype never falls back to adult voice when resolving same-scene collision
            child_lines = [
                {"id": "1", "speaker": "kid_a", "start": 1.0, "end": 2.5, "src": "Hey!"},
                {"id": "2", "speaker": "kid_b", "start": 2.6, "end": 4.0, "src": "Wait!"},
            ]
            child_voices = {
                "elevenlabs": {
                    "kid_a": {"voice_id": "V_CHILD", "voice_name": "Bank_child", "archetype": "child"},
                    "kid_b": {"voice_id": "V_CHILD", "voice_name": "Bank_child", "archetype": "child"},
                }
            }
            child_rep = {
                "casting": {
                    "speakers": {
                        "kid_a": {"archetype": "child", "gender": "child", "acoustic_gender": "child", "voiced_sec": 2.0},
                        "kid_b": {"archetype": "child", "gender": "child", "acoustic_gender": "child", "voiced_sec": 1.5},
                    }
                }
            }
            workflow.cast({"lines": child_lines}, child_voices, child_rep, assign=True, resolve_batch_collisions=True)
            self.assertEqual(child_voices["elevenlabs"]["kid_b"]["voice_id"], "V_CHILD")
            self.assertEqual(child_rep["scene_collision_audit"]["unresolved"][0]["reason"], "no_free_compatible_voice")

            # Shared explicit character_id must NOT be treated as a collision or split!
            voices_same_char = {
                "elevenlabs": {
                    "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young", "character_id": "char_lead"},
                    "spk_b": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young", "character_id": "char_lead"},
                }
            }
            rep_sc = copy.deepcopy(base_report)
            workflow.cast({"lines": copy.deepcopy(base_lines)}, voices_same_char, rep_sc, assign=True, resolve_batch_collisions=True)
            self.assertEqual(voices_same_char["elevenlabs"]["spk_a"]["voice_id"], "V_M_Y1")
            self.assertEqual(voices_same_char["elevenlabs"]["spk_b"]["voice_id"], "V_M_Y1")
            self.assertEqual(rep_sc["scene_collision_audit"]["initial_collision_count"], 0)

            # Per-line override protects override speaker AND blocks both its default and override voice_id when both appear in scene!
            ov_lines = [
                {"id": "0", "speaker": "spk_a", "start": 0.2, "end": 0.9, "src": "Hey."},
                {"id": "1", "speaker": "spk_a", "start": 1.0, "end": 2.5, "src": "Hi.", "overrides": {"elevenlabs": {"voice_id": "V_M_Y2"}}},
                {"id": "2", "speaker": "spk_b", "start": 2.6, "end": 4.0, "src": "Yo."},
                {"id": "3", "speaker": "spk_b", "start": 4.2, "end": 5.5, "src": "Wait."},
                {"id": "4", "speaker": "spk_b", "start": 5.6, "end": 7.0, "src": "Stop."},
            ]
            voices_ov = {
                "elevenlabs": {
                    "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
                    "spk_b": {"voice_id": "V_M_Y2", "voice_name": "Bank_male_y2", "archetype": "male_young"},
                }
            }
            rep_ov = copy.deepcopy(base_report)
            workflow.cast(
                {"lines": ov_lines}, voices_ov, rep_ov, assign=True,
                resolve_batch_collisions=True, available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_M_M2"},
            )
            # spk_a kept untouched (protected by per-line override), spk_b moved away from V_M_Y2 AND V_M_Y1!
            self.assertEqual(voices_ov["elevenlabs"]["spk_a"]["voice_id"], "V_M_Y1")
            self.assertNotIn(voices_ov["elevenlabs"]["spk_b"]["voice_id"], {"V_M_Y1", "V_M_Y2"})
            self.assertEqual(ov_lines[1]["overrides"]["elevenlabs"]["voice_id"], "V_M_Y2")

    def test_per_line_effective_voice_id_collisions_exact_cases(self):
        # Auditor Case 1: speakers A & B, B's line has override=A -> MUST detect 1 conflict (not 0)!
        meta = [
            {"speaker_id": "spk_a", "archetype": "male_young", "total_dur": 2.0, "first_time": 0.0},
            {"speaker_id": "spk_b", "archetype": "male_young", "total_dur": 2.0, "first_time": 1.5},
        ]
        lines_case1 = [
            {"id": "1", "speaker": "spk_a", "start": 0.0, "end": 1.0},
            {"id": "2", "speaker": "spk_b", "start": 1.5, "end": 2.5, "overrides": {"elevenlabs": {"voice_id": "V_M_Y1"}}},
        ]
        voices_case1 = {
            "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
            "spk_b": {"voice_id": "V_M_Y2", "voice_name": "Bank_male_y2", "archetype": "male_young"},
        }
        # Audit-only (apply_changes=False): exactly 1 conflict detected!
        aud1_ro = resolve_final_scene_collisions(
            meta, copy.deepcopy(voices_case1), lines_case1, FAKE_BANK,
            ac.iter_archetype_voices, ac.archetype_gender,
            available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_M_M2"},
            apply_changes=False,
        )
        self.assertEqual(aud1_ro["initial_collision_count"], 1)
        self.assertEqual(aud1_ro["unresolved_count"], 1)
        self.assertEqual(aud1_ro["initial_collisions"][0]["voice_id"], "V_M_Y1")
        self.assertTrue(aud1_ro["initial_collisions"][0]["via_override"])

        # Apply-changes (apply_changes=True): spk_b override protected, spk_a moved off V_M_Y1 -> 1 resolved, 0 unresolved!
        v1_rw = copy.deepcopy(voices_case1)
        aud1_rw = resolve_final_scene_collisions(
            meta, v1_rw, lines_case1, FAKE_BANK,
            ac.iter_archetype_voices, ac.archetype_gender,
            available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_M_M2"},
            apply_changes=True,
        )
        self.assertEqual(aud1_rw["initial_collision_count"], 1)
        self.assertEqual(aud1_rw["resolved_count"], 1)
        self.assertEqual(aud1_rw["unresolved_count"], 0)
        self.assertNotEqual(v1_rw["spk_a"]["voice_id"], "V_M_Y1")
        self.assertEqual(v1_rw["spk_b"]["voice_id"], "V_M_Y2")
        self.assertEqual(lines_case1[1]["overrides"]["elevenlabs"]["voice_id"], "V_M_Y1")

        # Auditor Case 2: speakers A & A, second speaker's line has override=B -> MUST detect 0 conflicts (not 1)!
        lines_case2 = [
            {"id": "1", "speaker": "spk_a", "start": 0.0, "end": 1.0},
            {"id": "2", "speaker": "spk_b", "start": 1.5, "end": 2.5, "overrides": {"elevenlabs": {"voice_id": "V_M_Y2"}}},
            # Also verify a non-overridden line of spk_b in a DIFFERENT scene (>18s away) does NOT cause a false conflict!
            {"id": "3", "speaker": "spk_b", "start": 50.0, "end": 51.0},
        ]
        voices_case2 = {
            "spk_a": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
            "spk_b": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
        }
        v2_rw = copy.deepcopy(voices_case2)
        aud2 = resolve_final_scene_collisions(
            meta, v2_rw, lines_case2, FAKE_BANK,
            ac.iter_archetype_voices, ac.archetype_gender,
            available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_M_M2"},
            apply_changes=True,
        )
        self.assertEqual(aud2["initial_collision_count"], 0)
        self.assertEqual(aud2["resolved_count"], 0)
        self.assertEqual(aud2["unresolved_count"], 0)
        self.assertEqual(v2_rw["spk_a"]["voice_id"], "V_M_Y1")
        self.assertEqual(v2_rw["spk_b"]["voice_id"], "V_M_Y1")

    def test_gender_conflict_blocks_speculative_name_merge_no_flip_no_masking(self):
        # General scenario: spk_lead (male audio + male vision "Alex Rivera") and
        # spk_conflict (female audio 236Hz 5.5s vs male vision "Alex Rivera") share a scene.
        lines = [
            {"id": "10", "speaker": "spk_lead", "start": 100.0, "end": 103.0, "src": "Line one."},
            {"id": "11", "speaker": "spk_conflict", "start": 103.2, "end": 105.0, "src": "Line two."},
            {"id": "12", "speaker": "spk_conflict", "start": 105.2, "end": 107.0, "src": "Line three."},
            {"id": "13", "speaker": "spk_lead", "start": 107.1, "end": 109.0, "src": "Line four."},
            {"id": "14", "speaker": "spk_conflict", "start": 109.1, "end": 111.0, "src": "Line five."},
        ]
        cast_speakers = {
            "spk_lead": {
                "archetype": "male_young", "gender": "male", "acoustic_gender": "male",
                "acoustic_archetype": "male_young", "f0_med_hz": 175.0, "voiced_sec": 12.0,
                "cast_source": "gemini_vision", "visual_confidence": "high",
                "character_name": "Alex Rivera", "is_lead": True, "speech_sec": 14.0,
            },
            "spk_conflict": {
                "archetype": "male_young", "gender": "male", "acoustic_gender": "female",
                "acoustic_archetype": "female_mid", "f0_med_hz": 236.0, "voiced_sec": 5.5,
                "cast_source": "gemini_vision", "visual_confidence": "high",
                "character_name": "Alex Rivera", "is_lead": True, "speech_sec": 5.6,
            },
        }
        generic_names = {"student", "man", "woman", "speaker"}
        named_char_voices: dict[tuple[str, str], tuple[str, str, str]] = {}
        assigned_voices: dict[str, dict] = {}
        used_bank_ids: set[str] = set()
        blocked_merges = []

        # A) Fresh batch initial selection + workflow.cast
        for spk in ("spk_lead", "spk_conflict"):
            sel = select_batch_speaker_voice(
                spk, cast_speakers[spk], "", [l for l in lines if l["speaker"] == spk],
                generic_names=generic_names, locks_map={}, emb_by_spk={},
                match_voice_lock_fn=lambda *a, **k: None,
                named_char_voices=named_char_voices, cam_same_map={},
                assigned_voices=assigned_voices, used_bank_ids=used_bank_ids,
                bank_cfg=FAKE_BANK, all_el_voices=[],
                match_el_voice_fn=ac.match_elevenlabs_voice,
                arch_gender_fn=ac.archetype_gender,
            )
            if sel.get("blocked_merge"):
                blocked_merges.append(sel["blocked_merge"])
            assigned_voices[spk] = {
                "voice_id": sel["voice_id"],
                "voice_name": sel["voice_name"],
                "archetype": sel["archetype"],
            }

        # Speculative name merge MUST be blocked and spk_conflict MUST NOT be hidden with another male voice!
        self.assertEqual(assigned_voices["spk_lead"]["voice_id"], "V_M_Y1")
        self.assertEqual(assigned_voices["spk_conflict"]["voice_id"], "")
        self.assertEqual(assigned_voices["spk_conflict"]["archetype"], "male_young")
        self.assertEqual(len(blocked_merges), 1)
        self.assertEqual(blocked_merges[0]["speaker"], "spk_conflict")
        self.assertEqual(blocked_merges[0]["partner_speaker"], "spk_lead")
        self.assertEqual(blocked_merges[0]["line_ids"], ["11", "12", "14"])

        voices_fresh = {"elevenlabs": copy.deepcopy(assigned_voices)}
        rep_fresh = {
            "casting": {"speakers": cast_speakers},
            "casting_guard": {"blocked_speculative_merges": blocked_merges},
        }
        with patch.object(ac, "load_voice_bank", return_value=FAKE_BANK):
            review = workflow.cast(
                {"lines": lines}, voices_fresh, rep_fresh,
                assign=True, resolve_batch_collisions=True,
                available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_F_M1", "V_F_M2", "V_F_Y1"},
            )
        # Still unassigned (neither flipped to female nor masked with another male voice)!
        self.assertEqual(voices_fresh["elevenlabs"]["spk_conflict"]["voice_id"], "")
        self.assertTrue(review["spk_conflict"]["needs_review"])
        self.assertEqual(review["spk_conflict"]["line_ids"], ["11", "12", "14"])
        self.assertEqual(review["spk_conflict"]["recommended_gender"], "female")
        self.assertIn("female", review["spk_conflict"]["candidate_options"])
        self.assertIn("male", review["spk_conflict"]["candidate_options"])
        self.assertTrue(review["spk_conflict"]["candidate_options"]["female"])
        self.assertIn("#11", review["spk_conflict"]["review_reason"])
        audit = rep_fresh["scene_collision_audit"]
        self.assertEqual(audit["unassigned_gender_conflicts"], ["spk_conflict"])
        self.assertEqual(len(audit["blocked_speculative_merges"]), 1)
        self.assertEqual(audit["gender_conflicts"][0]["line_ids"], ["11", "12", "14"])

        # B) Pre-existing colliding mapping (both already V_M_Y1): MUST NOT silently move spk_conflict to V_M_Y2!
        voices_existing = {
            "elevenlabs": {
                "spk_lead": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
                "spk_conflict": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"},
            }
        }
        rep_existing = {"casting": {"speakers": cast_speakers}}
        with patch.object(ac, "load_voice_bank", return_value=FAKE_BANK):
            workflow.cast(
                {"lines": lines}, voices_existing, rep_existing,
                assign=True, resolve_batch_collisions=True,
                available_voice_ids={"V_M_Y1", "V_M_Y2", "V_M_M1", "V_F_M1", "V_F_M2"},
            )
        self.assertEqual(voices_existing["elevenlabs"]["spk_conflict"]["voice_id"], "V_M_Y1")
        self.assertEqual(voices_existing["elevenlabs"]["spk_conflict"]["archetype"], "male_young")
        audit_ex = rep_existing["scene_collision_audit"]
        self.assertEqual(audit_ex["resolved_count"], 0)
        self.assertEqual(audit_ex["unresolved_count"], 1)
        self.assertEqual(audit_ex["unresolved"][0]["reason"], "gender_conflict_requires_review")
        self.assertEqual(audit_ex["unresolved"][0]["conflict_line_ids"], ["11", "12", "14"])
        self.assertIn("female", audit_ex["unresolved"][0]["candidate_options"])

    def test_asd_disagree_with_empty_links_triggers_casting_review(self):
        script = {
            "lines": [
                {"id": "1", "speaker": "spk_x", "start": 1.0, "end": 3.0, "src": "One."},
                {"id": "2", "speaker": "spk_x", "start": 4.0, "end": 6.0, "src": "Two."},
                {"id": "3", "speaker": "spk_x", "start": 7.0, "end": 9.0, "src": "Three."},
            ]
        }
        report = {
            "casting": {
                "speakers": {
                    "spk_x": {
                        "archetype": "male_young", "gender": "male", "acoustic_gender": "male",
                        "f0_med_hz": 160.0, "voiced_sec": 5.0, "cast_source": "gemini_vision",
                        "visual_confidence": "high", "active_speaker_verified": True,
                    }
                }
            }
        }
        voices = {"elevenlabs": {"spk_x": {"voice_id": "V_M_Y1", "voice_name": "Bank_male_y1", "archetype": "male_young"}}}
        av_data = {
            "rows": {
                "1": {"id": "1", "speaker": "spk_x", "active": True, "flags": [], "links": []},
                "2": {"id": "2", "speaker": "spk_x", "active": True, "flags": ["ASD_DISAGREE"], "links": []},
                "3": {"id": "3", "speaker": "spk_x", "active": True, "flags": [], "links": []},
            }
        }
        with patch.object(ac, "load_voice_bank", return_value=FAKE_BANK):
            review = workflow.cast(script, voices, report, assign=False, av_data=av_data)
        self.assertTrue(review["spk_x"]["needs_review"])
        self.assertIn("ASD_DISAGREE", review["spk_x"]["av_conflicts"])
        self.assertEqual(review["spk_x"]["asd_disagree_line_ids"], ["2"])
        self.assertIn("ASD_DISAGREE", review["spk_x"]["review_reason"])
        self.assertEqual(len(report["scene_collision_audit"]["asd_disagree_speakers"]), 1)
        self.assertEqual(report["scene_collision_audit"]["asd_disagree_speakers"][0]["asd_disagree_line_ids"], ["2"])


class TestPlacedOverlapMetrics(unittest.TestCase):
    def test_exact_min_end_minus_max_start_nested_shifted_non_adjacent_and_dedup(self):
        fit_lines = [
            # Auditor Case 3: [0, 1] and [0.98, 2] -> mathematically exact 20ms (1.0 - 0.98 = 0.020000000000000018 in IEEE-754) -> MUST NOT trigger (> 0.02s strict)!
            {"id": "1", "speaker": "s1", "voice_id": "V1", "placed": [0.0, 1.0]},
            {"id": "2", "speaker": "s2", "voice_id": "V1", "placed": [0.98, 2.0]},
            # Also 21ms ([3.0, 4.0] & [3.979, 5.0]) -> MUST trigger (> 0.02s)!
            {"id": "3", "speaker": "s1", "voice_id": "V1", "placed": [3.0, 4.0]},
            {"id": "4", "speaker": "s2", "voice_id": "V1", "placed": [3.979, 5.0]},
            # Cross overlap from shifted-earlier line (0.12s)
            {"id": "10", "speaker": "s2", "voice_id": "V1", "placed": [5.08, 5.63]},
            {"id": "11", "speaker": "s1", "voice_id": "V1", "placed": [5.51, 6.76]},
            # Earlier-starting line placed before previous line's start (0.40s cross, shifted_earlier=True)
            {"id": "20", "speaker": "s1", "voice_id": "V1", "placed": [10.50, 11.50]},
            {"id": "21", "speaker": "s2", "voice_id": "V1", "placed": [10.20, 10.90]},
            # Nested (#31 inside #30 -> min(end)-max(start) = 0.93s, NOT 1.80s!) + non-adjacent self (#30 & #32 -> 0.50s)
            {"id": "30", "speaker": "s1", "voice_id": "V1", "placed": [20.00, 22.00]},
            {"id": "31", "speaker": "s2", "voice_id": "V1", "placed": [20.20, 21.13]},
            {"id": "32", "speaker": "s1", "voice_id": "V1", "placed": [21.50, 22.50]},
            # Different speaker voices, but per-line override makes #41 use V2 -> cross overlap with #40!
            {"id": "40", "speaker": "s3", "voice_id": "V2", "placed": [30.00, 31.00]},
            {"id": "41", "speaker": "s4", "voice_id": "V3", "placed": [30.70, 31.40]},
        ]
        script_lines = [
            {"id": row["id"], "speaker": row["speaker"], "start": row["placed"][0], "end": row["placed"][1],
             "src": "x", "uz": "x",
             **({"overrides": {"elevenlabs": {"voice_id": "V2"}}} if row["id"] == "41" else {})}
            for row in fit_lines
        ]
        voices_cfg = {"s1": {"voice_id": "V1"}, "s2": {"voice_id": "V1"}, "s3": {"voice_id": "V2"}, "s4": {"voice_id": "V3"}}
        ov = compute_placed_voice_overlaps(fit_lines, voices_cfg, threshold_s=0.02, script_lines=script_lines)

        got = {(p["line_a"], p["line_b"]): p for p in ov["pairs"]}
        self.assertEqual(len(ov["pairs"]), len(got))  # every pair strictly once
        self.assertEqual(set(got.keys()), {("3", "4"), ("10", "11"), ("20", "21"), ("30", "31"), ("30", "32"), ("40", "41")})
        self.assertEqual(ov["total_pairs"], 6)
        self.assertEqual(ov["cross_pairs"], 5)
        self.assertEqual(ov["self_pairs"], 1)
        self.assertNotIn(("1", "2"), got)  # exact 20ms [0,1] vs [0.98,2] MUST be excluded
        self.assertAlmostEqual(got[("3", "4")]["overlap_s"], 0.021, places=3)

        self.assertAlmostEqual(got[("10", "11")]["overlap_s"], 0.12, places=3)
        self.assertEqual(got[("10", "11")]["kind"], "cross")
        self.assertAlmostEqual(got[("20", "21")]["overlap_s"], 0.40, places=3)
        self.assertTrue(got[("20", "21")]["shifted_earlier"])
        self.assertAlmostEqual(got[("30", "31")]["overlap_s"], 0.93, places=3)
        self.assertTrue(got[("30", "31")]["nested"])
        self.assertAlmostEqual(got[("30", "32")]["overlap_s"], 0.50, places=3)
        self.assertEqual(got[("30", "32")]["kind"], "self")
        self.assertTrue(got[("30", "32")]["non_adjacent"])
        self.assertAlmostEqual(got[("40", "41")]["overlap_s"], 0.30, places=3)
        self.assertEqual(got[("40", "41")]["kind"], "cross")

        # Verify qa_dub.run_director_qa emits exact same 5 unique VOICE_OVERLAP issues!
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "mix" / "elevenlabs").mkdir(parents=True)
            (wd / "voices.json").write_text(json.dumps({"elevenlabs": {"model_id": "eleven_v4", **voices_cfg}}), encoding="utf-8")
            (wd / "mix" / "elevenlabs" / "fit.json").write_text(json.dumps({"lines": fit_lines}), encoding="utf-8")
            qa = qa_dub.run_director_qa(wd, {"lines": script_lines}, engine="elevenlabs")
            vo_issues = [it for it in qa["issues"] if it["code"] == "VOICE_OVERLAP"]
            self.assertEqual(len(vo_issues), 6)
            qa_pairs = {(it["line_a"], it["line_b"], it["overlap_kind"], it["overlap_s"]) for it in vo_issues}
            self.assertEqual(
                qa_pairs,
                {
                    ("3", "4", "cross", 0.021),
                    ("10", "11", "cross", 0.12),
                    ("20", "21", "cross", 0.40),
                    ("30", "31", "cross", 0.93),
                    ("30", "32", "self", 0.50),
                    ("40", "41", "cross", 0.30),
                },
            )

    def test_dub_stage_mix_and_check_exact_overlaps_without_changing_audio(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "01_separate").mkdir(parents=True)
            sr_mix = dub.SR_MIX
            sf.write(wd / "01_separate" / "vocals.wav", np.zeros((sr_mix * 8, 2), dtype=np.float32), sr_mix)
            sf.write(wd / "01_separate" / "no_vocals.wav", np.zeros((sr_mix * 8, 2), dtype=np.float32), sr_mix)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=128x96:duration=8", "-c:v", "libx264", str(wd / "movie.mp4")],
                check=True,
            )
            # Line 1 (s1, V1) lasts ~1.6s starting at 1.0s; Line 2 (s2, V1) starts at 1.4s lasting ~0.8s (nested cross!)
            # Line 3 (s1, V1) starts at 2.1s lasting ~0.8s (non-adjacent self with line 1!)
            lines = [
                {"id": "1", "speaker": "s1", "start": 1.0, "end": 2.6, "max_end": 3.0, "src": "First long.", "uz": "Birinchi uzun.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
                {"id": "2", "speaker": "s2", "start": 1.4, "end": 2.2, "max_end": 2.4, "src": "Nested.", "uz": "Ichma-ich.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
                {"id": "3", "speaker": "s1", "start": 2.1, "end": 2.9, "max_end": 3.5, "src": "Third.", "uz": "Uchinchi.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
            ]
            ps.ensure_line_uids(lines)
            script = {"lines": lines}
            voices = {
                "elevenlabs": {
                    "model_id": "eleven_v4", "language_code": "uz", "use_context": False,
                    "s1": {"voice_id": "V1", "voice_name": "SharedVoice", "stability": 0.48, "seed": 1986},
                    "s2": {"voice_id": "V1", "voice_name": "SharedVoice", "stability": 0.48, "seed": 1986},
                }
            }
            ps.atomic_write_json(wd / "script.json", script)
            ps.atomic_write_json(wd / "voices.json", voices)
            for row, dur in zip(lines, (1.6, 0.7, 0.7)):
                ovp = ps.override_path(wd, "elevenlabs", row)
                ovp.parent.mkdir(parents=True, exist_ok=True)
                sf.write(ovp, _tone(24000, dur, 220.0), 24000)

            args = SimpleNamespace(
                video=wd / "movie.mp4", work=wd, script=wd / "script.json", voices=wd / "voices.json",
                engine="elevenlabs", out_dir=wd / "out", mix_preset="balanced", dynamics=None,
                dialog_db=-20.0, match_orig_level=False, dialog_offset_db=1.5, duck_db=2.0,
                lufs=-16.0, max_tempo=1.15, keep_nonverbal=False, auto_keep_reactions=False,
                nonverbal_db=-4.0, studio_fx=False, allow_stale_audio=True,
            )
            dub.stage_mix(args)
            check = dub.stage_check(args)
            fit = dub.load_json(wd / "mix" / "elevenlabs" / "fit.json")
            qa = qa_dub.run_director_qa(wd, script, engine="elevenlabs")

            # Verify fit.json, check.json, and qa_dub.py report identical exact placed-interval overlaps!
            recomputed = compute_placed_voice_overlaps(fit["lines"], voices["elevenlabs"], threshold_s=0.02, script_lines=lines)
            self.assertGreaterEqual(recomputed["cross_pairs"], 1)
            self.assertEqual(fit["voice_overlaps"]["pairs"], recomputed["pairs"])
            self.assertEqual(check["voice_overlap_pairs"], recomputed["pairs"])
            self.assertEqual(qa["voice_overlaps"]["pairs"], recomputed["pairs"])
            # Specifically verify nested cross pair (#1/#2) is captured with min(end)-max(start)
            p12 = next(p for p in fit["voice_overlaps"]["pairs"] if (p["line_a"], p["line_b"]) == ("1", "2"))
            self.assertEqual(p12["kind"], "cross")
            self.assertTrue(p12["nested"])
            p1_row = next(r for r in fit["lines"] if r["id"] == "1")
            p2_row = next(r for r in fit["lines"] if r["id"] == "2")
            expected_ov = round(min(p1_row["placed"][1], p2_row["placed"][1]) - max(p1_row["placed"][0], p2_row["placed"][0]), 3)
            self.assertAlmostEqual(p12["overlap_s"], expected_ov, places=3)
            self.assertGreater(p2_row["cross_voice_overlap_s"], 0.02)
            # Audio stem & mix produced cleanly and bit-identical regardless of voice_id overlap reporting!
            mix_bytes_shared = (wd / "mix" / "elevenlabs" / "mix.wav").read_bytes()
            stem_bytes_shared = (wd / "mix" / "elevenlabs" / "dialog_stem.wav").read_bytes()
            mix_wav, sr = sf.read(wd / "mix" / "elevenlabs" / "mix.wav")
            self.assertEqual(sr, dub.SR_MIX)
            self.assertGreater(float(np.abs(mix_wav).max()), 0.01)

            voices_diff = copy.deepcopy(voices)
            voices_diff["elevenlabs"]["s2"]["voice_id"] = "V2"
            ps.atomic_write_json(wd / "voices.json", voices_diff)
            dub.stage_mix(args)
            self.assertEqual((wd / "mix" / "elevenlabs" / "mix.wav").read_bytes(), mix_bytes_shared)
            self.assertEqual((wd / "mix" / "elevenlabs" / "dialog_stem.wav").read_bytes(), stem_bytes_shared)
            fit_diff = dub.load_json(wd / "mix" / "elevenlabs" / "fit.json")
            self.assertEqual(fit_diff["voice_overlaps"]["cross_pairs"], 0)

    def test_dub_mix_manifest_voice_id_priority_and_override_wav_safety_match_qa(self):
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            (wd / "01_separate").mkdir(parents=True)
            (wd / "tts" / "elevenlabs" / "cache").mkdir(parents=True)
            sr_mix = dub.SR_MIX
            sf.write(wd / "01_separate" / "vocals.wav", np.zeros((sr_mix * 8, 2), dtype=np.float32), sr_mix)
            sf.write(wd / "01_separate" / "no_vocals.wav", np.zeros((sr_mix * 8, 2), dtype=np.float32), sr_mix)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=128x96:duration=8", "-c:v", "libx264", str(wd / "movie.mp4")],
                check=True,
            )
            lines = [
                {"id": "1", "speaker": "s1", "start": 1.0, "end": 2.6, "max_end": 3.0, "src": "One.", "uz": "Bir.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
                {"id": "2", "speaker": "s2", "start": 1.4, "end": 2.2, "max_end": 2.6, "src": "Two.", "uz": "Ikki.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
                {"id": "3", "speaker": "s3", "start": 1.5, "end": 2.3, "max_end": 2.7, "src": "Three.", "uz": "Uch.", "fx": "none", "emotion": {"el_tags": "[casual]"}},
            ]
            ps.ensure_line_uids(lines)
            script = {"lines": lines}
            # voices.json has 3 DIFFERENT voice_ids, but real TTS manifest WAVs for #1 & #2 share V_MAN_SHARED,
            # while #3 has a real override WAV on disk AND a STALE manifest entry with V_MAN_SHARED!
            voices = {
                "elevenlabs": {
                    "model_id": "eleven_v4", "language_code": "uz", "use_context": False,
                    "s1": {"voice_id": "V_CFG_1", "voice_name": "Cfg1", "stability": 0.48, "seed": 1986},
                    "s2": {"voice_id": "V_CFG_2", "voice_name": "Cfg2", "stability": 0.48, "seed": 1986},
                    "s3": {"voice_id": "V_CFG_3", "voice_name": "Cfg3", "stability": 0.48, "seed": 1986},
                }
            }
            w1 = wd / "tts" / "elevenlabs" / "cache" / "l1.wav"
            w2 = wd / "tts" / "elevenlabs" / "cache" / "l2.wav"
            w3_stale = wd / "tts" / "elevenlabs" / "cache" / "l3_stale.wav"
            sf.write(w1, _tone(24000, 1.5, 200.0), 24000)
            sf.write(w2, _tone(24000, 0.8, 260.0), 24000)
            sf.write(w3_stale, _tone(24000, 0.8, 300.0), 24000)
            ov3 = ps.override_path(wd, "elevenlabs", lines[2])
            ov3.parent.mkdir(parents=True, exist_ok=True)
            sf.write(ov3, _tone(24000, 0.8, 340.0), 24000)

            manifest = {
                "1": {"hash": "h1", "wav": str(w1), "text": "[casual] Bir.", "voice_id": "V_MAN_SHARED", "speed": 1.0},
                "2": {"hash": "h2", "wav": str(w2), "text": "[casual] Ikki.", "voice_id": "V_MAN_SHARED", "speed": 1.0},
                "3": {"hash": "h3", "wav": str(w3_stale), "text": "[casual] Uch.", "voice_id": "V_MAN_SHARED", "speed": 1.0},
            }
            ps.atomic_write_json(wd / "script.json", script)
            ps.atomic_write_json(wd / "voices.json", voices)
            ps.atomic_write_json(wd / "tts" / "elevenlabs" / "manifest.json", manifest)

            args = SimpleNamespace(
                video=wd / "movie.mp4", work=wd, script=wd / "script.json", voices=wd / "voices.json",
                engine="elevenlabs", out_dir=wd / "out", mix_preset="balanced", dynamics=None,
                dialog_db=-20.0, match_orig_level=False, dialog_offset_db=1.5, duck_db=2.0,
                lufs=-16.0, max_tempo=1.15, keep_nonverbal=False, auto_keep_reactions=False,
                nonverbal_db=-4.0, studio_fx=False, allow_stale_audio=True,
            )
            dub.stage_mix(args)
            check = dub.stage_check(args)
            fit = dub.load_json(wd / "mix" / "elevenlabs" / "fit.json")
            qa = qa_dub.run_director_qa(wd, script, engine="elevenlabs")

            by_id = {str(r["id"]): r for r in fit["lines"]}
            # Real TTS lines (#1, #2) MUST use manifest.voice_id over eng_vcfg!
            self.assertEqual(by_id["1"]["voice_id"], "V_MAN_SHARED")
            self.assertEqual(by_id["1"]["source"], "tts")
            self.assertEqual(by_id["2"]["voice_id"], "V_MAN_SHARED")
            self.assertEqual(by_id["2"]["source"], "tts")
            # Override WAV (#3) MUST NOT inherit stale manifest.voice_id!
            self.assertEqual(by_id["3"]["voice_id"], "V_CFG_3")
            self.assertEqual(by_id["3"]["source"], "override")

            # fit, check, and QA MUST all report the exact same 1 overlap (#1/#2) and NOT false-collide with #3!
            self.assertEqual(fit["voice_overlaps"]["total_pairs"], 1)
            self.assertEqual(fit["voice_overlaps"]["pairs"], check["voice_overlap_pairs"])
            self.assertEqual(fit["voice_overlaps"]["pairs"], qa["voice_overlaps"]["pairs"])
            pair = fit["voice_overlaps"]["pairs"][0]
            self.assertEqual((pair["line_a"], pair["line_b"], pair["voice_id"], pair["kind"]), ("1", "2", "V_MAN_SHARED", "cross"))

            # Legacy fit.json without "source" field MUST still give identical QA results (override WAV safe)!
            fit_legacy = copy.deepcopy(fit)
            for row in fit_legacy["lines"]:
                row.pop("source", None)
            ps.atomic_write_json(wd / "mix" / "elevenlabs" / "fit.json", fit_legacy)
            qa_legacy = qa_dub.run_director_qa(wd, script, engine="elevenlabs")
            self.assertEqual(qa_legacy["voice_overlaps"]["pairs"], fit["voice_overlaps"]["pairs"])


class TestStudioNeedsReviewUI(unittest.TestCase):
    def test_needs_review_batch_card_opens_and_refreshes_without_auto_tts(self):
        html = (ROOT / "studio" / "index.html").read_text(encoding="utf-8")
        # Extract renderBatchJobs and job_update blocks
        m_render = html.index("function renderBatchJobs(jobs)")
        m_load = html.index("async function loadProjects()", m_render)
        render_block = html[m_render:m_load]
        self.assertIn("j.status === 'ready' || j.status === 'needs_review'", render_block)
        self.assertIn("openProject('${j.project_id}')", render_block)
        self.assertIn("cursor:${canOpen ? 'pointer' : 'default'}", render_block)
        self.assertIn("j.status === 'needs_review' ? 'warn'", render_block)

        m_sse = html.index("es.addEventListener('job_update'")
        m_end = html.index("});", m_sse) + 3
        sse_block = html[m_sse:m_end]
        self.assertIn("j.status === 'ready' || j.status === 'needs_review'", sse_block)
        self.assertIn("loadProjects();", sse_block)
        self.assertIn("loadStatus();", sse_block)
        # Must NEVER auto-trigger TTS from job_update or renderBatchJobs!
        for forbidden in ("/tts", "runTts", "startTts", "synthesize", "--stages"):
            self.assertNotIn(forbidden, render_block)
            self.assertNotIn(forbidden, sse_block)

        # Also verify JS syntax & runtime behavior cleanly if node is available
        node_bin = subprocess.run(["which", "node"], capture_output=True, text=True)
        if node_bin.returncode == 0 and node_bin.stdout.strip():
            js_probe = (
                "const escapeHtml = s => String(s);\n"
                "let htmlOut = '', loaded = 0, statuses = 0, toasts = [];\n"
                "const box = { style: {} }, wrap = { set innerHTML(v){ htmlOut = v; } };\n"
                "const document = { getElementById: id => id === 'batchBox' ? box : wrap };\n"
                "const toast = m => toasts.push(m);\n"
                "const loadProjects = () => { loaded++; };\n"
                "const loadStatus = () => { statuses++; };\n"
                "let cachedStatus = null;\n"
                "let handler = null;\n"
                "const es = { addEventListener: (ev, fn) => { if (ev === 'job_update') handler = fn; } };\n"
                + render_block
                + "\n"
                + sse_block
                + "\n"
                "handler({ data: JSON.stringify({ job_id: 'j1', title: 'Clip', status: 'needs_review', project_id: 'p_123', message: 'Check', progress: 72 }) });\n"
                "if (!htmlOut.includes(\"openProject('p_123')\") || !htmlOut.includes('cursor:pointer')) process.exit(2);\n"
                "if (loaded !== 1 || statuses !== 1 || toasts.length !== 1) process.exit(3);\n"
                "handler({ data: JSON.stringify({ job_id: 'j2', title: 'Run', status: 'casting', project_id: 'p_999', message: 'Work', progress: 40 }) });\n"
                "if (htmlOut.includes(\"openProject('p_999')\")) process.exit(4);\n"
                "if (loaded !== 1 || statuses !== 1) process.exit(5);\n"
            )
            res = subprocess.run([node_bin.stdout.strip(), "-e", js_probe], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"node probe failed: {res.stderr}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
