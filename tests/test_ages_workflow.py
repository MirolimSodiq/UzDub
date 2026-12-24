import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import auto_cast as ac  # noqa: E402
import casting_policy as cp  # noqa: E402
import workflow as wf  # noqa: E402


SYNTH_BANK = {
    "retired_voice_ids": [],
    "retired_voice_names": [],
    "archetypes": {
        "female_young": {"voice_id": "v_young_1", "voice_name": "Synth_female_young_1"},
        "female_mid": {
            "voices": [
                {"voice_id": "v_adult_1", "voice_name": "Synth_female_adult_1", "age_band": "adult"},
                {"voice_id": "v_ya_1", "voice_name": "Synth_female_studio", "age_band": "young_adult"},
            ],
        },
    },
}


class TestAgesWorkflow(unittest.TestCase):
    def test_young_blocks_adult_and_mature_but_allows_young_adult_and_unknown_unchanged(self):
        self.assertFalse(
            cp.age_group_compatible(
                "female_young", "female_mid", "Synth_female_adult_1",
                want_age_band="young", cand_age_band="adult", cand_voice_id="v_adult_1", bank_cfg=SYNTH_BANK,
            )
        )
        self.assertFalse(
            cp.age_group_compatible(
                "female_young", "female_mid", "Synth_female_mature_1",
                want_age_band="young", cand_age_band="mature_adult", cand_voice_id="v_mature_1", bank_cfg=SYNTH_BANK,
            )
        )
        self.assertTrue(
            cp.age_group_compatible(
                "female_young", "female_mid", "Synth_female_studio",
                want_age_band="young", cand_age_band="young_adult", cand_voice_id="v_ya_1", bank_cfg=SYNTH_BANK,
            )
        )
        # Unlabelled / unknown age remains unchanged
        self.assertTrue(
            cp.age_group_compatible(
                "female_young", "female_mid", "Synth_female_adult_1",
                want_age_band="unknown", cand_age_band="adult", cand_voice_id="v_adult_1", bank_cfg=SYNTH_BANK,
            )
        )

    def test_young_collision_uses_young_adult_backup_or_unresolved_never_steals_adult(self):
        script = {
            "meta": {"speaker_names": {"s_girl_a": "Schoolgirl A", "s_girl_b": "Schoolgirl B"}},
            "lines": [
                {"id": "1", "speaker": "s_girl_a", "start": 0.0, "end": 2.0, "src": "My mom wrote this note for class."},
                {"id": "2", "speaker": "s_girl_b", "start": 2.5, "end": 4.0, "src": "I forgot my homework for my teacher."},
            ],
        }
        voices = {
            "elevenlabs": {
                "s_girl_a": {"voice_id": "v_young_1", "voice_name": "Synth_female_young_1", "archetype": "female_young"},
                "s_girl_b": {"voice_id": "v_young_1", "voice_name": "Synth_female_young_1", "archetype": "female_young"},
            }
        }
        with patch.object(ac, "load_voice_bank", return_value=SYNTH_BANK):
            rep = {}
            res = wf.cast(script, copy.deepcopy(voices), rep, assign=True, resolve_batch_collisions=True)
            # s_girl_b moves to young_adult backup, NOT adult
            self.assertEqual(res["s_girl_b"]["current_id"], "v_ya_1")
            self.assertEqual(res["s_girl_b"]["voice_id"], "v_ya_1")
            self.assertNotEqual(res["s_girl_b"]["current_id"], "v_adult_1")

            # If young_adult is also unavailable, collision stays unresolved and never assigns adult
            rep2 = {}
            res2 = wf.cast(
                script, copy.deepcopy(voices), rep2,
                assign=True, resolve_batch_collisions=True, available_voice_ids={"v_young_1", "v_adult_1"},
            )
            self.assertNotEqual(res2["s_girl_b"]["current_id"], "v_adult_1")
            self.assertEqual(rep2["scene_collision_audit"]["unresolved_count"], 1)
            self.assertEqual(rep2["scene_collision_audit"]["unresolved"][0]["reason"], "no_free_compatible_voice")
            self.assertTrue(res2["s_girl_b"]["needs_review"])

    def test_mature_incompatible_current_replaced_on_assign_and_respected_when_protected_or_no_assign(self):
        script = {
            "meta": {"speaker_names": {"s_mat": "Older Teacher"}},
            "lines": [
                {"id": "1", "speaker": "s_mat", "start": 0.0, "end": 3.0, "src": "A woman my age should not be doing this."},
            ],
        }
        base_voices = {
            "elevenlabs": {
                "s_mat": {"voice_id": "v_ya_1", "voice_name": "Synth_female_studio", "archetype": "female_mid"},
            }
        }
        with patch.object(ac, "load_voice_bank", return_value=SYNTH_BANK):
            # assign=True replaces incompatible young_adult with compatible adult, marks review, syncs voice_id/voice_name
            v1 = copy.deepcopy(base_voices)
            res1 = wf.cast(script, v1, {}, assign=True, resolve_batch_collisions=True)
            self.assertEqual(v1["elevenlabs"]["s_mat"]["voice_id"], "v_adult_1")
            self.assertEqual(res1["s_mat"]["current_id"], "v_adult_1")
            self.assertEqual(res1["s_mat"]["voice_id"], "v_adult_1")
            self.assertEqual(res1["s_mat"]["voice_name"], "Synth_female_adult_1")
            self.assertTrue(res1["s_mat"]["needs_review"])

            # assign=False does not auto-switch
            v2 = copy.deepcopy(base_voices)
            res2 = wf.cast(script, v2, {}, assign=False)
            self.assertEqual(v2["elevenlabs"]["s_mat"]["voice_id"], "v_ya_1")
            self.assertEqual(res2["s_mat"]["age_fit"]["status"], "age_mismatch_blocked")

            # locked / manual / confirmed respected
            for flag in ("locked", "manual", "confirmed"):
                v_prot = copy.deepcopy(base_voices)
                v_prot["elevenlabs"]["s_mat"][flag] = True
                res_p = wf.cast(script, v_prot, {}, assign=True, resolve_batch_collisions=True)
                self.assertEqual(v_prot["elevenlabs"]["s_mat"]["voice_id"], "v_ya_1")
                self.assertEqual(res_p["s_mat"]["voice_id"], "v_ya_1")

            # No compatible available new candidate -> explicitly flagged unresolved + blocked for review
            v3 = copy.deepcopy(base_voices)
            res3 = wf.cast(
                script, v3, {}, assign=True, resolve_batch_collisions=True, available_voice_ids={"v_ya_1"},
            )
            self.assertEqual(v3["elevenlabs"]["s_mat"]["voice_id"], "v_ya_1")
            self.assertTrue(res3["s_mat"]["needs_review"])
            self.assertTrue(res3["s_mat"].get("unresolved_age_mismatch"))
            self.assertEqual(res3["s_mat"]["age_fit"]["status"], "age_mismatch_blocked")


if __name__ == "__main__":
    unittest.main()
