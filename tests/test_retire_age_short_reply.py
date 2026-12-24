#!/usr/bin/env python3
"""Offline regression tests for:
1) Retiring UzBank_female_young (oyok9vPOzSqmPaxjxGyJ / studio_female_2.mp3) ONLY, keeping UzBank_dub_female_young_1.
2) Age-band + character-role + active-speaker Vision casting & blocking young/mature mismatches.
3) General short-response context classification, aspirated-tag prevention, offline breath-only/missing-vocal SYNTH detection,
   and pre-release QA without blind paid retries.

100% offline (DUB_OFFLINE=1, 0 paid API calls), never mutates active project files or audio.
"""
from __future__ import annotations

import asyncio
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
from aiohttp.test_utils import TestClient, TestServer

os.environ["DUB_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import auto_cast as ac  # noqa: E402
import casting_policy as cp  # noqa: E402
import delivery_engine as de  # noqa: E402
import director  # noqa: E402
import dub  # noqa: E402
import pipeline_state as ps  # noqa: E402
import qa_dub  # noqa: E402
import translation_qa as tqa  # noqa: E402
import voice_direction as vd  # noqa: E402
import workflow  # noqa: E402
from studio import editor_api, server  # noqa: E402

ps.activate_offline()

RETIRED_VID = "oyok9vPOzSqmPaxjxGyJ"
ACTIVE_YOUNG_VID = "BgBUvd6NrJOKcL6YNy4g"
ADULT_FEMALE_VID = "kKlD8o1eNHDvE6cDap6N"
STUDIO_FEMALE_1_VID = "HFR5wbmYTYP6fhDb1BHG"


def _voiced_tone(dur_s: float, sr: int = 24000, freq: float = 210.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    y = amp * (0.65 * np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(2 * np.pi * 2 * freq * t) + 0.10 * np.sin(2 * np.pi * 3 * freq * t))
    return y.astype(np.float32)


def _breath_only_hhh(dur_s: float, sr: int = 24000, amp: float = 0.08, seed: int = 7) -> np.ndarray:
    """Simulates a breath-only aspirated exhale ('hhh') with high-frequency aspiration and no periodic vowel."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    x = rng.standard_normal(n).astype(np.float32)
    # High-pass emphasize aspiration band (~2.5-6 kHz)
    hp = np.diff(x, prepend=0.0).astype(np.float32)
    hp /= max(float(np.max(np.abs(hp))), 1e-6)
    env = np.hanning(n).astype(np.float32) if n > 4 else np.ones(n, dtype=np.float32)
    return (hp * env * amp).astype(np.float32)


def _make_dummy_video(path: Path, dur_s: float = 4.0) -> None:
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


class TestRetiredVoiceExclusion(unittest.TestCase):
    def test_voice_bank_retires_only_studio_female_2_and_cleans_female_mid_alt(self):
        bank = ac.load_voice_bank()
        archs = bank["archetypes"]

        # Retired voice excluded from ALL active archetypes
        all_active = [
            (arch, vid, vname)
            for arch, cfg in archs.items()
            for vid, vname in ac.iter_archetype_voices(arch, cfg)
        ]
        active_ids = {vid for _, vid, _ in all_active}
        active_names = {vname for _, _, vname in all_active}
        self.assertNotIn(RETIRED_VID, active_ids)
        self.assertNotIn("UzBank_female_young", active_names)

        # UzBank_dub_female_young_1 MUST remain active in female_young, and NOT in female_mid!
        self.assertIn(ACTIVE_YOUNG_VID, active_ids)
        self.assertIn("UzBank_dub_female_young_1", active_names)
        fmid_ids = {vid for vid, _ in ac.iter_archetype_voices("female_mid", archs["female_mid"])}
        self.assertNotIn(ACTIVE_YOUNG_VID, fmid_ids)
        self.assertIn(ADULT_FEMALE_VID, fmid_ids)

        # is_retired_voice precision: ONLY UzBank_female_young / oyok9vPOzSqmPaxjxGyJ / studio_female_2.mp3
        self.assertTrue(ac.is_retired_voice(voice_id=RETIRED_VID))
        self.assertTrue(ac.is_retired_voice(voice_name="UzBank_female_young"))
        self.assertTrue(ac.is_retired_voice(sample_file="voice_bank_samples/studio_female_2.mp3"))
        self.assertFalse(ac.is_retired_voice(voice_id=ACTIVE_YOUNG_VID, voice_name="UzBank_dub_female_young_1"))

    def test_retired_excluded_from_casting_fallbacks_locks_and_ui_pickers(self):
        # Even if a stale bank or ElevenLabs API list still contains the retired voice, every path excludes it!
        stale_bank = copy.deepcopy(ac.load_voice_bank())
        stale_bank["archetypes"]["female_young"]["alt_voice_id"] = RETIRED_VID
        stale_bank["archetypes"]["female_young"]["alt_voice_name"] = "UzBank_female_young"
        stale_bank["archetypes"]["female_young"]["voices"].append(
            {"voice_id": RETIRED_VID, "voice_name": "UzBank_female_young", "sample_file": "voice_bank_samples/studio_female_2.mp3"}
        )

        # 1) iter_archetype_voices
        fy_voices = ac.iter_archetype_voices("female_young", stale_bank["archetypes"]["female_young"])
        self.assertEqual([vid for vid, _ in fy_voices], [ACTIVE_YOUNG_VID])

        # 2) match_elevenlabs_voice (even when active bank voice already used & EL API returns retired voice!)
        el_voices = [
            {"voice_id": RETIRED_VID, "name": "UzBank_female_young", "labels": {"gender": "female", "age": "young"}},
            {"voice_id": "V_EL_OTHER_YOUNG", "name": "OtherYoung", "labels": {"gender": "female", "age": "young"}},
        ]
        vid, vname = ac.match_elevenlabs_voice("female_young", stale_bank, el_voices, used_ids={ACTIVE_YOUNG_VID})
        self.assertNotEqual(vid, RETIRED_VID)
        self.assertNotEqual(vname, "UzBank_female_young")

        # 3) _match_voice_lock ignores retired locks
        locks = {
            "sarah": {"voice_id": RETIRED_VID, "voice_name": "UzBank_female_young", "gender": "female", "embedding": [1.0, 0.0]},
        }
        self.assertIsNone(server._match_voice_lock("sarah", "female", [1.0, 0.0], locks, set()))

        # 4) Studio & Editor UI pickers exclude retired voice and keep UzBank_dub_female_young_1
        bank_entries, _ = server._load_voice_bank_speakers()
        self.assertNotIn(RETIRED_VID, {v["voice_id"] for v in bank_entries.values()})
        self.assertIn(ACTIVE_YOUNG_VID, {v["voice_id"] for v in bank_entries.values()})

        ed_voices = editor_api._load_voice_catalog()
        self.assertNotIn(RETIRED_VID, {v["voice_id"] for v in ed_voices})
        self.assertIn(ACTIVE_YOUNG_VID, {v["voice_id"] for v in ed_voices})

    def test_stale_retired_blocks_new_synthesis_but_allows_offline_playback_and_remix(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "hist_proj"
            out_dir = Path(td) / "out"
            (w / "01_separate").mkdir(parents=True)
            (w / "tts/elevenlabs/cache").mkdir(parents=True)
            video = w / "source.mp4"
            _make_dummy_video(video, 4.0)
            sr = 44100
            sf.write(w / "01_separate/vocals.wav", np.zeros((sr * 4, 2), dtype=np.float32), sr)
            sf.write(w / "01_separate/no_vocals.wav", np.zeros((sr * 4, 2), dtype=np.float32), sr)

            script = {
                "meta": {"title": "hist_proj"},
                "lines": [
                    {
                        "id": "1", "speaker": "s1", "start": 0.5, "end": 1.4, "max_end": 2.0,
                        "src": "Hi there.", "uz": "Salom.", "tts_text": "Salom.",
                        "fx": "cinema_close", "emotion": {"el_tags": "[casual]"},
                    }
                ],
            }
            voices = {
                "elevenlabs": {
                    "model_id": "eleven_v4", "language_code": "uz", "use_context": False,
                    "s1": {"voice_id": RETIRED_VID, "voice_name": "UzBank_female_young", "archetype": "female_young", "stability": 0.48, "seed": 1986},
                }
            }
            sp = w / "script.json"
            vp = w / "voices.json"
            sp.write_text(json.dumps(script), encoding="utf-8")
            vp.write_text(json.dumps(voices), encoding="utf-8")

            # 1) Missing WAV -> stage_tts MUST block synthesis with actionable RETIRED_VOICE message
            args = SimpleNamespace(
                video=video, work=w, script=sp, voices=vp, engine="elevenlabs",
                lines=None, force=False, allow_paid=True, paid_char_budget=10000, tts_workers=1,
                tests_dir=None,
            )
            with self.assertRaises(SystemExit) as ctx:
                dub.stage_tts(args)
            self.assertIn("RETIRED_VOICE", str(ctx.exception))
            self.assertIn("UzBank_dub_female_young_1", str(ctx.exception))

            # 2) Editor TTS helper also blocks retired voice
            with self.assertRaises(RuntimeError) as ctx_ed:
                editor_api._generate_tts_wav(RETIRED_VID, "Salom.", "[casual]", 0.48, w / "x.wav")
            self.assertIn("RETIRED_VOICE", str(ctx_ed.exception))

            # 3) Batch TTS review blocker flags retired speaker before paid TTS
            blockers = server.collect_batch_tts_review_blockers(script["lines"], voices, ["s1"])
            self.assertTrue(blockers["blocked"])
            self.assertIn("s1", blockers["retired_speakers"])

            # 4) Historical cached WAV present -> offline playback, cached stage_tts, and remix STILL SUCCEED!
            job = ps.final_job(dub.job_for, "elevenlabs", voices, script["lines"], 0)
            h = dub.job_hash(job)
            cached_wav = w / "tts/elevenlabs/cache" / f"{h}.wav"
            sf.write(cached_wav, _voiced_tone(0.65, sr=24000, freq=260.0), 24000)
            manifest = {
                "1": {
                    "hash": h, "wav": str(cached_wav), "text": job["text"], "voice_id": RETIRED_VID,
                    "wav_fingerprint": ps.file_fingerprint(cached_wav),
                }
            }
            (w / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            # Cached stage_tts (no new synthesis!) succeeds
            dub.stage_tts(args)
            # Offline remix succeeds
            mix_args = SimpleNamespace(
                video=video, work=w, script=sp, voices=vp, engine="elevenlabs", out_dir=out_dir,
                max_tempo=1.25, dialog_db=-20.0, match_orig_level=False, dialog_offset_db=0.0,
                mix_preset="balanced", dynamics=0.0, duck_db=2.0, lufs=-16.0,
                keep_nonverbal=False, auto_keep_reactions=False, dynamic_crowd_duck=True,
                studio_fx=False, nonverbal_db=0.0, allow_stale_audio=True,
            )
            dub.stage_mix(mix_args)
            self.assertTrue((out_dir / "dub_elevenlabs.mp4").is_file())

            # QA emits actionable RETIRED_VOICE error for historical project
            qa = qa_dub.run_director_qa(w, script, engine="elevenlabs")
            self.assertIn("RETIRED_VOICE", qa["by_code"])

            # Review API allows offline listen of historical take, blocks confirming retired voice
            async def _check_review_api():
                with patch.object(server, "WORK_DIR", w.parent):
                    async with TestClient(TestServer(server.create_app())) as c:
                        resp_listen = await c.get("/api/projects/hist_proj/review/listen", params={"track": "take", "line": "1"})
                        self.assertEqual(resp_listen.status, 200)
                        resp_confirm = await c.post(
                            "/api/projects/hist_proj/review",
                            json={"action": "confirm", "speaker": "s1", "voice_id": RETIRED_VID},
                        )
                        self.assertEqual(resp_confirm.status, 400)
            asyncio.run(_check_review_api())


class TestAgeBandAndRoleCasting(unittest.TestCase):
    def test_older_woman_with_high_f0_blocks_schoolgirl_and_studio_female_1(self):
        # Synthetic drama (different film): older judge/grandmother with high shrill F0=315Hz
        lines = [
            {"id": "1", "speaker": "spk_judge", "start": 10.0, "end": 13.0, "src": "At my age, I have seen enough nonsense in this courtroom."},
            {"id": "2", "speaker": "spk_student", "start": 14.0, "end": 16.0, "src": "My mom wrote this note for me to miss class."},
        ]
        ev_judge = cp.infer_speaker_age_evidence(
            [lines[0]], character_name="Older Judge", av_status="av_not_run",
            f0_med_hz=315.0, f0_p25_hz=265.0, voiced_sec=2.6, gender="female",
        )
        self.assertEqual(ev_judge["age_band"], "mature_adult")
        self.assertEqual(ev_judge["evidence_level"], "high")
        self.assertFalse(ev_judge["verified"])  # AV_NOT_RUN -> NEVER verified!
        self.assertIn("AV_NOT_RUN", ev_judge["flags"])

        # Student talking about 'my mom' -> young (NOT mother!)
        ev_student = cp.infer_speaker_age_evidence(
            [lines[1]], character_name="Witness Girl", av_status="av_not_run",
            f0_med_hz=255.0, voiced_sec=1.8, gender="female",
        )
        self.assertEqual(ev_student["age_band"], "young")
        self.assertFalse(ev_student["verified"])

        bank = ac.load_voice_bank()
        # Mature adult MUST block schoolgirl AND studio_female_1 (young_adult)
        self.assertFalse(cp.age_group_compatible("female_mid", "female_young", "UzBank_dub_female_young_1", want_age_band="mature_adult", cand_voice_id=ACTIVE_YOUNG_VID, bank_cfg=bank))
        self.assertFalse(cp.age_group_compatible("female_mid", "female_mid", "UzBank_female_studio", want_age_band="mature_adult", cand_voice_id=STUDIO_FEMALE_1_VID, bank_cfg=bank))
        self.assertTrue(cp.age_group_compatible("female_mid", "female_mid", "UzBank_dub_female_1", want_age_band="mature_adult", cand_voice_id=ADULT_FEMALE_VID, bank_cfg=bank))

        # Scene-aware assignment uses adult UzBank_dub_female_1 with adult_backup_for_mature review, never young/studio_female_1
        script = {
            "meta": {"speaker_names": {"spk_judge": "Older Judge", "spk_student": "Witness Girl"}},
            "characters": {
                "spk_judge": {"name": "Older Judge", "gender": "female", "archetype": "female_young"},  # wrong F0 guess!
                "spk_student": {"name": "Witness Girl", "gender": "female", "archetype": "female_young"},
            },
            "lines": lines,
        }
        voices = {"elevenlabs": {}}
        report = {
            "casting": {
                "speakers": {
                    "spk_judge": {"archetype": "female_young", "gender": "female", "f0_med_hz": 315.0, "voiced_sec": 2.6, "character_name": "Older Judge"},
                    "spk_student": {"archetype": "female_young", "gender": "female", "f0_med_hz": 255.0, "voiced_sec": 1.8, "character_name": "Witness Girl"},
                }
            }
        }
        review = workflow.cast(script, voices, report, assign=True, resolve_batch_collisions=True)
        self.assertEqual(voices["elevenlabs"]["spk_judge"]["voice_id"], ADULT_FEMALE_VID)
        self.assertEqual(voices["elevenlabs"]["spk_student"]["voice_id"], ACTIVE_YOUNG_VID)
        self.assertEqual(review["spk_judge"]["age_fit"]["status"], "adult_backup_for_mature")
        self.assertTrue(review["spk_judge"]["needs_review"])
        self.assertEqual(review["spk_judge"]["av_status"], "av_not_run")

    def test_unknown_age_low_evidence_and_locked_mismatch_warning(self):
        # Speaker with only F0 (no dialogue/role/Vision cues) -> unknown age, low evidence, never verified
        ev_unknown = cp.infer_speaker_age_evidence(
            [{"id": "1", "speaker": "s0", "start": 0.0, "end": 1.0, "src": "Okay, let's go."}],
            character_name="", av_status="av_not_run", f0_med_hz=270.0, voiced_sec=0.8, gender="female",
        )
        self.assertEqual(ev_unknown["age_band"], "unknown")
        self.assertEqual(ev_unknown["evidence_level"], "low")
        self.assertFalse(ev_unknown["verified"])
        self.assertIn("UNKNOWN_AGE", ev_unknown["flags"])
        self.assertIn("LOW_AGE_EVIDENCE", ev_unknown["flags"])
        self.assertIn("AV_NOT_RUN", ev_unknown["flags"])

        # Vision weight respects active-speaker verification (verified vs AV_NOT_RUN)
        ev_vis_ver = cp.infer_speaker_age_evidence(
            [{"id": "1", "speaker": "s0", "start": 0.0, "end": 1.0, "src": "Sit down."}],
            vision_age_band="mature_adult", vision_confidence="high", cast_source="gemini_vision",
            av_status="verified", gender="female",
        )
        ev_vis_unver = cp.infer_speaker_age_evidence(
            [{"id": "1", "speaker": "s0", "start": 0.0, "end": 1.0, "src": "Sit down."}],
            vision_age_band="mature_adult", vision_confidence="high", cast_source="gemini_vision",
            av_status="av_not_run", gender="female",
        )
        self.assertTrue(ev_vis_ver["verified"])
        self.assertFalse(ev_vis_unver["verified"])
        self.assertIn("AV_NOT_RUN", ev_vis_unver["flags"])

        # Locked choice is respected (NOT overwritten) while emitting a visible warning
        script = {
            "meta": {"speaker_names": {"s_elder": "Grandmother"}},
            "lines": [{"id": "1", "speaker": "s_elder", "start": 1.0, "end": 3.0, "src": "A woman my age needs rest."}],
        }
        voices = {
            "elevenlabs": {
                "s_elder": {
                    "voice_id": ACTIVE_YOUNG_VID, "voice_name": "UzBank_dub_female_young_1",
                    "archetype": "female_young", "locked": True,
                }
            }
        }
        review = workflow.cast(script, voices, {}, assign=True, resolve_batch_collisions=True)
        self.assertEqual(voices["elevenlabs"]["s_elder"]["voice_id"], ACTIVE_YOUNG_VID)
        self.assertEqual(review["s_elder"]["age_fit"]["status"], "locked_age_mismatch_warning")
        self.assertTrue(bool(review["s_elder"]["locked_warning"]))

        # When NO compatible voice exists in bank, never bypasses to schoolgirl/child
        young_only_bank = {
            "archetypes": {
                "female_young": {"gender": "female", "age_band": "young", "voice_id": ACTIVE_YOUNG_VID, "voice_name": "UzBank_dub_female_young_1"},
                "child": {"gender": "child", "age_band": "child", "voice_id": "V_CHILD", "voice_name": "UzBank_child"},
            }
        }
        vid, _ = ac.match_elevenlabs_voice("female_mid", young_only_bank, [], used_ids=set(), age_band="mature_adult")
        self.assertEqual(vid, "")


class TestShortResponsesAndOfflineVocalQA(unittest.TestCase):
    def test_short_response_context_distinctions_across_films(self):
        # 1) Address acknowledgment (tight 0.46s slot -> Labbay?, NOT Ha, eshitaman.)
        l1 = {"id": "1", "speaker": "s0", "start": 1.60, "end": 2.12, "src": "Excuse me.", "uz": "Kechirasiz."}
        l2 = {"id": "2", "speaker": "s1", "start": 2.52, "end": 2.84, "max_end": 2.98, "src": "Oh, yeah?", "uz": "Ha?", "emotion": {"el_tags": "[curious]"}}
        ev2 = tqa.evaluate_short_response_line(l2, prev_line=l1)
        self.assertEqual(ev2["context"]["kind"], "address_acknowledgment")
        self.assertTrue(ev2["context"]["allow_labbay"])
        self.assertEqual(ev2["suggested_uz"], "Labbay?")
        self.assertEqual(ev2["suggested_tags"], "[casual]")
        self.assertTrue(any(i["subcode"] == "FRAGILE_ADDRESS_ACK" for i in ev2["issues"]))

        # 2) Long form 'Ha, eshitaman.' rejected on tight slot, accepted when enough time (>=0.95s)
        l2_long_tight = {**l2, "uz": "Ha, eshitaman.", "tts_text": "Ha, eshitaman."}
        ev_tight = tqa.evaluate_short_response_line(l2_long_tight, prev_line=l1, avail_s=0.46)
        self.assertTrue(any(i["subcode"] == "LONG_ACK_TOO_TIGHT" for i in ev_tight["issues"]))
        ev_roomy = tqa.evaluate_short_response_line(l2_long_tight, prev_line=l1, avail_s=1.20)
        self.assertEqual(ev_roomy["issues"], [])

        # 3) Another film: detective calling witness by name -> 'Yes?' = address_acknowledgment
        d1 = {"id": "10", "speaker": "det", "start": 10.0, "end": 10.5, "src": "Sarah?"}
        d2 = {"id": "11", "speaker": "wit", "start": 10.8, "end": 11.2, "max_end": 11.7, "src": "Yes?", "uz": "Ha?"}
        ev_det = tqa.evaluate_short_response_line(d2, prev_line=d1)
        self.assertEqual(ev_det["context"]["kind"], "address_acknowledgment")
        self.assertEqual(ev_det["suggested_uz"], "Labbay?")

        # 4) Interrupted direction (#4 'Yeah, it's-' -> 'Ha, ana...') MUST NOT become Labbay
        l3 = {"id": "3", "speaker": "s0", "start": 3.04, "end": 4.90, "src": "Do you know where room 17 French is?"}
        l4 = {"id": "4", "speaker": "s1", "start": 5.06, "end": 5.36, "src": "Yeah, it's-", "uz": "Ha, ana..."}
        ev4 = tqa.evaluate_short_response_line(l4, prev_line=l3)
        self.assertEqual(ev4["context"]["kind"], "interrupted_direction")
        self.assertFalse(ev4["context"]["allow_labbay"])
        self.assertEqual(ev4["issues"], [])

        # 5) Confirming 'Yes.' / 'Yeah.' MUST NOT blanket-convert to Labbay; misapplied Labbay is flagged!
        q1 = {"id": "20", "speaker": "det", "start": 20.0, "end": 21.5, "src": "Did you lock the door?"}
        a1 = {"id": "21", "speaker": "wit", "start": 21.8, "end": 22.1, "src": "Yes.", "uz": "Ha."}
        ev_conf = tqa.evaluate_short_response_line(a1, prev_line=q1)
        self.assertEqual(ev_conf["context"]["kind"], "confirming_agreement")
        self.assertFalse(ev_conf["context"]["allow_labbay"])
        ev_bad_labbay = tqa.evaluate_short_response_line({**a1, "uz": "Labbay."}, prev_line=q1)
        self.assertTrue(any(i["subcode"] == "MISAPPLIED_LABBAY" for i in ev_bad_labbay["issues"]))

        # 6) Sarcastic challenge 'Oh, yeah?' after boast -> NOT Labbay
        b1 = {"id": "30", "speaker": "rival", "start": 30.0, "end": 31.5, "src": "You can't beat me."}
        b2 = {"id": "31", "speaker": "hero", "start": 31.8, "end": 32.3, "src": "Oh, yeah?", "uz": "Shunaqami?"}
        ev_chal = tqa.evaluate_short_response_line(b2, prev_line=b1)
        self.assertEqual(ev_chal["context"]["kind"], "challenge_or_disbelief")
        self.assertFalse(ev_chal["context"]["allow_labbay"])

        # 7) Negative ('No.') & Proper name ('You're Frankie.' -> 'Frenki.') -> NOT Labbay
        ev_neg = tqa.evaluate_short_response_line({"id": "19", "speaker": "s3", "start": 34.9, "end": 35.2, "src": "No.", "uz": "Yo'q!"})
        self.assertEqual(ev_neg["context"]["kind"], "negative_refusal")
        self.assertFalse(ev_neg["context"]["allow_labbay"])

        ev_name = tqa.evaluate_short_response_line({"id": "82", "speaker": "s10", "start": 205.1, "end": 205.8, "src": "You're Frankie.", "uz": "Frenki."})
        self.assertEqual(ev_name["context"]["kind"], "proper_name_or_call")
        self.assertFalse(ev_name["context"]["allow_labbay"])

    def test_prevent_aspirated_and_fragile_tags_on_short_replies(self):
        # Fragile '[curious] Ha?' -> stripped to '[casual]'
        plan_ha = de.resolve_delivery_plan(
            {"id": "2", "start": 2.52, "end": 2.84, "src": "Oh, yeah?", "uz": "Ha?", "emotion": {"el_tags": "[curious]"}},
            analysis={"delivery_style": "normal", "orig_rel_db": 2.0},
        )
        self.assertEqual(plan_ha["el_tags"], "[casual]")
        self.assertIn("prevented_fragile_tag_on_short_reply", plan_ha["adjustments"])

        # Aspirated '[sighs]' on short reply 'Labbay?' -> stripped to '[casual]'
        plan_sigh = de.resolve_delivery_plan(
            {"id": "2", "start": 2.52, "end": 2.84, "src": "Oh, yeah?", "uz": "Labbay?", "emotion": {"el_tags": "[sighs]"}},
            analysis={"delivery_style": "normal", "orig_rel_db": 1.0},
        )
        self.assertEqual(plan_sigh["el_tags"], "[casual]")
        self.assertIn("prevented_aspirated_tag_on_short_reply", plan_sigh["adjustments"])

        # Manual override is respected
        plan_man = de.resolve_delivery_plan(
            {"id": "2", "start": 2.52, "end": 2.84, "src": "Oh, yeah?", "uz": "Ha?", "emotion": {"el_tags": "[curious]"}, "manual_delivery_override": True},
            analysis={"delivery_style": "normal", "orig_rel_db": 2.0},
        )
        self.assertEqual(plan_man["el_tags"], "[curious]")

    def test_offline_breath_only_and_missing_vocal_detection_no_blind_paid_retry(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "synth_qa"
            (w / "01_separate").mkdir(parents=True)
            (w / "tts/elevenlabs/cache").mkdir(parents=True)
            sr = 24000

            # 1) Short breath-only 'hhh' (0.24s — shorter than old 0.28s cutoff!) AND 0.45s breath-only
            hhh_short = w / "tts/elevenlabs/cache/hhh_short.wav"
            sf.write(hhh_short, _breath_only_hhh(0.24, sr=sr), sr)
            res_short = de.detect_missing_vocal_content(hhh_short, expected_text="Ha?", delivery_style="normal")
            self.assertFalse(res_short["ok"])
            self.assertEqual(res_short["code"], "BREATH_ONLY_REPLY")

            # verify_tts_delivery catches it even below 0.28s!
            ver_short = de.verify_tts_delivery(hhh_short, {"delivery_style": "normal"}, expected_text="Ha?")
            self.assertEqual(ver_short["status"], "mismatch")
            self.assertEqual(ver_short["vocal_code"], "BREATH_ONLY_REPLY")

            # 2) Silent / empty WAV
            sil_wav = w / "tts/elevenlabs/cache/silent.wav"
            sf.write(sil_wav, np.zeros(int(sr * 0.4), dtype=np.float32), sr)
            res_sil = de.detect_missing_vocal_content(sil_wav, expected_text="Labbay?", delivery_style="normal")
            self.assertFalse(res_sil["ok"])
            self.assertEqual(res_sil["code"], "SILENT_OR_EMPTY")

            # 3) Clean voiced short reply ('Labbay?') passes cleanly
            clean_wav = w / "tts/elevenlabs/cache/clean.wav"
            sf.write(clean_wav, _voiced_tone(0.45, sr=sr, freq=240.0), sr)
            res_clean = de.detect_missing_vocal_content(clean_wav, expected_text="Labbay?", delivery_style="normal")
            self.assertTrue(res_clean["ok"])

            # 4) Director + QA emit actionable pre-release review with ZERO paid retries
            sf.write(w / "01_separate/vocals.wav", _voiced_tone(4.0, sr=sr, freq=180.0), sr)
            script = {
                "meta": {"title": "synth_qa"},
                "lines": [
                    {"id": "1", "speaker": "s0", "start": 0.2, "end": 0.8, "max_end": 1.0, "src": "Excuse me.", "uz": "Kechirasiz.", "emotion": {"el_tags": "[casual]"}},
                    {"id": "2", "speaker": "s1", "start": 1.1, "end": 1.34, "max_end": 1.6, "src": "Oh, yeah?", "uz": "Ha?", "emotion": {"el_tags": "[curious]"}},
                ],
            }
            voices = {
                "elevenlabs": {
                    "model_id": "eleven_v4", "language_code": "uz", "use_context": False,
                    "s0": {"voice_id": "seHxv0pcHSGA9vPdEe7w", "voice_name": "UzBank_dub_mid_2", "archetype": "male_young", "stability": 0.5, "seed": 1986},
                    "s1": {"voice_id": ACTIVE_YOUNG_VID, "voice_name": "UzBank_dub_female_young_1", "archetype": "female_young", "stability": 0.5, "seed": 1986},
                }
            }
            manifest = {
                "1": {"hash": "h1", "wav": str(clean_wav), "text": "[casual] Kechirasiz.", "voice_id": "seHxv0pcHSGA9vPdEe7w"},
                "2": {"hash": "h2", "wav": str(hhh_short), "text": "[curious] Ha?", "voice_id": ACTIVE_YOUNG_VID},
            }
            (w / "script.json").write_text(json.dumps(script), encoding="utf-8")
            (w / "voices.json").write_text(json.dumps(voices), encoding="utf-8")
            (w / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            drep = director.analyze(w)
            self.assertEqual(drep["paid_requests"], 0)
            self.assertFalse(drep["automatic_retry"])
            row2 = next(r for r in drep["rows"] if r["id"] == "2")
            self.assertIn("BREATH_ONLY_REPLY", row2["flags"])
            # Breath-only short reply MUST NOT be queued for blind paid retry!
            self.assertNotIn("2", drep["retry_candidates"])

            qa = qa_dub.run_director_qa(w, script, engine="elevenlabs")
            self.assertIn("BREATH_ONLY_REPLY", qa["by_code"])
            self.assertIn("SHORT_REPLY_RISK", qa["by_code"])


class TestTake2ReadOnlyAuditAndFixture(unittest.TestCase):
    def test_take2_readonly_qa_and_dry_run_fixture_integrity(self):
        take2_dir = ROOT / "work" / "catch_me_uzbank_take2"
        fix_path = ROOT / "tests" / "fixtures" / "catch_me_take2_proposed_cast_and_lines.json"
        self.assertTrue(fix_path.is_file())
        fixture = json.loads(fix_path.read_text(encoding="utf-8"))
        self.assertEqual(fixture["mode"], "dry_run_proposal_only")
        self.assertFalse(fixture["active_files_modified"])
        self.assertFalse(fixture["verified"])
        self.assertEqual(fixture["av_status"], "av_not_run")
        self.assertEqual(fixture["proposed_casting"]["speaker_8"]["proposed"]["voice_id"], ADULT_FEMALE_VID)
        self.assertEqual(fixture["proposed_casting"]["speaker_1"]["proposed"]["voice_id"], ACTIVE_YOUNG_VID)
        self.assertEqual(fixture["proposed_casting"]["speaker_6"]["proposed"]["voice_id"], ACTIVE_YOUNG_VID)

        if not (take2_dir / "script.json").is_file():
            return

        script = json.loads((take2_dir / "script.json").read_text(encoding="utf-8"))
        qa = qa_dub.run_director_qa(take2_dir, script, engine="elevenlabs")
        # Detects retired voice on speaker_1 & speaker_6
        retired_spks = {it["speaker"] for it in qa["grouped_by_code"].get("RETIRED_VOICE", {}).get("items", [])}
        self.assertTrue({"speaker_1", "speaker_6"}.issubset(retired_spks))
        # Detects older substitute teacher speaker_8 age mismatch with studio_female_1
        age_spks = {it["speaker"] for it in qa["grouped_by_code"].get("AGE_CAST_MISMATCH", {}).get("items", [])}
        self.assertIn("speaker_8", age_spks)
        # Detects short-reply risk on #2 and #70, NOT on #4/#19/#77/#81/#82
        sr_ids = {it["id"] for it in qa["grouped_by_code"].get("SHORT_REPLY_RISK", {}).get("items", [])}
        self.assertIn("2", sr_ids)
        self.assertIn("70", sr_ids)
        for keep_id in ("4", "19", "77", "81", "82"):
            self.assertNotIn(keep_id, sr_ids)


if __name__ == "__main__":
    unittest.main()
