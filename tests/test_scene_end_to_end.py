#!/usr/bin/env python3
"""Offline end-to-end integration tests for scene_editor (studio/server.py)
and scene_mix (dub.py). Strictly mocked: no live network, no credentials,
no TTS, no edits to historical work/output/input directories.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT / "tools"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dub  # noqa: E402
import pipeline_state as ps  # noqa: E402
from studio import server as srv  # noqa: E402
import scene_editor as se  # noqa: E402


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _gemini_wrap(obj: dict) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(obj, ensure_ascii=False)}]}}]}


def _openai_wrap(obj: dict) -> dict:
    return {"choices": [{"message": {"content": json.dumps(obj, ensure_ascii=False)}}]}


class TestSceneEditorServerIntegration(unittest.TestCase):
    def setUp(self):
        self._env_backup = dict(os.environ)
        os.environ.pop("DUB_OFFLINE", None)
        os.environ.pop("UZ_SCENE_EDITOR", None)
        os.environ.pop("UZ_TRANSLATION_MODEL", None)
        os.environ.pop("UZ_LOCAL_LLM_MODEL", None)
        os.environ["GEMINI_API_KEY"] = "test-fake-key-never-sent"
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("ANTHROPIC_API_KEY", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_model_allowlist_and_default(self):
        self.assertEqual(srv.resolve_translation_model(), "gemini-3.5-flash-lite")
        os.environ["UZ_TRANSLATION_MODEL"] = "gemini-3.1-flash-lite"
        self.assertEqual(srv.resolve_translation_model(), "gemini-3.1-flash-lite")
        os.environ["UZ_TRANSLATION_MODEL"] = "local"
        self.assertEqual(srv.resolve_translation_model(), "local")
        os.environ["UZ_TRANSLATION_MODEL"] = "unknown-model-xyz"
        self.assertEqual(srv.resolve_translation_model(), "gemini-3.5-flash-lite")

    def test_short_scenes_packed_bounded_prompt_and_script_metadata(self):
        # 10 short 2-line scenes separated by 6s pauses => 20 lines total.
        # Must pack into 1 bounded API request (<=30 lines), NOT 10 tiny requests.
        utts = []
        t = 0.0
        for s_idx in range(10):
            utts.append({
                "speaker": "speaker_0",
                "start": round(t, 2),
                "end": round(t + 1.4, 2),
                "text": "Give me 3 apples, Karim." if s_idx == 0 else f"Wait here {s_idx + 2} minutes.",
                "delivery": "NATURAL",
                "orig_rel_db": -1.0,
                **({"needs_review": True, "review_reason": "VAD timing check"} if s_idx == 0 else {}),
            })
            utts.append({
                "speaker": "speaker_1",
                "start": round(t + 1.55, 2),
                "end": round(t + 2.02, 2),
                "text": "Excuse me?" if s_idx == 0 else ("Oh, yeah?" if s_idx == 1 else "Bonjour, mon ami!" if s_idx == 2 else "Yes."),
                "delivery": "NATURAL",
                "orig_rel_db": -2.0,
                **({"keep_foreign": True, "foreign_phrases": ["Bonjour, mon ami"]} if s_idx == 2 else {}),
            })
            t += 8.0
        # Place line 3 (different speaker) ~0.52s after line 2 ("Excuse me?") starts
        utts[2]["start"] = 2.07
        utts[2]["end"] = 3.40

        captured_reqs = []

        def fake_urlopen(req, timeout=120):
            body = json.loads(req.data.decode("utf-8"))
            captured_reqs.append((req.full_url, dict(req.header_items()), body))
            prompt = body["contents"][0]["parts"][0]["text"]
            self.assertIn("professional Uzbek cinema dubbing editor", prompt)
            self.assertIn("scene_boundaries", prompt)
            self.assertIn("Labbay?", prompt)
            self.assertIn("[curious] Ha?", prompt)
            self.assertIn("Request variants ONLY for tight lines", prompt)
            self.assertIn("foreign_kept", prompt)

            lines_out = []
            for idx, u in enumerate(utts, start=1):
                gid = str(idx)
                if gid == "1":
                    lines_out.append({
                        "id": gid,
                        "uz": "Karim, menga uchta olma ber.",
                        "tts_text": "Karim, menga uchta olma ber.",
                        # Concise drops number '3' and name 'Karim' -> MUST be rejected!
                        "concise_uz": "Olma ber.",
                        "concise_tts_text": "Olma ber.",
                        "el_tags": "[casual]",
                        "fx": "cinema_close",
                        "scene_role": "lead",
                        "role_confidence": 0.94,
                    })
                elif gid == "2":
                    # Short interruption "Excuse me?" (~0.52s slot): natural is [curious] Ha?, concise is Labbay?
                    lines_out.append({
                        "id": gid,
                        "uz": "Ha?",
                        "tts_text": "Ha?",
                        "concise_uz": "Labbay?",
                        "concise_tts_text": "Labbay?",
                        "el_tags": "[curious]",
                        "fx": "cinema_close",
                        "scene_role": "supporting",
                        "role_confidence": 0.85,
                    })
                elif gid == "4":
                    # "Oh, yeah?" with only [curious] Ha? -> must flag needs_review
                    lines_out.append({
                        "id": gid,
                        "uz": "Ha?",
                        "tts_text": "Ha?",
                        "el_tags": "[curious]",
                        "fx": "cinema_close",
                    })
                elif gid == "6":
                    lines_out.append({
                        "id": gid,
                        "uz": "Bonjour, mon ami!",
                        "tts_text": "Bonjour, mon ami!",
                        "el_tags": "[casual]",
                        "fx": "cinema_close",
                        "foreign_kept": True,
                    })
                else:
                    txt = u["text"]
                    if txt == "Yes.":
                        uz_t = "Ha."
                    else:
                        num = txt.split()[2]
                        num_uz = {
                            "3": "uch", "4": "to'rt", "5": "besh", "6": "olti",
                            "7": "yetti", "8": "sakkiz", "9": "to'qqiz", "10": "o'n", "11": "o'n bir",
                        }.get(num, "ikki")
                        uz_t = f"Shu yerda {num_uz} daqiqa kut."
                    lines_out.append({
                        "id": gid,
                        "uz": uz_t,
                        "tts_text": uz_t,
                        "el_tags": "[casual]",
                        "fx": "cinema_close",
                        "scene_role": "incidental_crowd" if gid == "20" else "lead",
                        "role_confidence": 0.88 if gid == "20" else 0.9,
                    })
            return _FakeHTTPResponse(_gemini_wrap({"glossary": {"Karim": "Karim"}, "lines": lines_out}))

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            tr_list = srv.translate_lines_auto(utts, "en")

        # Bounded API calls: 10 short scenes (20 lines) packed into 1 request!
        self.assertEqual(len(captured_reqs), 1)
        url, _headers, body = captured_reqs[0]
        self.assertIn("gemini-3.5-flash-lite:generateContent", url)
        # No sampling params for Gemini 3.5!
        gen_cfg = body["generationConfig"]
        self.assertEqual(gen_cfg, {"responseMimeType": "application/json"})
        for forbidden in ("temperature", "topP", "topK", "presencePenalty", "frequencyPenalty"):
            self.assertNotIn(forbidden, gen_cfg)

        self.assertEqual([r["id"] for r in tr_list], [str(i) for i in range(1, 21)])
        by_id = {r["id"]: r for r in tr_list}
        # Line 1: concise candidate dropped facts -> natural kept
        self.assertEqual(by_id["1"]["uz"], "Karim, menga uchta olma ber.")
        self.assertEqual(by_id["1"]["selected_candidate"], "natural")
        # Line 2: "Excuse me?" (~0.52s before next speaker) avoided [curious] Ha? grunt, picked Labbay?, allowed review
        self.assertEqual(by_id["2"]["uz"], "Labbay?")
        self.assertTrue(by_id["2"].get("needs_review"))
        self.assertFalse(by_id["2"].get("review_blocking"))
        # Line 4: "Oh, yeah?" only had [curious] Ha? -> flagged for review
        self.assertTrue(by_id["4"].get("needs_review"))
        self.assertIn("Labbay?", by_id["4"].get("review_reason", ""))
        # Line 6: deliberate foreign reading preserved
        self.assertTrue(by_id["6"].get("foreign_kept"))
        self.assertEqual(by_id["6"]["uz"], "Bonjour, mon ami!")
        # Ordinary affirmative "Yes." -> "Ha." not flagged as grunt
        self.assertEqual(by_id["8"]["uz"], "Ha.")
        self.assertFalse(by_id["8"].get("needs_review"))

        # End-to-end script assembly carries role/confidence + timing/review metadata
        script_lines, speakers = srv.build_script_lines_from_utts(utts, tr_list, dur=90.0)
        self.assertEqual(speakers, ["speaker_0", "speaker_1"])
        sl1 = script_lines[0]
        self.assertEqual(sl1["scene_role"], "lead")
        self.assertAlmostEqual(sl1["role_confidence"], 0.94, places=2)
        self.assertIn("estimated_sec_nnls", sl1)
        self.assertIn("scene_id", sl1)
        self.assertTrue(sl1["needs_review"])
        self.assertIn("VAD timing check", sl1["review_reason"])
        self.assertEqual(script_lines[19]["scene_role"], "incidental_crowd")
        self.assertAlmostEqual(script_lines[19]["role_confidence"], 0.88, places=2)

    def test_cross_chunk_next_speaker_budget_and_reversible_env(self):
        # 35 lines -> split into 2 batches (<=30 each); line 30's next different speaker is line 31
        utts = [
            {"speaker": "speaker_0" if i % 2 == 0 else "speaker_1", "start": i * 1.0, "end": i * 1.0 + 0.8, "text": "Hello."}
            for i in range(35)
        ]
        # Make line 30 (index 29) very close to line 31 (index 30, different speaker)
        utts[29]["start"] = 29.0
        utts[29]["end"] = 29.50
        utts[30]["start"] = 29.52
        utts[30]["end"] = 30.20

        budgets = se.compute_scene_line_budgets(utts, start_id=1)
        self.assertEqual(budgets["30"]["next_diff_speaker_id"], "31")
        self.assertLessEqual(budgets["30"]["safe_end"], 29.52)

        # Reversible via UZ_SCENE_EDITOR=0 -> uses legacy _build_translation_prompt
        os.environ["UZ_SCENE_EDITOR"] = "0"
        self.assertFalse(srv.is_scene_editor_enabled())
        prompts_seen = []

        def fake_legacy(req, timeout=120):
            body = json.loads(req.data.decode("utf-8"))
            p = body["contents"][0]["parts"][0]["text"]
            prompts_seen.append(p)
            ids = [str(i) for i in range(1, 31)] if len(prompts_seen) == 1 else [str(i) for i in range(31, 36)]
            return _FakeHTTPResponse(_gemini_wrap({
                "glossary": {},
                "lines": [{"id": gid, "uz": "Salom.", "tts_text": "Salom.", "el_tags": "[casual]", "fx": "cinema_close"} for gid in ids],
            }))

        with mock.patch("urllib.request.urlopen", side_effect=fake_legacy):
            out = srv.translate_lines_auto(utts, "en")
        self.assertEqual(len(out), 35)
        self.assertEqual(len(prompts_seen), 2)
        self.assertNotIn("EDITABLE_LINES", prompts_seen[0])

    def test_retries_not_increased_and_offline_guard(self):
        utts = [{"speaker": "speaker_0", "start": 0.0, "end": 1.0, "text": "Hello."}]
        attempts = []

        def always_fail(req, timeout=120):
            attempts.append(req.full_url)
            raise RuntimeError("503 simulated")

        with mock.patch("urllib.request.urlopen", side_effect=always_fail), \
             mock.patch("time.sleep", return_value=None), \
             mock.patch.object(srv, "_google_translate_free", return_value="Salom."):
            out = srv.translate_lines_auto(utts, "en")

        # Must not exceed 4 Gemini attempts (legacy count = 4)
        self.assertLessEqual(len(attempts), 4)
        self.assertTrue(out[0].get("review_blocking"))
        self.assertTrue(out[0].get("scene_editor_fallback"))

        # Explicit offline guard blocks all network calls
        os.environ["DUB_OFFLINE"] = "1"
        net_calls = []
        with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **kw: net_calls.append(a)):
            out_off = srv.translate_lines_auto(utts, "en")
        self.assertEqual(net_calls, [])
        self.assertTrue(out_off[0].get("needs_review"))

    def test_local_llm_mode_no_credentials_offline_guard_and_no_cloud_fallback(self):
        os.environ["UZ_TRANSLATION_MODEL"] = "local"
        utts = [{"speaker": "speaker_0", "start": 0.0, "end": 1.2, "text": "Good morning."}]

        # 1) Offline guard blocks local LLM too
        os.environ["DUB_OFFLINE"] = "1"
        with self.assertRaises(ps.OfflineModeError):
            srv._call_local_llm("test prompt")
        os.environ.pop("DUB_OFFLINE", None)

        # 2) Valid local call hits 127.0.0.1:8080 with NO credentials
        seen = []

        def fake_local_ok(req, timeout=120):
            seen.append((req.full_url, dict(req.header_items())))
            return _FakeHTTPResponse(_openai_wrap({
                "glossary": {},
                "lines": [{"id": "1", "uz": "Xayrli tong.", "tts_text": "Xayrli tong.", "el_tags": "[casual]", "fx": "cinema_close"}],
            }))

        with mock.patch("urllib.request.urlopen", side_effect=fake_local_ok):
            res = srv.translate_lines_auto(utts, "en")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0][0], "http://127.0.0.1:8080/v1/chat/completions")
        hdrs_low = {k.lower(): v for k, v in seen[0][1].items()}
        self.assertNotIn("authorization", hdrs_low)
        self.assertNotIn("xi-api-key", hdrs_low)
        self.assertEqual(res[0]["uz"], "Xayrli tong.")
        self.assertEqual(res[0]["translation_model"], "local")

        # 3) On local error: NO cloud fallback (no Gemini/OpenAI/Claude/Google Translate!)
        cloud_calls = []

        def fail_local_only(req, timeout=120):
            cloud_calls.append(req.full_url)
            raise ConnectionRefusedError("local llama-server down")

        with mock.patch("urllib.request.urlopen", side_effect=fail_local_only), \
             mock.patch.object(srv, "_google_translate_free", side_effect=AssertionError("Must not call cloud Google Translate")):
            res_err = srv.translate_lines_auto(utts, "en")
        self.assertEqual(cloud_calls, ["http://127.0.0.1:8080/v1/chat/completions"])
        self.assertEqual(res_err[0]["translation_model"], "local_error")
        self.assertTrue(res_err[0].get("review_blocking"))
        self.assertTrue(res_err[0].get("needs_review"))


class TestDubSceneMixIntegration(unittest.TestCase):
    def _make_tone(self, dur_s: float, sr: int, freq: float = 220.0, amp: float = 0.2) -> np.ndarray:
        t = np.arange(int(dur_s * sr), dtype=np.float32) / sr
        return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    def _make_whisper_clip(self, dur_s: float, sr: int, amp: float = 0.15) -> np.ndarray:
        rng = np.random.default_rng(42)
        return (amp * rng.standard_normal(int(dur_s * sr))).astype(np.float32)

    def _build_fixture(self, tmp: Path):
        sr = dub.SR_MIX
        total_s = 14.0
        n = int(total_s * sr)
        bg = np.zeros((n, 2), dtype=np.float32)
        voc = np.zeros((n, 2), dtype=np.float32)

        # Place source vocal energy for each line (different loudness levels)
        def put_voc(st: float, en: float, amp: float):
            s0, e0 = int(st * sr), int(en * sr)
            sig = self._make_tone((e0 - s0) / sr, sr, freq=210.0, amp=amp)
            voc[s0:e0, 0] += sig
            voc[s0:e0, 1] += sig

        put_voc(0.5, 2.0, 0.25)   # L1 lead (median ref)
        put_voc(0.7, 1.9, 0.22)   # L2 confident incidental_crowd overlapping L1
        put_voc(2.5, 3.8, 0.24)   # L3 unknown role (must stay conservative)
        put_voc(4.5, 5.8, 0.04)   # L4 incidental_crowd already quiet in source (avoid double lower)
        put_voc(6.5, 7.8, 0.12)   # L5 confirmed whisper
        put_voc(8.5, 9.8, 0.09)   # L6 quiet spoken (NOT whisper)
        put_voc(10.5, 11.8, 0.20) # L7 manual override gain_rel_db

        (tmp / "01_separate").mkdir(parents=True)
        sf.write(tmp / "01_separate/no_vocals.wav", bg, sr)
        sf.write(tmp / "01_separate/vocals.wav", voc, sr)

        # ASR scribe.json with words (including a word overlapping a nonverbal reaction window at 12.2-12.7)
        (tmp / "02_asr").mkdir(parents=True)
        (tmp / "02_asr/scribe.json").write_text(json.dumps({
            "words": [
                {"type": "word", "start": 0.5, "end": 1.9, "text": "Hello"},
                {"type": "word", "start": 12.3, "end": 12.6, "text": "Wait"},
            ]
        }), encoding="utf-8")

        lines = [
            {
                "id": "1", "speaker": "spk_lead", "start": 0.5, "end": 2.0, "max_end": 2.1,
                "src": "Listen.", "uz": "Eshit.", "tts_text": "Eshit.", "fx": "none",
                "emotion": {"el_tags": "[casual]"}, "scene_role": "lead", "role_confidence": 0.95,
            },
            {
                "id": "2", "speaker": "spk_crowd", "start": 0.7, "end": 1.9, "max_end": 2.0,
                "src": "Hey there.", "uz": "Hoy.", "tts_text": "Hoy.", "fx": "none",
                "emotion": {"el_tags": "[casual]"}, "scene_role": "incidental_crowd", "role_confidence": 0.92,
            },
            {
                "id": "3", "speaker": "spk_unk", "start": 2.5, "end": 3.8, "max_end": 4.0,
                "src": "Who is it?", "uz": "Kim u?", "tts_text": "Kim u?", "fx": "none",
                "emotion": {"el_tags": "[casual]"}, "scene_role": "unknown", "role_confidence": 0.3,
            },
            {
                "id": "4", "speaker": "spk_crowd2", "start": 4.5, "end": 5.8, "max_end": 6.0,
                "src": "Murmur.", "uz": "Shivir.", "tts_text": "Shivir.", "fx": "none",
                "emotion": {"el_tags": "[casual]"}, "scene_role": "incidental_crowd", "role_confidence": 0.90,
            },
            {
                "id": "5", "speaker": "spk_lead", "start": 6.5, "end": 7.8, "max_end": 8.0,
                "src": "Be quiet.", "uz": "Jim bo'l.", "tts_text": "Jim bo'l.", "fx": "none",
                "emotion": {"el_tags": "[whispers]"}, "is_whisper": True,
                "delivery_plan": {
                    "delivery_style": "whisper",
                    "features": {"voiced_ratio": 0.15, "breathiness": 0.55, "zcr": 0.14, "dur": 1.2, "active_rms_db": -26.0},
                },
            },
            {
                "id": "6", "speaker": "spk_lead", "start": 8.5, "end": 9.8, "max_end": 10.0,
                "src": "Okay.", "uz": "Xo'p.", "tts_text": "Xo'p.", "fx": "none",
                "emotion": {"el_tags": "[calm]"},
                "delivery_plan": {
                    "delivery_style": "calm",
                    "features": {"voiced_ratio": 0.85, "breathiness": 0.10, "zcr": 0.04, "dur": 1.2, "active_rms_db": -28.0},
                },
            },
            {
                "id": "7", "speaker": "spk_crowd", "start": 10.5, "end": 11.8, "max_end": 12.0,
                "src": "Watch out.", "uz": "Ehtiyot bo'l.", "tts_text": "Ehtiyot bo'l.", "fx": "none",
                "emotion": {"el_tags": "[casual]"}, "scene_role": "incidental_crowd", "role_confidence": 0.95,
                "mix_override": {"gain_rel_db": -1.0, "whisper_dsp": False},
            },
        ]
        ps.ensure_line_uids(lines)
        script = {
            "meta": {"source": str(tmp / "src.mp4"), "duration": total_s},
            "characters": {},
            "lines": lines,
            "nonverbal": [{"start": 12.2, "end": 12.7, "what": "laugh"}],
        }
        voices = {
            "elevenlabs": {
                "model_id": "eleven_v4",
                "language_code": "uz",
                "use_context": False,
                "spk_lead": {"voice_id": "v_lead", "stability": 0.5, "seed": 1},
                "spk_crowd": {"voice_id": "v_crowd", "stability": 0.5, "seed": 2},
                "spk_unk": {"voice_id": "v_unk", "stability": 0.5, "seed": 3},
                "spk_crowd2": {"voice_id": "v_crowd2", "stability": 0.5, "seed": 4},
            }
        }
        script_p = tmp / "script.json"
        voices_p = tmp / "voices.json"
        script_p.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")
        voices_p.write_text(json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")
        (tmp / "src.mp4").write_bytes(b"fake-mp4")

        cache_dir = tmp / "tts/elevenlabs/cache"
        cache_dir.mkdir(parents=True)
        manifest = {}
        for l in lines:
            job = dub.job_for("elevenlabs", voices, l)
            h = dub.job_hash(job)
            wpath = cache_dir / f"{h}.wav"
            clip = self._make_whisper_clip(0.9, dub.SR_TTS) if l["id"] == "5" else self._make_tone(0.9, dub.SR_TTS)
            sf.write(wpath, clip, dub.SR_TTS)
            manifest[str(l["id"])] = {
                "hash": h,
                "wav": str(wpath),
                "text": job["text"],
                "slug": dub.line_slug(l),
                "line_uid": l["line_uid"],
                "voice_id": job["voice_id"],
                "speed": 1.0,
                "wav_fingerprint": ps.file_fingerprint(wpath),
            }
        (tmp / "tts/elevenlabs/manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return script_p, voices_p

    def _run_stage_mix(self, tmp: Path, script_p: Path, voices_p: Path, *, scene_mix: bool, whisper_dsp: bool):
        out_dir = tmp / ("out_on" if scene_mix else "out_off")
        args = types.SimpleNamespace(
            video=tmp / "src.mp4",
            work=tmp,
            script=script_p,
            voices=voices_p,
            engine="elevenlabs",
            out_dir=out_dir,
            mix_preset="balanced",
            dynamics=None,
            dialog_db=-20.0,
            match_orig_level=True,
            dialog_offset_db=1.5,
            duck_db=2.0,
            lufs=-16.0,
            max_tempo=1.15,
            keep_nonverbal=True,
            auto_keep_reactions=True,
            dynamic_crowd_duck=True,
            scene_mix=scene_mix,
            whisper_dsp=whisper_dsp,
            studio_fx=False,
            nonverbal_db=0.0,
            allow_stale_audio=True,
        )

        def fake_run(cmd, **kw):
            # Final ffmpeg mux creates output mp4
            out_p = Path(cmd[-1])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"fake-out-mp4")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(dub, "run", side_effect=fake_run):
            dub.stage_mix(args)
        fit = json.loads((tmp / "mix/elevenlabs/fit.json").read_text(encoding="utf-8"))
        react = json.loads((tmp / "mix/elevenlabs/reactions_report.json").read_text(encoding="utf-8"))
        return fit, react

    def test_scene_mix_enabled_and_opt_out(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            script_p, voices_p = self._build_fixture(tmp)

            fit_on, react_on = self._run_stage_mix(tmp, script_p, voices_p, scene_mix=True, whisper_dsp=True)
            self.assertTrue(fit_on["scene_mix"]["enabled"])
            self.assertTrue(fit_on["scene_mix"]["whisper_dsp_enabled"])
            rows = {str(r["id"]): r for r in fit_on["lines"]}

            # L1 lead preserved
            self.assertEqual(rows["1"]["scene_role"], "lead")
            self.assertEqual(rows["1"]["scene_mix_extra_db"], 0.0)
            # L2 confident incidental_crowd under lead lowered adaptively, honest gain_rel_db
            self.assertEqual(rows["2"]["scene_role"], "incidental_crowd")
            self.assertLess(rows["2"]["scene_mix_extra_db"], -0.5)
            self.assertLess(rows["2"]["gain_rel_db"], rows["1"]["gain_rel_db"])
            # L3 unknown role conservatively preserved
            self.assertEqual(rows["3"]["scene_role"], "unknown")
            self.assertEqual(rows["3"]["scene_mix_extra_db"], 0.0)
            # L4 already quiet incidental_crowd -> avoids double lowering
            self.assertTrue(rows["4"]["avoided_double_lower"])
            self.assertEqual(rows["4"]["scene_mix_extra_db"], 0.0)
            # L5 true whisper gets smooth whisper DSP; L6 quiet spoken does NOT
            self.assertEqual(rows["5"]["whisper_classification"], "whisper")
            self.assertTrue(rows["5"]["whisper_dsp_applied"])
            self.assertEqual(rows["6"]["whisper_classification"], "quiet_spoken")
            self.assertFalse(rows["6"]["whisper_dsp_applied"])
            # L7 manual override gain_rel_db=-1.0 honored verbatim
            self.assertAlmostEqual(rows["7"]["gain_rel_db"], -1.0, places=2)
            self.assertFalse(rows["7"]["whisper_dsp_applied"])

            # Reaction lexical bleed review recorded (12.2-12.7 overlaps ASR word "Wait" at 12.3-12.6)
            self.assertTrue(react_on["scene_mix"])
            self.assertGreaterEqual(react_on["reaction_bleed_summary"]["lexical_bleed_flagged"], 1)
            self.assertTrue(any(c.get("lexical_bleed_risk") and "Wait" in (c.get("bleed_words") or []) for c in react_on["candidates"]))

            # Opt-out (--no-scene-mix) cleanly disables scene_mix & whisper_dsp
            fit_off, react_off = self._run_stage_mix(tmp, script_p, voices_p, scene_mix=False, whisper_dsp=True)
            self.assertFalse(fit_off["scene_mix"]["enabled"])
            self.assertFalse(fit_off["scene_mix"]["whisper_dsp_enabled"])
            rows_off = {str(r["id"]): r for r in fit_off["lines"]}
            self.assertEqual(rows_off["2"]["scene_mix_extra_db"], 0.0)
            self.assertNotIn("whisper_dsp_applied", rows_off["5"])
            self.assertFalse(react_off["scene_mix"])


if __name__ == "__main__":
    unittest.main()
