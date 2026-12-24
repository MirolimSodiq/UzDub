"""Mocked unit tests for local CLI translation providers and server integration."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
if str(ROOT / "studio") not in sys.path:
    sys.path.insert(0, str(ROOT / "studio"))

import cli_translation as ct  # noqa: E402
import pipeline_state as ps  # noqa: E402
import server as srv  # noqa: E402


@mock.patch.dict(os.environ, {"DUB_OFFLINE": "0"})
class TestCallCli(unittest.TestCase):
    def test_agy_sonnet_and_auto_cli_args_env_cwd_and_stream_json(self) -> None:
        stream_out = "\n".join([
            json.dumps({"type": "status", "message": "thinking"}),
            json.dumps({"type": "result", "result": {"response": '{"lines": [{"id": "1", "uz": "Eski"}]}'}}),
            json.dumps({"type": "result", "result": {"response": '```json\n{"lines": [{"id": "1", "uz": "Salom"}]}\n```'}}),
        ])
        captured: dict = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(cmd, 0, stdout=stream_out, stderr="")

        dirty_env = {
            **os.environ,
            "GEMINI_API_KEY": "secret-gem",
            "OPENAI_API_KEY": "secret-oai",
            "ANTHROPIC_API_KEY": "secret-ant",
            "ANTHROPIC_BASE_URL": "https://evil.example",
            "UZ_TRANSLATION_MODEL": "gemini-2.5-flash",
        }
        for choice in ("auto-cli", "agy-sonnet"):
            with mock.patch.dict(os.environ, dirty_env, clear=True), \
                 mock.patch.object(ct.subprocess, "run", side_effect=fake_run):
                out = ct.call_cli("Translate this", choice, timeout_sec=42.0)

            self.assertEqual(json.loads(out), {"lines": [{"id": "1", "uz": "Salom"}]})
            self.assertEqual(
                captured["cmd"],
                [
                    ct.AGY_BIN,
                    "--model",
                    "claude-sonnet-5-5-medium",
                    "--mode",
                    "plan",
                    "--disable-slash-commands",
                    "--output-format",
                    "stream-json",
                    "-p",
                    ct._SAFE_PROMPT_PREFIX + "Translate this",
                ],
            )
            self.assertFalse(captured["kwargs"]["shell"])
            self.assertEqual(captured["kwargs"]["timeout"], 42.0)
            self.assertNotEqual(Path(captured["kwargs"]["cwd"]).resolve(), ROOT.resolve())
            sub_env = captured["kwargs"]["env"]
            for forbidden in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "UZ_TRANSLATION_MODEL"):
                self.assertNotIn(forbidden, sub_env)

    def test_agy_neon_and_claude_cli_commands(self) -> None:
        cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            if cmd[0] == ct.AGY_BIN:
                stdout = json.dumps({"type": "result", "response": '{"ok": true}'})
            else:
                stdout = '{"ok": true}'
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with mock.patch.object(ct.subprocess, "run", side_effect=fake_run):
            self.assertEqual(json.loads(ct.call_cli("p1", "agy-neon")), {"ok": True})
            self.assertEqual(json.loads(ct.call_cli("p2", "claude-cli")), {"ok": True})

        self.assertIn("gemini-4-neon-medium", cmds[0])
        self.assertEqual(
            cmds[1],
            ["claude", "-p", ct._SAFE_PROMPT_PREFIX + "p2", "--tools", "", "--no-session-persistence", "--model", "sonnet"],
        )

    def test_cli_errors_and_offline_guard(self) -> None:
        with mock.patch.object(
            ct.subprocess, "run", return_value=subprocess.CompletedProcess(["agy"], 1, stdout="", stderr="boom")
        ):
            with self.assertRaises(ct.CliTranslationError):
                ct.call_cli("p", "agy-sonnet")

        with mock.patch.object(
            ct.subprocess, "run", side_effect=subprocess.TimeoutExpired(["agy"], 5)
        ):
            with self.assertRaises(ct.CliTranslationError):
                ct.call_cli("p", "agy-sonnet", timeout_sec=5)

        with mock.patch.object(
            ct.subprocess, "run", return_value=subprocess.CompletedProcess(["claude"], 0, stdout="not json", stderr="")
        ):
            with self.assertRaises(ct.CliTranslationError):
                ct.call_cli("p", "claude-cli")

        with mock.patch.object(ct.ps, "guard_network_call", side_effect=ps.OfflineModeError("offline")):
            with self.assertRaises(ps.OfflineModeError):
                ct.call_cli("p", "agy-sonnet")


class TestServerCliIntegration(unittest.TestCase):
    def test_resolve_translation_model_preserves_legacy_defaults_and_no_env_mutation(self) -> None:
        before = dict(os.environ)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UZ_TRANSLATION_MODEL", None)
            with mock.patch.dict(srv.ENV, {}, clear=True):
                self.assertEqual(srv.resolve_translation_model(None), srv.DEFAULT_TRANSLATION_MODEL)
                self.assertEqual(srv.resolve_translation_model(""), srv.DEFAULT_TRANSLATION_MODEL)
                self.assertEqual(srv.resolve_translation_model("auto-cli"), "auto-cli")
                self.assertEqual(srv.resolve_translation_model("agy-sonnet"), "agy-sonnet")
                self.assertEqual(srv.resolve_translation_model("agy-neon"), "agy-neon")
                self.assertEqual(srv.resolve_translation_model("claude-cli"), "claude-cli")
        self.assertEqual(os.environ.get("UZ_TRANSLATION_MODEL"), before.get("UZ_TRANSLATION_MODEL"))

    def test_cli_failure_never_falls_back_to_paid_apis(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "fake-gem",
                "OPENAI_API_KEY": "fake-oai",
                "ANTHROPIC_API_KEY": "fake-ant",
            },
            clear=False,
        ), mock.patch.object(ct, "call_cli", side_effect=ct.CliTranslationError("cli failed")), \
           mock.patch.object(srv.urllib.request, "urlopen") as m_urlopen:
            out = srv._invoke_translation_llm("prompt", lambda t: json.loads(t), model_choice="auto-cli")
            self.assertIsNone(out)
            m_urlopen.assert_not_called()

    def test_translate_lines_auto_cli_forces_scene_editor_caches_and_stops_before_tts_on_failure(self) -> None:
        utts = [
            {"start": 0.0, "end": 1.8, "speaker": "speaker_0", "text": "Привет, друг!", "delivery": "NATURAL", "orig_rel_db": -16.0}
        ]
        valid_payload = json.dumps({
            "lines": [
                {
                    "id": "1",
                    "uz": "Salom, do'stim!",
                    "tts_text": "Salom, do'stim!",
                    "el_tags": "[friendly]",
                    "fx": "cinema_close",
                }
            ]
        })

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "03_translate_cache"
            # Force UZ_SCENE_EDITOR=0 to verify CLI still forces scene_editor
            with mock.patch.dict(os.environ, {"UZ_SCENE_EDITOR": "0"}, clear=False), \
                 mock.patch.object(ct, "call_cli", return_value=valid_payload) as m_cli:
                res1 = srv.translate_lines_auto(
                    utts, "ru", translation_model="agy-sonnet", cache_dir=cache_dir
                )
                res2 = srv.translate_lines_auto(
                    utts, "ru", translation_model="agy-sonnet", cache_dir=cache_dir
                )
                self.assertEqual(m_cli.call_count, 1)
                self.assertEqual(res1[0]["uz"], "Salom, do'stim!")
                self.assertEqual(res2[0]["uz"], "Salom, do'stim!")
                self.assertEqual(res1[0]["translation_model"], "agy-sonnet")

            # On CLI failure: no cloud fallback, marks review_blocking so TTS stops
            with mock.patch.object(ct, "call_cli", side_effect=ct.CliTranslationError("down")), \
                 mock.patch.object(srv, "_google_translate_free") as m_gt:
                failed = srv.translate_lines_auto(
                    utts, "ru", translation_model="agy-neon", cache_dir=Path(td) / "empty_cache"
                )
                m_gt.assert_not_called()
                self.assertTrue(failed[0].get("needs_review"))
                self.assertTrue(failed[0].get("review_blocking"))
                self.assertEqual(failed[0].get("translation_model"), "agy-neon_error")
                lines, speakers = srv.build_script_lines_from_utts(utts, failed, 2.0)
                blockers = srv.collect_batch_tts_review_blockers(lines, {"elevenlabs": {}}, speakers)
                self.assertTrue(blockers["blocked"])


if __name__ == "__main__":
    unittest.main()
