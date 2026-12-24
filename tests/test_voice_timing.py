import json
import os
import sys

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import voice_timing as vt  # noqa: E402


@pytest.fixture(autouse=True)
def fake_estimate(monkeypatch):
    monkeypatch.setattr(vt, "estimate_tts_duration_nnls",
                        lambda text, planned_tts_speed=1.0, el_tags=None: 1.0)


def make_project(root, name, voice, n, dur, tags=(), script_text=None):
    proj = root / name
    (proj / "tts" / "elevenlabs" / "cache").mkdir(parents=True)
    sr = 16000
    man, lines = {}, []
    for i in range(n):
        wav = proj / "tts" / "elevenlabs" / "cache" / f"l{i}.wav"
        sig = np.zeros(int(sr * (dur + 1.0)), dtype="float32")
        s = int(sr * 0.5)
        sig[s:s + int(sr * dur)] = 0.5 * np.sin(np.arange(int(sr * dur)) * 0.3)
        sf.write(str(wav), sig, sr)
        text = f"line number {name} {i}"
        man[str(i)] = {"text": "[casual] " + text, "voice_id": voice,
                       "wav": "/elsewhere/cache/l%d.wav" % i, "speed": 1.0,
                       "el_tags": list(tags)}
        lines.append({"id": str(i), "tts_text": script_text or text, "uz": text})
    (proj / "tts" / "elevenlabs" / "manifest.json").write_text(json.dumps(man))
    (proj / "script.json").write_text(json.dumps({"lines": lines}))


def test_active_duration(tmp_path):
    f = tmp_path / "sample.wav"
    sf.write(f, np.r_[np.zeros(8000), np.ones(16000)*.2, np.zeros(8000)], 16000)
    assert vt.active_duration(f) == pytest.approx(1.0)


def test_learn_and_factor(tmp_path):
    make_project(tmp_path, "a", "v1", 6, 1.2)
    p = vt.learn_profiles(str(tmp_path))
    assert p["v1"]["normal"]["n"] == 6
    f = vt.factor(p, "v1", [])
    assert 1.0 < f <= 1.25
    assert vt.factor(p, "v1", ["whisper"]) == 1.0
    assert vt.factor(p, "nope", []) == 1.0


def test_held_out_exclusion(tmp_path):
    make_project(tmp_path, "a", "v1", 4, 1.1)
    make_project(tmp_path, "cur", "v1", 4, 1.1)
    p = vt.learn_profiles(str(tmp_path), exclude_work=str(tmp_path / "cur"))
    assert p["v1"]["normal"]["n"] == 4


def test_min_samples_and_whisper(tmp_path):
    make_project(tmp_path, "a", "v1", 2, 1.1)
    make_project(tmp_path, "b", "v2", 4, 0.5, tags=["whisper"])
    p = vt.learn_profiles(str(tmp_path))
    assert "v1" not in p
    assert p["v2"]["whisper"]["n"] == 4
    assert vt.factor(p, "v2", ["whisper"]) < 1.0
    assert vt.factor(p, "v2", []) == 1.0


def test_stale_and_missing_skipped(tmp_path):
    make_project(tmp_path, "a", "v1", 5, 1.1, script_text="changed text")
    assert vt.learn_profiles(str(tmp_path)) == {}
    make_project(tmp_path, "b", "v1", 5, 1.1)
    os.remove(tmp_path / "b" / "tts" / "elevenlabs" / "cache" / "l0.wav")
    (tmp_path / "b" / "tts" / "elevenlabs" / "cache" / "l1.wav").write_bytes(b"junk")
    p = vt.learn_profiles(str(tmp_path))
    assert p["v1"]["normal"]["n"] == 3


def test_clip(tmp_path):
    make_project(tmp_path, "a", "v1", 30, 10.0)
    p = vt.learn_profiles(str(tmp_path))
    assert p["v1"]["normal"]["factor"] == 1.25
