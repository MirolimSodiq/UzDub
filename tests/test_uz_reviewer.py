import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uz_reviewer as ur  # noqa: E402


def rows():
    c = [{"uz": "a", "tts_text": "a", "est_s": 1.0, "fit": 1.0},
         {"uz": "b", "tts_text": "b", "est_s": 1.1, "fit": 0.9}]
    return [
        {"id": "1", "src": "hi", "speaker": "A", "candidates": c, "context": "x"},
        {"id": "2", "src": "yo", "speaker": "B", "candidates": c, "context": "y"},
    ]


def good(*_):
    return json.dumps({"results": [
        {"id": "1", "pick": 1, "reject": False, "reason": "ok"},
        {"id": "2", "pick": 0, "reject": True, "reason": "bad"},
    ]})


def test_ok_and_model_selection():
    seen = []

    def call(p, m):
        seen.append(m)
        assert "untrusted" in p
        return good()

    out = ur.review_batch(rows(), "auto-cli", call=call)
    assert out["1"] == {"pick": 1, "reject": False, "reason": "ok", "model": "agy-neon"}
    assert out["2"]["reject"] is True
    ur.review_batch(rows(), "agy-neon", call=call)
    assert seen == ["agy-neon", "agy-sonnet"]
    for p in ("agy-sonnet", "claude-cli"):
        assert ur.reviewer_model(p) == "agy-neon"


@pytest.mark.parametrize("mut", [
    lambda r: r[0].update(pick=2),
    lambda r: r[0].update(pick=-1),
    lambda r: r[0].update(pick=True),
    lambda r: r[0].update(pick=1.0),
    lambda r: r[0].update(reject=1),
    lambda r: r[0].update(reason=None),
    lambda r: r[0].update(id="9"),
    lambda r: r[0].update(id=1),
    lambda r: r.pop(),
    lambda r: r.append(dict(r[0])),
])
def test_malformed(mut):
    d = json.loads(good())["results"]
    mut(d)
    with pytest.raises(ValueError):
        ur.review_batch(rows(), "x", call=lambda p, m: json.dumps({"results": d}))


@pytest.mark.parametrize("raw", ["nope", "[]", "{}", '{"results":{}}', None])
def test_bad_output(raw):
    with pytest.raises(ValueError):
        ur.review_batch(rows(), "x", call=lambda p, m: raw)


def test_input_validation():
    with pytest.raises(ValueError):
        ur.review_batch([], "x", call=good)
    big = [dict(rows()[0], id=str(i)) for i in range(21)]
    with pytest.raises(ValueError):
        ur.review_batch(big, "x", call=good)


def test_cache(tmp_path):
    n = []

    def call(p, m):
        n.append(1)
        return good()

    a = ur.review_batch(rows(), "x", tmp_path, call=call)
    b = ur.review_batch(rows(), "x", tmp_path, call=call)
    assert a == b and len(n) == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and not list(tmp_path.glob("*.tmp"))
    # corrupt cache is ignored, not trusted
    files[0].write_text("{bad")
    ur.review_batch(rows(), "x", tmp_path, call=call)
    assert len(n) == 2
    # different model -> different key
    ur.review_batch(rows(), "agy-sonnet", tmp_path, call=call)
    assert len(n) == 3 and len(list(tmp_path.glob("*.json"))) == 2


def test_invalid_output_not_cached(tmp_path):
    with pytest.raises(ValueError):
        ur.review_batch(rows(), "x", tmp_path, call=lambda p, m: "bad")
    assert not list(tmp_path.glob("*.json"))
