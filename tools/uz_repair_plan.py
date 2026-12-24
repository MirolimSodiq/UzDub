import copy
import re
import unittest

_TAG_RE = re.compile(r"(\[[^\[\]]*\])")


class PlanError(ValueError):
    pass


def _index(script):
    if not isinstance(script, dict) or not isinstance(script.get("lines"), list):
        raise PlanError("script must be a dict with a 'lines' list")
    idx = {}
    for i, row in enumerate(script["lines"]):
        if not isinstance(row, dict):
            raise PlanError("line %d is not a dict" % i)
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise PlanError("invalid line id at position %d: %r" % (i, rid))
        if rid in idx:
            raise PlanError("duplicate script id: %s" % rid)
        idx[rid] = i
    return idx


def _duration(row):
    try:
        s = float(row.get("start"))
        e = float(row.get("end"))
    except (TypeError, ValueError):
        raise PlanError("line %r has invalid start/end" % row.get("id"))
    if e < s:
        raise PlanError("line %r has end before start" % row.get("id"))
    return round(e - s, 3)


def _alias_pattern(name):
    return re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE | re.UNICODE)


def _validate_aliases(aliases):
    if aliases is None:
        return {}
    if not isinstance(aliases, dict):
        raise PlanError("aliases must be a dict")
    for k, v in aliases.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise PlanError("invalid alias entry: %r -> %r" % (k, v))
    # case-insensitive duplicate keys
    seen = {}
    for k in aliases:
        low = k.casefold()
        if low in seen:
            raise PlanError("duplicate alias (case-insensitive): %s" % k)
        seen[low] = k
    return aliases


def _apply_aliases(text, aliases):
    """Replace whole-word names outside [tags]; single pass, longest name first."""
    if not aliases or not isinstance(text, str):
        return text
    names = sorted(aliases, key=len, reverse=True)
    combined = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(n) for n in names) + r")(?!\w)",
        re.IGNORECASE | re.UNICODE,
    )
    lookup = {n.casefold(): aliases[n] for n in names}

    def sub(m):
        return lookup.get(m.group(0).casefold(), m.group(0))

    parts = _TAG_RE.split(text)
    out = []
    for p in parts:
        if _TAG_RE.fullmatch(p):
            out.append(p)
        else:
            out.append(combined.sub(sub, p))
    return "".join(out)



def _clear_stale(row):
    row["manual_audio_slug"] = None
    row["reviewed_by_editor"] = False
    row.pop("uz_review", None)
    row["review_blocking"] = True


def plan(script, post, director_ids, aliases, replacements):
    idx = _index(script)
    new = copy.deepcopy(script)
    rows = new["lines"]

    # --- validate inputs ---
    director_ids = list(director_ids or [])
    if len(set(director_ids)) != len(director_ids):
        raise PlanError("duplicate director ids")
    for d in director_ids:
        if not isinstance(d, str) or d not in idx:
            raise PlanError("invalid director id: %r" % (d,))

    replacements = replacements or {}
    if not isinstance(replacements, dict):
        raise PlanError("replacements must be a dict")
    for rid, rep in replacements.items():
        if not isinstance(rid, str) or rid not in idx:
            raise PlanError("invalid replacement id: %r" % (rid,))
        if not isinstance(rep, dict) or not rep:
            raise PlanError("empty replacement for %s" % rid)
        unknown = set(rep) - {"uz", "tts_text"}
        if unknown:
            raise PlanError("unknown replacement keys for %s: %s" % (rid, sorted(unknown)))
        for key, val in rep.items():
            if not isinstance(val, str) or not val.strip():
                raise PlanError("empty replacement %s for %s" % (key, rid))

    aliases = _validate_aliases(aliases)

    post_lines = []
    if post is not None:
        if not isinstance(post, dict) or not isinstance(post.get("lines", []), list):
            raise PlanError("post must be a dict with a 'lines' list")
        post_lines = post.get("lines", [])
    flags = {}
    for pl in post_lines:
        if not isinstance(pl, dict):
            raise PlanError("post line is not a dict")
        pid = pl.get("id")
        if not isinstance(pid, str) or pid not in idx:
            raise PlanError("invalid post id: %r" % (pid,))
        if pid in flags:
            raise PlanError("duplicate post id: %s" % pid)
        fl = pl.get("flags") or []
        if not isinstance(fl, list) or not all(isinstance(f, str) for f in fl):
            raise PlanError("invalid flags for %s" % pid)
        flags[pid] = list(fl)

    reasons = {}
    changed = set()

    def add(rid, reason):
        reasons.setdefault(rid, [])
        if reason not in reasons[rid]:
            reasons[rid].append(reason)

    # flagged rows are queued for review; flags (ASR-derived) never cause edits by themselves
    for rid, fl in flags.items():
        for f in fl:
            add(rid, "flag:" + f)

    # 1. editor replacements
    for rid, rep in replacements.items():
        row = rows[idx[rid]]
        for key, val in rep.items():
            if row.get(key) != val:
                row[key] = val
                changed.add(rid)
        add(rid, "replacement")

    # 2. aliases across all occurrences, TTS only
    if aliases:
        for row in rows:
            old = row.get("tts_text") or row.get("uz")
            if not isinstance(old, str):
                continue
            nt = _apply_aliases(old, aliases)
            if nt != old:
                row["tts_text"] = nt
                changed.add(row["id"])
                add(row["id"], "alias")

    # 3. director breath ids
    for rid in director_ids:
        add(rid, "director_breath")

    for rid in changed:
        _clear_stale(rows[idx[rid]])

    queue = []
    for row in rows:
        rid = row["id"]
        if rid in reasons:
            queue.append({
                "id": rid,
                "duration": _duration(row),
                "reasons": list(reasons[rid]),
                "changed": rid in changed,
                "review_blocking": rid in changed,
            })
    return new, queue


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.script = {"lines": [
            {"id": "a", "uz": "Salom Jon", "tts_text": "Salom [soft] Jon, jon!",
             "start": 0, "end": 2.5, "reviewed_by_editor": True,
             "manual_audio_slug": "x", "uz_review": "ok"},
            {"id": "b", "uz": "Xayr", "tts_text": "Xayr", "start": 3, "end": 4,
             "reviewed_by_editor": True, "manual_audio_slug": "y"},
            {"id": "c", "uz": "Jonli", "tts_text": "Jonli", "start": 5, "end": 6},
        ]}
        self.post = {"lines": [{"id": "b", "flags": ["high_cer"]},
                               {"id": "c", "flags": ["name_mismatch"]}]}

    def test_alias_whole_word_tags(self):
        s, q = plan(self.script, self.post, [], {"jon": "Djon"}, {})
        self.assertEqual(s["lines"][0]["tts_text"], "Salom [soft] Djon, Djon!")
        self.assertEqual(s["lines"][2]["tts_text"], "Jonli")
        self.assertEqual(s["lines"][0]["uz"], "Salom Jon")
        r = s["lines"][0]
        self.assertIsNone(r["manual_audio_slug"])
        self.assertFalse(r["reviewed_by_editor"])
        self.assertNotIn("uz_review", r)
        self.assertTrue(r["review_blocking"])

    def test_alias_skips_tag_content(self):
        sc = {"lines": [{"id": "a", "uz": "", "tts_text": "[jon] jon", "start": 0, "end": 1}]}
        s, _ = plan(sc, {"lines": []}, [], {"Jon": "Djon"}, {})
        self.assertEqual(s["lines"][0]["tts_text"], "[jon] Djon")

    def test_no_inplace_and_flags_only_queue(self):
        import copy as c
        orig = c.deepcopy(self.script)
        s, q = plan(self.script, self.post, [], {}, {})
        self.assertEqual(self.script, orig)
        self.assertEqual(s, orig)
        self.assertEqual([x["id"] for x in q], ["b", "c"])
        self.assertEqual(q[0]["duration"], 1.0)
        self.assertEqual(q[0]["reasons"], ["flag:high_cer"])
        self.assertFalse(q[0]["changed"])
        self.assertEqual(s["lines"][1]["manual_audio_slug"], "y")

    def test_replacement_and_breath(self):
        s, q = plan(self.script, self.post, ["c"], {}, {"b": {"uz": "Yaxshi", "tts_text": "Yaxshi"}})
        self.assertEqual(s["lines"][1]["uz"], "Yaxshi")
        self.assertTrue(s["lines"][1]["review_blocking"])
        self.assertEqual(s["lines"][2], self.script["lines"][2])
        self.assertEqual(s["lines"][2]["uz"], "Jonli")
        qb = {x["id"]: x for x in q}
        self.assertIn("replacement", qb["b"]["reasons"])
        self.assertIn("director_breath", qb["c"]["reasons"])

    def test_breath_idempotent(self):
        sc = {"lines": [{"id": "a", "uz": "", "tts_text": "[breath] hi", "start": 0, "end": 1}]}
        s, q = plan(sc, {"lines": []}, ["a"], {}, {})
        self.assertEqual(s["lines"][0]["tts_text"], "[breath] hi")
        self.assertFalse(q[0]["changed"])

    def test_errors(self):
        with self.assertRaises(PlanError):
            plan(self.script, self.post, ["zz"], {}, {})
        with self.assertRaises(PlanError):
            plan(self.script, self.post, [], {}, {"zz": {"uz": "x"}})
        with self.assertRaises(PlanError):
            plan(self.script, self.post, [], {}, {"a": {}})
        with self.assertRaises(PlanError):
            plan(self.script, self.post, [], {}, {"a": {"uz": " "}})
        with self.assertRaises(PlanError):
            plan(self.script, self.post, ["a", "a"], {}, {})
        dup = {"lines": self.script["lines"] + [dict(self.script["lines"][0])]}
        with self.assertRaises(PlanError):
            plan(dup, self.post, [], {}, {})
        with self.assertRaises(PlanError):
            plan(self.script, {"lines": [{"id": "q", "flags": []}]}, [], {}, {})


def main():
    import argparse, json
    from pathlib import Path
    cli = argparse.ArgumentParser(description="Offline Uzbek dubbing review. No TTS. Writes a review bundle, never overwrites.")
    cli.add_argument('work', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--config', type=Path, help='JSON with editor-confirmed aliases and replacements')
    args = cli.parse_args()
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    cfg = read(args.config) if args.config else {}
    issues = read(args.work/'qa_report.json')['director_qa']['issues']
    ids = list(dict.fromkeys(str(x['id']) for x in issues
        if x['code'] in ('BREATH_ONLY_REPLY', 'NO_VOCAL_CONTENT')))
    script, queue = plan(read(args.work/'script.json'), read(args.work/'uz_postflight.json'),
                         ids, cfg.get('aliases', {}), cfg.get('replacements', {}))
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(dict(queue=queue, candidate=script), out, indent=2, ensure_ascii=False)

if __name__ == '__main__':
    main()
