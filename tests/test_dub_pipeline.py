from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from studio import server
import pipeline_state as ps
import dub_pipeline as dp
import uz_postflight as post
import scene_editor as editor
import dub


class Stages(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work=Path(d.name)
        self.voices={"elevenlabs":{"model_id":"eleven_v4","s":{"voice_id":"v"}}}
        self.utts=[dict(id="1",start=0,end=3,speaker="s",text="Please wait.",scene_signal={"faces":1})]

    def translate(self):
        payload=json.dumps(dict(lines=[dict(id="1",uz="Iltimos, kuting.",concise_uz="Kuting.",alt_uz="Bir zum.")]))
        with patch("cli_translation.call_cli",return_value=payload) as cli:
            tr=server.translate_lines_auto(self.utts,"en",translation_model="auto-cli",eight_stage=True)
            prompt=cli.call_args.args[0]
            self.assertIn("EVERY editable",prompt)
            self.assertIn("scene_signal",prompt)
        lines,_=server.build_script_lines_from_utts(self.utts,tr,4)
        self.assertEqual(len(lines[0]["dub_options"]),3)
        return lines

    def test_full_to_job(self):
        lines=self.translate()
        def reviewer(rows,primary,cache):
            self.assertEqual(rows[0]["context"]["signal"]["faces"],1)
            return {"1":dict(pick=1,reject=False,model="agy-neon",reason="ok")}
        dp.review_and_fit(self.work,dict(lines=lines), self.voices,"auto-cli",reviewer=reviewer,
                          profiles={"v":{"normal":{"factor":1.13}}})
        self.assertEqual(lines[0]["voice_timing"]["factor"],1.13)
        self.assertEqual(lines[0]["uz"],"Kuting.")
        self.assertTrue(dub.job_for("elevenlabs",self.voices,lines[0])["text"].endswith("Kuting."))
        self.assertFalse(lines[0].get("review_blocking"))

    def test_unavailable_or_rejected(self):
        def down(*a): raise ValueError()
        for fn in (down,lambda *args:{"1":dict(pick=0,reject=True,reason="bad")}):
            lines=self.translate()
            result=dp.review_and_fit(self.work,dict(lines=lines),self.voices,"auto-cli",reviewer=fn)
            self.assertEqual(result["blocked"],["1"])
            self.assertTrue(server.collect_batch_tts_review_blockers(lines,self.voices,["s"])["blocked"])

    def test_manual(self):
        lines=self.translate()
        lines[0]["manual_translation"]=True
        dp.review_and_fit(self.work,dict(lines=lines),self.voices,"auto-cli",reviewer=None)
        self.assertNotIn("uz_review",lines[0])

    def test_glossary(self):
        hints=editor.extract_proper_name_hints('In Bright City, Tom called.',{"Bright City":"Nur shahri"})
        self.assertEqual([x["source"] for x in hints],["Bright City","Tom"])

    def test_postflight(self):
        l=self.translate()[0]
        l["tts_text"]="Bugun Bobur uch marta keldi."
        p=ps.override_path(self.work,"elevenlabs",l)
        p.parent.mkdir(parents=True)
        sf.write(p,np.ones(1600)*.25,16000)
        ps.atomic_write_json(self.work/"mix/elevenlabs/fit.json",dict(lines=[dict(id="1",placed=[0,1],overrun_s=.03,total_speed=1.32)]))
        r=post.run(self.work,{"lines":[l]},recognize=lambda p:"Bugun kelmadi")
        self.assertEqual(r["status"],"needs_review")
        self.assertTrue({"missing_number","name_mismatch","overrun","high_speed"}<=set(r["lines"][0]["flags"]))
        with patch.object(post,"_snapshot",side_effect=post.SttUnavailable("missing")):
            self.assertEqual(post.run(self.work,dict(lines=[l]))["status"],"unavailable")

    def test_studio_cli_batch_with_fake_services(self):
        import asyncio
        from contextlib import ExitStack
        jobs=[]
        sent=[]
        async def local(args):
            if "demucs.separate" in args:
                path=Path(args[args.index("-o")+1])/"htdemucs/original"
                path.mkdir(parents=True)
                for name in ("vocals","no_vocals"):
                    sf.write(path/(name+".wav"),np.ones(64000)*.05,16000)
            if "tts,mix,check" in args:
                sent.append(json.loads(Path(args[args.index("--script")+1]).read_text()))
            if any("uz_postflight.py" in str(a) for a in args):
                ps.atomic_write_json(Path(args[-1])/"uz_postflight.json",{"status":"passed"})
            return 0,"4"
        def cli(prompt,model):
            if model=="agy-neon":
                return json.dumps(dict(results=[dict(id="1",pick=1,reject=False,reason="ok")]))
            return json.dumps(dict(lines=[dict(id="1",uz="Iltimos, kuting.",concise_uz="Kuting.",alt_uz="Bir zum.")]))
        with ExitStack() as stack:
            def swap(name,value):
                stack.enter_context(patch.object(server,name,value))
            swap("WORK_DIR",self.work)
            swap("OUTPUT_DIR",self.work/"out")
            swap("run_subproc",local)
            swap("update_job",lambda job_id,**kw:jobs.append(kw))
            swap("prepare_from_asr",lambda *a:(self.utts,[]))
            swap("el_multipart",lambda *a:{"words":[]})
            swap("el_get_json",lambda *a:{"voices":[]})
            stack.enter_context(patch("cli_translation.call_cli",side_effect=cli))
            stack.enter_context(patch("uz_reviewer.call_cli",side_effect=cli))
            stack.enter_context(patch("workflow.cast"))
            stack.enter_context(patch("director.av_for",return_value={}))
            stack.enter_context(patch("casting_policy.select_batch_speaker_voice",return_value=dict(
                voice_id="v",voice_name="voice",archetype="male_mid",is_locked=False,
                lock_source=None,stab_override=None,decision="assigned")))
            asyncio.run(server.process_batch_video("test","fake",server.ROOT/"fake.mp4",
                       dict(translation_model="auto-cli",source_lang="en",av_mode="off")))
        self.assertEqual(jobs[-1]["status"],"ready",jobs[-1])
        self.assertEqual(sent[0]["lines"][0]["uz"],"Kuting.")
        self.assertTrue(sent[0]["meta"]["eight_stage"])
