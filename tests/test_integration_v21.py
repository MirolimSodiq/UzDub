"""Offline integration tests. No writes outside temporary fixture roots."""
import asyncio, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import soundfile as sf
from aiohttp.test_utils import TestClient, TestServer
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
os.environ['DUB_OFFLINE']='1'
import dub, pipeline_state as ps
from studio import server

def fixture(w):
    lines = [dict(id=str(i), speaker='a', start=t, end=t+.9, src='Go!', uz='Tez!', emotion={'el_tags':tag})
             for i,(t,tag) in enumerate([(0,'[urgent]'), (1,'[shouting]'),(9,'[confident]')],1)]
    ps.atomic_write_json(w/'script.json', {'lines':lines})
    ps.atomic_write_json(w/'voices.json', {'elevenlabs':{'model_id':'eleven_v4','a':{'voice_id':'V'}}})
    (w/'01_separate').mkdir()
    for stem in ('vocals','no_vocals'):
        sf.write(w/f'01_separate/{stem}.wav',np.zeros((441000,2)),44100)
    ps.atomic_write_json(w/'02_asr/scribe.json', {'words':[]})
    (w/'movie.mp4').touch()
    return lines

def cached(w, sel=''):
    args=SimpleNamespace(work=w,engine='elevenlabs',lines=sel,script=w/'script.json',voices=w/'voices.json',tests_dir=None,force=False)
    real=dub.job_hash
    def fake(job):
        key=real(job)
        sf.write(w/f'tts/elevenlabs/cache/{key}.wav',np.zeros(480),24000)
        return key
    with patch.object(dub,'job_hash',fake):
        dub.stage_tts(args)

def plan(w, mode='voice_swap'):
    return ps.plan_pipeline_run(w, mode, job_builder=dub.job_for, job_hasher=dub.job_hash,root_dir=ROOT)

class Integration(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.w=Path(td.name)
        self.lines=fixture(self.w)
    def test_after_tts(self):
        cached(self.w)
        self.assertTrue(plan(self.w)['manifest_check']['ok'])
        self.lines[1]['uz']='To‘xta!'
        ps.atomic_write_json(self.w/'script.json',{'lines':self.lines})
        self.assertEqual({l['id'] for l in plan(self.w)['manifest_check']['stale_lines']},{'1','2'})
    def test_override(self):
        path=server._override_wav_path(self.w,self.lines[0])
        path.parent.mkdir(parents=True)
        sf.write(path,np.zeros(200),24000)
        self.assertEqual(plan(self.w)['manifest_check']['override_count'],1)
    def test_modes(self):
        for mode,first in [('voice_swap','tts'),('reanalyze_from_asr','reanalyze'),('full_fresh','separate'),('mix_only','mix')]:
            with self.subTest(mode=mode):
                ops=[]
                w=self.w/'new' if mode=='full_fresh' else self.w
                stages={'stage_'+name:(lambda a,k=name:ops.append(k)) for name in dub.STAGES}
                if mode=='full_fresh':
                    stages['stage_script']=lambda a: (ops.append('script'),fixture(a.work))
                with patch.multiple(dub,**stages),patch.object(sys,'argv',['dub','--work',str(w),'--video',str(self.w/'movie.mp4'),'--mode',mode,'--no-pause']):
                    dub.main()
                self.assertEqual(ops[0],first)
                self.assertEqual(ops,plan(w,mode)['will_run'])
    def test_routes(self):
        async def test():
            with patch.object(server,'WORK_DIR',self.w.parent / self.w.name / 'projects'):
                w=server.WORK_DIR/'demo'
                fixture(w)
                async with TestClient(TestServer(server.create_app())) as c:
                    for path,status in [('demo/plan',200),('demo/reactions',200),('demo/plan?mode=bad',400),('missing/plan',404),('missing/reactions',404)]:
                        self.assertEqual((await c.get('/api/projects/'+path)).status,status,path)
                    self.assertEqual((await c.get('/review.js')).status,200)
                    url='/api/projects/demo/review'
                    rep=await (await c.get(url)).json()
                    self.assertIn("a",rep["cast"])
                    self.assertEqual((await c.get(url+'/listen?track=vocals&time=0')).status,200)
                    for op in ("keep","mute","reset"):
                        response=await c.post(url,json={"action":op,"start":.5,"end":1.,"gain_db":-6})
                        self.assertEqual(response.status,200)
                    response=await c.post(url,json={"action":"confirm","speaker":"a","voice_id":"V"})
                    self.assertEqual(response.status,200)
                    self.assertTrue(dub.load_json(w/"voices.json")["elevenlabs"]["a"]["confirmed"])
        asyncio.run(test())
    def test_block_google(self):
        with patch('urllib.request.urlopen') as call:
            with self.assertRaises(ps.OfflineModeError):
                server._google_translate_free('demo','en','uz')
            call.assert_not_called()
    def test_style(self):
        v=dub.load_json(self.w/'voices.json')
        for tag in ('urgent','confident','playful','rushed'):
            self.lines[0]['emotion']['el_tags']='['+tag+']'
            self.assertNotIn('[casual]',dub.job_for('elevenlabs',v,self.lines[0])['text'])
    def test_stale_input(self):
        cached(self.w)
        self.lines[0]['uz']='Changed'
        ps.atomic_write_json(self.w/'script.json',{'lines':self.lines})
        self.assertNotEqual(plan(self.w)['stages']['tts']['state'],'fresh')

    def test_parallel_updates(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        cached(self.w)
        m=self.w/'tts/elevenlabs/manifest.json'
        m.write_text('{}')
        barrier=Barrier(2)
        original=dub.job_hash
        def sync(job):
            barrier.wait(timeout=4)
            return original(job)
        def run(lid):
            dub.stage_tts(SimpleNamespace(work=self.w,script=self.w/'script.json',
                voices=self.w/'voices.json',engine='elevenlabs',lines=lid,tests_dir=None,force=False))
        with patch.object(dub,'job_hash',sync),ThreadPoolExecutor(2) as pool:
            list(pool.map(run,['1','3']))
        self.assertEqual(set(dub.load_json(m)),{'1','3'})

    def test_manual_alternatives(self):
        import workflow
        w=self.w
        original=dub.load_json(w/'script.json')
        original['lines'][0].update(manual_translation=True,src='abc')
        before=json.dumps(original)
        new=workflow.resegment(w,original,[dict(start=0,end=2,speaker='a',text='abc xyz')],[],'elevenlabs')
        self.assertTrue(new['lineage']['conflicts'])
        self.assertEqual(json.dumps(original),before)
        self.assertTrue(new['lines'][0]['needs_review'])

    def test_mute_blocks_rescue(self):
        from reaction_layers import extract_layered_reactions
        ps.atomic_write_json(self.w/'02_asr/scribe.json',{'words':[{'start':0,'end':1,'type':'audio_event','text':'(laugh)'}]})
        ps.atomic_write_json(self.w/'reaction_edits.json',{'manual':{'start':.25,'end':.65,'mute':True}})
        samples=np.ones((16000,2))*.2
        nv,_=extract_layered_reactions(samples,samples*0,16000,[],[],self.w)
        self.assertGreater(abs(nv[1000:3000]).max(),.01)
        self.assertEqual(abs(nv[4000:10400]).max(),0)
    def test_cli_no_cloud(self):
        with patch.object(dub,'stage_elevenlabs_dubbing') as cloud,patch.object(sys,'argv',
            ['dub','--video','x','--mode','mix_only','--engine','elevenlabs_dubbing']):
            with self.assertRaises(SystemExit):
                dub.main()
            cloud.assert_not_called()

    def test_cli_real_mix(self):
        import subprocess
        w=self.w
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','color=size=128x96:duration=10','-c:v','libx264',str(w/'movie.mp4')],check=True)
        for row in self.lines:
            dest=ps.override_path(w,'elevenlabs',row)
            dest.parent.mkdir(exist_ok=True,parents=True)
            sf.write(dest,.2*np.sin(2*np.pi*220*np.arange(12000)/24000),24000)
        self.assertFalse((w/'tts/elevenlabs/manifest.json').exists())
        with patch.object(sys,'argv',['dub','--work',str(w),'--video',str(w/'movie.mp4'),'--out-dir',str(w/'out'),'--mode','mix_only','--offline']):
            dub.main()
        report=dub.load_json(w/'mix/elevenlabs/check.json')
        self.assertTrue(report['video_bitexact_copy'])
        self.assertTrue((w/'out/dub_elevenlabs.srt').exists())
        self.assertEqual(plan(w,'mix_only')['stages']['mix']['state'],'fresh')
        original=dest.read_bytes()
        sf.write(dest,np.zeros(5000),24000)
        self.assertEqual(plan(w,'mix_only')['stages']['mix']['state'],'stale_artifact')
        dest.write_bytes(original)
        self.assertEqual(plan(w,'mix_only')['stages']['mix']['state'],'fresh')
        ps.atomic_write_json(w/'reaction_edits.json',{})
        self.assertEqual(plan(w,'mix_only')['stages']['mix']['state'],'stale_artifact')

    def test_offline_child_process(self):
        import subprocess
        # Fire the Python audit event directly. No packet is sent, even on a broken guard.
        child = ("import sys; assert sys._dub_offline; "
                 "sys.audit('socket.connect', None, ('192.0.2.1',443))")
        p=subprocess.run([sys.executable,"-c",child],capture_output=True,text=True)
        self.assertNotEqual(p.returncode,0)
        self.assertIn("OfflineModeError",p.stderr)

    def test_delivery_through_studio(self):
        import workflow
        cases=[
            ("Quiet.", "whisper", -12, "[softly]", "[whispers]", "cinema_far"),
            ("What?", "calm", -8, "[softly] [shouting]", "[calm]", "cinema_room"),
            ("WHAT?!", "shouting", 10, "[shouting]", "[shouting]", "cinema_room"),
            ("Hey!", "projecting", -6, "[whispers]", "[urgent]", "cinema_far"),
            ("Sure.", "normal", 0, "[sarcastic]", "[sarcastic]", "cinema_room"),
            ("Beware.", "normal", 2, "[threatening]", "[threatening]", "cinema_close")]
        voices=dub.load_json(self.w/"voices.json")
        for src,style,db,raw,expected,fx in cases:
            with self.subTest(src=src):
                p=dict(delivery_style=style,orig_rel_db=db,pace="normal",acoustics=fx)
                words=[dict(start=1,end=2,speaker_id="a",text=src,type="word")]
                with patch("delivery_engine.analyze_dialogue_delivery",return_value={"1":p}):
                    utts,_=server.prepare_from_asr({"words":words},self.w/"01_separate/vocals.wav",10)
                u=utts[0]
                tag=server._sanitize_emotion_tags(raw,u["orig_rel_db"],u["delivery"],src,fx)
                line=workflow.enrich(dict(self.lines[0],src=src,fx=fx,emotion={"el_tags":tag}),u)
                final=ps.final_job(dub.job_for,"elevenlabs",voices,[line],0)
                self.assertIn(expected,final["text"])
                if style!="whisper":
                    self.assertNotRegex(final["text"],r"whisper|softly")

    def test_legacy_and_current_override_priority(self):
        row=self.lines[0]
        new=ps.override_path(self.w,"elevenlabs",row)
        new.parent.mkdir(parents=True)
        legacy=new.with_name("001_a.wav")
        sf.write(legacy,np.zeros(500),24000)
        self.assertEqual(ps.override_path(self.w,"elevenlabs",row),legacy)
        sf.write(new,np.zeros(900),24000)
        self.assertEqual(ps.override_path(self.w,"elevenlabs",row),new)
