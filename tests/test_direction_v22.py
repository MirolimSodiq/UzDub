"""Offline tests using temporary WAVs and no remote service."""
import asyncio, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from test_integration_v21 import fixture, cached, server, ps
import active_cast as av
import voice_direction as vd
import director, dub

class AV(unittest.TestCase):
    def test_ambiguous(self):
        t=dict(score=1.5,speaking_fraction=.8,coverage=.6)
        self.assertIs(av.choose([t]),t)
        self.assertIsNone(av.choose([t,t]))
        self.assertIsNone(av.possible([t,t]))
        weak=dict(t,score=.4)
        self.assertIsNone(av.choose([weak]))
        self.assertIs(av.possible([weak]),weak)
        self.assertIsNone(av.possible([dict(t,coverage=.21)]))

    def test_no_automatic_merges(self):
        rows={k:dict(speaker=s,active=k!='d',start=i,end=i+1,flags=[],links=[])
              for i,(k,s) in enumerate(zip('abcd','xxyz'))}
        a,b=np.eye(2)
        av.fuse(rows,{'a':a,'b':b,'c':a},{'a':a,'b':b,'c':a})
        self.assertIn('POSSIBLE_FACE_CONFLICT',rows['a']['flags'])
        self.assertIn('SAME_FACE_VOICE',rows['c']['flags'])
        self.assertEqual(rows['d']['flags'],['NO_VISUAL_CONFIRMATION'])
        self.assertEqual(''.join(x['speaker'] for x in rows.values()),'xxyz')

    def test_signature(self):
        l=dict(id=10,start=2,end=4,speaker='one')
        for key,value in [('speaker','two'),('start',1),('end',4.1)]:
            self.assertNotEqual(av.signature([l]),av.signature([{**l,key:value}]))

class Voice(unittest.TestCase):
    def test_protection(self):
        p=dict(el_tags='[surprised]',stability=.45)
        l=dict(src='What?',delivery_plan=dict(delivery_style='normal',orig_rel_db=1))
        profile={'cautious':True}
        self.assertEqual(vd.profile_plan(p,l,profile)['el_tags'],'[curious]')
        for k,v in [('locked',True),('manual_delivery_override',True),('manual_translation',True),
                    ('overrides',{'elevenlabs':{'voice_id':'X'}}),('delivery_plan',{}),
                    ('delivery_plan',dict(delivery_style='shouting',orig_rel_db=10))]:
            self.assertIs(vd.profile_plan(p,{**l,k:v},profile),p)
        self.assertIs(vd.profile_plan(p,l,{}),p)

    def test_tts_profile_opt_in(self):
        l=dict(id=1,speaker='a',start=1,end=3,src='Peter.',uz='Piter.',
               emotion=dict(el_tags='[surprised]'),delivery_plan=dict(delivery_style='normal',orig_rel_db=-2))
        cfg=dict(a=dict(voice_id='V'),model_id='test')
        def job():
            return dub.job_for('elevenlabs',dict(elevenlabs=cfg),l)
        with patch.object(vd,'read',return_value={'profiles':{'V':{'cautious':True}}}):
            before=job()
            cfg['use_voice_profiles']=True
            after=job()
            self.assertTrue(after['text'].startswith('[conversational]'))
            self.assertNotEqual(dub.job_hash(before),dub.job_hash(after))
            self.assertEqual(after['voice_id'],before['voice_id'])
            cfg['a']['locked']=True
            self.assertEqual(before,job())

    def test_expression(self):
        take=dict(spoken_sec=1.9,clipped=True,active_rms_db=-17,f0_med=210,breathiness=.04,voiced_ratio=.87,pause_sec=.32)
        line=dict(start=1,end=2)
        src=dict(delivery_style='normal',orig_rel_db=1)
        profile=dict(normal_db=-24,normal_f0=130,cautious=True)
        flags=vd.compare(line,src,take,profile,{'surprised'})
        self.assertEqual(set(flags),{'CLIPPED','OVERRUN','SHOUT_RISK','EXPRESSION_CHECK'})
        self.assertIn('WHISPER_LOST',vd.compare(line,dict(src,delivery_style='whisper'),take,profile,set()))
        self.assertNotIn('SHOUT_RISK',vd.compare(line,dict(src,evidence_quality='low'),take,profile,{'shouting'}))
        self.assertEqual(vd.compare(line,src,dict(take,spoken_sec=0),profile,set()),['SILENT'])

class Review(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.w=Path(td.name)/'demo'
        fixture(self.w)
        cached(self.w)

    def test_freshness(self):
        w=self.w
        video=w/'movie.mp4'
        script=vd.read(w/'script.json')
        voices=vd.read(w/'voices.json')
        report=director.analyze(w,video)
        self.assertTrue(director.current(w,video,script,voices))
        self.assertFalse(report['automatic_retry'])
        self.assertEqual(report['paid_requests'],0)
        self.assertEqual(report['summary']['by_flag']['SILENT'],3)
        self.assertFalse(director.current(w,video,script,{}))
        next((w/'tts/elevenlabs/cache').glob('*.wav')).write_bytes(b'broken')
        self.assertFalse(director.current(w,video,script,voices))
        self.assertIn('BROKEN_WAV',director.analyze(w,video)['summary']['by_flag'])

    def test_routes(self):
        async def run():
            with patch.object(server,'WORK_DIR',self.w.parent):
                async with TestClient(TestServer(server.create_app())) as c:
                    url='/api/projects/demo/review'
                    for mode,status in [('wrong',400),('reuse',200)]:
                        response=await c.post(url,json=dict(action='analyze',mode=mode))
                        self.assertEqual(response.status,status)
                    rep=await (await c.get(url)).json()
                    self.assertEqual(rep['director']['summary']['wav'],3)
                    for k,status in [('1',200),('9999',404),('../x',404)]:
                        resp=await c.get(url+'/listen',params=dict(track='take',line=k))
                        self.assertEqual(resp.status,status)
                        if status==200:self.assertTrue((await resp.read()).startswith(b'RIFF'))
        asyncio.run(run())
