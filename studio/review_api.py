"""Local, per-project listening decisions. Does not invoke TTS."""
from pathlib import Path
import asyncio, math, io, os, tempfile
from aiohttp import web
import soundfile as sf
import pipeline_state as ps
import workflow, director, sys, subprocess

def register(app, discover):
    prefix='/api/projects/{pid}/review'
    busy=set()

    def project(req):
        p=discover().get(req.match_info['pid'])
        if not p:
            raise web.HTTPNotFound()
        return p,p['work_dir']

    def load(p,w):
        script=workflow.read(p["script_path"])
        draft=workflow.read(w/'reanalyzed.draft.json')
        voices=workflow.read(p['voices_path'])
        video=p.get("orig_video") or w/"source.mp4"
        review=director.current(w,video,script,voices)
        cast=workflow.cast(script,voices,workflow.read(w/'auto_cast_report.json'),av_data=director.av_for(w,script['lines'],video))
        import auto_cast as ac
        bank_cfg=ac.load_voice_bank()
        bank={vid:name for a,conf in bank_cfg['archetypes'].items()
              for vid,name in ac.iter_archetype_voices(a,conf)
              if not ac.is_retired_voice(vid,name,bank_cfg=bank_cfg)}
        retired_voices={}
        for spk_k,row in voices.get('elevenlabs',{}).items():
            if isinstance(row,dict) and row.get('voice_id'):
                if ac.is_retired_voice(row['voice_id'],row.get('voice_name',''),bank_cfg=bank_cfg):
                    retired_voices[spk_k]=ac.retired_voice_reassignment_hint(row['voice_id'],row.get('voice_name',''),bank_cfg=bank_cfg)
                else:
                    bank[row['voice_id']]=row.get('voice_name') or 'Studio'
        report=workflow.read(w/'review/reactions_report.json') or workflow.read(w/'mix/elevenlabs/reactions_report.json')
        return dict(cast=cast,bank=bank,retired_voices=retired_voices,director=review,
                    hasvideo=bool(p.get('orig_video') and p['orig_video'].is_file()),
                    hasvocals=(w/'01_separate/vocals.wav').is_file(),
                    hasstem=(w/'mix/elevenlabs/dialog_stem.wav').is_file(),
                    hasmix=(w/"mix/elevenlabs/mix.wav").is_file(),
                    hasoriginal=(w/"01_separate/original.wav").is_file(),candidates=report.get('candidates',[]),
                    edits=workflow.read(w/'reaction_edits.json'),
                    alternatives=draft.get('crowd_review',script.get('crowd_review',[])),
                    timing=[l for l in (draft or script)['lines'] if l.get("needs_review")],
                    preview=(w/'review/preview.wav').is_file())

    async def get(req):
        p,w=project(req)
        return web.json_response(await asyncio.to_thread(load,p,w))

    async def change(req):
        p,w=project(req)
        data=await req.json()
        action=data.get('action')
        if w in busy:
            raise web.HTTPConflict(text='Miks band')
        if action=='analyze':
            mode=data.get('mode')
            if mode not in ('live','audio','reuse'):raise web.HTTPBadRequest()
            video=p.get("orig_video") or w/"source.mp4"
            if mode=='live' and not video.is_file():
                raise web.HTTPConflict(text="Video topilmadi. Faqat ovoz rejimini tanlang.")
            if not (w/"01_separate/vocals.wav").is_file():
                raise web.HTTPConflict(text="Asl vokal yo‘q")
            busy.add(w)
            try:
                if mode!='reuse':
                    env={**os.environ,'DUB_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
                    cmd=[sys.executable,str(director.ROOT/'tools/active_cast.py'),str(w),'--mode',mode,'--video',str(video)]
                    proc=await asyncio.to_thread(subprocess.run,cmd,capture_output=True,env=env)
                    if proc.returncode:
                        raise web.HTTPConflict(text='Mahalliy tahlil ishlamadi. '+proc.stderr.decode('utf-8','replace')[-280:])
                await asyncio.to_thread(director.analyze,w,video,p['script_path'],p['voices_path'])
                return web.json_response({'ok':True})
            finally:busy.discard(w)
        if action=='preview':
            if not (w/'mix/elevenlabs/dialog_stem.wav').is_file():
                raise web.HTTPConflict(text='Dialog stem topilmadi')
            from preview_reactions import preview
            busy.add(w)
            try:
                with tempfile.TemporaryDirectory(dir=w) as td:
                    await asyncio.to_thread(preview,w,Path(td))
                    (w/'review').mkdir(exist_ok=True)
                    for name in ('preview.wav','reactions_report.json'):
                        os.replace(Path(td)/name,w/'review'/name)
            finally:
                busy.discard(w)
            return web.json_response({'ok':True})
        with ps.project_lock(w):
            if action=='confirm':
                import auto_cast as ac
                rows=load(p,w)
                spk,vid=data.get('speaker'),data.get('voice_id')
                if ac.is_retired_voice(vid or ''):
                    hint=ac.retired_voice_reassignment_hint(vid or '')
                    raise web.HTTPBadRequest(text=hint['message'])
                if spk not in rows['cast'] or vid not in rows['bank']:
                    raise web.HTTPBadRequest()
                voices=workflow.read(p['voices_path'])
                obj=voices.setdefault('elevenlabs',{}).setdefault(spk,{})
                if obj.get('locked') and obj.get('voice_id')!=vid:
                    raise web.HTTPConflict(text='Avval ovoz qulfini oching')
                obj.update(voice_id=vid,voice_name=rows['bank'][vid],confirmed=True)
                ps.atomic_write_json(w/'voices.json',voices)
            elif action in ('keep','mute','reset'):
                try:
                    st,en,gain=(float(data[k]) for k in ('start','end','gain_db'))
                except (KeyError,TypeError,ValueError):
                    raise web.HTTPBadRequest()
                if not (0<=st<en<=st+60 and math.isfinite(st) and -45<=gain<=3):
                    raise web.HTTPBadRequest()
                path=w/'reaction_edits.json'
                rows=workflow.read(path)
                key=f'{st:.3f}-{en:.3f}'
                rows.pop(key,None)
                if action!='reset':
                    rows[key]=dict(start=st,end=en,gain_db=gain,mute=action=='mute')
                ps.atomic_write_json(path,rows)
            else:
                raise web.HTTPBadRequest()
        return web.json_response({'ok':True})

    async def listen(req):
        p,w=project(req)
        if req.query.get('track')=='take':
            k=req.query.get('line')
            line=next((l for l in workflow.read(p["script_path"])["lines"] if str(l['id'])==k),None)
            if not line:raise web.HTTPNotFound()
            base=w/'tts/elevenlabs'
            entry=workflow.read(base/'manifest.json').get(k,{})
            path,_=director.wav(w,line,entry)
            if not path.is_file() or not path.resolve().is_relative_to(base.resolve()) or path.suffix.lower()!='.wav':
                raise web.HTTPNotFound()
            return web.FileResponse(path,headers={'Cache-Control':'no-store'})
        files={'source':'01_separate/original.wav','vocals':'01_separate/vocals.wav',
               'mix':'mix/elevenlabs/mix.wav','preview':'review/preview.wav'}
        name=files.get(req.query.get('track'))
        if not name or not (w/name).is_file():
            raise web.HTTPNotFound()
        try:
            t=float(req.query['time'])
            length=float(req.query.get('length',4))
            if not (0<=t<1e7 and 0<length<=60):
                raise ValueError()
        except (ValueError,KeyError):
            raise web.HTTPBadRequest()
        with sf.SoundFile(w/name) as f:
            if t>=len(f)/f.samplerate:
                raise web.HTTPBadRequest()
            f.seek(int(t*f.samplerate))
            buf=io.BytesIO()
            sf.write(buf,f.read(int(length*f.samplerate)),f.samplerate,format='WAV')
        return web.Response(body=buf.getvalue(),content_type='audio/wav',headers={'Cache-Control':'no-store'})

    app.router.add_get(prefix,get)
    app.router.add_post(prefix,change)
    app.router.add_get(prefix+'/listen',listen)

