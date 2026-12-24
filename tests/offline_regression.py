"""Read-only project inputs. Uses a temporary silent TTS cache, never synthetic speech."""
from pathlib import Path
import os, sys, json, tempfile, shutil
os.environ['DUB_OFFLINE']='1'
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'tools')]
from test_integration_v21 import cached, plan
from studio import server
import dub, workflow, pipeline_state as ps, qa_dub

def run(p):
    script=workflow.read(p/'script.json')
    lines=script['lines']
    voices=workflow.read(p/'voices.json')
    old=workflow.read(p/'tts/elevenlabs/manifest.json')
    initial=ps.verify_manifest_integrity(p,script,voices,'elevenlabs',dub.job_for,dub.job_hash,p.parent.parent)
    with tempfile.TemporaryDirectory() as td:
        w=Path(td)
        for k in ('script.json','voices.json'):
            shutil.copyfile(p/k,w/k)
        cached(w)
        new=workflow.read(w/'tts/elevenlabs/manifest.json')
        check=plan(w)['manifest_check']
        assert check['ok'],check
        assert plan(w)['tts_lines_to_regen']==0
        diff=[k for k in new if new[k]['hash']!=old[k]['hash']]
        assert set(diff)=={x['id'] for x in initial['stale_lines']}, (diff,initial['missing_lines'])
        target=lines[len(lines)//2]
        before=target.get('tts_text')
        target["tts_text"]=(before or target['uz'])+' test'
        ps.atomic_write_json(w/'script.json',script)
        changed=plan(w)['manifest_check']['stale_lines']
        assert 0<len(changed)<=3
        if before is None:
            del target['tts_text']
        else:
            target["tts_text"]=before
    source=workflow.read(p/'02_asr/scribe.json')
    voc=p/'01_separate/vocals.wav'
    utts,crowd=server.prepare_from_asr(source,voc,source['audio_duration_secs'])
    draft=workflow.resegment(p,script,utts,crowd,'elevenlabs')
    review=workflow.cast(script,voices,workflow.read(p/'auto_cast_report.json'))
    qa=qa_dub.run_director_qa(p,script)
    return dict(lines=len(lines),cached_ok=check["ok_count"],false_stale=check['stale_count'],
                missing=check['missing_count'],old_job_diff=len(diff),
                single_edit_affected=[x['id'] for x in changed],
                to_casual=sum(new[k]['text'].startswith('[casual]') and not old[k]['text'].startswith('[casual]') for k in new),
                clean_lines=len(utts),timing_review=sum(bool(u.get('needs_review')) for u in utts),
                short_after=sum(u['end']-u['start']<=.15 for u in utts),alternatives=len(crowd),
                cast_review=[k for k,x in review.items() if x["needs_review"]],
                old_render_qa=qa['by_code'])

if __name__=='__main__':
    result={}
    for p in map(Path,sys.argv[1:]):
        result[p.name]=run(p)
    print(json.dumps(result,indent=2))
