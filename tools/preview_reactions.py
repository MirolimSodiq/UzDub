"""Offline A/B for a fixed, already-rendered dialog stem. Never updates the TTS manifest."""
from pathlib import Path
import argparse, sys, json
import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from scipy.ndimage import maximum_filter1d, uniform_filter1d

sys.path[:0]=[str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import pipeline_state as ps
from reaction_layers import extract_layered_reactions
from dub import soft_limiter, db

def preview(work, dest, engine='elevenlabs', dynamic_crowd_duck=True):
    work, dest = Path(work), Path(dest)
    mixdir = work/'mix'/engine
    dest.mkdir(parents=True,exist_ok=True)
    fit=json.loads((mixdir/'fit.json').read_text())
    script=json.loads((work/'script.json').read_text())
    rows={str(l['id']):l for l in script['lines']}
    lines=[]
    for f in fit['lines']:
        line=rows[str(f['id'])]
        lines.append(dict(line,placed_start=f['placed'][0],placed_end=f['placed'][1]))
    def load(p):
        a, rate=sf.read(p,always_2d=True,dtype='float32')
        if rate!=44100 or a.shape[1]!=2:
            raise ValueError("Preview requires 44.1 kHz stereo stems")
        return a
    sr=44100
    voc=load(work/'01_separate/vocals.wav')
    bg=load(work/'01_separate/no_vocals.wav')
    dialog=load(mixdir/'dialog_stem.wav')
    if not len(voc)==len(bg)==len(dialog):
        raise ValueError('Stem durations differ')
    nv, report=extract_layered_reactions(
        voc,bg,sr,lines,script.get('nonverbal',[]),work,nonverbal_db=0.,
        fit_lines=fit['lines'],dialog=dialog,dialog_base_db=float(fit.get('dialog_db',-20.)),
        dynamic_crowd_duck=bool(dynamic_crowd_duck),
    )
    env=np.abs(dialog).max(axis=1)
    env=uniform_filter1d(maximum_filter1d(env,int(.05*sr)),int(.15*sr))
    act=np.clip((db(env)-(fit['dialog_db']-22))/18,0,1)
    act=uniform_filter1d(maximum_filter1d(act,int(.18*sr)),int(.14*sr))
    mixed=bg*(10**(-fit['duck_db']*act/20))[:,None]+dialog+nv
    meter=pyln.Meter(sr)
    for _ in range(2):
        level=meter.integrated_loudness(mixed)
        if np.isfinite(level):
            mixed=soft_limiter(mixed*10**((-16-level)/20),sr)
    sf.write(dest/'preview.wav',mixed,sr,subtype='PCM_24')
    ps.atomic_write_json(dest/'reactions_report.json',{'engine':engine,'fixed_dialog':True,'dynamic_crowd_duck':bool(dynamic_crowd_duck),'candidates':report})
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--dynamic-crowd-duck',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args()
    ps.activate_offline()
    preview(args.work,args.dest,dynamic_crowd_duck=args.dynamic_crowd_duck)
