"""Condition on each R7 history and enumerate all 16 current signs and 256 successors.

The draw is an index to the realized child. Off-path children never replace that
child, including when a constraint check fails. Results are separate by policy.
"""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np

from . import common_seven as ref
from .record import (require,read,rows,digest,close,check_hashes,private_directory,
                     fingerprints,write_json,finish)

core = ref.core
FILES = [*ref.FILES,Path(__file__).resolve()]
PLAN = dict(policy='R7',ids=core.PLAN['cases'],paths=32,months=69,dates=[35,63],shards=2,
            seed=core.PLAN['seed'],kernel=16,limit=core.PLAN['limit'],settle=core.PLAN['settle'],
            note='All histories and every impact sign. Warm-up state reproduced on each history. '
                 'Contemporaneous responses condition on the pre-shock state. No fitting.')


def open_model(base,e,name):
    path = core.files(base,e)[PLAN['ids'].index(name)].with_name('order7.npz')
    m,f,mod = ref.load(path,name)
    require(len(m.prob)==16 and np.all(m.prob==1./16) and m.eps.shape==(16,4) and
            len(np.unique(m.eps,axis=0))==16 and (abs(m.eps)==1).all(),'Kernel')
    return path,m,f,mod


def replay(m,f,mod,tape,path,output):
    start,end = PLAN['dates']
    x = m.base.copy()
    shift = m.eps*np.array(m.p.shock_scales)
    last = []
    for t in range(end):
        s = int(tape[t])
        cur = np.tile(x,(16,1))
        cur[:,:4] += shift
        if t<start:
            a = f(cur[s:s+1])
            take = 0
        else:
            a,checks = mod.evaluate(m,f,cur)
            require(len(checks)==16 and len(last)>=2,'Expected branches')
            take = s
            for j,r in enumerate(checks):
                why = r['raw'].get('message','')
                reason = ('domain' if why else 'margin' if r['floor']<=0 else
                          'settlement' if abs(r['settlement'])>PLAN['settle'] else
                          r['binding'] if r['peak']>PLAN['limit'] else '')
                output.append(dict(path=path,t=t,sign=j,selected=s,
                       state=json.dumps(cur[j].tolist()),previous=last[-1],older=last[-2],
                       inherited=float(cur[j,4]),prior=float(cur[j,17]),
                       revised=float(a.get('revision',cur[:,17])[j]),
                       **{k:float(a[k][j]) for k in mod.FIELDS},failure=reason,
                       floor=r['floor'],settle=r['settlement'],peak=r['peak'],
                       raw=json.dumps(r['raw'],allow_nan=False)))
        last.append(float(a['spot'][take]))
        if t<end-1:
            successors = m.successors(cur if t>=start else cur[s:s+1],a)[take]
            center = successors.copy()
            center[:,:4] -= shift
            require(np.max(abs(center-center[:1]))<1.e-13,'A new sign changes inherited quantities')
            # Use the transition for the next actual branch. Only the four primitive states differ.
            x = center[tape[t+1]].copy()


def run(base,e,name,part,out,resume):
    path,m,f,mod = open_model(base,e,name)
    require(part in range(PLAN['shards']),'Shard')
    tape = core.draw()
    chosen = np.arange(part,len(tape),PLAN['shards'])
    header = dict(plan=PLAN,model=name,part=part,sha256_lf=fingerprints(FILES),
                  weights=digest(path),eps=m.eps.tolist(),scales=list(m.p.shock_scales),
                  tape=tape[chosen].tolist(),indices=chosen.tolist())
    if resume:
        require(read(out/'start.json')==header and not (out/'audit.json').exists(),'Resume')
    else:
        private_directory(out)
        write_json(out/'start.json',header)
    now = monotonic()
    blocks = []
    for idx in chosen:
        i = int(idx)
        csv = out/f'fork{i:02}.csv'
        meta = csv.with_suffix('.json')
        if not meta.exists():
            from .record import write_csv
            data = []
            replay(m,f,mod,tape[i],i,data)
            write_csv(csv,data)
            write_json(meta,dict(id=i,sha256=digest(csv),count=len(data),
                      failed=sum(bool(v['failure']) for v in data),
                      peak=max((v['peak'] for v in data if v['peak'] is not None),default=None)))
        entry = read(meta)
        require(entry['count']==28*16 and entry['sha256']==digest(csv),'Incomplete history')
        blocks.append(entry)
        print(name,i,entry['failed'],entry['peak'],round(monotonic()-now,1),flush=True)
    check_hashes(header,FILES)
    require(digest(path)==header['weights'],'Weights changed')
    write_json(out/'audit.json',dict(**header,blocks=blocks))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--name',choices=PLAN['ids'],required=True)
    cli.add_argument('--part',type=int,required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
