"""Apply the longer and adversarial paths unchanged to the globally corrected policies."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import feed_domain as fd
from .record import check_hashes, digest, fingerprints, finish, private_directory, read, require

ft,pa = fd.ft,fd.pa
FILES = list(dict.fromkeys([*ft.FILES,*pa.FILES,Path(__file__).resolve()]))
PLAN = dict(stress=ft.PLAN,base=pa.PLAN,
            purpose='Same sign histories as T6 and R6. Never tune using these paths.')


def run(root,key,out):
    private_directory(out)
    src = root/'原料随机'
    fit = root/'原料投影政策'
    m,f,meta = pa.pr.load_rule(key,fit,src)
    ref = root/'原料投影冻结'/key/'audit.json'
    prev = read(ref)
    check_hashes(prev,pa.FILES)
    require(prev['key']==key and prev['solution']==meta['correction'] and
            prev['policy']==meta['policy'] and prev['plan']==pa.PLAN,'Initial rule')
    file = root/'原料投影输入'/key/'projection.npz'
    require(digest(file)==meta['sample'],'Training archive')
    with np.load(file,allow_pickle=False) as z:
        cut = pa.pr.PLAN['burn']*pa.fp.PLAN['paths']
        states = {pa.row_key(x) for x in z['states'][cut:]}
    rec = dict(plan=PLAN,sha256_lf=fingerprints(FILES),key=key,policy=prev['policy'],
               rule=prev['solution'],original=digest(ref),direct={},overlap={},groups={})
    rows,paths = [],[]
    for tag,tape in ft.tapes():
        batch = []
        engine = ft.a.driver(6).au.replay()
        probes = rec['direct'][tag] = []
        g = rec['groups'][tag] = engine.follow(m,f,tag,1.,tape,batch,probes)
        rec['overlap'][tag] = sum(pa.row_key(json.loads(r['state'])) in states for r in batch)
        for t in [*ft.PLAN['checkpoints'],tape.shape[1]-1]:
            r = next((u for u in batch if not u['path'] and u['t']==t and not u['error']),None)
            if r is None:
                continue
            info = []
            try:
                diff = ft.a.two_step(m,np.array(json.loads(r['state']))[None],f,info)[0]
                probes.append(dict(t=t,branches=256,absolute=float(abs(diff)),**info[0]))
            except ValueError as err:
                probes.append(dict(t=t,error=str(err)))
        for r in batch:
            r.update(tag=tag,raw=json.dumps(r['raw'],allow_nan=False))
            for k in ('forecast','basis','premium'):
                r.setdefault(k,None)
        print(key,tag,g['passed'],tape.size,g['peak'],g['first'],flush=True)
        rows.extend(batch)
        paths.extend(dict(tag=tag,path=i,signs=json.dumps(u.tolist())) for i,u in enumerate(tape))
    require(digest(src/key/'order6.npz')==rec['policy'] and digest(fit/key/'rule.npz')==rec['rule'],
            'Files remained frozen')
    return finish(out,rec,{'rows.csv':rows,'tapes.csv':paths})


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--root',type=Path,required=True)
    cmd.add_argument('--key',choices=pa.fp.PLAN['cases'],required=True)
    cmd.add_argument('--out',type=Path,required=True)
    x = cmd.parse_args()
    run(x.root,x.key,x.out)
