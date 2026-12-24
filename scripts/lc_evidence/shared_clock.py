"""Paired coverage experiment on the two windows not excluded by the four-moment hull."""
import argparse
from pathlib import Path

import numpy as np

from . import market_shares as ms
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,write_json)

ov = ms.ov
DOC = ROOT/'references/lc_evidence_shared_clock_20261225.json'
OUT = VERIFY/'lc_evidence_shared_clock_20261225.json'
FILES = [*ms.FILES,ms.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
EPS = PLAN['tolerance']


def search(windows,grid):
    H,u = ms.directions(grid)
    a,b = np.maximum(0.,H),np.minimum(0.,H)
    cells = np.zeros((1,2),int)
    leaves = []
    for depth in range(PLAN['max_depth']+1):
        pending = []
        for i in range(0,len(cells),256):
            xy = cells[i:i+256]
            boxes = [w.bound(xy,depth) for w in windows]
            tests = np.stack([v[:,0]@a.T+v[:,1]@b.T-u for v in boxes],axis=1)
            for cell,G in zip(xy,tests,strict=True):
                j,k = np.unravel_index(G.argmax(),G.shape)
                margin = G[j,k]
                if margin<=EPS:
                    point = (cell+.5)/2**depth
                    values = np.stack([w.at(point) for w in windows])
                    if (values@H.T-u).max()<=EPS:
                        result = [ov.support(grid,x) for x in values]
                        if all(r['distance']<=EPS for r in result):
                            return dict(status='inside',shares=point.tolist(),values=values.tolist(),
                                        certificates=result),[]
                    if depth<PLAN['max_depth']:
                        pending.append(cell)
                        continue
                leaves.append(dict(d=depth,i=int(cell[0]),j=int(cell[1]),which=int(j),gap=float(margin),
                                   **{f'v{m}':float(x) for m,x in enumerate(H[k])}))
        if not pending:
            break
        cells = (2*np.array(pending)[:,None,:]+ms.CORNERS.astype(int)).reshape(-1,2)
    require(sum(4.**(-z['d']) for z in leaves)==1.,'Complete square')
    unknown = sum(4.**(-z['d']) for z in leaves if z['gap']<=EPS)
    return dict(status='unresolved' if unknown else 'excluded',leaves=len(leaves),
                smallest=min(z['gap'] for z in leaves),unknown=unknown),leaves


def candidates(root,grid):
    v = ms.validate(read(ms.OUT))
    arms = ms.rj.validate(read(ms.rj.OUT))
    windows,records = [],[]
    cols = [7,8,10]
    lo,hi = grid.min((0,1))[cols],grid.max((0,1))[cols]
    require(sum(a['unresolved'] for a in v['reports'])==0,'Unresolved prior results')
    for a,c in zip(v['reports'],arms['cases'],strict=True):
        for proof in a['proofs']:
            s,l,d,j,t = a['s'],a['label'],a['design'],proof['path'],proof['start']
            ref,z,_ = ms.mc.jc.unpack(root,s,l,d,'ratio')
            require(ref['archive']==c['archive'],'Original data')
            data = {k:z[k][j,t:t+22] for k in ['spot','forward','q','state','c','physical','inv']}
            w = ms.Window(data)
            np.testing.assert_allclose(w.at(proof['shares']),proof['values'],atol=1.e-11,rtol=0.)
            y = np.column_stack([np.diff(np.log(data['spot'])),np.diff(np.log(data['q'])),
                                 np.log(data['forward'][1:]/data['spot'][1:])])
            sd = y.std(0,ddof=1)
            L,U = ov.scale(sd,lo,hi)
            windows.append(w)
            records.append(dict(s=s,label=l,design=d,path=j,start=t,sd=sd.tolist(),
                                lower=(lo/sd).tolist(),upper=(hi/sd).tolist(),interval=[L,U]))
    require(len(windows)==2,'Two windows')
    return windows,records


def validate(v):
    check_hashes(v,FILES)
    prev = ms.validate(read(ms.OUT))
    keys = [(a['s'],a['label'],a['design'],b['path'],b['start']) for a in prev['reports']
            for b in a['proofs']]
    require(v['plan']==PLAN and list(v['checks'])==['paired','first_clean','long_clean','paired_clean']
            and [(a['s'],a['label'],a['design'],a['path'],a['start']) for a in v['records']]==keys,
            'Paired keys')
    for a in v['records']:
        require(a['interval']==[max(a['lower']),min(a['upper'])] and min(a['sd'])>0.,'Scale')
    for k,r in v['checks'].items():
        if r['status']=='inside':
            require(len(r['certificates'])==(2 if k.startswith('paired') else 1)
                    and all(a['distance']<=EPS for a in r['certificates']),'Witness')
        elif r['status']=='unresolved':
            require(0<r['unknown']<=1.,'Keep open')
        else:
            require(r['status']=='excluded' and r['smallest']>EPS and r['unknown']==0.,'Separation')
    return v


def run(base,night,out):
    private_directory(out)
    grid = ov.targets(base,night)
    windows,records = candidates(night/'交互A',grid)
    flags = ov.rm.validate(read(ov.rm.OUT))['flags']
    require([k for k in flags if flags[k]]==['7_close','7_settlement'] and
            list(flags)[12:14]==['7_close','7_settlement'],'Existing clock flags')
    full = grid[:,:,:4]
    clean = np.delete(full,[12,13],axis=0)
    checks,ledger = {},[]
    for key,w,g in [('paired',windows,full),('first_clean',windows[:1],clean),
                    ('long_clean',windows[1:],clean),('paired_clean',windows,clean)]:
        r,rows = search(w,g)
        checks[key] = r
        ledger.extend(dict(key=key,**z) for z in rows)
        print(key,r['status'],r.get('shares'),len(rows),flush=True)
    v = validate(dict(plan=PLAN,records=records,checks=checks,sha256_lf=fingerprints(FILES)))
    return finish(out,v,{'cells.csv':ledger} if ledger else {})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for k in ('base','night','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    a = parser.parse_args()
    v = run(a.base,a.night,a.out)
    if a.publish:
        write_json(OUT,v)
