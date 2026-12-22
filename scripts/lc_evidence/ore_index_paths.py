"""Re-read the frozen index variants and validate payer, owner, technology and settlement."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import operating_paths as op, ore_index as oi, delivery_timing as dt
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_ore_index_paths_20261222.json'
FILES = list(dict.fromkeys([*oi.FILES,*op.FILES,op.OUT,*dt.FILES,dt.OUT,Path(__file__).resolve()]))
PLAN = dict(names=['baseline','spot','forward'],rate=1.,order=6,seed=202612205301,
            new_seed=202612228001,paths=32,extra=8,horizon=69,checks=[0,34,68],limit=1.e-8,
            settlement=1.e-12,
            note='Small price takers, domestic input owner W, separate variable settlement '
            'per tonne processed. Same information and signs. A failed path is never replaced.')


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    now = policy(x) if today is None else today
    nxt = m.successors(x,now).reshape(-1,m.ns)
    later = policy(nxt)

    def reuse(v):
        require(np.array_equal(v,nxt),'Child order')
        return later

    def ledger(z):
        L = m.p.m_bar*m.rate*(z[m.reference]/m.c0.spot-1)
        flow = L*z['q']
        error = np.maximum.reduce([abs(z['index_fee']-L),abs(z['transfer']-flow),
                                   abs(z['paid']-z['m']-L)])
        return L,flow,error

    L,flow,err = ledger(now)
    _,_,ferr = ledger(later)
    for i,item in enumerate(op.au.audit(m,x,reuse,now)):
        sl = slice(16*i,16*i+16)
        r = item['raw'].copy()
        r['E33.budget_W'] -= flow[i]
        r['E33.budget_I'] += flow[i]
        r['E09.production_foc'] -= L[i]
        r['ore_invoice'] = max(err[i],max(ferr[sl]))
        floor = min(item['floor'],now['paid'][i],min(later['paid'][sl]))
        require(np.isfinite([*r.values(),floor]).all(),'Equation or domain')
        binding = max(r,key=lambda k:abs(r[k]))
        yield dict(item,raw={k:float(v) for k,v in r.items()},floor=float(floor),
                   peak=float(abs(r[binding])),binding=binding)


def tapes():
    yield 'impact',np.arange(16)[:,None]
    for name,n,key in [('same','paths','seed'),('new','extra','new_seed')]:
        yield name,np.random.default_rng(PLAN[key]).integers(16,size=(PLAN[n],PLAN['horizon']))


def frozen(name,folder):
    path = folder/f"order{PLAN['order']}.npz"
    mod = op.replay()
    if name=='baseline':
        require(digest(path)==read(op.OUT)['weights'][str(PLAN['order'])],'Wrong baseline')
        m = op.jets.load(path)
    else:
        m = oi.engine(name,PLAN['rate']).load(path)
        mod.au = SimpleNamespace(audit=audit,two_step=op.au.old.two_step)
        mod.FIELDS = [*op.FIELDS,'index_fee','transfer','paid']
    return m,mod,digest(path)


def measured(series,n):
    order = sorted(series,key=lambda r:(int(r['path']),int(r['t'])))
    require([(int(r['path']),int(r['t'])) for r in order]==
            [(i,t) for i in range(n) for t in range(69)],'Missing date')
    P,Q,S,F,I,B,H = [np.array([float(r[k]) for r in order]).reshape(n,69)
                     for k in ('spot','q','physical','forward','inv','earmarked','client')]
    require(np.max(abs(S-I-B-H))<1e-12,'Inventory')
    p,q,s = np.diff(np.log([P,Q,S]),axis=2)
    def scale(x):
        return ((x-x.mean(1,keepdims=True))/np.sqrt(n*(x.shape[1]-1))).ravel()
    def cor(a,b):
        return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    # Jan 2024 through Aug 2025 origins, 20 complete triplets.
    now,fut = map(scale,(p[:,47:67],p[:,48:68]))
    spread = scale(np.log(F[:,48:68]/P[:,48:68]))
    r = dt.score(*map(scale,(p[:,36:63],q[:,36:63],p[:,35:62])),'lag')
    z = dt.score(*map(scale,(p[:,52:68],q[:,52:68],s[:,52:68])),'ps')
    return dict(route=r,stock=z,chain=dict(now=cor(now,spread),future=cor(spread,fut),
                serial=cor(now,fut),sd=float(np.linalg.norm(spread)),
                ratio=float(np.linalg.norm(spread)/np.linalg.norm(now))),
                stock_floor=float(I.min()),max_basis=float(abs(F/P-1).max()))


def run(name,folder,out):
    require(name in PLAN['names'],'Unknown case')
    private_directory(out)
    m,mod,sha = frozen(name,folder)
    f = op.au.rat.Frozen(m,False)
    logs,tape_rows,direct = [],[],[]
    v = dict(plan=PLAN,name=name,policy=sha,sha256_lf=fingerprints(FILES),groups={},direct=direct)
    for tag,indices in tapes():
        batch = []
        info = mod.follow(m,f,'anchor' if tag=='same' else tag,1.,indices,batch,direct)
        if tag!='impact' and info['passed']==indices.size:
            info['moments'] = measured(batch,len(indices))
        tape_rows.extend(dict(group=tag,path=i,signs=json.dumps(s.tolist()))
                         for i,s in enumerate(indices))
        for row in batch:
            row['raw'] = json.dumps(row['raw'],allow_nan=False)
            row['tag'] = tag
        v['groups'][tag] = info
        logs.extend(batch)
        print(name,tag,info['passed'],info['requested'],info['peak'],flush=True)
    v['accepted'] = passed(v)
    return finish(out,v,{'rows.csv':logs,'tapes.csv':tape_rows})


def passed(case):
    return all(case['groups'][k]['passed']==t.size for k,t in tapes()) and (
        [r['t'] for r in case['direct']]==PLAN['checks'] and all(
            r['branches']==256 and r['absolute']<=PLAN['limit'] for r in case['direct']))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['names'],'Design')
    for name,item in v['cases'].items():
        require(item['accepted']==passed(item) and len(item['policy'])==64,'Conclusions')
        for tag,t in tapes():
            r = item['groups'][tag]
            require(r['requested']==t.size==r['attempted']+r['after_stop'] and
                    r['attempted']==r['failed_rows']+r['passed']==r['audited']+r['domain_stops'],
                    'Dropped history')
            require(('moments' in r)==(tag!='impact' and r['passed']==t.size),'Scoring')
            if r['passed']==t.size:
                require(r['peak']<=PLAN['limit'] and r['settlement']<=PLAN['settlement'] and
                        r['minimum_slack']>0,'Gate')
    return v


def merge(root,out):
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases={})
    for name in PLAN['names']:
        src = root/name
        val = read(src/'audit.json')
        check_hashes(val,FILES)
        require(val['name']==name and val['plan']==PLAN,'Archive')
        series = rows(src/'rows.csv',val['local_sha256']['rows.csv'])
        signs = rows(src/'tapes.csv',val['local_sha256']['tapes.csv'])
        for tag,t in tapes():
            tape = np.array([json.loads(r['signs']) for r in signs if r['group']==tag])
            sample = [r for r in series if r['tag']==tag]
            require(np.array_equal(tape,t) and all(int(r['sign'])==t[int(r['path']),int(r['t'])]
                    for r in sample),'Shocks')
            info = val['groups'][tag]
            require(len(sample)==info['attempted'] and
                    sum(r['valid']=='True' for r in sample)==info['passed'],'Count')
            if 'moments' in info:
                require(measured(sample,len(t))==info['moments'],'Raw rows')
        v['cases'][name] = {k:val[k] for k in ('policy','groups','direct','accepted','local_sha256')}
    write_json(out/'audit.json',validate(v))
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=PLAN['names']+['merge'],required=True)
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.name=='merge':
        data = merge(a.folder,a.out)
        if a.publish:
            write_json(OUT,data)
    else:
        run(a.name,a.folder,a.out)
