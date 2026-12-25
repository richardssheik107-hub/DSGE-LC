"""Joint six-step test of the quantity and credit projections, worker accounting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from multiprocessing import get_context,shared_memory
from pathlib import Path
from types import MethodType

import numpy as np

from . import live_combined as combined
from .record import (ROOT,VERIFY,read,require,write_json,private_directory,fingerprints,digest,check_hashes)

end,credit,check = combined.end,combined.credit,combined.check
deep = end.branch.deep
DOC = ROOT/'references/lc_evidence_live_deep_credit_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = [*combined.FILES,DOC,Path(__file__).resolve()]


def system(par):
    t = end.branch.system(par)
    t.unconstrained,t.inner = t.equations,t.residual
    t.equations,t.residual = MethodType(credit.equations,t),MethodType(credit.residual,t)
    t.consumption = 3+list(t.fixed).index(9)
    t.s = t.center.copy()
    require(t.closure==P['closure'] and t.consumption==9 and t.id==6 and t.lam==1.,'Same worker closure')
    return t


def initialize(par,d,name):
    deep.WORK = system(par)
    deep.AREA = shared_memory.SharedMemory(name=name,create=False)
    deep.BLOCKS = deep.access(deep.AREA,deep.layout(deep.WORK,d)[1])


@contextmanager
def arena(par,t,workers):
    d = P['horizon']
    size,dims = deep.layout(t,d)
    mem = shared_memory.SharedMemory(create=True,size=size)
    try:
        blocks = deep.access(mem,dims)
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
                                 initializer=initialize,initargs=(par,d,mem.name)) as pool:
            yield pool,blocks
    finally:
        mem.close()
        mem.unlink()


def inputs(study,mode,version,d):
    par = end.branch.args(study,mode,'worker')
    t = system(par)
    root = study/'实据校核_20261225'
    f = root/'末期调整A'/f'{mode}_worker'/f'd{d}'
    cert = read(root/f'末期复验{version}'/f'{mode}_worker_{d}.json')
    check_hashes(cert,end.FILES)
    meta = read(f/'audit.json')
    check_hashes(meta,end.branch.FILES)
    require(cert['source']==t.artifact and cert['depth']==d and cert['mode']==mode and
            cert['audit']==digest(f/'audit.json') and cert['artifact']==meta['artifact']==digest(f/'solution.npz')
            and cert['independent']['numerical'],'Verified #400 source')
    if version=='B':
        alt = end.reference.alternate(study,root,mode,'worker')
        require(alt.artifact==t.artifact and np.array_equal(alt.policy,t.policy) and
                np.array_equal(alt.center,t.center) and (mode=='free' or alt.volume==t.volume),
                'Alternate policy')
    with np.load(f/'solution.npz',allow_pickle=False) as p:
        v = [p[f'v{j}'] for j in range(d+1)]
        x = t.state(v)
        for j,s in enumerate(x):
            np.testing.assert_allclose(s,p[f'x{j}'],atol=1.e-11,rtol=0)
    return par,t,cert,x,v


def margins(t,x,v):
    rows = []
    for j,(a,b) in enumerate(zip(x,v,strict=True)):
        debt,fee,raw,zeros = [],[],[],[]
        for k in range(0,len(b),768):
            s,u = a[k:k+768],b[k:k+768]
            z = t.allocation(s,u)
            record = check.credit.risk.book.detail(t,s,z)
            debt.append(z['next_bonds'][:,2]-t.m.p.debt_floors[2])
            fee.append(record['margins']['net_fee'])
            raw.append(z['fee'])
            zeros.append(abs(z['inv'])<=deep.D['raw'])
        a,b,c,e = map(np.concatenate,(debt,fee,raw,zeros))
        rows.append(dict(month=j,n=len(a),min_debt=float(a.min()),net=float(b.min()),gross=float(c.min()),
                         over=int((a < -deep.D['raw']).sum()),binding=int((abs(a)<=deep.D['raw']).sum()),
                         nonpositive=int((b<=0.).sum()),zero=int(e.sum())))
    return rows


def accepted(scan,limit):
    return bool(limit<=deep.D['raw'] and not scan['failed'] and not scan['bad'])


def solve(study,mode,out,workers,deadline):
    d = P['horizon']
    par,t,prior,x,v = inputs(study,mode,'A',d)
    private_directory(out)
    verdict = check.tree(t,x,v)
    trace = [dict(alpha=0.,**t.measure(x,v))]
    already = accepted(verdict,trace[0]['limit'])
    reason = 'prior_pass'
    parity = None
    start = margins(t,x,v)
    print('Prior',mode,trace[0]['limit'],already,start[-1],flush=True)
    if not already:
        with arena(par,t,workers) as (pool,blocks):
            parity = end.branch.parity(pool,blocks,t,study)
            x,v,reason = deep.correct(pool,blocks,t,x,v,trace,out,deadline,prior['artifact'])
        key = deep.snapshot(out/'solution.npz',x,v)
        verdict = check.tree(t,x,v)
    else:
        key = prior['artifact']
    r = dict(sha256_lf=fingerprints(FILES),mode=mode,previous=prior['artifact'],policy=t.artifact,
             artifact=key,reused=already,initial=start,parity=parity,workers=workers,
             final=margins(t,x,v),verification=verdict,reason=reason,trace=trace,
             passed=accepted(verdict,trace[-1]['limit']) and reason!='deadline')
    write_json(out/'audit.json',r)
    print(mode,r['passed'],reason,r['final'][-1],flush=True)

def review(study,mode,archive,version):
    folder = archive/mode
    r = read(folder/'audit.json')
    check_hashes(r,FILES)
    _,t,old,a,b = inputs(study,mode,version,P['horizon'])
    initial = t.measure(a,b)
    require(r['mode']==mode and t.artifact==r['policy'] and old['artifact']==r['previous'] and
            r['initial']==margins(t,a,b) and dict(alpha=0.,**initial)==r['trace'][0],
            'Original debt and quantities')
    if r['reused']:
        require(r['artifact']==old['artifact'],'Unmodified tree')
        x,v = a,b
    else:
        require(digest(folder/'solution.npz')==r['artifact'],'New solution')
        with np.load(folder/'solution.npz',allow_pickle=False) as data:
            v = [data[f'v{j}'] for j in range(7)]
            x = t.state(v)
            for j,s in enumerate(x):
                np.testing.assert_allclose(s,data[f'x{j}'],atol=1.e-11,rtol=0.)
    e = t.measure(x,v)
    scan = check.tree(t,x,v)
    require(r['final']==margins(t,x,v) and scan==r['verification'] and
            e['limit']==r['trace'][-1]['limit'] and
            r['passed']==(accepted(scan,e['limit']) and r['reason']!='deadline'),'Recomputed')
    change = [deep_change(t,j,a,b,x,v) for j in range(5)]
    score = None
    if r['passed']:
        _,_,prev,xx,vv = inputs(study,mode,version,5)
        require(prev['passed'] and accepted(check.tree(t,xx,vv),t.measure(xx,vv)['limit']),
                'Credit-compatible earlier tree')
        score = dict(current=end.market(study,version,t,x,v),
                     shorter=end.market(study,version,t,xx,vv),
                     fourth=end.reference.spread(t.allocation(xx[4],vv[4]),t.allocation(x[4],v[4])))
    return dict(**{k:w for k,w in r.items() if k!='sha256_lf'},score=score,change=change)


def deep_change(t,j,a,b,x,v):
    return end.reference.spread(t.allocation(a[j],b[j]),t.allocation(x[j],v[j]))


def validate(obj):
    check_hashes(obj,FILES)
    require([r['mode'] for r in obj['cases']]==P['cases'],'Complete scenarios')
    for r in obj['cases']:
        e = r['verification']
        require(r['passed']==(r['score'] is not None) and (r['reused']==(r['reason']=='prior_pass')) and
                e['branches']==599184 and len(r['initial'])==len(r['final'])==7 and
                [z['n'] for z in r['final']]==[8**j for j in range(7)],'History population')
        require(r['reused'] or r['parity']<=end.T['comparison'],'Schur parity')
        if r['passed']:
            require(accepted(e,r['trace'][-1]['limit']) and e['minimum']>0. and
                    all(not z['over'] and z['nonpositive']==0 for z in r['final']) and
                    e['leaf_binding']==r['final'][-1]['binding'] and
                    e['dynamic_binding']==sum(z['binding'] for z in r['final'][:-1]) and
                    all(r['score'][s]['windows']==14 for s in ('current','shorter')),
                    'Admissible histories')
    return obj


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--mode',choices=P['cases'])
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--deadline',type=datetime.fromisoformat)
    p.add_argument('--version',choices=['A','B'])
    p.add_argument('--dest',type=Path)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT),'Restricted data')
    if a.mode:
        solve(a.study,a.mode,a.archive/a.mode,a.workers,a.deadline)
    else:
        private_directory(a.dest)
        data = validate(dict(sha256_lf=fingerprints(FILES),
                    cases=[review(a.study,mode,a.archive,a.version) for mode in P['cases']]))
        write_json(a.dest/'audit.json',data)
        if a.public:
            write_json(OUT,data)
