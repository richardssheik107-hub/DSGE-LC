"""V2.0. Signed finite-horizon regression reference, no solver calls or real-time claims."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from . import (dispatch_dated_inputs as signed, dispatch_local_audit as original,
               dispatch_v2_state as state, dispatch_v2_residuals as equations)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_v2_reference_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*signed.FILES,*original.FILES,*state.FILES,*equations.FILES,
                            REG,Path(__file__).resolve(),
                            *(ROOT/f'tests/test_lc_dispatch_v2_{n}.py'
                              for n in ('reference','state','residuals'))]))
DAYS = tuple(signed.DAYS)
PAIRS = tuple((d,k) for d in DAYS for k in range(8))
COUNTS = (1,8,64,512,4096)
N = sum(COUNTS)
T, ROUND = 1.e-8,1.e-10
control = original.screen


def canonical(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False,
                                    separators=(',',':'),default=lambda v:v.tolist()).encode()).hexdigest()


def signature():
    p = read(REG)
    require(p['id']==816 and p['tolerance']==T and p['identity']==ROUND
            and p['pairs']==len(PAIRS)==176 and DAYS[0]=='2024-08' and DAYS[-1]=='2026-06'
            and p['delayed']=='2026-03' and p['skip']=='2025-04' and p['skip'] not in DAYS
            and (signed.ARM,signed.RULE)==('both','i1_near')
            and len(equations.ROWS)==len(equations.LEAF)==32,'Unchanged signed reference')
    return canonical(fingerprints(FILES))


def seal(path,data):
    if path.exists():
        require(read(path)==data,'Use fresh location after any change')
    else:
        write_json(path,data)


def private(lab):
    dest = lab/'v2_816'
    require(lab.is_absolute() and dest.resolve()==dest and not dest.is_relative_to(ROOT),
            'Keep dated controls and signed rows outside the repository')
    return dest


def blocks(a):
    """Rows and signs remain in their original order on disk."""
    require(a.shape==(2,N,2,32) and a.dtype==np.float64 and np.isfinite(a).all(),
            'Two signed trees, all solver rows, separate native and scaled residuals')
    require(abs(a).max()<=T,'Solver row tolerance')
    layers = np.split(a,np.cumsum(COUNTS[:-1]),axis=1)
    return np.stack([np.abs(z).max(axis=(0,1)) for z in layers])


def check_one(t,x,v,key):
    """Counterfactual root sign changes collateral. Rebuild each tree from controls."""
    frozen = original.freeze(t,x[0],key)
    checks, arrays, gaps = [],[],{}
    saved = t.s
    try:
        for side,root in enumerate(frozen['starts']):
            t.s = root.copy()
            rebuilt = control.arrival.b.states(t,v)
            for j,(a,b) in enumerate(zip(x,rebuilt,strict=True)):
                diff = a-b
                diff[:,3] -= side*2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                control.arrival.rr.close(diff,0.,control.arrival.b.K['state'])
            sign = key['sign']-side
            audit = control.check_sign(t,rebuilt,v,key,sign,1.)
            require(audit['passed'] and audit['branches']==9360 and not audit['failed']
                    and not audit['bad'] and audit['limit']<=T,'Original economic and numerical gates')
            independent = state.check(t,rebuilt,v)
            require(independent and all(0<=u<=ROUND for u in independent.values()),'Restart of each state')
            for k,u in independent.items():
                gaps[k] = max(float(u),gaps.get(k,0.))
            a = equations.rows(t,rebuilt,v)
            require(abs(float(abs(a).max())-audit['limit'])<=ROUND,'Original complete projection')
            arrays.append(a)
            checks.append(dict(sign=sign,receipt=canonical(audit),
                               peak=float(audit['limit']),branches=audit['branches']))
    finally:
        t.s = saved
    require(original._fixed(t)==frozen['fixed'],'No coefficient or closure changed')
    return np.stack(arrays),checks,gaps


def path(home,d,k):
    return home/d/f'pair{k}'


def check_file(folder,source,d,k,opening):
    record = read(folder/'audit.json')
    file = folder/'residuals.npy'
    require(record['inputs']==dict(day=d,pair=k,seal=opening,code=source)
            and record['rows']==digest(file),'Authenticated start, source and residual arrays')
    require(blocks(np.load(file,allow_pickle=False)).tolist()==record['maxima'],'Signed layer maxima')
    return record


def run(lab,edition,lane):
    code = signature()
    study = lab.parent.parent
    out = private(lab)/edition
    seq = signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',edition,lane,8)
    records = []
    for d,k,j,t,(x,v),seal0,_,key in seq:
        require(k==lane and j==(2 if d=='2026-03' else 1),'Layer and original address')
        folder = path(out,d,k)
        opening = canonical(seal0)
        if not (folder/'audit.json').exists():
            saved = t.s
            try:
                t.s = x[0][0].copy()
                with control.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                    data,checks,gaps = check_one(t,x,v,key)
            finally:
                t.s = saved
            maxima = blocks(data)
            folder.mkdir(parents=True,exist_ok=True)
            table = folder/'residuals.npy'
            if table.exists():
                require(np.array_equal(np.load(table,allow_pickle=False),data),'Preserve earlier array')
            else:
                with table.open('xb') as stream:
                    np.save(stream,data,allow_pickle=False)
            item = dict(inputs=dict(day=d,pair=k,seal=opening,code=code),checks=checks,
                        errors=gaps,maxima=maxima.tolist(),rows=digest(table))
            seal(folder/'audit.json',item)
        record = check_file(folder,code,d,k,opening)
        records.append((d,k,canonical(record)))
        print(edition,d,k,np.max(record['maxima']),flush=True)
    require([q[:2] for q in records]==[(d,lane) for d in DAYS] and code==signature(),
            'One immutable reference per calendar')
    seal(out/f'lane{lane}.json',dict(code=code,items=[list(a) for a in records]))


def validate(starts,record):
    d,k = starts
    require((record['inputs']['day'],record['inputs']['pair'])==(d,k)
            and [r['sign'] for r in record['checks']]==[2*k+1,2*k]
            and all(0.<=r['peak']<=T and r['branches']==9360
                    and len(bytes.fromhex(r['receipt']))==32 for r in record['checks']),
            'Root signs, native checks and address')
    a = np.asarray(record['maxima'])
    require(a.shape==(5,2,32) and (a>=0.).all() and a.max()<=T
            and abs(a.max()-max(q['peak'] for q in record['checks']))<=ROUND,
            'Five signed layers')
    verify_errors(record['errors'])


def verify_errors(errors):
    names = {'x%02d'%k for k in range(27)} | {'lots','titles','securities','plan','news','uninterrupted',
                 'predetermined','inherited_h','cohort_carry','inherited_bonds','raw_material'}
    require(names<=errors.keys() and all(0.<=x<=ROUND for x in errors.values()),
            'All stocks and precommitments, no change in horizon')


def book(lab,edition):
    home = private(lab)/edition
    result = {}
    code = signature()
    for k in range(8):
        lane = read(home/f'lane{k}.json')
        require(lane['code']==code and [(d,i) for d,i,u in lane['items']]==[(d,k) for d in DAYS],
                'Every registered calendar')
        for d,i,u in lane['items']:
            folder = path(home,d,i)
            address = read(folder/'audit.json')['inputs']['seal']
            record = check_file(folder,code,d,i,address)
            validate((d,k),record)
            require(canonical(record)==u and (d,k) not in result,'No duplicate starts')
            result[d,k] = record
    require(set(result)==set(PAIRS),'All original starts')
    return result


def verify(q):
    require(q['id']==816 and q['code']==signature() and q['layers']==list(COUNTS)
            and q['rows']==list(equations.ROWS) and q['leaf']==list(equations.LEAF)
            and q['signed']==352 and q['edges']==352*9360 and len(bytes.fromhex(q['reference']))==32,
            'Frozen D schema and two reference checks')
    maxima = np.asarray(q['maxima'])
    require(maxima.shape==(5,2,32) and (maxima>=0.).all() and maxima.max()<=T,
            'All rows within tolerance')
    verify_errors(q['restart'])
    return q['edges'],maxima.max(axis=(0,2)).tolist(),max(q['restart'].values())


def release(lab):
    code = signature()
    a,b = [book(lab,e) for e in 'AB']
    require(a==b and code==signature(),'Archive A/B identical full reference')
    matrix = np.max([r['maxima'] for r in a.values()],axis=0)
    fields = a[PAIRS[0]]['errors'].keys()
    require(all(z['errors'].keys()==fields for z in a.values()),'Same state schema')
    result = dict(id=816,code=code,reference=canonical([a[k] for k in PAIRS]),
                  signed=2*len(a),edges=2*len(a)*9360,layers=list(COUNTS),rows=list(equations.ROWS),
                  leaf=list(equations.LEAF),maxima=matrix.tolist(),
                  restart={k:max(z['errors'][k] for z in a.values()) for k in fields})
    print(verify(result))
    seal(PUBLIC,result)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--lane',type=int,choices=range(8))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.edition is None)==(a.lane is None)
            and (a.lab is None)==(not a.publish and a.edition is None)
            and not (a.publish and a.edition is not None),'Explicit partition or completed double replay')
    if a.lab is None:
        print(verify(read(PUBLIC)))
    elif a.publish:
        release(a.lab)
    else:
        run(a.lab,a.edition,a.lane)
