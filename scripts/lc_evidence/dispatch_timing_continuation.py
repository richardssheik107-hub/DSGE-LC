"""#965. Conditional six-step audit at one frozen #962 control. No parent optimizer."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import gc
from pathlib import Path
import time

import numpy as np

from . import dispatch_timing_parent as fixed
from .record import ROOT, VERIFY, require, fingerprints, read, digest, write_json

fb,old = fixed.fb,fixed.old
tr,kernel = fb.tr,fb.h.kernel
parallel,tp = tr.parallel,tr.tp
ORDER = (3,0,1,2,4,5,6,7)
REG = ROOT/'references/lc_evidence_dispatch_timing_continuation_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*fixed.FILES,fixed.PUBLIC,*kernel.FILES,*tr.FILES,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_timing_continuation.py']))
TOL = 1.e-8
array_sha,peak = old.src._array_sha,old.peak


def signature():
    r = read(REG)
    signed = read(fixed.PUBLIC)
    fixed.verify(signed)
    require(r['id']==965 and r['origin']==signed['private'] and tuple(r['order'])==ORDER
            and r['raw']==r['scaled']==kernel.PLAN['tol']==TOL and
            all(r[k]==kernel.PLAN[k] for k in ('depth','internal','iterations','backtrack'))
            and r['workers']==4 and r['depth']==6,'One changed parent, no horizon increase')
    return tr.canonical(fingerprints(FILES))


def freeze(lab):
    paths = [fixed.folder(lab)/f'{ed}{s}.json' for ed in 'AB' for s in old.SIGNS]
    require(tr.canonical([digest(p) for p in paths])==read(REG)['origin'],'Four original seals')
    u = [read(p)['final'] for p in paths]
    require(all(q['controls']==u[0]['controls'] and q['children']==u[0]['children'] and
                q['domain'] and q['limit']<=TOL and not q['interface'] for q in u),'Fixed control')
    return np.array([u[0]['controls']]),np.array(u[0]['children'])


def folder(lab):
    require(lab.is_absolute() and lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private records')
    return lab/'结构续验_20261230'/'父子联立'/'固定决策续验'


def preserve(path,record):
    if not path.exists():
        write_json(path,record)
    require(read(path)==record,'Same durable record: '+path.name)


@contextmanager
def case(lab,ed):
    t,x,v,y,w,_,_,_,_,stamp = old.archive(lab,ed)
    require(stamp==fb.registration()['anchors'],'#722 histories')
    action,child = freeze(lab)
    with parallel._single_thread(),parallel.model.installed(t,'both'),tp.terminal(t),np.errstate(
            all='raise',under='ignore'):
        moved = old.advance(t,x,action)
        require(moved.shape==(8,27) and peak((moved-y)-(moved-y)[0])<=1.e-11 and
                peak(moved-y)>TOL,'Only one inherited shift across shock labels')
        yield t,x,y,w,action,child,moved


def initial(lab,t,y,w,seed,moved,k):
    X,V,ref = fb.tree(t,lab,k,y,w)
    start = moved[k:k+1]
    t.s = start[0].copy()
    if k==3:
        cache = lab/'transport882'
        fb.cached(lab,fb.registration())
        for j,h in enumerate(read(cache/'complete.json')['files']):
            require(tr.streamed(cache/f'H{j}.npy')==h,'Signed full #882 policy transport')
        _,v,edits = tr.forward(t,X,V,cache,start)
        require(peak(v[0]-seed[k:k+1])<=1.e-10,'Match transported root')
        del _
    else:
        v = [seed[k:k+1].copy(),*V[1:]]
        edits = []
    del X,V
    x,v = t.init(6,v)
    require(np.array_equal(x[0],start),'New inherited state')
    status = t.measure(x,v)
    require(np.isfinite([status['limit'],status['merit']]).all(),'Starting point')
    plan = dict(id=965,child=k,source=kernel.signature(),experiment=signature(),
                old=ref,start=array_sha(*v),opening=array_sha(start),edits=edits,reused=[],current=status)
    return x,v,plan


def previous(root,k,code):
    for j in ORDER[:ORDER.index(k)]:
        p = root/f'child{j}'
        q = read(p/'review.json')
        require(q['passed'] and q['code']==code and q['child']==j and
                q['last']==digest(p/'end.json'),'Prior conditional acceptance')


def review(t,path,start,code):
    reg = read(path/'start.json')
    last = read(path/'end.json')
    require(reg['source']==kernel.signature() and reg['experiment']==code and
            reg['opening']==array_sha(start) and reg['child']==last['child'] and
            last['parity']==[12]*len(last['parity']) and last['count']<=len(last['parity'])<=18,
            'Ordered immutable conditional archive')
    t.s = start[0].copy()
    require(last['count']>0,'No new conditional iterate to verify')
    # resume reads the last controls only after checking every saved step, its merit and digest.
    x,v,m,prev,count = kernel.resume(path,t,None,None,reg)
    require((m,prev,count)==(last['last'],last['previous'],last['count']) and
            np.array_equal(x[0],start),'Identical replay of the inherited state')
    checks = tr.guard.verify(t,x,v)
    approved = kernel.old.parent.six.review.check_pair(checks,4,kernel.old.parent.six.EDGES)
    require(m['limit']==checks[0]['limit'] and sum(q['branches'] for q in checks)==1198368,
            'Full two-sign conditional residual check')
    stats = dict(child=reg['child'],code=code,opening=reg['opening'],last=digest(path/'end.json'),
                 source=reg['old']['tree'],original=reg['old']['limit'],passed=bool(approved),
                 checks=[tr.signed(q) for q in checks],first=reg['current']['limit'],
                 limit=m['limit'],steps=count,control=array_sha(v[0]),sha=array_sha(*x,*v))
    preserve(path/'review.json',stats)
    return stats,v[0].copy()


def run(lab,k,workers):
    code = signature()
    root = folder(lab)
    previous(root,k,code)
    p = root/f'child{k}'
    p.mkdir(parents=True,exist_ok=True)
    tr.log('case',k,'available',tr.memory())
    if not (p/'end.json').exists():
        require(tr.memory()>=tr.MEMORY,'Reserve before loading solver')
        with case(lab,'A') as (t,x0,y,w,a,s,z):
            x,v,plan = initial(lab,t,y,w,s,z,k)
            plan['fixed'] = array_sha(x0,a,z)
            preserve(p/'start.json',plan)
            tr.log('opening',k,plan['current']['limit'],'reserve',tr.memory())
            kernel.iterate(t,lab.parent.parent/'交付与存量_20261226',p,x,v,plan,workers)
            del x,v,t
        gc.collect()
    if not read(p/'end.json')['count']:
        tr.log('No accepted update',k)
        return False
    with case(lab,'B') as (t,x0,y,w,a,s,z):
        require(read(p/'start.json')['fixed']==array_sha(x0,a,z),'Same independent frozen parent')
        r,_ = review(t,p,z[k:k+1],code)
        tr.log('tested',k,r['passed'],r['limit'],r['steps'])
        return r['passed']

def verdict(records):
    valid = bool(len(records)==8 and sorted(a['child'] for a in records)==list(range(8)))
    return valid and all(r['passed'] and r['limit']<=TOL and len(r['checks'])==2 and
                         all(h['passed'] and h['peak']<=TOL for h in r['checks'])
                         for r in records)


def parent(t,x,v,w,children):
    require(verdict(children),'All eight signed continuations first')
    result = []
    for sign in old.SIGNS:
        ctx = fixed.renew._context(t,x,old.advance(t,x,v),v,sign)
        doc = fixed.renew._evaluate(t,ctx,v,w,sign)
        row = dict(passed=doc['passed'],sign=sign,failed=sorted(doc['failed']),bad=sorted(doc['bad']))
        for unit in fixed.UNITS:
            r = t.residual(ctx[0],v,w,unit=='scaled')[0]
            require(peak(r-doc[unit+'_rows'])<=1.e-10 and doc['branches']==16,
                    'Compressed and expanded parent')
            row[unit] = dict(**fixed.metrics(r),bonds=r[old.E35].tolist())
        result.append(row)
    return result


def decision(rows,p):
    if not verdict(rows):
        require(not p,'No comparison of incomplete blocks')
        return 'unverified'
    require([a['sign'] for a in p]==list(old.SIGNS),'Original sign order')
    return 'local_pass' if all(a['passed'] and max(a[u]['limit'] for u in fixed.UNITS)<=TOL
                               for a in p) else 'parent_failure'


def replay(lab):
    root = folder(lab)
    code = signature()
    with case(lab,'B') as (t,x,y,w,a,s,z):
        rows = []
        controls = {}
        for k in ORDER:
            path = root/f'child{k}'
            require(read(path/'start.json')['fixed']==array_sha(x,a,z),'Unchanged parent')
            r,d = review(t,path,z[k:k+1],code)
            rows.append(r)
            controls[k] = d
            if not r['passed']:
                break
        paired = []
        if verdict(rows):
            W = np.vstack([controls[k] for k in range(8)])
            paired = parent(t,x,a,W,rows)
            with case(lab,'A') as (t2,x2,y2,w2,a2,s2,z2):
                require(array_sha(x2,a2,z2)==array_sha(x,a,z) and
                        parent(t2,x2,a2,W,rows)==paired,'Same parent in both archives')
    result = dict(id=965,code=code,n=len(rows),depth=6,passed=sum(int(r['passed']) for r in rows),
                  records=tr.canonical(rows),parent=paired,verdict=decision(rows,paired),
                  transitions=sum(h['branches'] for r in rows for h in r['checks']),
                  limits=[r['limit'] for r in rows],steps=[r['steps'] for r in rows])
    return dict(result,sha=tr.canonical(result))


def verify(r):
    require(r['id']==965 and r['code']==signature() and r['depth']==6 and
            r['sha']==tr.canonical({k:v for k,v in r.items() if k!='sha'}) and
            r['transitions']==1198368*r['n'] and r['n']==len(r['limits'])==len(r['steps']) and
            1<=r['n']<=8 and r['n']-1<=r['passed']<=r['n'] and
            all(0<n<=18 for n in r['steps']),'Original receipts')
    if r['passed']==8:
        require(max(r['limits'])<=TOL and [p['sign'] for p in r['parent']]==list(old.SIGNS)
                and (r['verdict']=='local_pass')==all(p['passed'] and max(p[u]['limit'] for
                u in fixed.UNITS)<=TOL for p in r['parent']),'Fixed conditional connection')
    else:
        require(not r['parent'] and r['verdict']=='unverified','Unverified connection')
    return r['verdict']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    p.add_argument('--child',type=int,choices=ORDER)
    p.add_argument('--stop-before',type=datetime.fromisoformat)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.child is not None:
        require(a.lab and not a.publish,'One private child')
        if a.stop_before:
            original = kernel.parallel.deep.backward
            def guard(*args,**kwargs):
                if datetime.now()>=a.stop_before:
                    raise SystemExit('Numerical cutoff, keep checkpoints')
                return original(*args,**kwargs)
            kernel.parallel.deep.backward = guard
        if not run(a.lab,a.child,a.workers):
            raise SystemExit(2)
        return
    require(not a.publish or a.lab,'Signed private replay before release')
    result = replay(a.lab) if a.lab else read(PUBLIC)
    print(verify(result))
    if a.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if a.lab:
        require(read(PUBLIC)==result,'Unchanged review')


if __name__=='__main__':
    main()
