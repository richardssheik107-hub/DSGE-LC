"""#915. One conditional continuation at the corrected high-stock parent.

This single branch cannot certify the remaining seven continuations.
Use the #721 projected Newton kernel without changing its registry.
"""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_hours_splice as splice, dispatch_industry_child_transport as tr,
               dispatch_rolling_projected as kernel)
from .record import ROOT, VERIFY, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_hours_inherit_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*splice.FILES,splice.PUBLIC,*tr.FILES,tr.PUBLIC,*kernel.FILES,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_hours_inherit.py']))
K = 3
peak = tr.peak
TOL = 1.e-8


def signature():
    p = kernel.PLAN
    require((p['depth'],p['iterations'],p['backtrack'],p['internal'],p['tol'])==(6,18,10,1.e-10,TOL)
            and read(REG)['id']==915 and tr.CHILD==K,'One inherited state and original numerical kernel')
    return tr.canonical(fingerprints(FILES))


def directory(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private directory')
    return lab/'结构续验_20261230'/'高库存单支'


def match(t,x,v,w):
    start = tr.old.advance(t,x,v)
    result = []
    for sign in tr.old.SIGNS:
        ctx = tr.old.patch.renew._context(t,x,start,v,sign)
        expanded = tr.old.patch.renew._evaluate(t,ctx,v,w,sign)
        entry = {}
        for unit in tr.local.UNITS:
            r = t.residual(ctx[0],v,w,unit=='scaled')[0]
            require(peak(r-expanded[unit+'_rows'])<1.e-10,'All 16 parent branches')
            entry[unit] = dict(limit=peak(r),E35=peak(r[tr.old.E35]),row=int(abs(r).argmax()))
        entry['passed'] = expanded['passed']
        result.append(entry)
    require(result[0]==result[1],'Identical parent measurements across collateral signs')
    return result[0]


def add_child(w,child):
    require(w.shape==(8,32) and child.shape==(1,32),'One separate child response')
    out = w.copy()
    out[K] = child[0]
    return out


def guard(value,bound):
    require(np.isfinite(value) and TOL<value<=bound and bound<1.,'Nontrivial feasible-size correction')


def prepare(lab,t,frame,X,V,seal,v,w):
    path = directory(lab)
    parent = frame[0][0]
    root = match(t,parent,v,w)
    require(root['passed'] and (lab/'transport882/complete.json').is_file(),'Original local pass and slopes')
    cache,sha = tr.slopes(lab,t,X,V,seal)
    start = tr.old.advance(t,parent,v)[K:K+1]
    require(start.shape==(1,27) and np.isfinite(start).all() and min(start[0,[4,5,6,17,19]])>0.,
            'Inherited production, order, capital, plan and commitment')
    t.s = start[0].copy()
    ox,ov,edits = tr.forward(t,X,V,cache,start)
    x,u = t.init(6,ov)
    require(max(peak(a-b) for a,b in zip(ox,x,strict=True))<1.e-11,'Original transfer and replay')
    del ox,ov
    initial = t.measure(x,u)
    first = tr.profile(t,x,u)
    require(first['peak']==initial['limit'],'Original raw and scaled initial residual')
    bound = read(tr.old.PUBLIC)['metrics']['scaled']
    plan = dict(id=915,child=K,source=kernel.signature(),experiment=signature(),old=seal,
                design=digest(path/'登记.md'),cache=sha,start=tr.old.src._array_sha(*u),
                opening=tr.old.src._array_sha(start),fixed=tr.old.src._array_sha(v,w),
                edits=edits,first=first,root=root,ref=bound,
                transported=match(t,parent,v,add_child(w,u[0])),reused=[],current=initial)
    return x,u,plan


def finish(t,path,frame,v,w,x,u,plan):
    original = tr.diagnostics(t,x,u)
    xx,uu,last,prev,n = kernel.resume(path,t,x,u,plan)
    end = read(path/'end.json')
    require((last,prev,n)==(end['last'],end['previous'],end['count']) and end['child']==K and
            end['parity']==[12]*len(end['parity']) and len(end['parity'])>=n,'Ordered steps and parity')
    final = tr.profile(t,xx,uu)
    tables = tr.diagnostics(t,xx,uu)
    switches = [tr.local.changes(a[0],b[0]) for a,b in zip(original,tables,strict=True)]
    checks = tr.guard.verify(t,xx,uu)
    require(final['peak']==checks[0]['limit']==last['limit'],'Full nonlinear child checks')
    parent = match(t,frame[0][0],v,add_child(w,uu[0]))
    left,right = (t.allocation(xx[0],r) for r in (w[K:K+1],uu[0]))
    changes = {k:float(np.log(right[k][0]/left[k][0])) for k in
               ('q','spot','forward','planned','plant_stock','c','gate_out','bond_price')}
    passage = [read(path/f'step{i:02d}.json') for i in range(1,n+1)]
    return dict(source=signature(),first=plan['first'],goal=plan['root'],bound=plan['ref'],
                initial_feedback=plan['transported'],checks=[tr.signed(c) for c in checks],
                original=plan['old']['peak'],child=K,code=end['code'],tries=len(end['parity']),
                limits=[a['state']['limit'] for a in passage],
                cuts=[len(a['history'])-1 for a in passage],switches=switches,
                initial_accounts=[a[1] for a in original],final_accounts=[a[1] for a in tables],
                final=final,changes=changes,feedback=parent,
                private=tr.canonical([digest(path/'start.json'),digest(path/'end.json'),checks,
                                      tr.old.src._array_sha(*xx,*uu)]))


def run(lab,action,workers):
    root = directory(lab)
    require(workers in range(1,5),'Maximum four local workers')
    splice.verify(read(splice.PUBLIC))
    tr.verify(read(tr.PUBLIC))
    folder = root/'trial'
    folder.mkdir(exist_ok=True)
    kernel.clock('preparing',action,signature(),tr.memory())
    with tr.parallel._single_thread(),np.errstate(all='raise',under='ignore'):
        require(splice.release(lab)==read(splice.PUBLIC),'Original matched block')
        with np.load(root.parent/'局部接回/A.npz',allow_pickle=False) as z:
            v,w = z['v'],z['w']
        t,frame,X,V,seal = tr.inputs(lab)
        with tr.parallel.model.installed(t,'both'),tr.tp.terminal(t):
            x,u,plan = prepare(lab,t,frame,X,V,seal,v,w)
            del X,V
            header = folder/'start.json'
            if not header.exists() and action=='prepare':
                write_json(header,plan)
            require(read(header)==plan,'Initial condition and prior slope checks')
            kernel.clock('inherited',plan['first']['peak'],plan['ref'],plan['transported'])
            guard(plan['first']['peak'],plan['ref'])
            if action=='prepare':
                return
            if action=='run':
                require(not (folder/'end.json').exists(),'No repeat of a completed run')
                kernel.iterate(t,lab.parent.parent/'交付与存量_20261226',folder,x,u,plan,workers)
                return
            return finish(t,folder,frame,v,w,x,u,plan)


def verify(a):
    require(a['source']==signature() and a['child']==K and a['goal']['passed'] and
            a['original']<=TOL and len(a['private'])==64,'Same single inherited response')
    guard(a['first']['peak'],a['bound'])
    for key in ('first','final'):
        tr.verify_profile(a[key])
    for key in ('initial_accounts','final_accounts'):
        tr.verify_ledgers(a[key])
    require(len(a['switches'])==7 and len(a['limits'])==len(a['cuts'])<=a['tries']<=18 and
            all(0<=n<=10 for n in a['cuts']) and len(a['checks'])==2 and
            sum(c['branches'] for c in a['checks'])==1198368 and
            a['final']['peak']==a['checks'][0]['peak'] and
            all(not c['passed'] or c['peak']<=TOL for c in a['checks']),'Full signed coverage')
    if a['feedback']['passed']:
        require(max(a['feedback'][k]['limit'] for k in tr.local.UNITS)<=TOL,'Parent rows')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--action',choices=('prepare','run','review'),default='review')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.lab:
        doc = run(a.lab,a.action,a.workers)
        if a.action!='review':
            return
    else:
        require(a.action=='review','Private experiment needs its data')
        doc = read(PUBLIC)
    verify(doc)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'New local verification required')
        write_json(PUBLIC,doc)
    require(read(PUBLIC)==doc,'Original private trial and public record')
    print(doc['limits'],doc['feedback'],[c['passed'] for c in doc['checks']])


if __name__=='__main__':
    main()
