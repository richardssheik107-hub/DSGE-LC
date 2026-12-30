"""Replay #940, #941, and score only independently feasible signed trees."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_formula_warm as w, dispatch_formula_boundary_audit as audit
from .record import read, digest, require, fingerprints

p,b,ref = w.p,w.b,w.ref
screen,f,gate = p.screen,p.f,b.gate
FILES = list(dict.fromkeys([*w.FILES,*audit.FILES,Path(__file__).resolve()]))


def verify_pair(t,x,v,key):
    rows = audit.verify(t,x,v,key)
    ok = ref.verify_checks(dict(passed=True,checks=rows))
    require([r['sign'] for r in rows]==[key['sign'],key['sign']-1],'Both inherited collateral signs')
    result = dict(checks=rows,numerical=ok,financial=False)
    if not ok:
        return p.plain(result)
    positions,values = [],[]
    original = t.s
    try:
        for sign in (key['sign'],key['sign']-1):
            t.s = audit.base._opening(t,key,sign)[:27]
            xx = t.state(v)
            z = ref.book.audit(t,xx,v,1)
            y = f.obs(t,xx,v)
            screen.marks.same(z['repricing'],y[:,8:10],'Verified marginal quotes')
            positions.append(z)
            values.append(y)
    finally:
        t.s = original
    screen.marks.same(*values,'Same physical and pricing columns across collateral signs')
    require(positions[0]['supported']==positions[1]['supported'],'Same finance support')
    return p.plain(dict(result,books=positions,values=values[0],
                      financial=all(a['passed'] for a in positions)))



def replay(lab,day):
    root = w.folder(lab)/day
    proof,t,key,(x,v),(X,V) = w.inputs(lab,day,'B')
    raw = read(root/'solve.json')
    direct = read(b.folder(lab)/day/'solve.json')
    require(proof==raw['proof'],'Same archived inputs')
    with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        zero = b.Boundary(t,0.,screen.SHARE)
        prior = verify_pair(zero,x,v,key)
        require(prior['numerical'] and prior['financial'],'D passes without a change')
        alt = b.Boundary(t,1.,screen.SHARE)
        xx,vv = p.solver.read_policy(b.folder(lab)/day/'policy.npz',direct['policy'])
        require(float(alt.measure(xx,vv)['limit'])==direct['limit'] and
                direct['limit']>p.TOL and direct['history']['reason']=='no descent','Old halt')
        init,log = w.initialize(alt,X,V)
        require(p.plain(log)==raw['warm'] and log['limit']<=w.cold.TOL,'Initializer independently rebuilt')
        xx,vv = p.solver.read_policy(root/'initial.npz',raw['start'])
        require(all(np.array_equal(a,d) for a,d in zip(X+init,xx+vv,strict=True)),'Every input position')
        xx,vv = p.solver.read_policy(root/'policy.npz',raw['policy'])
        require(float(alt.measure(xx,vv)['limit'])==raw['limit'] and
                raw['solved']==(max(raw['states'],raw['limit'])<=p.TOL),'Surviving or failed endpoint')
        row = verify_pair(alt,xx,vv,key)
        require(not row['numerical'] or raw['solved'],'Numerical replay')
        legacy = f.m.Formula(t,1.,screen.SHARE)
        displaced = float(abs(legacy.residual(xx[-1],vv[-1])[:,10]).max())
        record = dict(initial=prior,final=row,proof=proof,sha=digest(root/'solve.json'),lost_target=displaced)
        p.seal(root/'audit.json',record)
        print(day,row['numerical'],row['financial'],displaced,flush=True)


def signature():
    return gate.marks.canonical(fingerprints(FILES))


def review(lab):
    codes = [b.signature(),w.signature()]
    targets = [screen.marks.archive(lab,e)[1] for e in 'AB']
    direct,cases,study = {},{},{}
    paths = []
    for day in ref.NEW:
        start = b.folder(lab)/day/'solve.json'
        alt = w.folder(lab)/day
        old,sol,check = [read(j) for j in (start,alt/'solve.json',alt/'audit.json')]
        require(check['proof']==sol['proof'] and check['sha']==digest(alt/'solve.json')
                and check['proof']['initial']==old['proof'] and check['proof']['previous']==digest(start)
                and [old['proof']['source'],sol['proof']['source']]==codes,
                'Review both records, including unsuccessful iterations')
        paths.append(digest(alt/'audit.json'))
        direct[day] = {k:old[k] for k in ('reversion','solved','init','seconds','limit')}
        direct[day].update(reason=old['history']['reason'],steps=len(old['history']['trace'])-1)
        r = check['final']
        q = r['checks']
        require(len(q)==2 and q[0]['sign']==1 and q[1]['sign']==0 and
                all(a['branches']==9360 for a in q),'Both collateral openings')
        cases[day] = dict(initial=sol['warm']['initial'],warm=sol['warm']['limit'],twin=True,
                          init_steps=len(sol['warm']['steps']),newton=len(sol['history']['trace'])-1,
                          seconds=sol['seconds'],numerical=r['numerical'],financial=r['financial'],
                          binding=[a['margins'][-1]['worker_binding'] for a in q],
                          min_worker=min(a['margins'][-1]['worker_min'] for a in q),
                          irregular=sum(v['worker_over'] for a in q for v in a['margins']),
                          strict=min(v['worker_min'] for a in q for v in a['margins'][:-1]),
                          peak=max(a['limit'] for a in q),lost_target=check['lost_target'])
        s = dict(available=r['financial'] and r['numerical'])
        for side,data in [('old',check['initial']),('new',r)]:
            if side=='new' and not s['available']:
                continue
            x = np.array(data['values'])
            s[side] = dict(tech=gate.technology(x))
            for k in screen.marks.MARKS:
                y = targets[0][day][k][0]
                screen.marks.same(y,targets[1][day][k][0],'Same marks')
                s[side][k] = gate.compare(x,y)
        study[day] = s
    d = dict(id=940,source=codes[0],cases=direct)
    v = dict(id=941,source=signature(),private=gate.marks.canonical(paths),cases=cases,
             study=study,comparison=gate.admit(study),expand=False)
    return d,v


def verify(v):
    d = read(b.PUBLIC)
    require(d['id']==940 and d['source']==b.signature() and v['id']==941
            and v['source']==signature() and len(v['private'])==64 and not v['expand']
            and set(d['cases'])==set(v['cases'])==set(v['study'])==set(ref.NEW)
            and v['comparison']==gate.admit(v['study']),'Keep worker sensitivity separate')
    for day,r in v['cases'].items():
        prev = d['cases'][day]
        require(not prev['solved'] and prev['reason']=='no descent' and prev['limit']>p.TOL
                and prev['reversion']==0. and r['twin'] and r['warm']<=w.cold.TOL
                and r['initial']>p.TOL and r['financial']<=r['numerical']
                and r['financial']==v['study'][day]['available'],'Both registered outcomes')
        if r['numerical']:
            require(r['peak']<=p.TOL and r['irregular']==0 and r['min_worker']>=-p.TOL
                    and r['strict']>0 and r['lost_target']>0 and min(r['binding'])>0,
                    'Full worker and terminal limits')


def main():
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda a:Path(a).resolve())
    parser.add_argument('--day',choices=ref.NEW)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.day:
        require(args.lab and not args.publish,'Separate independent replay')
        replay(args.lab,args.day)
        return
    d,v = review(args.lab) if args.lab else (read(b.PUBLIC),read(w.PUBLIC))
    if args.publish:
        require(args.lab and not w.PUBLIC.exists() and not b.PUBLIC.exists(),'Fresh signatures')
        p.seal(b.PUBLIC,d)
        verify(v)
        p.seal(w.PUBLIC,v)
    require(d==read(b.PUBLIC) and v==read(w.PUBLIC),'Signed warm receipts')
    verify(v)
    print(v['cases'],v['comparison'])


if __name__=='__main__':
    main()
