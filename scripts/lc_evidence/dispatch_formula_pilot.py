"""#937. Two complete nonlinear endpoints. No data-dependent step selection."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_formula_screen as screen, dispatch_formula_audit as audit, dispatch_pool_trial as solver
from .record import ROOT, VERIFY, read, digest, require, fingerprints

ref,f = screen.ref,screen.f
REG = ROOT/'references/lc_evidence_dispatch_formula_pilot_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*screen.FILES,screen.PUBLIC,*audit.FILES,*solver.FILES,REG,Path(__file__).resolve()]))
TOL = 1.e-8
seal = ref.save
plain = solver.plain


def signature():
    reg = read(REG)
    receipt = read(screen.PUBLIC)
    screen.verify(receipt)
    require(receipt['only_first_pair'] and tuple(reg['dates'])==ref.NEW and reg['endpoint']==1
            and reg['pair']==0 and reg['id']==937 and solver.T==reg['tolerance']==TOL and
            reg['minimum']==solver.MIN and reg['levels']==solver.LEVELS
            and all(reg[k]==solver.pre.previous.SPEC[k] for k in ('target','maxiter','backtrack')),
            'Only the registered nonlinear endpoint')
    return screen.marks.canonical(fingerprints(FILES))


def folder(lab):
    return f.folder(lab).parent/'endpoint'


def attempt(path,core,controls,proof):
    done,jump = 0.,1.
    tape = []
    require(not (path/'level00.json').exists(),'Preserve previous attempts')
    for j in range(solver.LEVELS):
        if done==1. or jump<solver.MIN:
            break
        level = done+jump
        start = perf_counter()
        file = path/f'level{j:02d}.json'
        row = dict(input=proof,from_level=done,trial=level,jump=jump,passing=False)
        t = f.m.Formula(core,level,screen.SHARE)
        try:
            x,v,log = solver.pre.previous.correct(t,t.state(controls),controls)
            check = t.measure(x,v)
            gap = audit.peak(*(a-b for a,b in zip(x,t.state(v),strict=True)))
        except solver.NUMERICAL as exc:
            row.update(reason=f'{type(exc).__name__}: {exc}')
        else:
            row.update(**log,limit=float(check['limit']),states=gap,
                       policy=solver.archive(file.with_suffix('.npz'),x,v))
            row['passing'] = bool(max(gap,row['limit'])<=TOL)
            if row['passing']:
                controls = v
        row['seconds'] = perf_counter()-start
        seal(file,plain(row))
        tape.append(digest(file))
        done,jump = solver.next_step(done,jump,row['passing'])
        print('attempt',level,row['reason'],row.get('limit'),row['seconds'],flush=True)
    require(proof['source']==signature(),'Unchanged program')
    seal(path/'solve.json',dict(input=proof,achieved=done,levels=tape))


def verify_pair(t,x,v,key):
    rows = audit.verify(t,x,v,key)
    ok = ref.verify_checks(dict(passed=True,checks=rows))
    require([r['sign'] for r in rows]==[key['sign'],key['sign']-1],'Both inherited collateral signs')
    result = dict(checks=rows,numerical=ok,financial=False)
    if not ok:
        return plain(result)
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
    return plain(dict(result,books=positions,values=values[0],
                      financial=all(a['passed'] for a in positions)))


def inspect(path,proof):
    report,choice = solver.load(path,proof)
    return report,choice


def run(lab,day,k,action):
    code = signature()
    key0 = ref.signature()
    root = folder(lab)
    path = root/day/f'pair{k}'
    path.mkdir(parents=True,exist_ok=True)
    require(k==0 and day in ref.NEW,'Only fixed pair zero')
    edition = 'A' if action=='run' else 'B'
    t,x,v,key,stored = ref.case.load(lab,day,k,edition,ref.folder(lab),key0)
    signed,sha = ref.sealed(lab,day,k,key0)
    require(stored['passed'] and signed['numerical'] and signed['check']['support'],'Original audited pair')
    slope = f.folder(lab)/f'{day}_{k}{edition}.json'
    require(read(slope)['code']==f.signature() and read(slope)['source']==sha,'Measured live case')
    proof = dict(source=code,original=sha,slope=digest(slope),day=day,lane=k)
    with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        zero = f.m.Formula(t,0.,screen.SHARE)
        if action=='run':
            require(not (path/'solve.json').exists(),'Only one solve per case')
            require(t.measure(x,v)==zero.measure(x,v) and
                    f.u.error(f.gl.residual(t,x,v),f.gl.residual(zero,x,v))==0.,
                    'All original equations at the D endpoint')
            attempt(path,t,v,proof)
            return
        report,choice = inspect(path,proof)
        baseline = verify_pair(zero,x,v,key)
        require(baseline['numerical'] and baseline['financial'],'Backup D revalidates')
        screen.marks.same(baseline['values'],read(slope)['base'],'Sealed original decision columns')
        body = dict(input=proof,original=baseline,solve=digest(path/'solve.json'),
                    achieved=report['achieved'],numerical=False,financial=False)
        if report['achieved']==1.:
            X,V = solver.read_policy(*choice)
            target = f.m.Formula(t,1.,screen.SHARE)
            body.update(verify_pair(target,X,V,key))
            body['policy'] = choice[1]
        seal(path/'verify.json',body)
        print(day,k,body['numerical'],body['financial'],flush=True)


def review(lab):
    code = signature()
    paths,checks,history = [],[],[]
    status = {}
    for day in ref.NEW:
        path = folder(lab)/day/'pair0'
        v = read(path/'verify.json')
        proof = v['input']
        require((proof['source'],proof['day'],proof['lane'])==(code,day,0) and
                v['solve']==digest(path/'solve.json'),'Original pair and sealed ledger')
        r,best = inspect(path,proof)
        require(r['achieved']==v['achieved'] and v['original']['numerical']
                and v['original']['financial'],'Both D starts passed')
        series = [read(path/f'level{j:02d}.json') for j in range(len(r['levels']))]
        history.extend(series)
        if v['achieved']==1.:
            require(v['policy']==best[1] and len(v['checks'])==2 and
                    v['numerical']==all(q['passed'] and q['limit']<=TOL and q['branches']==9360
                                         for q in v['checks']),'Full audit at physical recipe')
            checks.extend(v['checks'])
        status[day] = dict(achieved=v['achieved'],numerical=v['numerical'],financial=v['financial'],
                           steps=len(series),failed=sum(not q['passing'] for q in series))
        paths.append(digest(path/'verify.json'))
    return dict(id=937,source=code,private=screen.marks.canonical(paths),pairs=len(paths),
                status=status,edges=sum(q['branches'] for q in checks),
                peak=max([q['limit'] for q in checks],default=None),
                seconds=sum(q['seconds'] for q in history),audited=all(s['financial'] for s in status.values()))


def verify(z):
    require(z['id']==937 and z['source']==signature() and len(z['private'])==64
            and z['pairs']==2 and set(z['status'])==set(ref.NEW)
            and z['edges']==18720*sum(s['achieved']==1 for s in z['status'].values())
            and z['audited']==all(s['financial'] for s in z['status'].values())
            and (not z['audited'] or z['peak']<=TOL),'Full pilot attempts, no partial promotion')
    for s in z['status'].values():
        require(0<=s['achieved']<=1 and 0<=s['failed']<=s['steps']<=solver.LEVELS
                and s['financial']<=s['numerical']<=(s['achieved']==1.),'Original gates')


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--day',choices=ref.NEW)
    p.add_argument('--lane',type=int,choices=(0,))
    p.add_argument('--action',choices=('run','verify'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.action:
        require(a.lab and a.day and a.lane is not None and not a.publish,'Complete private case address')
        run(a.lab,a.day,a.lane,a.action)
        return
    doc = review(a.lab) if a.lab else read(PUBLIC)
    verify(doc)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'First full review')
        seal(PUBLIC,doc)
    require(doc==read(PUBLIC),'Same audited results')
    print(doc)


if __name__=='__main__':
    main()
