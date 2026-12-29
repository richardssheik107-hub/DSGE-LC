"""#919. One CES pilot, two old openings, no data-dependent curvature choices."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_recipe_screen as screen, dispatch_recipe_audit as audit, dispatch_pool_trial as solver
from .record import ROOT, VERIFY, read, digest, require, fingerprints

ref = screen.ref
REG = ROOT/'references/lc_evidence_dispatch_recipe_solve_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*screen.FILES,screen.PUBLIC,*audit.FILES,*solver.FILES,REG,Path(__file__).resolve()]))
TOL = 1.e-8
seal = ref.save
plain = solver.plain


def signature():
    reg = read(REG)
    receipt = read(screen.PUBLIC)
    screen.verify(receipt)
    require(receipt['gate']['enter'] and tuple(reg['cases'])==ref.NEW and reg['curvature']==-1
            and reg['pairs']==8 and reg['id']==919 and solver.T==reg['tol']==TOL and
            reg['minstep']==solver.MIN and reg['maxlevels']==solver.LEVELS
            and all(reg[k]==solver.pre.previous.SPEC[k] for k in ('target','maxiter','backtrack')),
            'Only the registered nonlinear endpoint')
    return screen.marks.canonical(fingerprints(FILES))


def folder(lab):
    return screen.folder(lab).parent/'solve'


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
        t = screen.tech.Recipe(core,-level)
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
            y = screen.obs(t,xx,v)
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
    pilot = (day,k)==ref.PILOT
    if not pilot:
        p = root/ref.PILOT[0]/'pair0'/'verify.json'
        require(read(p)['input']['source']==code and read(p)['numerical'] and read(p)['financial'],
                'First real solution and independent sign and cash audit')
    edition = 'A' if action=='run' else 'B'
    t,x,v,key,stored = ref.case.load(lab,day,k,edition,ref.folder(lab),key0)
    signed,sha = ref.sealed(lab,day,k,key0)
    require(stored['passed'] and signed['numerical'] and signed['check']['support'],'Original audited pair')
    slope = screen.folder(lab)/f'{day}_{k}{edition}.json'
    require(read(slope)['code']==screen.signature() and read(slope)['source']==sha,'Measured live case')
    proof = dict(source=code,original=sha,slope=digest(slope),day=day,lane=k)
    with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        zero = screen.tech.Recipe(t,0.)
        if action=='run':
            require(not (path/'solve.json').exists(),'Only one solve per case')
            require(t.measure(x,v)==zero.measure(x,v) and
                    screen.error(screen.gl.residual(t,x,v),screen.gl.residual(zero,x,v))==0.,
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
            target = screen.tech.Recipe(t,-1.)
            body.update(verify_pair(target,X,V,key))
            body['policy'] = choice[1]
        seal(path/'verify.json',body)
        print(day,k,body['numerical'],body['financial'],flush=True)


def review(lab):
    code = signature()
    paths,checks,history = [],[],[]
    passed = support = n = retries = 0
    for day in ref.NEW:
        for k in range(8):
            path = folder(lab)/day/f'pair{k}'
            v = read(path/'verify.json')
            proof = v['input']
            require((proof['source'],proof['day'],proof['lane'])==(code,day,k) and
                    v['solve']==digest(path/'solve.json'),'Full B replay')
            outcome,best = inspect(path,proof)
            require(outcome['achieved']==v['achieved'] and v['original']['numerical'] and
                    v['original']['financial'],'Reversion and all attempted controls')
            for j in range(len(outcome['levels'])):
                row = read(path/f'level{j:02d}.json')
                n += len(row.get('trace',[]))-int('trace' in row)
                retries += int(not row['passing'])
                history.append(row['seconds'])
            if v['achieved']==1.:
                require(v['policy']==best[1] and len(v['checks'])==2 and
                        v['numerical']==all(r['passed'] and r['limit']<=TOL and r['branches']==9360
                                            for r in v['checks']), 'Both collateral signs for full endpoint')
                checks.extend(v['checks'])
            passed += int(v['numerical'])
            support += int(v['financial'])
            paths.append(digest(path/'verify.json'))
    return dict(id=919,source=code,private=screen.marks.canonical(paths),pairs=len(paths),
                achieved=len(checks)//2,numerical=passed,financial=support,
                edges=sum(r['branches'] for r in checks),peak=max([r['limit'] for r in checks],default=None),
                attempts=len(history),steps=n,failed_levels=retries,seconds=sum(history),
                eligible=passed==support==16)


def verify(z):
    require(z['id']==919 and z['source']==signature() and len(z['private'])==64 and
            z['pairs']==16 and 0<=z['financial']<=z['numerical']<=z['achieved']<=16 and
            z['edges']==z['achieved']*18720 and z['attempts']>=16 and
            z['eligible']==(z['financial']==16) and (not z['eligible'] or z['peak']<=TOL),
            'Numerical gate only, not a market acceptance')


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--day',choices=ref.NEW)
    p.add_argument('--lane',type=int,choices=range(8))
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
