"""#736. Direct nonlinear checks of the first #735 implicit response on #607 D.

Use --action run, then --action verify in a separate B process, optionally
one --parameter per job. --action summary requires all 32 paired receipts.
--action smoke is an isolated non-reportable positive adjustment_q trial.
All trees, traces, signed checks and response values remain outside Git.
"""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_local_screen as pilot, dispatch_exposure_audit as testing
from . import dispatch_solve605 as original, live_continuation as continuation
from .record import ROOT, read, write_json, require, fingerprints, digest, private_directory


REG = ROOT/'references/lc_evidence_dispatch_local_resolve_20261229.json'
SPEC = read(REG)
FILES = list(dict.fromkeys([*pilot.FILES, *original.FILES, *continuation.FILES,
                            *testing.FILES, REG, Path(__file__).resolve()]))
DAY, NAMES, STEPS = pilot.PILOT[0], pilot.NAMES, pilot.STEPS
SIGNS = (1, -1)
ERRORS = (ArithmeticError, RuntimeWarning, ValueError, np.linalg.LinAlgError)
POSITIVE = ('spot','bond_price','forward','consumption','q','plant_stock',
            'planned','c','picked','flex_price','w')


def signature():
    require((SPEC['id'],SPEC['day'],SPEC['pair'],SPEC['rule'],SPEC['arm'],SPEC['depth'])==
            (736,DAY,0,'i1_near','both',4) and tuple(SPEC['parameters'])==NAMES
            and tuple(SPEC['steps'])==STEPS and tuple(SPEC['signs'])==SIGNS
            and [SPEC[k] for k in ('iterations','backtrack','internal','tol')]==
            [continuation.P[k] for k in ('iterations','backtrack','internal','raw')]==
            [18,10,1.e-10,1.e-8], 'Registered #607 direct solve and #735 pilot')
    return pilot.canonical(fingerprints(FILES))


def reference(lab):
    path = lab/'local735'/'lane0'/(DAY+'.json')
    row = read(path)
    seal, data = row['opening'], row['result']
    require(row['id']==735 and row['source']==pilot.signature() and data['passed'] is True
            and (seal['id'],seal['day'],seal['pair'],seal['arm'],seal['rule'],seal['sign'])==
            (607,DAY,0,'both','i1_near',1), 'Fixed #735 pilot and original D seal')
    pilot.validate(data)
    return row, digest(path)


def address(output, name, step):
    require(name in NAMES and abs(step) in STEPS, 'Registered log perturbation')
    path = output/name/(('plus' if step>0 else 'minus')+str(STEPS.index(abs(step))))
    require(path.resolve()==output.resolve()/name/path.name, 'Dedicated parameter and step')
    return path


def retained(path, record):
    if not path.exists():
        write_json(path,record)
    require(read(path)==record,'Frozen private receipt')


def trace(rows, first, last):
    require(1<=len(rows)<=19 and rows[0]==dict(alpha=0.,**first)
            and all(rows[-1][k]==a for k,a in last.items()), 'Original seed and final residual')
    for j,r in enumerate(rows):
        require(set(r)=={'alpha','merit','limit','raw','score'} and
                len(r['raw'])==len(r['score'])==5 and min(*r['raw'],*r['score'])>=0.
                and np.isfinite([*r['raw'],*r['score']]).all()
                and r['merit']==r['limit']==max(*r['raw'],*r['score']), 'All native residual layers')
        if j:
            require(rows[j-1]['limit']>SPEC['internal'] and r['merit']<rows[j-1]['merit']
                    and r['alpha'] in [2.**-k for k in range(11)], 'First-order budget and descent')


def switches(old, new):
    require(set(old)==set(new) and all(a.shape==new[k].shape for k,a in old.items()),
            'Same dynamic and leaf addresses')
    return {k:int((a!=new[k]).sum()) for k,a in old.items() if not np.array_equal(a,new[k])}


def inspect(t, X, V, j, opening, faces):
    """Original measurement includes the full terminal residual, raw and scaled."""
    pilot.obs._layout(X,V,range(5))
    require(np.array_equal(opening,X[0][0]),'Shifted opening')
    m = t.measure(X,V)
    delta = pilot.tangent.residual(t,X,V).transition
    transition = [float(abs(a).max()) for a in delta]
    low = {}
    for x,v in zip(X,V,strict=True):
        z = t.allocation(x,v)
        for k in POSITIVE:
            require(np.isfinite(z[k]).all(),'Finite positive-domain check')
            low[k] = min(low.get(k,np.inf),float(np.min(z[k])))
        del z
    ok = bool(max(m['limit'],*transition)<=SPEC['tol'] and min(low.values())>0.)
    outcome = pilot.obs.observables(t,X,V,j).tolist() if min(low.values())>0. else None
    return dict(measure=m,transition=transition,minimum=low,numerical=ok,
                faces=switches(faces,pilot.obs.faces(t,X,V)),target=outcome)


def evaluate(t, X, V, j, opening, faces):
    try:
        return inspect(t,X,V,j,opening,faces)
    except ERRORS as error:
        return dict(error=type(error).__name__,numerical=False)


def attempt(t, path, v, j, opening, faces):
    """Exactly one original #607 direct correction, never a half-arm restart."""
    t.trace = []
    try:
        with original.speed.accelerated(t) as counts:
            X,V = t.correct(4,[b.copy() for b in v])
    except ERRORS as error:
        return dict(error=type(error).__name__,trace=t.trace,numerical=False)
    result = evaluate(t,X,V,j,opening,faces)
    sha = original.save(path/'tree.npz',X,V)
    last = t.trace[-1]['limit']
    stop = 'internal' if last<=SPEC['internal'] else 'cap' if len(t.trace)==19 else 'backtrack'
    return dict(sha=sha,trace=t.trace,blocks=counts,stop=stop,result=result,
                numerical=result['numerical'])


def replay(t, path, trial, v, j, opening, faces):
    """Regenerate from unchanged controls. B replays levels, not a Newton search."""
    file = path/'tree.npz'
    require(file.is_file()==('sha' in trial)==('error' not in trial), 'One final archive or failure')
    if 'error' in trial:
        require(trial['numerical'] is False,'No numerical acceptance on exception')
        if not trial['trace']:
            return None
    x0,v0 = t.init(4,list(v))
    require(np.array_equal(x0[0][0],opening) and all(np.array_equal(a,b) for a,b in zip(v0,v,strict=True)),
            'Same D controls at shifted opening')
    first = t.measure(x0,v0)
    if 'error' in trial:
        trace(trial['trace'],first,{k:trial['trace'][-1][k] for k in first})
        return None
    X,V = original.load(file,trial['sha'])
    require(np.array_equal(X[0][0],opening),'Exact signed opening on replay')
    last = t.measure(X,V)
    trace(trial['trace'],first,last)
    stop = 'internal' if last['limit']<=SPEC['internal'] else 'cap' if len(trial['trace'])==19 else 'backtrack'
    result = evaluate(t,X,V,j,opening,faces)
    require(trial['stop']==stop and trial['result']==result and trial['numerical'] is result['numerical'],
            'Independent final equation, transition, face and observable replay')
    return X,V


def signoff(audit,t,tree,key,frozen,name,step):
    if tree is None:
        return dict(signed=False,error='NoFinalTree')
    try:
        rows = audit.verify(t,*tree,key,frozen,name,step)
    except ERRORS as error:
        return dict(signed=False,error=type(error).__name__)
    validate_signs(rows)
    return dict(signed=all(r['passed'] for r in rows),checks=rows)


def validate_signs(rows):
    require(len(rows)==2,'Both inherited collateral signs')
    for row,sign in zip(rows,(1,0),strict=True):
        testing._sign(row,sign)


def registration(code, seen, name, step):
    return dict(id=736,source=code,pilot=seen,parameter=name,step=step)


def compare(item, plus, minus, signed):
    """A numerical central quotient is not by itself a signed acceptance."""
    numerical = all(r['numerical'] for r in (plus,minus))
    result = dict(parameter=item['parameter'],h=item['h'],numerical=numerical,
                  signed=all(signed),accepted=numerical and all(signed),
                  predicted_faces=[item['up'],item['down']],
                  resolved_faces=[r.get('result',{}).get('faces') for r in (plus,minus)],
                  implicit=item['total'],difference=None)
    if not numerical:
        return result
    a,b = [np.asarray(r['result']['target']) for r in (plus,minus)]
    require(a.shape==b.shape==(8,5) and np.isfinite([a,b]).all(),'Same eight pilot branches')
    actual = ((a-b)/(2.*item['h'])).mean(0)
    expected = np.asarray(item['total'])
    diff = actual-expected
    result.update(resolved=actual.tolist(),difference=diff.tolist(),max_abs=float(abs(diff).max()),
                  relative=float(np.linalg.norm(diff)/max(np.linalg.norm(expected),1.e-8)))
    return result


def summarize(output, row, code, seen, audit_code):
    cases, pairs = [], []
    for i,name in enumerate(NAMES):
        for k,h in enumerate(STEPS):
            trials, signed = [], []
            for side in SIGNS:
                path = address(output,name,side*h)
                start, trial, review = [read(path/(a+'.json')) for a in ('registration','trial','review')]
                require(start==registration(code,seen,name,side*h) and review['edition']=='B'
                        and review['source']==audit_code and review['trial']==digest(path/'trial.json')
                        and review['registration']==digest(path/'registration.json'), 'Signed A and B artifacts')
                require(('sha' in trial)==(path/'tree.npz').is_file()
                        and ('sha' not in trial or trial['sha']==digest(path/'tree.npz')), 'Final array hash')
                if 'checks' in review:
                    validate_signs(review['checks'])
                    require(review['signed'] is all(q['passed'] for q in review['checks']), 'Both sign judgments')
                else:
                    require('error' in review and not review['signed'],'Retain incomplete sign checks')
                trials.append(trial)
                signed.append(review['signed'])
                cases.append(dict(parameter=name,step=side*h,receipt=digest(path/'review.json'),
                                  numerical=trial['numerical'],signed=review['signed'],
                                  stop=trial.get('stop',trial.get('error')),updates=max(0,len(trial['trace'])-1),
                                  error=trial.get('error') or trial.get('result',{}).get('error') or review.get('error'),
                                  limit=trial['trace'][-1]['limit'] if trial['trace'] else None,
                                  failed=sorted({key for q in review.get('checks',[]) for key in (*q['failed'],*q['bad'])})))
            pairs.append(compare(row['result']['items'][2*i+k],*trials,signed))
    result = dict(id=736,source=code,pilot=seen,audit_source=audit_code,cases=cases,pairs=pairs,
                  numerical=sum(r['numerical'] for r in cases),signed=sum(r['signed'] for r in cases),
                  accepted_pairs=sum(r['accepted'] for r in pairs))
    retained(output/'summary.json',result)
    print('736 numerical, signed, paired',result['numerical'],result['signed'],result['accepted_pairs'],flush=True)
    return result


def run(base,root,lab,action,parameter=None):
    require(action in ('smoke','run','verify','summary') and
            (parameter is None or (parameter in NAMES and action in ('run','verify'))),
            'One smoke trial, a parameter batch, or full summary')
    name = 'smoke736' if action=='smoke' else 'resolve736'
    output = lab/name
    require(output.resolve()==lab.resolve()/name and not lab.resolve().is_relative_to(ROOT)
            and all(not output.resolve().is_relative_to(p.resolve()) for p in (base,root)), 'Private new output')
    code = signature()
    row,seen = reference(lab)
    verifying = action=='verify'
    if verifying or action=='summary':
        from . import dispatch_local_audit as audit
        audit_code = pilot.canonical(fingerprints([*FILES,*audit.FILES]))
        if action=='summary':
            return summarize(output,row,code,seen,audit_code)
    stream = pilot.inputs.stream(base,root,'B' if verifying else 'A',0,8)
    day,k,j,t,(x,v),seal,_,key = next(stream)
    stream.close()
    require((day,k,j)==(DAY,0,1) and seal==row['opening'],'Only the first signed #735 opening')
    names = [parameter] if parameter else NAMES
    cases = [(n,h*s) for n in names for h in STEPS for s in SIGNS]
    if action=='smoke':
        cases = cases[:1]
    with pilot.model.installed(t,'both'), pilot.tangent.parallel._single_thread(), np.errstate(all='raise',under='ignore'):
        t.s = x[0][0].copy()
        require(pilot.par.values(t)==row['result']['values'] and t.measure(x,v)['limit']<=pilot.TOL,
                'Exact D parameters and equilibrium')
        faces = pilot.obs.faces(t,x,v)
        frozen = audit.freeze(t,x[0][0],key) if verifying else None
        for name,step in cases:
            path = address(output,name,step)
            header = registration(code,seen,name,step)
            if not verifying and not path.exists():
                write_json(private_directory(path)/'registration.json',header)
            require(read(path/'registration.json')==header,'Exact signed parameters and source')
            file = path/'trial.json'
            with pilot.par.shift(t,name,step,x[0][0]) as opening:
                if not verifying and not file.exists():
                    write_json(file,attempt(t,path,v,j,opening,faces))
                trial = read(file)
                tree = replay(t,path,trial,v,j,opening,faces)
                signed = None
                if verifying:
                    check = signoff(audit,t,tree,key,frozen,name,step)
                    review = dict(edition='B',registration=digest(path/'registration.json'),trial=digest(file),
                                  source=audit_code,**check)
                    retained(path/'review.json',review)
                    signed = check['signed']
            print(736,action,name,step,trial['numerical'],signed,len(trial['trace'])-1,flush=True)
        require(pilot.par.values(t)==row['result']['values'] and np.array_equal(t.s,x[0][0])
                and code==signature(),'Restored model, opening and frozen source')
    return None


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','root','lab'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--parameter',choices=NAMES)
    cli.add_argument('--action',choices=('smoke','run','verify','summary'),required=True)
    run(**vars(cli.parse_args()))
