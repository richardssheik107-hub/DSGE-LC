"""#880. Finite local steps on #865. No nonlinear search, no additional depth."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_parent_step as old, dispatch_feasible_release as quota,
               dispatch_local_observables as obs, live_credit)
from .record import ROOT, VERIFY, read, require, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_parent_remainder_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,*quota.FILES,*obs.FILES,
                            Path(live_credit.__file__).resolve(),REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_parent_remainder.py']))
TOL = 1.e-8
ALPHAS = (1.,.5)
MODES = ('unprojected','projected')
UNITS = ('raw','scaled')
NAMES = ('parent','child','grandchild','parent_E35','grandchild_33_line23')
peak = old.peak
canonical = old.patch.canonical


def signature():
    r = read(REG)
    require(r['id']==880 and 'alpha=1 then 1/2 only' in r['scope']
            and '1e-8' in r['test'] and 'in both, stop' in r['decision']
            and old.patch.TOL==TOL, 'Fixed local finite-step registration')
    return canonical(fingerprints(FILES))


def source():
    ref = read(old.PUBLIC)
    old.verify(ref)
    return ref


def direction(t,x,v,y,w,u):
    """Reproduce #865: fixed grandchild controls but a changing inherited state."""
    require(np.array_equal(old.advance(t,x,v),y),'Unchanged inherited state')
    G,H = t.block(y,w,(u.reshape(8,8,32),np.zeros((8,8,32)),np.zeros((8,8,32,27))))
    g,_ = t.block(x,v,(w[None],G[None],H[None]))
    dy = old.advance(t,x,v+1j*old.EPS*g).imag/old.EPS
    return g,G+np.einsum('ijk,ik->ij',H,dy)


def proposal(v,dv,alpha,project,n,volume):
    require(alpha in ALPHAS and v.shape==dv.shape and np.isfinite(v+dv).all(),'Two fixed step sizes')
    a = v+alpha*dv
    before = a.copy()
    if project:
        quota.bounded(a,n,volume)
    return a,dict(changed=int(np.any(a!=before,axis=1).sum()),max_change=peak(a-before))


def resource(t,y,z):
    # Analytic continuation of E38 for the complex directional derivative.
    # The independent real ledger is recomputed at every reported point.
    m = t.m
    early = m.e*((1.-m.late)*z['c']+m.late*y[:,5])/m.p.inventory_survival
    costs = sum(z[k] for k in ('cq','cj','extra','adjustment','storage','ac','dispatch_bill'))
    return z['output']-z['consumption'].sum(1)-costs-m.p.storage_linear*early


def evaluate(t,x,v,w,u,later):
    x,v,w,u,later = old.uniform(x,v,w,u,later)
    controls = (v,w,u,later)
    states = [x]
    for a in controls[:-1]:
        states.append(old.advance(t,states[-1],a))
    r = {name:tuple(t.residual(states[j],controls[j],controls[j+1],name=='scaled')
                    for j in range(3)) for name in UNITS}
    y = states[1]
    r['E38'] = resource(t,y,t.allocation(y,w))
    if np.iscomplexobj(x):
        return {k:np.imag(a)/old.EPS if k=='E38' else tuple(b.imag/old.EPS for b in a)
                for k,a in r.items()}
    z = [t.allocation(s,a) for s,a in zip(states,controls,strict=True)]
    # Reconstruct E35 with the 16 original probabilities, including the borrowing floor.
    m = t.m
    slack = z[0]['next_bonds'][:,2]-m.p.debt_floors[2]
    euler = old.bonds(t,x,v,w)
    errors = {}
    for name in UNITS:
        scaled = name=='scaled'
        a = euler.copy()/(m.p.beta if scaled else 1.)
        a[:,2] = live_credit.euler(slack,a[:,2],m.c0.output,m.p.beta,scaled)
        errors[name] = peak(a-r[name][0][:,old.E35])
    actual = old.resources(t,y,w)
    errors['ledger'] = peak(actual-r['E38'])
    require(max(errors.values())<1.e-10,'Full probability E35 and independent E38')
    r['E38'] = actual
    sets = [obs._layer(t,states[j],controls[j],z[j],z[j+1]) for j in range(3)]
    return r,sets,errors


def changes(before,after):
    require(set(before)==set(after),'Same local active sets')
    counts = {}
    for k,a in before.items():
        require(a.shape==after[k].shape,'Same local addresses')
        diff = int(np.count_nonzero(a!=after[k]))
        if diff:
            counts[k] = diff
    return counts


def stats(before,after,slope,alpha):
    require(before.shape==after.shape==slope.shape,'Paired local equation rows')
    return dict(initial=peak(before),final=peak(after),change=peak(after-before),
                linear=peak(alpha*slope),remainder=peak((after-before)-alpha*slope))


def pieces(rows):
    a,b,c = rows
    return a,b,c,a[:,old.E35],c[27:28,23:24]


def summary(baseline,actual,slope,alpha,output):
    result = {}
    for unit in UNITS:
        inputs = [pieces(item[unit]) for item in (baseline,actual,slope)]
        result[unit] = {k:stats(a,b,c,alpha) for k,a,b,c in zip(NAMES,*inputs,strict=True)}
    ledger = [item['E38'] for item in (baseline,actual,slope)]
    result['E38'] = dict(raw=stats(*ledger,alpha),
                         per_output=stats(*(a/output for a in ledger),alpha))
    return result


def metric(e):
    layers = [e[k][n] for k in UNITS for n in NAMES[:3]]
    initial = max(a['initial'] for a in layers)
    final = max(a['final'] for a in layers)
    remainder = max(e[k][n]['remainder'] for k in UNITS for n in NAMES[:2])
    propagated = max(e[k]['grandchild']['final'] for k in UNITS)
    return dict(initial=initial,final=final,local_remainder=remainder,propagated=propagated,
                reduced=final<initial,remainder_at_least_propagated=remainder>=propagated,
                within_local_rows=final<=TOL and e['E38']['raw']['final']<=TOL)


def decision(rows):
    require(tuple(a['alpha'] for a in rows)==ALPHAS,'Complete ordered steps')
    if any('error' in a for a in rows):
        return 'stop_incomplete'
    m = [a['metric'] for a in rows]
    if all(not z['reduced'] for z in m) or all(z['remainder_at_least_propagated'] for z in m):
        return 'stop'
    return 'conditional_child3_only'


def label_sets(items):
    return [{k:int(np.count_nonzero(a)) for k,a in layer.items()} for layer in items]


def trial(t,x,v,w,u,later,g,dw,baseline,faces,slope,alpha,mode):
    project = mode=='projected'
    V,ev = proposal(v,g,alpha,project,t.m.npositive,t.volume)
    W,ew = proposal(w,dw,alpha,project,t.m.npositive,t.volume)
    actual,sets,errors = evaluate(t,x,V,W,u,later)
    e = summary(baseline,actual,slope,alpha,t.m.c0.output)
    return dict(alpha=alpha,equations=e,metric=metric(e),projection=[ev,ew],crosscheck=errors,
                switches=[changes(a,b) for a,b in zip(faces,sets,strict=True)])


def check_point(t,x,v,y,w,u,later,ref):
    g,dw = direction(t,x,v,y,w,u)
    baseline,faces,errors = evaluate(t,x,v,w,u,later)
    slope = evaluate(t,x,v+1j*old.EPS*g,w+1j*old.EPS*dw,u,later)
    match = dict(parent_step=peak(g),child_step=peak(dw),boundary=peak(slope['scaled'][2]),
                 raw=peak(baseline['raw'][0]),scaled=peak(baseline['scaled'][0]))
    require(old.address(slope['scaled'][2])==ref['boundary_index']==[27,23] and all(
        abs(ref[k]-a)<1.e-12 for k,a in match.items()),'Original #865 direction and rejected root')
    linear = max(peak(a+b) for a,b in zip(baseline['scaled'][:2],slope['scaled'][:2],strict=True))
    require(linear<1.e-10 and max(peak(baseline[k][j]) for k in UNITS for j in (1,2))<=TOL
            and peak(baseline['E38'])<=TOL,'Original solution rows and linear cancellation')
    tested = {m:[] for m in MODES}
    for alpha in ALPHAS:
        for mode in MODES:
            try:
                a = trial(t,x,v,w,u,later,g,dw,baseline,faces,slope,alpha,mode)
            except (ArithmeticError,RuntimeWarning) as exc:
                a = dict(alpha=alpha,error=type(exc).__name__)
            tested[mode].append(a)
    return dict(initial_active=label_sets(faces),linear_error=linear,initial_checks=errors,
                trials=tested,decision={k:decision(rows) for k,rows in tested.items()})

def batch(lab,edition,ref):
    t,x,v,y,w,u,later,proof,_,seal = old.archive(lab,edition)
    require(seal==ref['controls'],'Unchanged signed parent and all children')
    rows = []
    with old.prior.six.d5.model.installed(t,'both'),old.prior.parent.solve.tp.terminal(t),\
            np.errstate(all='raise',under='ignore'):
        require(t.ns==27 and t.nu==32 and t.lam==t.adjust==1.,'Original dynamic equations')
        for i,sign in enumerate(old.SIGNS):
            ctx = old.patch.renew._context(t,x,y,v,sign)
            report = old.patch.renew._evaluate(t,ctx,v,w,sign)
            require(report==proof['renewed'][i] and not report['passed'],'Retain both parent failures')
            rows.append(check_point(t,ctx[0],v,ctx[3],w,u,later,ref['metrics']))
    require(rows[0]==rows[1],'Identical local aggregates for both inherited collateral signs')
    return rows[0]


def compute(lab):
    require(not lab.resolve().is_relative_to(ROOT),'Private archive outside repository')
    code = signature()
    ref = source()
    a,b = [batch(lab,ed,ref) for ed in 'AB']
    require(a==b and signature()==code,'Two equal edition replays')
    return dict(id=880,code=code,controls=ref['controls'],signs=list(old.SIGNS),editions=['A','B'],
                scope='local_steps_only',result=a,aggregate=canonical(a))


def validate_stats(values):
    require(set(values)=={'initial','final','change','linear','remainder'} and
            all(map(old.numeric,values.values())),'Finite absolute peaks')
    for keys in (('initial','final','change'),('change','linear','remainder')):
        a,b,c = (values[k] for k in keys)
        require(abs(a-b)<=c+1.e-12 and c<=a+b+1.e-12,'Peak triangle inequality')


def validate_checks(row):
    require(set(row)=={'raw','scaled','ledger'} and all(old.numeric(a) and a<1.e-10
            for a in row.values()),'Raw and scaled E35, raw E38')


def validate_trial(row,mode,ref,active):
    if 'error' in row:
        require(set(row)=={'alpha','error'} and row['error'] in
                ('ArithmeticError','OverflowError','FloatingPointError','ZeroDivisionError','RuntimeWarning'),
                'Retained numerical failure')
        return
    require(set(row)=={'alpha','equations','metric','projection','switches','crosscheck'},
            'Complete local trial')
    e = row['equations']
    validate_checks(row['crosscheck'])
    require(set(e)=={'raw','scaled','E38'} and set(e['E38'])=={'raw','per_output'},
            'Independent ledger normalization')
    for k in UNITS:
        require(set(e[k])==set(NAMES) and abs(e[k]['parent']['initial']-ref[k])<1.e-12
                and max(e[k][n]['initial'] for n in ('child','grandchild'))<=TOL,
                'Original rejected parent and accepted descendant controls')
        for a in e[k].values():
            validate_stats(a)
        for part,whole in zip(NAMES[3:],('parent','grandchild'),strict=True):
            require(all(z<=e[k][whole][j]+1.e-12 for j,z in e[k][part].items()),
                    'Selected rows within complete peaks')
    for a in e['E38'].values():
        validate_stats(a)
    require(e['E38']['raw']['initial']<=TOL and row['metric']==metric(e) and
            abs(e['scaled'][NAMES[-1]]['linear']-row['alpha']*ref['boundary'])<1.e-12,
            'Same omitted address and local verdict')
    for item,n in zip(row['projection'],(1,8),strict=True):
        require(set(item)=={'changed','max_change'} and type(item['changed']) is int and
                item['changed'] in range(n+1) and old.numeric(item['max_change']) and
                (item['max_change']>0.)==(item['changed']>0) and (mode=='projected' or not item['changed']),
                'Separate submitted and projected proposals')
    for counts,initial,n in zip(row['switches'],active,(1,8,64),strict=True):
        require(counts.keys()<=initial.keys() and all(type(x) is int and 1<=x<=n for x in counts.values()),
                'Complete switch counts')


def same_direction(full,half):
    for unit,values in full.items():
        for name,z in values.items():
            other = half[unit][name]
            require(z['initial']==other['initial'] and z['linear']==2.*other['linear'],
                    'Same signed baseline and half of the original directional term')


def verify(body):
    ref = source()
    result = body['result']
    require(body==dict(id=880,code=signature(),controls=ref['controls'],signs=list(old.SIGNS),
            editions=['A','B'],scope='local_steps_only',result=result,aggregate=canonical(result)),
            'Signed local-only comparison')
    require(set(result)=={'initial_active','initial_checks','linear_error','trials','decision'}
            and set(result['trials'])==set(result['decision'])==set(MODES)
            and old.numeric(result['linear_error']) and result['linear_error']<1.e-10,
            'Same two local directions')
    validate_checks(result['initial_checks'])
    active = result['initial_active']
    for flags,n in zip(active,(1,8,64),strict=True):
        require(set(flags)==set(obs.CELLS)|{'debt_W','debt_I','debt_D','stock','flex','rush',
                                            'collateral','H_I','H_D','H_F'} and
                all(type(x) is int and 0<=x<=n for x in flags.values()),'Local binding sets')
    for mode,rows in result['trials'].items():
        require(result['decision'][mode]==decision(rows),'Same stopping rule on both proposals')
        for row in rows:
            validate_trial(row,mode,ref['metrics'],active)
        if all('equations' in a for a in rows):
            same_direction(*(a['equations'] for a in rows))
    for raw,projected in zip(*(result['trials'][k] for k in MODES),strict=True):
        if 'error' not in projected and not any(p['changed'] for p in projected['projection']):
            require(raw==projected,'Unchanged controls give the same diagnostics')
        if 'error' not in raw and 'error' not in projected:
            for unit,values in raw['equations'].items():
                for name,z in values.items():
                    other = projected['equations'][unit][name]
                    require(all(z[k]==other[k] for k in ('linear','initial')),
                            'Same tangent before and after the position check')
    return result['decision']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private replays required')
    report = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if args.lab and PUBLIC.exists():
        require(report==read(PUBLIC),'Unchanged public receipt')
