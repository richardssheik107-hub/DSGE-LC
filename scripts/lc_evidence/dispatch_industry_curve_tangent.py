"""#868. Implicit derivatives of both same-contract marks on the original D branches.

Neither the updated derivatives nor the diagnostic finite displacements are policies.
Use --action pilot before --action A; --action B checks the stored directions by
direct substitution on a second archive. Store computational timings separately.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import time

import numpy as np

from . import dispatch_industry_curve_move as price, dispatch_industry_curve_check as independent
from . import dispatch_local_resolve as archived
from . import dispatch_local_release as release
from .record import ROOT, VERIFY, read, require, fingerprints, digest

s = archived.pilot
basis = price.issue.basis
REG = ROOT/'references/lc_evidence_dispatch_industry_curve_tangent_20261229.json'
PUBLIC = VERIFY/REG.name
NAMES = (*s.NAMES,'demand_sigma')
STEPS = s.STEPS
OLD = VERIFY/s.REG.name
FILES = list(dict.fromkeys([*price.FILES,price.PUBLIC,*release.FILES,OLD,REG,
                            Path(__file__).resolve(),Path(independent.__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_curve_check.py',
                            ROOT/'tests/test_lc_dispatch_industry_curve_tangent.py']))
OBS = (*s.obs.FIELDS,'draw','flex','order','leg1','leg2')
TOL = 1.e-8


def signature():
    require(read(REG)['id']==868 and read(OLD)['source']==release.signature()
            and s.DAYS==price.DATES and STEPS==(.001,.0005),'Verified calendar, directions and steps')
    return basis.canonical(fingerprints(FILES))


def folder(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT),'Only private paths')
    return lab/'夜间_20261229'/'同码局部'/'test868'


def near(a,b,why,tol=TOL):
    a,b = np.asarray(a),np.asarray(b)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),why)
    err = float(np.max(abs(a-b)))
    require(err<=tol,why+': '+str(err))
    return err


@contextmanager
def shift(t,name,h,x0):
    require(name in NAMES and abs(h) in STEPS,'Fixed two-step diagnostic')
    if name!='demand_sigma':
        with s.par.shift(t,name,h,x0) as opening:
            yield opening
        return
    # Only future demand innovations change. Old realizations and news stay fixed.
    b = t.m.base_model
    par,raw = b.p,b.primitive
    fixed = s.par._fixed(t)
    try:
        b.primitive = (raw[0]*float(np.exp(h)),*raw[1:])
        b.p = replace(par,shock_scales=(b.now*b.primitive[0],*raw[1:])).validate()
        require(b.p is t.m.p and (b.now,b.later,b.end)==(1.,0.,0.)
                and np.array_equal(t.s,x0),'Same D initialization and installment fractions')
        yield x0.copy()
    finally:
        b.p,b.primitive = par,raw
        require(s.par._fixed(t)==fixed,'Restore inherited demand and original shock kernel')


def claims(F1,F2,c1,c2,gamma):
    """F1 and F2 are consecutive near quotes. Earlier H values F1; earlier J values H1."""
    def roll(f,c):
        require(f.shape==c.shape and f.ndim==1 and len(f)%8==0 and (f>0).all()
                and (c>0).all() and np.isfinite(gamma) and gamma>0,'Interior positive valuation')
        w = c.reshape(-1,8)**(-gamma)
        return (w*f.reshape(-1,8)).sum(1)/w.sum(1)
    H1 = roll(F2,c2)
    require(H1.shape==F1.shape,'Sibling prices two levels ahead')
    legs = [np.log(y/np.repeat(roll(y,c1),8)) for y in (F1,H1)]
    return np.column_stack(legs)


def observe(t,x,v,j):
    w = s.obs.observables(t,x,v,j)
    before,a,b = [t.allocation(x[n],v[n]) for n in (j-1,j,j+1)]
    legs = claims(a['forward'],b['forward'],a['consumption'][:,3],b['consumption'][:,3],t.m.p.gamma[3])
    flow = np.column_stack([a[p] for p in ('gate_out','ds','c')])
    more = np.log(flow/np.repeat(before['q'],8)[:,None])
    out = np.column_stack((w,more,legs))
    require(out.shape==(8**j,len(OBS)) and np.isfinite(out).all(),'All signed address targets')
    return out


def inputs(t,x,v,j):
    cols,initial,partial,fixed = [],[],[],[]
    for name in NAMES:
        for h in STEPS:
            res,opens,pin,roll = [],[],[],[]
            for a in (h,-h):
                with shift(t,name,a,x[0][0]) as start:
                    res.append(s.tangent.residual(t,x,v))
                    opens.append(start)
                    pin.append(observe(t,x,v,j))
                    roll.append(observe(t,s.propagate(t,start,v),v,j))
            cols.append(s.tangent.central(*res,h))
            initial.append((opens[0]-opens[1])/(2*h))
            partial.append((pin[0]-pin[1])/(2*h))
            fixed.append((roll[0]-roll[1])/(2*h))
    return cols,np.array(initial),np.stack(partial),np.stack(fixed)


def comparison(t,lab,x,local):
    """Read all signed nonlinear trial files. No solver run here."""
    root = lab/'resolve736'
    row,seal = archived.reference(lab)
    summary = read(root/'summary.json')
    require(summary['accepted_pairs']==16 and summary['pilot']==seal and
            summary['source']==archived.signature(),'Pilot cases signed')
    marks = {}
    for i,name in enumerate(s.NAMES):
        for g,h in enumerate(STEPS):
            values = []
            for sign in (1,-1):
                path = archived.address(root,name,h*sign)
                a,r,b = [read(path/(key+'.json')) for key in ('registration','trial','review')]
                require(a==archived.registration(summary['source'],seal,name,sign*h) and b['signed']
                        and b['edition']=='B' and b['trial']==digest(path/'trial.json')
                        and b['registration']==digest(path/'registration.json')
                        and b['source']==summary['audit_source'] and r['numerical']
                        and r['trace'][-1]['limit']<=TOL,'Accepted archived perturbation')
                archived.validate_signs(b['checks'])
                xx,vv = archived.original.load(path/'tree.npz',r['sha'])
                with shift(t,name,h*sign,x[0][0]) as opening:
                    near(xx[0][0],opening,'Perturbation opening')
                    values.append(observe(t,xx,vv,1)[:,-2:])
            secant = (values[0]-values[1])/(2*h)
            gap = near(local[2*i+g,:,-2:],secant,'Two realized pricing leg derivatives',1.e-4)
            marks[f'{name}_{g}'] = dict(peak=gap,norm=float(np.linalg.norm(secant)),
                                       actual=secant.tolist())
    return marks


def endpoints(t,x,v,j,dx,dv,name,h,faces):
    levels,counts,peaks = [],[],[]
    for a in (h,-h):
        X,V = s.moved(x,dx,a),s.moved(v,dv,a)
        with shift(t,name,a,x[0][0]) as start:
            X[0] = start[None,:]
            levels.append(observe(t,X,V,j))
            counts.append(archived.switches(faces,s.obs.faces(t,X,V)))
            residual = s.tangent.residual(t,X,V)
            peaks.append(max(s.high(residual.eq),s.high(residual.transition)))
    return (levels[0]-levels[1])/(2*h),counts,peaks


def process(t,x,v,j,path,prior,verify):
    columns,initial,pin,fixed = inputs(t,x,v,j)
    faces = s.obs.faces(t,x,v)
    stored = path/'direction.npz'
    if verify:
        with np.load(stored,allow_pickle=False) as a:
            xs = [a['x'+str(i)] for i in range(5)]
            vs = [a['v'+str(i)] for i in range(5)]
        dirs = [([a[i] for a in xs],[a[i] for a in vs]) for i in range(18)]
    else:
        dirs = s.tangent.solve(t,x,v,columns,initial)
    audit,central,analytic = [],[],[]
    require(len(dirs)==len(columns)==18,'One simultaneous multi-RHS tangent')
    for i,((dx,dv),d,init) in enumerate(zip(dirs,columns,initial,strict=True)):
        name,h = NAMES[i//2],STEPS[i%2]
        check = s.tangent.check(t,x,v,d,dx,dv,init)['limit']
        require(check<=TOL,'Direct linear residual replay')
        deriv,switches,resid = endpoints(t,x,v,j,dx,dv,name,h,faces)
        direct = independent.calc(t,x,v,j,dx,dv,name)
        require(direct.shape==(8**j,2) and np.isfinite(direct).all(),'Analytic repricing direction')
        if i<16:
            z = prior['result']['items'][i]
            require((z['parameter'],z['h'])==(name,h) and switches==[z['up'],z['down']],
                    'Same #735 parameter and active-set changes')
            near(deriv[:,:5].mean(0),z['total'],'Same local five-target mean')
        audit.append(dict(linear=check,faces=switches,extrapolated=resid,
                          difference=float(np.max(abs(deriv[:,-2:]-direct)))))
        central.append(deriv)
        analytic.append(direct)
    if not verify:
        require(not stored.exists(),'Unused private direction filename')
        np.savez(stored,**{key+str(i):np.stack([d[q][i] for d in dirs])
                           for q,key in enumerate('xv') for i in range(5)})
    return dict(sha=digest(stored),audit=audit,pinned=pin.tolist(),fixed=fixed.tolist(),
                total=np.stack(central).tolist(),analytical=np.stack(analytic).tolist())


def run(lab,lane,action):
    require(lane in range(8) and (action!='pilot' or lane==0),'Eight original lanes and one pilot')
    code = signature()
    output = folder(lab)
    local_code = s.signature()
    release.signed(lab)
    is_b = action=='B'
    root = lab.parent.parent
    base,r = root/'交付与存量_20261226',root/'交付与货权_20261227'
    if action!='pilot':
        smoke = read(output/'pilot.json')
        require(smoke['code']==code and smoke['passed']
                and smoke['receipt']==digest(output/'lane0'/archived.DAY/'A.json'),'Pilot gate')
    _,panels = s.trace.load(r)
    prices = price._model(lab,'B' if is_b else 'A',read(price.book.PUBLIC),read(price.issue.PUBLIC))
    stream = s.inputs.stream(base,r,'B' if is_b else 'A',lane,8)
    opened = time.perf_counter()
    roster = []
    for day,k,j,t,(x,v),seal,_,_ in stream:
        start = time.perf_counter()
        require(start-opened<3*3600 and k==lane and day==s.DAYS[len(roster)],'Lane and time cap')
        previous = lab/'local735'/f'lane{k}'/(day+'.json')
        prior = read(previous)
        require(prior['opening']==seal and prior['result']['passed'] and prior['source']==local_code,
                'Same D opening, parameter and reference signature')
        path = output/f'lane{k}'/day
        path.mkdir(parents=True,exist_ok=True)
        written = path/('B.json' if is_b else 'A.json')
        if is_b:
            check = read(path/'A.json')
            require(digest(path/'direction.npz')==check['result']['sha'],'Re-read A derivative arrays')
        header = dict(code=code,prior=digest(previous),day=day,lane=lane)
        with s.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            t.s = x[0][0].copy()
            reference = panels['both_i1_near'][s.DAYS.index(day)][k*8**j:(k+1)*8**j]
            baseline = s.archive(t,x,v,j,reference)
            obs = observe(t,x,v,j)
            near(obs[:,:5],baseline,'Original target mapping')
            near(obs[:,-2:],prices[day].reshape(-1,2)[k*8**j:(k+1)*8**j],'Signed same-code marks')
            header['base'] = obs.tolist()
            if written.exists():
                old = read(written)
                require(old==dict(header,result=old['result']) and
                        old['result']['sha']==digest(path/'direction.npz'),'Unchanged previous receipt')
                data = old['result']
                phase = 'resume'
            else:
                data = process(t,x,v,j,path,prior,is_b)
                phase = 'review' if is_b else 'tangent'
                if is_b:
                    require(dict(header,result=data)==check,'Exact substitution and measurement agreement')
                basis.seal(written,dict(header,result=data))
            if day==archived.DAY and lane==0:
                test = comparison(t,lab,x,np.asarray(data['total']))
                basis.seal(output/'pilot.json',dict(code=code,receipt=digest(written),
                                                   comparisons=test,passed=True))
        elapsed = time.perf_counter()-start
        print(datetime.now().astimezone().isoformat(timespec='seconds'),lane,day,phase,
              round(elapsed,3),max(z['linear'] for z in data['audit']),
              max(z['difference'] for z in data['audit']),flush=True)
        roster.append(digest(written))
        if action=='pilot':
            stream.close()
            return
    require(len(roster)==22 and code==signature(),'All 22 openings per lane')
    basis.seal(output/f'lane{lane}'/(action+'.json'),dict(code=code,roster=roster))


def review(lab):
    code = signature()
    out = folder(lab)
    private = []
    linear,peak = 0.,0.
    face = np.zeros((18,),int)
    for i in range(8):
        path = out/f'lane{i}'
        signed = read(path/'A.json')
        require(signed['code']==code and signed==read(path/'B.json'),'Same lane in both archives')
        for day,h in zip(s.DAYS,signed['roster'],strict=True):
            d = path/day
            require(digest(d/'A.json')==digest(d/'B.json')==h,'Replayed entry')
            block = read(d/'B.json')['result']
            require(block['sha']==digest(d/'direction.npz'),'Sealed state and control derivatives')
            linear = max(linear,max(q['linear'] for q in block['audit']))
            peak = max(peak,max(q['difference'] for q in block['audit']))
            face += [sum(bool(r) for r in q['faces']) for q in block['audit']]
        private.append(digest(path/'A.json'))
    smoke = read(out/'pilot.json')
    cmp = max(x['peak'] for x in smoke['comparisons'].values())
    return dict(id=868,code=code,private=private,n=176,addresses=1856,linear=linear,
                difference=peak,nonlinear=cmp,faces=face.tolist(),pilot=digest(out/'pilot.json'))


def verify(r):
    require(r['id']==868 and r['code']==signature() and r['n']==176 and r['addresses']==1856 and
            len(set(r['private']))==8 and all(len(bytes.fromhex(h))==32 for h in [*r['private'],r['pilot']])
            and 0<=r['linear']<=TOL and 0<=r['nonlinear']<=1.e-4 and np.isfinite(r['difference'])
            and len(r['faces'])==18 and all(0<=i<=352 for i in r['faces']),'Matched tangent receipt')
    return {k:r[k] for k in ('n','addresses','linear','difference','nonlinear','faces')}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--action',choices=('pilot','A','B','review'))
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.action is None) and (not a.publish or a.action=='review'),
            'A private run needs a stage; publish only after complete replay')
    if a.action in ('pilot','A','B'):
        run(a.lab,a.lane,a.action)
    else:
        body = review(a.lab) if a.action else read(PUBLIC)
        print(verify(body))
        if a.publish:
            basis.seal(PUBLIC,body)
