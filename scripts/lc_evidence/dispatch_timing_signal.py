"""#961. A dated demand signal can precede final use, without a second order."""
import argparse
import time
from pathlib import Path

import numpy as np

from . import (dispatch_recipe_screen as c, dispatch_bridge_signals as old,
               dispatch_bridge_curve as pricing)
from .record import ROOT, VERIFY, read, digest, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_timing_signal_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*c.FILES,*old.FILES,*pricing.FILES,old.PUBLIC,pricing.PUBLIC,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_timing_signal.py']))
f,gl,ref,marks = c.curve,c.gl,c.ref,c.marks
STEP,TOL,BAND = gl.STEP,1.e-8,.01
OBS = (*f.OBS,'revision_1','revision_2','premium_1','premium_2','current_pick')
seal = marks.canonical


def signature():
    r = read(REG)
    require(r['id']==961 and tuple(r['sample'])==ref.NEW and r['pairs']==8 and r['tolerance']==TOL
            and r['band']==BAND and len(OBS)==21,'Predeclared split')
    return seal(fingerprints(FILES))


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private conditional trees')
    return lab/'结构续验_20261230'/'需求辨别'/'首轮信号'


def direct(x,v):
    """Partial derivative of the independent-state residual, sign opposite move."""
    require(len(x)==len(v)==5 and x[1].shape==(8,27) and v[1].shape==(8,32),'First decision target')
    u = x[1][:,0]-x[1][:,23]
    require(np.max(abs(x[1][:,24]))<1.e-12 and
            np.max(abs(u-u[-1]*old.basis()[:,1]))<1.e-12 and u[-1]>0,'D demand signs')
    delay,amplitude = (gl.Residual([np.zeros_like(z) for z in v],[np.zeros_like(z) for z in x[1:]])
                       for _ in range(2))
    delay.transition[0][:,0] = u
    delay.transition[1][:,[0,23]] = -np.repeat(u,8)[:,None]
    amplitude.transition[0][:,0] = -u
    return delay,amplitude


def check_transition(x,dx,kind):
    u = x[1][:,0]-x[1][:,23]
    for j in range(1,5):
        amp = .8**(j-1)
        a = amp if kind==1 else (-amp if j==1 else (.2*.8**(j-2)))
        b = a if j>1 else 0.
        expected = np.repeat(u,8**(j-1))
        require(max(abs(dx[j][:,0]-a*expected).max(),abs(dx[j][:,23]-b*expected).max(),
                    abs(dx[j][:,24]).max())<=1.e-10,'No second announcement or leftover payment')


def observe(t,x,v):
    z = f.preview(t,x,v,1)
    # Reprice using each delivery-date spot endpoint and the physical kernel.
    rev = []
    for j in (2,3):
        p = t.allocation(x[j],v[j])['spot'].reshape(8,-1)
        rev.append(np.log(p.mean(1)/p.mean()))
    w = np.column_stack(rev)
    pickup = t.allocation(x[1],v[1])['picked']
    return np.column_stack([z,w,z[:,8:10]-w,np.log(pickup)])


def replay(t,x,v,col,dx,dv,idx):
    check_transition(x,dx,idx)
    linear = gl.check(t,x,v,col,dx,dv)['limit']
    moved = f.s.moved
    def readout(h):
        return observe(t,moved(x,dx,h),moved(v,dv,h))
    change = readout(1.j*STEP).imag/STEP
    analytic = f.old.independent.calc(t,x,v,1,dx,dv,'fixed_kernel')
    pair_error = float(abs(change[:,8:10]-analytic).max())
    identity = float(abs(change[:,8]-change[:,0]-change[:,3]+change[:,11]).max())
    require(np.ptp(change[:,20])<=1.e-10,'Same previous commitments at every sibling')
    h = .001
    faces = f.s.obs.faces(t,x,v)
    eps = []
    switch = []
    for step in (h,h/2.):
        a,b,d,e = [readout(k*step) for k in (-2.,-1.,1.,2.)]
        eps.append(float(abs((a-8*b+8*d-e)/(12*step)-change).max()))
        switch.append(f.old.archived.switches(faces,f.s.obs.faces(t,moved(x,dx,step),moved(v,dv,step))))
    require(max(eps+[linear,pair_error,identity])<=TOL,'Tangent, quotes and difference checks')
    return change,dict(linear=linear,pricing=pair_error,identity=identity,step=eps,switched=switch)


def screen(t,x,v,path,edition):
    initial = c.peak(gl.residual(t,x,v))
    require(max(initial,t.measure(x,v)['limit'])<=TOL,'Unmodified D including terminal')
    base = observe(t,x,v)
    cols = direct(x,v)
    if edition=='A' and not path.exists():
        directions = gl.solve(t,x,v,cols)
        with path.open('xb') as dest:
            np.savez(dest,**{k+str(j):np.stack([d[i][j] for d in directions])
                             for i,k in enumerate('xv') for j in range(5)})
    else:
        with np.load(path,allow_pickle=False) as z:
            directions = [tuple([z[k+str(j)][i] for j in range(5)] for k in 'xv') for i in range(2)]
    changes,checks = zip(*(replay(t,x,v,col,dx,dv,i)
                           for i,(col,(dx,dv)) in enumerate(zip(cols,directions,strict=True))))
    return dict(base=base.tolist(),delay=changes[0].tolist(),amplitude=changes[1].tolist(),
                reversion=initial,checks=list(checks),sha=digest(path))


def run(lab,day,k):
    code,source = signature(),ref.signature()
    home = folder(lab)
    home.mkdir(exist_ok=True,parents=True)
    if (day,k)!=ref.PILOT:
        require(read(home/'pilot.json')['code']==code,'Pilot first')
    name = f'{day}_{k}'
    path = home/(name+'.npz')
    for ed in 'AB':
        start = time.perf_counter()
        t,x,v,key,r = ref.case.load(lab,day,k,ed,ref.folder(lab),source)
        signed,h = ref.sealed(lab,day,k,source)
        require(key['layer']==1 and r['passed'] and signed['numerical'] and signed['check']['support'],
                'Accepted original paired quotes')
        with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            row = screen(t,x,v,path,ed)
            marks.same(np.array(row['base'])[:,:10],np.array(signed['check']['values']),'Reference')
        out = dict(code=code,source=h,day=day,lane=k,**row)
        ref.save(home/(name+ed+'.json'),out)
        print(day,k,ed,time.perf_counter()-start,flush=True)
    require(out==read(home/(name+'A.json')),'Separate input and direct replay')
    if (day,k)==ref.PILOT:
        ref.save(home/'pilot.json',dict(code=code,first=digest(home/(name+'A.json'))))

def deficits(z,d,m,y):
    """Per-component maxima over 0<=delay<=lambda, lambda in [0,2]."""
    require(z.shape==d.shape==m.shape and y.shape==(6,),'Consistent price and physical gauges')
    i = [1,2,8,9]
    err = abs(z[:,i]-y[[1,2,4,5]])
    result = []
    for delta in (np.zeros_like(d),abs(d),np.maximum(abs(m),abs(m+2*d))):
        excess = err-delta[:,i]-BAND
        result.append(float(excess.max(1).min()))
    return result


def metrics(z,y):
    return [float(c.score.metrics(z[:,:4],y[:4],np.zeros(4))['energy']),
            float(abs(z[:,2].mean()-y[2])),float(np.mean((z[:,8:10].mean(1)-y[4:].mean())**2))]


def measure(z,d,m,y):
    a = metrics(z,y)
    w = metrics(z+.5*d,y)
    return dict(D=a,delay=w,gap=deficits(z,d,m,y))


def decide(rows):
    ans = []
    for i,day in enumerate(ref.NEW):
        for mark in marks.MARKS:
            x = rows[day]['marks'][mark]
            a,b = np.array(x['D']),np.array(x['delay'])
            ans.append(bool(np.all(b<a) if i==0 else np.all(b[:2]<=a[:2])))
    return dict(checks=ans,expand=all(ans))


def review(lab):
    home = folder(lab)
    code = signature()
    _,a,_ = marks.archive(lab,'A')
    _,b,_ = marks.archive(lab,'B')
    proofs,tests,results = [],[],{}
    for day in ref.NEW:
        batch = []
        for k in range(8):
            name = f'{day}_{k}'
            r = read(home/(name+'A.json'))
            require(r==read(home/(name+'B.json')) and r['code']==code and
                    (r['day'],r['lane'])==(day,k) and digest(home/(name+'.npz'))==r['sha'],
                    'Paired proof for every registered direction')
            tests.extend(r['checks'])
            proofs.append(digest(home/(name+'A.json')))
            batch.append(r)
        z,d,m = (np.vstack([r[label] for r in batch]) for label in ('base','delay','amplitude'))
        require(z.shape==(64,len(OBS)) and np.isfinite([z,d,m]).all(),'Eight parents')
        report = {}
        for mark in marks.MARKS:
            y = a[day][mark][0]
            marks.same(y,b[day][mark][0],'Same actual target')
            report[mark] = measure(z,d,m,y)
        pulse = (d.reshape(8,8,-1)*old.basis()[None,:,1:2]).mean((0,1))
        results[day] = dict(marks=report,signal=pulse.tolist(),peak=abs(d).max(0).tolist())
    checks = {k:max(x[k] for x in tests) for k in ('linear','pricing','identity')}
    checks['finite'] = max(max(x['step']) for x in tests)
    checks['switch'] = [sum(int(bool(x['switched'][i])) for x in tests) for i in range(2)]
    body = dict(id=961,code=code,proof=seal(proofs),n=len(tests),results=results,
                checks=checks,decision=decide(results))
    return dict(body,sha=seal(body))


def verify(r):
    require(r['sha']==seal({k:v for k,v in r.items() if k!='sha'}) and r['id']==961 and
            r['code']==signature() and r['n']==32 and r['decision']==decide(r['results']) and
            max(r['checks'][k] for k in ('linear','pricing','identity','finite'))<=TOL,'Tangent receipt')
    for day in ref.NEW:
        row = r['results'][day]
        require(len(row['signal'])==len(OBS) and len(row['peak'])==len(OBS),'Original gauges')
        for mark in marks.MARKS:
            a,b,d = row['marks'][mark]['gap']
            require(a+1.e-12>=b and b+1.e-12>=d,'Nested outer gaps')
    return r['decision']


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--date',choices=ref.NEW)
    parser.add_argument('--lane',type=int,choices=range(8))
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.date:
        require(args.lab and args.lane is not None and not args.publish,'Private paired run')
        run(args.lab,args.date,args.lane)
    else:
        require(args.lab or not args.publish,'Review required')
        out = review(args.lab) if args.lab else read(PUBLIC)
        print(verify(out))
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,out)
        if args.lab:
            require(out==read(PUBLIC),'Archive comparison')
