"""#918. Local evidence for one change in short-run input substitutability."""
import argparse
import time
from pathlib import Path

import numpy as np

from . import (dispatch_recipe as tech, dispatch_hours_strip as curve,
               dispatch_industry_opening_clock as ref, dispatch_hours_marks as marks,
               dispatch_forecast_score as score)
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_recipe_screen_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*tech.FILES,*curve.FILES,curve.PUBLIC,*ref.FILES,*marks.FILES,
                            marks.PUBLIC,*score.FILES,REG,Path(__file__).resolve()]))
gl = curve.gl
STEP = gl.STEP
OBS = (*curve.OBS,'intensity','material','output_b','labor_b','outlay')
TOL = 1.e-8


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private cases only')
    return lab/'结构续验_20261230'/'技术互补'/'screen'


def signature():
    require(read(REG)['id']==918 and ref.NEW==('2026-01','2025-10'),'Fixed #875 cases')
    return marks.canonical(fingerprints(FILES))


def obs(t,x,v):
    a = t.allocation(x[1],v[1])
    f0,L0,N0,y0 = t.norm
    use = (a['ds']+a['picked'])/(f0+L0)
    y = a['yb']/y0
    return np.column_stack((curve.preview(t,x,v,1),np.log(use/y),np.log(use),np.log(y),
                            np.log(a['nd']/N0),np.log(a['flex_price']*a['ds']/(a['yb']*a['pb']))))


def peak(r):
    return float(max(abs(a).max() for seq in r for a in seq))


def error(r,w):
    return float(max(abs(a-b).max() for p,q in zip(r,w,strict=True) for a,b in zip(p,q,strict=True)))


def derivative(r):
    return gl.Residual(*[[a.imag/STEP for a in seq] for seq in r])


def five(f,h):
    a,b,c,d = [f(k*h) for k in (-2,-1,1,2)]
    return gl.Residual(*[[(v0-8*v1+8*v2-v3)/(12*h) for v0,v1,v2,v3 in zip(*q,strict=True)]
                         for q in zip(a,b,c,d,strict=True)])


def static(t,x,v):
    """Independent primal formulas and all three FOCs at the r=-1 endpoint."""
    k = tech.Recipe(t,-1.)
    p = k.m.p
    f0,L0,N0,y0 = k.norm
    n,s,c = p.labor_share,p.alpha_s,p.alpha_c
    a = s+c
    b = a+n
    maxima = []
    for u,w in zip(x,v,strict=True):
        base = t.allocation(u,w)
        z = k.allocation(u,w)
        f,L,N,R = z['ds'],z['picked'],z['nd'],z['yb']*z['pb']
        require(min(q.min() for q in (f,L,N,R,z['w'],z['yb']))>0.,'Positive static interior')
        A = ((f/f0)**s*(L/L0)**c)**(1./a)
        B = N/N0
        D = (a/A+n/B)/b
        checks = [z['yb']-y0*D**(-b),z['flex_price']*f-s*R/(A*D),
                  z['w']*N-n*R/(B*D),z['pool_marginal_l']*L-c*R/(A*D),
                  z['queue_shadow']-base['queue_shadow'],z['next_bonds'].sum(1)-base['next_bonds'].sum(1),
                  z['pool_marginal_l']-c*base['yb']*base['pb']/L]
        maxima.append(max(float(abs(r).max()) for r in checks))
    require(max(maxima)<=1.e-10,'Primal technology, FOCs, fixed-input contract margin, cash')
    return max(maxima)


def tangent(t,x,v,path,edition):
    neutral = tech.Recipe(t,0.)
    base = obs(neutral,x,v)
    direct = gl.residual(t,x,v)
    zero = gl.residual(neutral,x,v)
    require(error(direct,zero)==0. and peak(direct)<=TOL and t.measure(x,v)['limit']<=TOL,
            'Exact D reversion including the terminal condition')
    limit = static(t,x,v)
    shifted = tech.Recipe(t,-1j*STEP)
    X,V = [[a.astype(complex) for a in seq] for seq in (x,v)]
    d = derivative(gl.residual(shifted,X,V))

    def at(g):
        return gl.residual(tech.Recipe(t,-g),x,v)
    differences = [error(five(at,h),d) for h in (.001,.0005)]
    require(max(differences)<=TOL,'Five-point partial and analytic limit agree')
    if edition=='A' and not path.exists():
        dx,dv = gl.solve(t,x,v,[d])[0]
        with path.open('xb') as f:
            np.savez(f,**{k+str(i):arr[i] for k,arr in zip('xv',(dx,dv)) for i in range(5)})
    else:
        with np.load(path,allow_pickle=False) as f:
            dx,dv = [[f[k+str(i)] for i in range(5)] for k in 'xv']
    require(np.count_nonzero(dx[0])==0,'No historical change')
    linear = gl.check(t,x,v,d,dx,dv)['limit']
    P,Q = curve.s.moved(x,dx,1j*STEP),curve.s.moved(v,dv,1j*STEP)
    replay = peak(derivative(gl.residual(shifted,P,Q)))
    direction = obs(shifted,P,Q).imag/STEP
    gap = []
    for h in (.001,.0005):
        def at_step(g):
            return obs(tech.Recipe(t,-g),curve.s.moved(x,dx,g),curve.s.moved(v,dv,g))
        slope = (at_step(-2*h)-8*at_step(-h)+8*at_step(h)-at_step(2*h))/(12*h)
        gap.append(float(abs(slope-direction).max()))
    require(max(replay,linear,*gap)<=TOL,'Full linear replay and total response')
    return dict(reversion=peak(zero),static=limit,linear=linear,replay=replay,finite=differences,readout=gap,
                shift=direction.tolist(),base=base.tolist(),sha=digest(path))


def run(lab,day,k):
    dest = folder(lab)
    dest.mkdir(parents=True,exist_ok=True)
    code = signature()
    source = ref.signature()
    pilot = (day,k)==ref.PILOT
    if not pilot:
        require(read(dest/'pilot.json')['code']==code,'Pilot before expansion')
    name = f'{day}_{k}'
    path = dest/(name+'.npz')
    for ed in 'AB':
        start = time.perf_counter()
        t,x,v,key,review = ref.case.load(lab,day,k,ed,ref.folder(lab),source)
        signed,seal = ref.sealed(lab,day,k,source)
        require(review['passed'] and signed['numerical'] and signed['check']['support'],
                'Certified interior #875 history')
        with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            row = tangent(t,x,v,path,ed)
            marks.same(np.array(row['base'])[:,:10],np.array(signed['check']['values']),'Original marks')
        full = dict(code=code,source=seal,day=day,lane=k,**row)
        ref.save(dest/(name+ed+'.json'),full)
        print(day,k,ed,row['linear'],row['replay'],row['finite'],time.perf_counter()-start,flush=True)
    require(read(dest/(name+'A.json'))==full,'Dual archived tangent')
    if pilot:
        ref.save(dest/'pilot.json',dict(code=code,first=digest(dest/(name+'A.json'))))


def changes(values,truth):
    x = values[:,:4]
    err = x.mean(0)-truth[:4]
    common = values[:,8:10].mean(1)-truth[4:].mean()
    return np.r_[values[:,16].std(),abs(err[2]),np.mean(common**2),
                 score.metrics(x,truth[:4],np.zeros(4))['energy']]


def slope(a,b,y):
    require(a.shape==b.shape==(64,len(OBS)) and y.shape==(6,),'All original outcomes')
    slopes = []
    for h in (.001,.0005):
        l,r = [changes(a+u*h*b,y) for u in (-1.,1.)]
        slopes.append((r-l)/(2.*h))
    return np.array(slopes)


def decide(rows):
    stress = rows[ref.NEW[0]]
    mechanism = any(all(r['intensity']<0.) and min(r['response'])>=1.e-5 for r in rows.values())
    improvement = bool(np.any(np.all(stress['market']<0.,axis=0)))
    return dict(channel=bool(mechanism),market=improvement,enter=bool(mechanism and improvement))


def review(lab):
    root = folder(lab)
    code = signature()
    _,obs_a,_ = marks.archive(lab,'A')
    _,obs_b,_ = marks.archive(lab,'B')
    records = []
    rows = {}
    for day in ref.NEW:
        batch = []
        for lane in range(8):
            name = f'{day}_{lane}'
            a = read(root/(name+'A.json'))
            require(a==read(root/(name+'B.json')) and a['code']==code and
                    (a['day'],a['lane'])==(day,lane) and digest(root/(name+'.npz'))==a['sha'],
                    'Signed coefficient pairs')
            batch.append(a)
        records.extend(batch)
        x,z = [np.vstack([r[k] for r in batch]) for k in ('base','shift')]
        v = []
        for mark in marks.MARKS:
            y = obs_a[day][mark][0]
            marks.same(y,obs_b[day][mark][0],'Same actual targets')
            v.append(slope(x,z,y))
        marks.same(v[0][:,:2],v[1][:,:2],'Mark-free industrial changes')
        rows[day] = dict(intensity=v[0][:,0],market=np.maximum(v[0][:,1:],v[1][:,1:]),
                         response=np.abs(z[:,[6,7]]).max(0),close=v[0],settle=v[1],
                         average=z.mean(0),base_sd=float(x[:,16].std()))
    decision = decide(rows)
    metrics = {k:max(float(np.max(r[k])) for r in records)
               for k in ('reversion','static','linear','replay','finite','readout')}
    return dict(id=918,source=code,pairs=len(records),private=marks.canonical(records),
                checks=metrics,gate=decision,
                pilot={k:{n:np.asarray(a).tolist() for n,a in row.items()} for k,row in rows.items()})


def verify(a):
    require(a['source']==signature() and a['id']==918 and a['pairs']==16 and
            len(a['private'])==64 and all(0<=v<=TOL for v in a['checks'].values())
            and set(a['pilot'])==set(ref.NEW),'Pilot receipts')
    restored = {k:{key:np.asarray(v) for key,v in row.items()} for k,row in a['pilot'].items()}
    for row in restored.values():
        require(row['intensity'].shape==(2,) and row['market'].shape==(2,3) and
                np.array_equal(row['intensity'],row['close'][:,0]) and
                np.array_equal(row['market'],np.maximum(row['close'][:,1:],row['settle'][:,1:])),
                'Registered primary scores')
    require(decide(restored)==a['gate'],'Local eligibility only')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--day',choices=ref.NEW)
    p.add_argument('--lane',type=int,choices=range(8))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.day:
        require(a.lab is not None and a.lane is not None and not a.publish,'Private job')
        run(a.lab,a.day,a.lane)
        return
    z = review(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'New verified batch')
        ref.save(PUBLIC,z)
    require(z==read(PUBLIC),'Original pilot release')
    print(z['checks'],z['gate'])


if __name__=='__main__':
    main()
