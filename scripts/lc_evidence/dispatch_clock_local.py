"""One new input timing constraint on exactly the certified paired histories."""
from pathlib import Path

import numpy as np

from . import dispatch_recipe_screen as u, dispatch_clock_model as m, dispatch_clock_audit as audit
from .record import ROOT, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_clock_screen_20261230.json'
FILES = list(dict.fromkeys([*u.FILES,*m.FILES,*audit.FILES,u.PUBLIC,REG,Path(__file__).resolve()]))
ref,gl,STEP = u.ref,u.gl,u.STEP
ARMS = ('empty','stationary_entry')
H = (.001,.0005)
TOL = 1.e-8
OBS = (*u.curve.OBS,'material','use','value_ratio','stock_per_output','open_per_output')


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private cases only')
    return lab/'结构续验_20261230'/'领料时钟'/'screen'


def signature():
    a = read(REG)
    require(a['id']==929 and tuple(a['cases'])==ref.NEW and tuple(a['arms'])==ARMS and
            tuple(a['step'])==H and a['eps']==TOL and a['pairs']==8 and a['dynamic']==m.LAST and
            a['rate']==[0,1] and a['band']==.01 and a['labels']==list(u.marks.MARKS),'Registration')
    return u.marks.canonical(fingerprints(FILES))


def forward(a,b,c,d,e,h):
    return (48.*(b-a)-36.*(c-a)+16.*(d-a)-3.*(e-a))/(12.*h)


def partial(f,h,zero):
    return gl.Residual(*[[forward(*q,h) for q in zip(*p,strict=True)]
                          for p in zip(zero,*(f(j*h) for j in range(1,5)),strict=True)])


def obs(t,x,v):
    z = t.allocation(x[1],v[1])
    q0 = t.allocation(x[0],v[0])['q'][0]
    return np.column_stack((u.curve.preview(t,x,v,1),np.log((z['buyer_use']+z['picked'])/q0),
                            np.log(z['buyer_use']/q0),np.log(z['buyer_value']/z['flex_price']),
                            z['buyer_stock']/q0,z['buyer_open']/q0))


def tangent(t,x,v,key,path,edition):
    X,V = m.lift(x,v)
    neutral = m.Clock(t,0.)
    base = obs(neutral,X,V)
    zero = gl.residual(neutral,X,V)
    old = gl.residual(t,x,v)
    rebuilt = gl.Residual([q[:,:32] for q in zero.eq],[q[:,:27] for q in zero.transition])
    receipts = audit.verify(neutral,X,V,key)
    limit = max(u.peak(zero),neutral.measure(X,V)['limit'],*(r['limit'] for r in receipts))
    revert = u.error(old,rebuilt)
    require(revert<=1.e-12 and limit<=TOL and all(r['passed'] for r in receipts),'Full zero reversion')
    plus = m.Clock(t,1j*STEP)
    r = u.derivative(gl.residual(plus,*[[w.astype(complex) for w in seq] for seq in (X,V)]))
    initial = np.zeros((2,29))
    initial[1,27] = t.m.c0.flexible
    gaps = [u.error(r,partial(lambda a:gl.residual(m.Clock(t,a),X,V),h,zero)) for h in H]
    require(max(gaps)<=TOL,'One-sided forcing checks')
    if edition=='A' and not path.exists():
        dirs = gl.solve(neutral,X,V,[r,r],initial)
        with path.open('xb') as f:
            np.savez(f,**{f'{j}{k}{i}':a for j,p in enumerate(dirs) for k,seq in zip('xv',p)
                          for i,a in enumerate(seq)})
    else:
        with np.load(path,allow_pickle=False) as f:
            dirs = [[[f[f'{j}{k}{i}'] for i in range(5)] for k in 'xv'] for j in range(2)]
    shifts,replays = {},{}
    for i,(name,(dx,dv)) in enumerate(zip(ARMS,dirs,strict=True)):
        require(np.array_equal(dx[0][0],initial[i]) and all(np.count_nonzero(b[:,28])==0 for b in dx),
                'No stage timing perturbation')
        linear = gl.check(neutral,X,V,r,dx,dv,initial[i])['limit']

        def moved(s):
            return u.curve.s.moved(X,dx,s),u.curve.s.moved(V,dv,s)
        P,Q = moved(1j*STEP)
        replay = u.peak(u.derivative(gl.residual(plus,P,Q)))
        direction = obs(plus,P,Q).imag/STEP
        diffs = []
        for h in H:
            fd = forward(base,*(obs(m.Clock(t,j*h,name),*moved(j*h)) for j in range(1,5)),h)
            diffs.append(float(abs(fd-direction).max()))
        require(max(replay,linear,*diffs)<=TOL,'Both full-equilibrium response checks')
        shifts[name] = direction.tolist()
        replays[name] = dict(linear=linear,replay=replay,readout=diffs)
    return dict(reversion=revert,limit=limit,edges=sum(z['branches'] for z in receipts),finite=gaps,
                checks=replays,base=base.tolist(),shift=shifts,sha=digest(path))


def run(lab,day,k):
    root = folder(lab)
    root.mkdir(parents=True,exist_ok=True)
    code,source = signature(),ref.signature()
    name = f'{day}_{k}'
    pilot = (day,k)==ref.PILOT
    if not pilot:
        require(read(root/'pilot.json')['code']==code,'Pilot before expansion')
    for ed in 'AB':
        t,x,v,key,review = ref.case.load(lab,day,k,ed,ref.folder(lab),source)
        signed,seal = ref.sealed(lab,day,k,source)
        require(review['passed'] and signed['numerical'] and signed['check']['support'],'Signed originals')
        with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
            row = tangent(t,x,v,key,root/(name+'.npz'),ed)
        u.marks.same(np.array(row['base'])[:,:10],np.array(signed['check']['values']),'Original marks')
        full = dict(code=code,source=seal,day=day,lane=k,**row)
        ref.save(root/(name+ed+'.json'),full)
        print(day,k,ed,row['limit'],row['finite'],row['checks'],flush=True)
    require(read(root/(name+'A.json'))==full,'Dual archived tangent')
    if pilot:
        ref.save(root/'pilot.json',dict(code=code,first=digest(root/(name+'A.json'))))


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve(),required=True)
    p.add_argument('--day',choices=ref.NEW,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    args = p.parse_args()
    run(args.lab,args.day,args.lane)
