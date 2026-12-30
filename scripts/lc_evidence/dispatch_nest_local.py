"""#946. Local derivatives of a fixed conversion with final assembly."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_nest_model as m, dispatch_formula_local as previous,
               dispatch_nest_conversion as conv)
from .record import ROOT, read, digest, require, fingerprints

screen,local,u,ref = previous.screen,previous.local,previous.u,previous.ref
gl,H,STEP,OBS,obs = previous.gl,previous.H,previous.STEP,previous.OBS,previous.obs
REG = ROOT/'references/lc_evidence_dispatch_nest_screen_20261230.json'
FILES = list(dict.fromkeys([*previous.FILES,*m.FILES,REG,Path(__file__).resolve(),
                            Path(previous.__file__),conv.PUBLIC,*conv.FILES]))
TOL = 1.e-8


def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private cases only')
    return lab/'结构续验_20261230'/'嵌套'/'signed'


def signature():
    a = read(REG)
    require(a['id']==946 and tuple(a['cases'])==ref.NEW and tuple(a['inputs'])==m.CHANNELS
            and tuple(a['steps'])==H and a['threshold']==TOL and a['pairs']==8 and
            a['bounds']==[0,1] and a['band']==.01 and read(conv.PUBLIC)['robust']
            and a['material']==read(conv.anchor.PUBLIC)['anchor']['share'],'Signed split and prior')
    return u.marks.canonical(fingerprints(FILES))


def static(t,x,v,share):
    model = m.Nested(t,1.,share)
    f0,L0,N0,Y0 = model.norm
    a = .25/share
    n = .85-a
    checks = []
    for b,d in zip(x,v,strict=True):
        z,old = model.allocation(b,d),t.allocation(b,d)
        U = z['ds']+z['picked']
        M = U/(f0+L0)
        R = z['yb']*z['pb']
        V = z['flex_price']*U
        labor = M*(a-.25)*N0/.6
        assembly = z['nd']-labor
        checks.extend([M-z['material'],assembly-z['nassembly'],
                       z['yb']/Y0-M**a*(assembly/(N0*n/.6))**n,
                       z['w']*assembly-n*R,a*R-z['w']*labor-V,
                       z['w']*z['nd']+V-.85*R,z['pool_marginal_l']-z['flex_price'],
                       z['next_bonds'].sum(1)-old['next_bonds'].sum(1)])
        require(min(assembly.min(),labor.min(),M.min())>0.,'Two distinct production tasks')
    return max(float(abs(a).max()) for a in checks)


def direction(t,x,v,share,channel,zero):
    g = m.Nested(t,1j*STEP,share,channel)
    X,V = [[a.astype(complex) for a in seq] for seq in (x,v)]
    r = u.derivative(gl.residual(g,X,V))

    def at(h):
        return gl.residual(m.Nested(t,h,share,channel),x,v)
    diff = [u.error(r,local.partial(at,h,zero)) for h in H]
    require(max(diff)<=TOL,'One-sided forcing checks')
    return r,diff


def tangent(t,x,v,path,ed):
    share = read(REG)['material']
    neutral = m.Nested(t,0.,share)
    base = obs(neutral,x,v)
    zero = gl.residual(neutral,x,v)
    direct = gl.residual(t,x,v)
    revert = u.error(zero,direct)
    limit = max(u.peak(zero),neutral.measure(x,v)['limit'])
    identity = static(t,x,v,share)
    require(revert==0. and limit<=TOL and identity<=1.e-11,'Exact reversion and terminal technology')
    cols,finite = zip(*(direction(t,x,v,share,e,zero) for e in m.CHANNELS))
    if ed=='A' and not path.exists():
        dirs = gl.solve(neutral,x,v,cols)
        with path.open('xb') as f:
            np.savez(f,**{f'{j}{k}{i}':a for j,p in enumerate(dirs) for k,seq in zip('xv',p)
                          for i,a in enumerate(seq)})
    else:
        with np.load(path,allow_pickle=False) as f:
            dirs = [[[f[f'{j}{k}{i}'] for i in range(5)] for k in 'xv'] for j in range(3)]
    shifts,replays = {},{}
    for name,r,(dx,dv) in zip(m.CHANNELS,cols,dirs,strict=True):
        require(np.count_nonzero(dx[0])==0,'Fixed opening')
        linear = gl.check(neutral,x,v,r,dx,dv)['limit']

        def moved(s):
            return u.curve.s.moved(x,dx,s),u.curve.s.moved(v,dv,s)
        P,Q = moved(1j*STEP)
        g = m.Nested(t,1j*STEP,share,name)
        replay = u.peak(u.derivative(gl.residual(g,P,Q)))
        shift = obs(g,P,Q).imag/STEP
        diffs = []
        for h in H:
            fd = local.forward(base,*(obs(m.Nested(t,j*h,share,name),*moved(j*h))
                                       for j in range(1,5)),h)
            diffs.append(float(abs(fd-shift).max()))
        require(max(replay,linear,*diffs)<=TOL,'Full-equilibrium response checks')
        shifts[name] = shift.tolist()
        replays[name] = dict(linear=linear,replay=replay,readout=diffs)
    z,a,b = [np.array(shifts[k]) for k in m.CHANNELS]
    add = float(abs(z-a-b).max())
    require(add<=TOL,'Partial derivatives add at common equilibrium')
    return dict(reversion=revert,limit=limit,static=identity,finite=list(finite),add=add,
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
            row = tangent(t,x,v,root/(name+'.npz'),ed)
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
