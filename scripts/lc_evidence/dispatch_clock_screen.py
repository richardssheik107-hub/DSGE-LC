"""#929. Same-address first-order distances and independent historical curvature."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_recipe_solve as q, dispatch_clock_local as local
from .record import ROOT, VERIFY, read, digest, require, fingerprints

u,ref = local.u,local.ref
PUBLIC = VERIFY/local.REG.name
FILES = list(dict.fromkeys([*local.FILES,*q.FILES,q.PUBLIC,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_clock_screen.py']))
SETS = dict(core=(0,1,2,3), stock_strip=(1,2,4,5), together=tuple(range(6)))


def signature():
    local.signature()
    q.verify(read(q.PUBLIC))
    return u.marks.canonical(fingerprints(FILES))


def rowdist(x,d,y,cap=1.):
    """Lower bounds. Signed uses closure at zero, never certifies a hit."""
    require(x.shape==d.shape==y.shape and x.ndim==1 and x.size>=1 and 0.<=cap<=1.
            and np.isfinite([x,d,y]).all(),'Same address and a nonnegative finite support')
    e = x-y
    f,g = np.r_[e,-e],np.r_[d,-d]
    den = g[:,None]-g
    ii,jj = np.nonzero(np.triu(den!=0.,k=1))
    cross = (f[jj]-f[ii])/den[ii,jj]

    def distance(lo,hi):
        ss = np.r_[lo,hi,cross[(cross>lo)&(cross<hi)]]
        return float(np.min(np.max(abs(e[None,:]+ss[:,None]*d),axis=1))-.01)
    lo,hi = 0.,cap
    for a,b,c in zip(x,d,y,strict=True):
        if c==0.:
            if b!=0.:
                lo,hi = max(lo,-a/b),min(hi,-a/b)
            elif a!=0.:
                lo,hi = 1.,-1.
        elif b*np.sign(c)>0.:
            lo = max(lo,-a/b)
        elif b*np.sign(c)<0.:
            hi = min(hi,-a/b)
        elif a*np.sign(c)<0.:
            lo,hi = 1.,-1.
    easy = float(np.max(abs(e)-cap*abs(d))-.01)
    return easy,distance(0.,cap),distance(lo,hi) if lo<=hi else None


def gaps(x,d,y,cap=1.):
    require(x.shape==d.shape==(64,6) and y.shape==(6,),'Keep every scenario')
    out = {}
    for name,cols in SETS.items():
        xy = y[list(cols)]
        r = [rowdist(a,b,xy,cap) for a,b in zip(x[:,cols],d[:,cols],strict=True)]
        signed = [s for _,_,s in r if s is not None]
        out[name] = dict(optimistic=min(a for a,_,_ in r),one_h=min(a for _,a,_ in r),
                         sign_closure=min(signed) if signed else None,possible_sign=len(signed))
    return out


def metrics(x,y):
    mark = u.score.metrics(x[:,:4],y[:4],np.zeros(4))
    common = x[:,8:10].mean(1)-y[4:].mean()
    return np.r_[mark['energy'],mark['distance'],mark['half_spread'],mark['crps'],
                 abs(x[:,:4].mean(0)-y[:4]),np.mean(common**2)]


def outcomes(x,b,y):
    require(x.shape==b.shape and x.shape[0]==64 and x.shape[1]>=10,'Columns')
    cols = [0,1,2,3,8,9]
    start = metrics(x,y)
    slopes = [local.forward(start,*(metrics(x+k*h*b,y) for k in range(1,5)),h).tolist() for h in local.H]
    return dict(bounds=gaps(x[:,cols],b[:,cols],y),slopes=slopes)


def review(lab):
    code = signature()
    data = [u.marks.archive(lab,e)[1] for e in 'AB']
    root = local.folder(lab)
    records,curves,old,paths = [],{},{},[]
    for day in ref.NEW:
        batch,delta,actual = [],[],[]
        for k in range(8):
            name = f'{day}_{k}'
            a = read(root/(name+'A.json'))
            require(a==read(root/(name+'B.json')) and a['code']==local.signature()
                    and (a['day'],a['lane'])==(day,k) and digest(root/(name+'.npz'))==a['sha']
                    and a['edges']==18720,'Signed zero and directions')
            z = read(u.folder(lab)/(name+'A.json'))
            require(z==read(u.folder(lab)/(name+'B.json')) and z['code']==u.signature(),'Original directions')
            path = q.folder(lab)/day/f'pair{k}'/'verify.json'
            v = read(path)
            paths.append(digest(path))
            require(v['numerical'] and v['financial'] and v['input']['day']==day
                    and v['input']['lane']==k,'Complete prior endpoint')
            u.marks.same(np.asarray(a['base'])[:,:16],np.asarray(z['base'])[:,:16],'Same opening')
            batch.append(a)
            delta.extend(z['shift'])
            actual.extend(v['values'])
        records.extend(batch)
        x = np.vstack([r['base'] for r in batch])
        d = np.asarray(delta)[:,:16]
        rem = abs(np.asarray(actual)[:,:16]-x[:,:16]-d)
        curves[day] = {}
        old[day] = dict(remainder=float(rem[:,[1,2,8,9]].max()))
        for e in local.ARMS:
            b = np.vstack([r['shift'][e] for r in batch])
            curves[day][e] = dict(average=b.mean(0).tolist(),peak=abs(b).max(0).tolist())
            for mark in u.marks.MARKS:
                y = data[0][day][mark][0]
                u.marks.same(y,data[1][day][mark][0],'Actual targets')
                curves[day][e][mark] = outcomes(x,b,y)
                old[day][mark] = outcomes(x[:,:16],d,y)['bounds']['stock_strip']
    require(u.marks.canonical(paths)==read(q.PUBLIC)['private'],'Prior pilot receipts')
    checks = {k:max(float(np.max(r[k])) for r in records) for k in ('reversion','limit','finite')}
    checks.update({k:max(float(np.max(r['checks'][e][k])) for r in records for e in local.ARMS)
                   for k in ('linear','replay','readout')})
    return dict(id=929,source=code,private=u.marks.canonical(records),pairs=len(records),
                edges=sum(r['edges'] for r in records),checks=checks,before=old,local=curves,
                nonlinear=False)


def validate(a):
    require(set(a)=={'optimistic','one_h','sign_closure','possible_sign'} and
            0<=a['possible_sign']<=64 and np.isfinite([a['optimistic'],a['one_h']]).all() and
            a['optimistic']<=a['one_h']+1.e-12 and a['one_h']>=-.01 and
            ((a['sign_closure'] is None and not a['possible_sign']) or
             (a['possible_sign'] and a['sign_closure'] is not None and
              np.isfinite(a['sign_closure']) and a['one_h']<=a['sign_closure']+1.e-12)),
            'Distances and closed-sign bounds')


def verify(z):
    require(z['id']==929 and z['source']==signature() and len(z['private'])==64 and
            z['pairs']==16 and z['edges']==299520 and z['nonlinear'] is False and
            set(z['checks'])=={'reversion','limit','finite','linear','replay','readout'}
            and all(0<=a<=local.TOL for a in z['checks'].values()) and
            set(z['local'])==set(z['before'])==set(ref.NEW),'Full local receipt')
    for day in ref.NEW:
        prior = z['before'][day]
        require(0<=prior['remainder']<1. and set(z['local'][day])==set(local.ARMS),'Cases')
        for mark in u.marks.MARKS:
            validate(prior[mark])
            for entry in local.ARMS:
                a = z['local'][day][entry]
                require(np.shape(a['average'])==np.shape(a['peak'])==(len(local.OBS),)
                        and np.isfinite([a['average'],a['peak']]).all()
                        and (abs(np.array(a['average']))<=np.array(a['peak'])+1.e-12).all()
                        and np.shape(a[mark]['slopes'])==(2,12) and np.isfinite(a[mark]['slopes']).all()
                        and set(a[mark]['bounds'])==set(SETS),'All signals and metrics')
                for b in a[mark]['bounds'].values():
                    validate(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = review(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'New batch')
        ref.save(PUBLIC,z)
    require(z==read(PUBLIC),'Signed diagnostic')
    print(z['checks'],z['before'])


if __name__=='__main__':
    main()
