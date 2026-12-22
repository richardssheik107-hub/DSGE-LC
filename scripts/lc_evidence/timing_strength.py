"""How large can all four signed correlations be simultaneously?"""
import argparse
import heapq
from pathlib import Path

import numpy as np

from . import timing_simplex as ts
from .record import VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,write_json

OUT = VERIFY/'lc_evidence_timing_strength_20261223.json'
FILES = [*ts.FILES,ts.OUT,Path(__file__).resolve()]
PLAN = dict(precision=1.e-4,guard=1.e-10,modes=['sum','energy','instant'],
            score='Minimum of corr(P,Q), -corr(P,S), corr(P,b) and corr(P,b)-corr(b,Pnext). '
            'Instant allows arbitrary nonnegative demand variance today with no advance news. '
            'An upper bound on a common strength, not a fitted mechanism.')


def choices(h,mode):
    if mode!='instant':
        return ts.restrict(h,mode)
    # t = relative variance/(1+relative variance), other costs unchanged.
    # Quadratic interpolation exactly reproduces a line on the simplex.
    a,c = h[:,0,0],h[:,3,3]+h[:,4,4]
    pair = np.column_stack([a,c])
    return .5*(pair[:,:,None]+pair[:,None,:])


def ceiling(T):
    """All vertex products in the cell bound each variance and cross moment."""
    lo,hi = T.min(axis=(1,2)),T.max(axis=(1,2))
    def upper(x,i,j):
        den = lo if x>0 else hi
        if min(den[i],den[j])<=0:
            return 1.
        return min(1.,float(x/np.sqrt(den[i]*den[j])))
    now = upper(hi[2],4,7)
    basic = min(upper(hi[0],4,5),upper(-lo[1],4,6),now,now+upper(-lo[3],8,7))
    if lo[4:].min()<=0:
        return basic+PLAN['guard']
    # Joint first-order range over the same barycentric products, plus an
    # absolute Taylor remainder for x/sqrt(a*b). This retains cancellations.
    c = (lo+hi)/2
    d = (hi-lo)/2
    def major(k,i,j,sign=1):
        X,A,B = c[k],c[i],c[j]
        z = (T[k]-.5*X*((T[i]-A)/A+(T[j]-B)/B))*(sign/np.sqrt(A*B))
        ra,rb = d[i]/lo[i],d[j]/lo[j]
        R = (.5*d[k]*(ra+rb)+(abs(X)+d[k])*(.375*(ra*ra+rb*rb)+.25*ra*rb))/np.sqrt(lo[i]*lo[j])
        return z+R
    b = major(2,4,7)
    joint = min(major(0,4,5).max(),major(1,4,6,-1).max(),b.max(),(b+major(3,8,7,-1)).max())
    return min(basic,joint)+PLAN['guard']


def split(c):
    if len(c)==2:
        a,b = c
        m = (a+b)/2
        return [np.array([a,m]),np.array([m,b])]
    a,b,d = c
    l,r,t = (a+b)/2,(b+d)/2,(d+a)/2
    return [np.array(u) for u in ([a,l,t],[b,r,l],[d,t,r],[l,r,t])]


def frontier(G):
    def score(w):
        return min(ts.ratios(w@G@w))
    best,where = -3.,None
    serial = 0
    queue = []
    u = np.eye(G.shape[1])
    for w in u:
        if score(w)>best:
            best,where = score(w),w
    heapq.heappush(queue,(-ceiling(u@G@u.T),serial,u))
    while -queue[0][0]>best+PLAN['precision']:
        _,_,c = heapq.heappop(queue)
        for b in split(c):
            w = b.mean(axis=0)
            s = score(w)
            if s>best:
                best,where = s,w
            top = ceiling(b@G@b.T)
            require(s<=top+PLAN['guard'],'Bound')
            serial += 1
            heapq.heappush(queue,(-top,serial,b))
        require(serial<200000,'Unclosed region')
    return dict(lower=best,upper=max(best,-queue[0][0]),coordinates=where.tolist(),
                signs=ts.ratios(where@G@where),cells=serial+1)


def solve(src):
    for name,group in src['cases'].items():
        for item in group['items']:
            for period,b in item['periods'].items():
                h = np.asarray(b['moments'])
                for mode in PLAN['modes']:
                    r = frontier(choices(h,mode))
                    if mode!='instant':
                        ref = b[mode]['search']['result']
                        require(not (ref=='possible' and r['upper']<=0) and
                                not (ref=='excluded' and r['lower']>0),'Signs')
                    yield dict(production=name,j=item['j'],period=period,mode=mode,**r)


def validate(v,again=False):
    check_hashes(v,FILES)
    src = ts.validate(read(ts.OUT))
    require(v['plan']==PLAN and len(v['solutions'])==270,'Scope')
    for k,z in enumerate(v['solutions']):
        i,j = divmod(k,54)
        pos,slot = divmod(j,6)
        name = ts.ns.PLAN['sources'][i]
        key = list(ts.PLAN['intervals'])[slot//3]
        mode = PLAN['modes'][slot%3]
        require([z[l] for l in ['production','j','period','mode']]==[name,11*pos,key,mode],'Ordering')
        h = np.asarray(src['cases'][name]['items'][pos]['periods'][key]['moments'])
        G = choices(h,mode)
        w = np.asarray(z['coordinates'])
        close(w.sum(),1.,1.e-12)
        require(min(w)>=0 and 0<=z['upper']-z['lower']<=PLAN['precision']+1.e-12,'Coordinates')
        close(abs(np.subtract(z['signs'],ts.ratios(w@G@w))).max(),0.,1.e-11)
        close(min(z['signs']),z['lower'],1.e-11)
        if again:
            r = frontier(G)
            for k in ('lower','upper'):
                close(r[k],z[k],1.e-9)
    return v


def run(out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),solutions=list(solve(ts.validate(read(ts.OUT)))))
    return finish(out,validate(v),{'limits.csv':v['solutions']})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.out is None:
        require(not a.publish,'Provide output')
        validate(read(OUT),True)
    else:
        v = run(a.out)
        if a.publish:
            write_json(OUT,v)
