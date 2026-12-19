"""Common price/volume conversion check with all past capacity and positive load costs."""
from calendar import monthrange
from pathlib import Path
import argparse
import numpy as np

from . import price_bounds as pair
from .record import (HERE, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     months, private_directory, read, require, write_json)

SCOPE = HERE/'price_history_scope.json'
PLAN = read(SCOPE)
OUT = VERIFY/'lc_evidence_price_history_20261220.json'
FILES = [*pair.FILES,pair.OUT,SCOPE,Path(__file__).resolve()]


def curves(p,q,j,err):
    y = pair.PLAN['cases'][j]
    c = pair.constants(y)
    n = len(p)
    p,q = p/max(p),q/max(q)
    prev = np.zeros(n)
    for i in range(1,n):
        prev[i] = .97*max(prev[i-1],q[i-1])
    f = np.exp(err)
    u = q[1:]*f**2/prev[1:]
    high = np.flatnonzero(u < 1.-PLAN['guard'])+1
    low = np.arange(1,n-2)
    upper = np.column_stack((c['upper']-.80*(1-u[high-1]**2),
            .15*((1+y['B'])*q[high]*f-q[high-1]/f),np.zeros(len(high)))) / p[high,None]
    lower = np.column_stack((np.full(len(low),c['lower']),
            c['gain']*(q[low]/f-q[low-1]*f),.80*c['gain']/.15*(q[low]/f/y['U'])**2)) / p[low,None]
    top = c['cap']*f
    require(np.all(upper[:,0]>0) and np.all(upper[:,0]+top*upper[:,1]>0),'Upper positivity')
    return top,high,low,upper,lower


def value(row,x):
    return row[...,0]+x*(row[...,1]+x*row[...,2])


def minimum(row,top):
    require(row[2]>=0.,'Convex')
    x = np.clip(-row[1]/(2.*row[2]),0.,top) if row[2] else (0. if row[1]>=0 else top)
    return float(value(row,x))


def optimize(top,H,L):
    # Minimize the maximum of convex-quadratic / positive affine ratios.
    # At x, the sign of the derivative of a maximizing pair rules out one half
    # of the interval. Independently certify the global lower bound at the end.
    def active(x):
        h,l = value(H,x),value(L,x)
        a,b = int(h.argmin()),int(l.argmax())
        require(l[b]>0.,'A positive lower envelope is required')
        rate = l[b]/h[a]
        slope = L[b,1]+2*x*L[b,2]-rate*H[a,1]
        return (a,b),rate,slope
    left,right = 0.,top
    for _ in range(PLAN['bisections']):
        x = (left+right)/2
        _,_,slope = active(x)
        if slope<0:
            left = x
        else:
            right = x
    x = (left+right)/2
    a,rate,slope = active(x)
    if x < 1e-13:
        x = 0.
    if x > top-1e-13:
        x = top
    a,rate,_ = active(x)
    target = float(rate-PLAN['guard'])
    candidates = [a,active(left)[0],active(right)[0]]
    def poly(key):
        h,l = key
        return L[l]-target*H[h]
    def grad(key):
        z = poly(key)
        return z[1]+2*x*z[2]
    lo,hi = min(candidates,key=grad),max(candidates,key=grad)
    den = grad(hi)-grad(lo)
    weight = float(np.clip(grad(hi)/den,0.,1.)) if den>0 else 1.
    proof = weight*poly(lo)+(1.-weight)*poly(hi)
    gap = minimum(proof,top)
    # The convex combination excludes the target if this is strictly positive.
    require(gap>1.e-12 and target>0.,'Missing separating polynomial')
    xs = np.linspace(0.,top,PLAN['grid'])
    def grid(Y):
        return Y@np.vstack([np.ones_like(xs),xs,xs**2])
    grid_min = float(np.min(np.max(grid(L),axis=0)/np.min(grid(H),axis=0)))
    require(grid_min>=target,'Grid challenge')
    return dict(top=float(top),x=float(x),rate=float(rate),certified=target,grid_min=grid_min,
                floor=max(0.,float(.5*np.log(target))),poly=proof.tolist(),
                gap=gap,weight=weight), (lo,hi)


def validate(rec):
    check_hashes(rec,FILES)
    old = pair.validate(read(pair.OUT))
    for a,b in zip(rec['results'],old['results'],strict=True):
        require(all(a[k]==b[k] for k in ('scenario','unit','window','delta')) and
                a['slack']>=b['slack'] and a['floor']+2e-9>=b['floor'],'Nested restrictions')
        if a['slack']:
            require(0<=a['x']<=a['top'] and a['grid_min']>=a['certified'] and
                    0<=a['weight']<=1 and minimum(np.array(a['poly']),a['top'])>0.,'Dual')
            close(a['certified'],a['rate']-PLAN['guard'],1e-13)
            close(a['floor'],max(0.,.5*np.log(a['certified'])),1e-13)
        else:
            require(a['floor']==0 and 'poly' not in a,'No forced slack')
    return rec


def run(base,out):
    sig = fingerprints(FILES)
    old = pair.validate(read(pair.OUT))
    _,levels = pair.data.empirical(base)
    p,q = np.exp(levels).T
    cal = months('2020-01','2025-09')
    days = np.array([monthrange(*map(int,z.split('-')))[1] for z in cal])
    results,detail = [],[]
    for row in old['results']:
        keys = {k:row[k] for k in ('window','unit','scenario','delta')}
        lo,hi = pair.PLAN['windows'][row['window']]
        y = q if row['unit']=='month' else q/days
        top,high,low,H,L = curves(p[lo:hi],y[lo:hi],row['scenario'],row['delta'])
        if len(high):
            a,duals = optimize(top,H,L)
            for k,(i,j) in enumerate(duals):
                detail.append(dict(**keys,
                    high=cal[lo+high[i]],low=cal[lo+low[j]],dual=(1-a['weight'] if k else a['weight']),
                    upper0=H[i,0],upper1=H[i,1],lower0=L[j,0],lower1=L[j,1],lower2=L[j,2]))
        else:
            a = dict(floor=0.)
        results.append(dict(**keys,slack=len(high),**a))
    rec = validate(dict(sha256_lf=sig,results=results))
    cols = list(dict.fromkeys(k for a in results for k in a))
    return finish(private_directory(out),rec,{'summary.csv':[{k:v.get(k) for k in cols} for v in results],
                                               'dual.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.base or args.out:
        require(args.base and args.out,'Full input')
        result = run(args.base,args.out)
        if args.publish:
            write_json(OUT,result)
    else:
        require(not args.publish,'Full run needed')
        result = validate(read(OUT))
    for z in result['results']:
        if z['unit']=='month' and z['scenario'] in (0,2):
            print(z['window'],z['scenario'],z['delta'],z['slack'],round(z['floor'],5))
