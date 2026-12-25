"""Leading equilibrium portfolios subject to a common scenario quantity allowance."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from . import live_scale as base
from .record import ROOT,VERIFY,read,require,write_json,private_directory,fingerprints,digest

DOC = ROOT/'references/lc_evidence_live_limits_20261225.json'
P = read(DOC)
EARLY = DOC.with_name('lc_evidence_live_interest_prior_20261225.json')
FILES = list(dict.fromkeys([*base.FILES,DOC,EARLY,VERIFY/EARLY.name,Path(__file__).resolve()]))
CASES = list(product(P['ids'],P['families'],P['settings']))


def sizes():
    from . import live_interest as interest
    raw = interest.prior()
    require(all(raw[f]['n']==5 for f in P['families']),'Complete pre-window')
    return {(f,k):float(raw[f][k]) for f in P['families'] for k in P['settings']}


def project(u,limit):
    """Project a stack of three holdings onto zero sum and symmetric boxes.

    The maximal absolute centered coordinate, if infeasible, binds first.
    The other two must share its opposite; each then lies in a segment
    between zero and that opposite. Return the clearing multiplier too.
    """
    require(limit>0 and u.ndim==2 and u.shape[1]==3,'Quantity constraint')
    avg = u.mean(1)
    x = u-avg[:,None]
    i = np.arange(len(u))
    a = abs(x.real).argmax(1)
    sign = np.where(x[i,a].real>0,1.,-1.)
    bind = abs(x[i,a].real)>limit
    j,k = (a+1)%3,(a+2)%3
    # Keep the imaginary part on the selected smooth face.
    diff = u[i,j]-u[i,k]
    second = abs(diff.real)>limit
    diff = np.where(second,limit*np.sign(diff.real),diff)
    bound = np.empty_like(x)
    bound[i,a] = sign*limit
    bound[i,j] = (-sign*limit+diff)*.5
    bound[i,k] = (-sign*limit-diff)*.5
    free = np.where(sign*diff.real>0,j,k)
    multiplier = np.where(second,u[i,free],(u[i,j]+u[i,k]+sign*limit)*.5)
    return np.where(bind[:,None],bound,x),np.where(bind,multiplier,avg)


def kkt(h,q,limit,price):
    """KKT residual independent of the projection, for real arrays."""
    gap = q-np.asarray(price)[...,None]
    required = np.where(h>=limit-1e-10,np.maximum(-gap,0.),
                        np.where(h<=-limit+1e-10,np.maximum(gap,0.),abs(gap)))
    return np.maximum.reduce([np.max(required,axis=-1),abs(h.sum(-1)),np.max(abs(h),axis=-1)-limit])


def faces(a,b,limit):
    """Enumerate all nonempty faces; need at least one interior trader."""
    spread = np.array([[1.,0.],[0.,1.],[-1.,-1.]])
    answers = []
    for face in product((-1,0,1),repeat=3):
        f = np.array(face)
        if not np.any(f==0):
            continue
        matrix = np.column_stack([np.where(f[:,None]==0,b,spread),-(f==0).astype(float)])
        rhs = np.where(f==0,-a,limit*f)
        if np.linalg.matrix_rank(matrix)!=3:
            continue
        y = np.linalg.solve(matrix,rhs)
        h = spread@y[:2]
        q = a+b@y[:2]
        if kkt(h,q,limit,y[2])>1e-9:
            continue
        if not any(abs(h-r[0]).max()<=1e-9 for r in answers):
            answers.append((h,float(y[2])))
    require(len(answers)==1,'Finite affine active-face candidate count '+str(len(answers)))
    return answers[0]


def pricing(m,h):
    sol = base.s.re.solve_linear(m,h[:2])
    _,p,q = m.covariance(sol)
    return sol,p,q[1:]


def family(m):
    zero = pricing(m,np.zeros(2))
    qa = pricing(m,np.array([m.c0.q,0.]))
    qb = pricing(m,np.array([0.,m.c0.q]))
    a = zero[2]
    b = np.column_stack([qa[2]-a,qb[2]-a])/m.c0.q
    dr = np.array([[1.,0.,-1.],[0.,1.,-1.]])@b
    sym = -.5*(dr+dr.T)
    require(np.linalg.eigvalsh(sym)[0]>0.,'Monotonicity of candidate covariance map')
    return a,b,zero[1]


def solve(m,case,ratio,affine):
    i,f,k = case
    limit = m.c0.q*ratio
    a,b,ref = affine
    h,price = faces(a,b,limit)
    sol,spot,q = pricing(m,h)
    unit = m.risk_scale**2*m.c0.spot
    choice,qstar = project((h+q/unit)[None],limit)
    faceerr = float(kkt(h,q,limit,price)/unit)
    cross = max(float(abs(h-choice[0]).max()),float(abs(price/unit-qstar[0])))
    check = float(max(abs(q-a-b@h[:2]).max(),abs(spot-ref).max()))
    require(faceerr<P['tolerance']['prices'] and cross<P['tolerance']['prices'] and
            check<1e-10 and abs(h.sum())<1.e-12,'Re-solved valuation/KKT')
    if base.CASES[i][1]=='none':
        M,tests = base.s.screens(m,sol)
        M = np.vstack([M,M[6]@sol['transition']])
    else:
        M,tests = base.b.derivatives(m,sol)
    steady = m.core.stationary_check(sol)
    slack = m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(h[2])
    roots = np.abs(sol['closed_eigenvalues'])
    linear = sol['linear_equation_max_residual']
    require(steady<1e-10 and slack>0 and np.sum(abs(roots-1)<2e-7)==3 and linear<1e-8,
            'Local checks')
    rec = dict(case=list(case),ratio=ratio,limit=float(limit),price_shift=price,
               scale=float(max(abs(h))/m.c0.q),h=h.tolist(),face=np.where(abs(h)>=limit-1e-10,
               np.sign(h),0.).astype(int).tolist(),surplus=(q-price).tolist(),covariances=q.tolist(),
               faceerr=faceerr,projection=cross,identity=check,steady=float(steady),linear=float(linear),
               margin=float(slack),var=float(spot@spot),**tests)
    return rec,dict(h=h,G=sol['policy'],T=sol['transition'],M=M,W=m.shock,signs=m.signs)


def load(folder,case):
    path = folder/str(case[0])/(case[1]+'_'+case[2]+'.npz')
    rec = read(path.with_suffix('.json'))
    require(rec['sha256_lf']==fingerprints(FILES) and rec['case']==list(case)
            and rec['artifact']==digest(path),'Coefficients')
    with np.load(path,allow_pickle=False) as f:
        data = dict(f)
    require(all(np.isfinite(v).all() for v in data.values()),'Finite')
    return rec,data


def run(run,folder,ids):
    config = base.settings(run)
    levels = sizes()
    for i in ids:
        dest = private_directory(folder/str(i))
        m = base.model(base.CASES[i],config)
        affine = family(m)
        for _,f,k in [r for r in CASES if r[0]==i]:
            path = dest/(f+'_'+k+'.npz')
            try:
                meta,z = solve(m,(i,f,k),levels[f,k],affine)
            except (ArithmeticError,ValueError,AssertionError,RuntimeError,np.linalg.LinAlgError) as e:
                write_json(path.with_suffix('.json'),dict(case=[i,f,k],exception=type(e).__name__,
                           reason=str(e),sha256_lf=fingerprints(FILES)))
                print('Failed',i,f,k,str(e),flush=True)
                continue
            with path.open('xb') as handle:
                np.savez_compressed(handle,**z)
            write_json(path.with_suffix('.json'),dict(**meta,artifact=digest(path),sha256_lf=fingerprints(FILES)))
            load(folder,(i,f,k))
            print(i,f,k,meta['face'],meta['scale'],meta['faceerr'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',choices=P['ids'],default=P['ids'])
    run(**vars(p.parse_args()))
