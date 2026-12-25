"""Does the time profile of output recover the source of route variation?

All data are in monthly log quantities or linear deviations. Each experiment
profiles one common variance, not one scaling per channel or per period.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import helmert,solve_triangular

from . import emp_screen as sc
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_shape_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*sc.FILES,sc.OUT,DOC,Path(__file__).resolve()]
N,B = PLAN['replications'],PLAN['start']
CASES = sc.sp.CASES
L = len(CASES)
HORIZONS = dict(zip(PLAN['levels'],('calibration','prior','routes'),strict=True))
VIEWS = {'routes':np.eye(3),'relative':np.array([[1.,0.,-1.],[0.,1.,-1.]])}


def contrast(n):
    """Remove each finite history's mean growth by orthonormal contrasts."""
    return helmert(n-1)@np.diff(np.eye(n),axis=0)


def innovations(z,n):
    t = z['W']
    responses = []
    for j in range(n+B):
        responses.append(z['M'][:3]@t)
        t = z['T']@t
    ages = np.arange(B,n+B)[:,None]-np.arange(n+B)
    table = np.where((ages>=0)[:,:,None,None],np.stack(responses)[ages],0.)
    return table.transpose(0,2,1,3).reshape(3*n,-1)


def weights(moment,change,view,noise):
    # Pooled output increment SD, before projecting onto relative outputs.
    U = np.kron(change,np.eye(3))@moment
    unit = .5*np.sum(U*U)/len(U)
    C = np.kron(change,view)
    H = C@moment
    V = (H@H.T)+(noise*noise*unit)*(C@C.T)
    eig = np.linalg.eigvalsh(V)
    cond = float(eig[-1]/eig[0]) if eig[0]>0 else None
    if cond is None or cond>PLAN['cond_max']:
        return None,cond
    ch = np.linalg.cholesky(V)
    W = solve_triangular(ch,np.eye(len(ch)),lower=True)
    return (W,float(2.*np.log(np.diag(ch)).sum()),float(unit)),cond


def project(levels,D,R):
    return (D@levels@R.T).reshape(len(levels),-1)


def scores(x,kernels):
    out = []
    for W,vol,_ in kernels:
        # Whitening via triangular solves in weights. Avoid subtracting
        # nearly collinear quadratic forms evaluated as x' inv(V) x.
        q = ((x@W.T)**2).mean(1)
        require(q.min()>0 and np.isfinite(q).all(),'Nondegenerate contrasts')
        out.append(vol+W.shape[0]*np.log(q))
    return np.column_stack(out)


def audit(root,folder):
    prev = sc.validate(read(sc.OUT))
    loaded = [sc.sp.load(folder,i) for i in range(L)]
    require(all(r['artifact']==record['artifact'] for (r,z),record in
                zip(loaded,prev['records'],strict=True)),'Identical local policies')
    rng = np.random.default_rng(PLAN['seed'])
    tape = rng.choice([-1.,1.],size=(N,B+max(HORIZONS),8))
    error = rng.choice([-1.,1.],size=(N,max(HORIZONS),3))
    # Finitely many predicted and observed contrasts. No fitted shocks.
    runs = np.stack([sc.simulate(z,i,tape)[:,:,:3] for i,(_,z) in enumerate(loaded)])
    details,confusion,designs = [],[],[]
    for n,key in HORIZONS.items():
        D = contrast(n)
        levels = np.vstack([sc.historic(root,key,d)[:,:,:3] for d in (False,True)])
        moments = [innovations(z,n) for _,z in loaded]
        for label,R in VIEWS.items():
            x = project(levels,D,R)
            raw = project(runs[:,:,:n].reshape(-1,n,3),D,R)
            errors = project(error[:,:n],D,R)
            for noise in PLAN['measurement']:
                spec = dict(levels=n,view=label,noise=noise)
                row = dict(spec)
                kernels,conditions = zip(*(weights(u,D,R,noise) for u in moments),strict=True)
                row['bad'] = [i for i,z in enumerate(kernels) if z is None]
                row['max_condition'] = max((c for c in conditions if c is not None),default=None)
                designs.append(row)
                if row['bad']:
                    print('Excluded entire design',spec,row['bad'],flush=True)
                    continue
                observed = scores(x,kernels)
                pred = np.argmin(observed,axis=1)
                errors_by_case = np.repeat([noise*np.sqrt(k[2]) for k in kernels],N)
                sample = raw+np.tile(errors,(L,1))*errors_by_case[:,None]
                score = scores(sample,kernels).reshape(L,N,L)
                match = np.argmin(score,axis=2)
                correct = np.sum(match==np.arange(L)[:,None],axis=1)
                fam = np.asarray(sc.KEYS)
                family = np.sum(fam[match]==fam[:,None],axis=1)
                row.update(monthly=int(pred[0]),daily=int(pred[1]),min_family=int(min(family)),
                           min_joint=int(min(correct)),pass_family=int(sum(family>=N*PLAN['cutoff'])),
                           pass_joint=int(sum(correct>=N*PLAN['cutoff'])),
                           mean_family=float(family.mean()/N),mean_joint=float(correct.mean()/N),
                           common=int(correct[0]),monthly_correct=int(correct[pred[0]]),
                           monthly_family=int(family[pred[0]]))
                for i in range(L):
                    details.append(dict(spec,i=i,cond=conditions[i],monthly=observed[0,i],
                                        daily=observed[1,i],family=family[i],joint=correct[i],
                                        log_sd=np.log(kernels[i][2])/2))
                    bins = np.bincount(match[i],minlength=L)
                    confusion.append(dict(spec,i=i,**{'as_'+str(j):a for j,a in enumerate(bins)}))
                print(row,flush=True)
    info = dict(plan=PLAN,sha256_lf=fingerprints(FILES),designs=designs,
                candidates=L,estimation=False,retrospective=True)
    return info,{'confusion.csv':confusion,'scores.csv':details}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['designs'])==18 and not v['estimation']
            and v['retrospective'] and v['candidates']==L,'All screens')
    require([(r['levels'],r['view'],r['noise']) for r in v['designs']]==
            [(n,label,p) for n in HORIZONS for label in VIEWS for p in PLAN['measurement']],
            'Complete fixed order')
    for r in v['designs']:
        if r['bad']:
            require('monthly' not in r and 'daily' not in r,'Invalid condition exclusion')
        else:
            require(r['max_condition']<=PLAN['cond_max'] and
                    0<=r['pass_joint']<=r['pass_family']<=L and
                    0<=r['min_joint']<=r['min_family']<=N and
                    0<=r['mean_joint']<=r['mean_family']<=1. and
                    0<=min(r['monthly'],r['daily'])<=max(r['monthly'],r['daily'])<L,
                    'Power and selections')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    info,tables = audit(args.root,args.folder)
    validate(finish(private_directory(args.out),info,tables))
    if args.publish:
        write_json(OUT,info)
    else:
        require(info==read(OUT),'Exact reproduction')
