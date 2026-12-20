"""Can price, output and revised plans match as a group? A fixed-filter outer bound."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog

from . import early_schedule as revision
from .record import (VERIFY,read,rows,require,close,check_hashes,fingerprints,finish,
                     private_directory,write_json)

pi = revision.pi
OUT = VERIFY/'lc_evidence_schedule_envelope_20261220.json'
FILES = [*revision.FILES,revision.OUT,Path(__file__).resolve()]
FIELDS = ['p_q','lag_q','p_p','lag_lag','p_lag','plan_q','p_plan','lag_plan','plan_plan']
PAIRS = [(0,2),(1,2),(0,0),(1,1),(0,1),(3,2),(0,3),(1,3),(3,3)]
PLAN = dict(window=pi.PLAN['window'],columns=FIELDS,groups=[2,5,8,9],max_rounds=240,
            precision=1e-7,guard=1e-6,scales=['diagonal','psd'],
            note='All covariance products divided by within-window output growth variance. '
                 'Market hull contains original and all single deletions. Model hull includes '
                 'all complete timing designs, variance mixtures and, separately, PSD covariance '
                 'with coefficients held fixed. Certificates recomputed from eigenvalues. '
                 'Post hoc descriptive support, not inference or a new equilibrium.')


def observed(base):
    path = base/'合同与生产_20261220/排产分解/正式核验/monthly.csv'
    records = rows(path,read(pi.empirical.OUT)['local_sha256']['monthly.csv'])[:28]
    require([r['month'] for r in records]==pi.empirical.months(*PLAN['window']),'Scope')
    y = np.array([[float(r[k]) for k in ('price','lag_price','book','plan')] for r in records])
    values = []
    for j in range(-1,len(y)):
        sample = y if j==-1 else np.delete(y,j,axis=0)
        Y = pi.center(sample)
        mat = Y.T@Y
        values.append([mat[a,b]/mat[2,2] for a,b in PAIRS])
    close(values[0][0]/np.sqrt(values[0][2]),pi.target()[0][0])
    close(values[0][1]/np.sqrt(values[0][3]),pi.target()[1][0])
    close(values[0][6]/np.sqrt(values[0][2]),pi.target()[0][1])
    close(values[0][7]/np.sqrt(values[0][3]),pi.target()[1][1])
    return np.array(values)


def inputs(source):
    ref = revision.validate(read(revision.OUT))
    path = source/'ir.csv'
    records = rows(path,ref['local_sha256']['ir.csv'])
    require([int(t['id']) for t in records]==list(range(44)),'Incomplete screen')
    for t,case in zip(records,ref['cases'],strict=True):
        arr = np.array(json.loads(t['impulse']))
        ir = arr[:,:-4].reshape((69,15,4))
        r = arr[0,-4:-1]
        (x,l,q,plan,u),gap = pi.expose(ir[:,[0,1,4],:].transpose(0,2,1))
        plan[np.arange(len(q)),np.arange(pi.START,pi.END)] += r
        z = [x,l,q,plan]
        meters = np.stack([pi.gram(z[i],z[j]) for i,j in PAIRS])
        B = pi.gram(q,q)
        require(np.min(np.linalg.eigvalsh(B))>1.e-16,'Output denominator')
        for name,i,j in [('now',0,6),('lag',1,7)]:
            norm = np.sqrt(meters[2+i].trace()*B.trace())
            close(meters[i].trace()/norm,case[name]['total'])
            close(meters[j].trace()/norm,case[name]['updated'])
        yield meters,B


def whiten(mats):
    """All unrestricted covariances can mix Rayleigh directions in output-variance units."""
    primary,free = [],[]
    for M,B in mats:
        w,V = eigh(B)
        K = V/np.sqrt(w)
        primary.extend((M.diagonal(axis1=1,axis2=2)/B.diagonal()).T)
        free.append(K.T@M@K)
    return np.array(primary),np.array(free)


def separation(data,pool,free):
    # ||w||_1<=1. t is below all data scores, s above the model scores.
    d = data.shape[1]
    emp = np.column_stack((-data,data,np.ones(len(data)),np.zeros(len(data))))
    cap = np.r_[np.ones(2*d),0.,0.]
    cost = np.r_[np.zeros(2*d),-1.,1.]
    for count in range(1,PLAN['max_rounds']+1):
        candidates = np.column_stack((pool,-pool,np.zeros(len(pool)),-np.ones(len(pool))))
        A = np.vstack((cap,emp,candidates))
        fit = linprog(cost,A_ub=A,b_ub=np.r_[1.,np.zeros(len(A)-1)],
                      bounds=[(0,None)]*(2*d)+[(None,None)]*2,method='highs',
                      options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        require(fit.success,fit.message)
        w = fit.x[:d]-fit.x[d:2*d]
        lower,upper = float((data@w).min()),float((pool@w).max())
        if free is not None:
            Q = np.einsum('ijab,j->iab',free,w)
            values,v = np.linalg.eigh(Q)
            run = values[:,-1]
            worst = int(run.argmax())
            upper = float(run[worst])
            viol = run>fit.x[-1]+PLAN['precision']
            if np.any(viol):
                dirs = v[viol,:,-1]
                extra = np.einsum('ijab,ia,ib->ij',free[viol],dirs,dirs)
                pool = np.vstack((pool,extra))
                continue
        else:
            worst = int((pool@w).argmax()//3)
        diff = lower-upper
        close(diff,-fit.fun,PLAN['precision']*2)
        return dict(weights=w.tolist(),lower=lower,upper=upper,gap=float(diff),rounds=count,
                    separated=bool(diff>PLAN['guard']),maximizer=worst,
                    minimum_at=int((data@w).argmin())-1)
    raise ValueError('Incomplete outer optimization')


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['solutions'])==8 and v['market']==pi.target(),'Scope')
    for (d,k),t in zip(((d,k) for d in PLAN['groups'] for k in PLAN['scales']),
                       v['solutions'],strict=True):
        w = np.array(t['weights'])
        require(t['d']==d and k==t['structure'] and len(w)==d and abs(w).sum()<=1.0000001
                and t['separated']==(t['gap']>PLAN['guard']) and 0<=t['maximizer']<44,'Witness')
        close(t['gap'],t['lower']-t['upper'])
    return v


def run(base,source,out):
    private_directory(out)
    sig = fingerprints(FILES)
    x = observed(base)
    mats = list(inputs(source))
    diagonal,unrestricted = whiten(mats)
    answers,detail = [],[]
    for d in PLAN['groups']:
        for kind in PLAN['scales']:
            free = None if kind=='diagonal' else unrestricted[:,:d]
            sol = separation(x[:,:d],diagonal[:,:d],free)
            w = np.array(sol['weights'])
            checks = []
            for i,(M,B) in enumerate(mats):
                gram = np.einsum('i,ijk->jk',w,M[:d])
                score = float(max(gram.diagonal()/B.diagonal()) if free is None else
                              max(eigh(gram,B,eigvals_only=True)))
                checks.append(score)
                detail.append(dict(d=d,kind=kind,id=i,score=score))
            close(max(checks),sol['upper'],1e-9)
            answers.append(dict(d=d,structure=kind,**sol))
            print(d,kind,round(sol['gap'],6),sol['rounds'],np.round(w,4),flush=True)
    require(sig==fingerprints(FILES),'Dependency changed')
    result = validate(dict(plan=PLAN,market=pi.target(),sha256_lf=sig,solutions=answers))
    market = [dict(omitted=j-1,**dict(zip(FIELDS,t.tolist(),strict=True))) for j,t in enumerate(x)]
    return finish(out,result,{'market.csv':market,'scores.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    rec = run(a.base,a.source,a.out)
    if a.publish:
        write_json(OUT,rec)
