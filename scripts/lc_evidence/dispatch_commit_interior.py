"""#801. A single small displacement of a witnessed allocation, no optimizer retry."""
import argparse
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning

from . import dispatch_commit_point_summary as prior
from .record import ROOT,read,require,fingerprints,digest


job = prior.job
p = prior.p
old = job.old
REG = ROOT/'references/lc_evidence_dispatch_commit_interior_20261229.json'
FILES = [*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]
FOLDER = 'boundary801'
T = 1.e-8
EPS = 1.e-9
STEP = 1.e-4
U = 1.e-7


def signature():
    require(read(REG)['precision']==dict(raw=T,physical=EPS,band=.01,direction=1.e-10,
            seek=U,guard=T,step=STEP,unit=U),'Fixed inward displacement')
    return old.canonical(fingerprints(FILES))


def ratio(c):
    z = c['b']['z']
    s,t = c['s'],c['t']
    j = t+1
    P,Q,I = (c[k] for k in ('P','Q','I'))
    r = I[0]+(z['held1'][s]+z['reserve1'][s])*p.E
    h = I[j]+(z['held2'][s,t]+z['reserve2'][s,t])*p.E
    left = np.vstack([P[0],Q[0],r,p.B[23],P[j],Q[j],h])
    right = np.vstack([z['P']*p.E,z['Q']*p.E,z['stock']*p.E,P[0],P[0],Q[0],r])
    truth = c['b']['truth']
    lo,hi,_,_ = old.cap.market._log_band(truth)
    flat = lambda x:np.r_[x[0],x[1,:3]]
    return left,right,flat(lo),flat(hi),abs(flat(truth))<=1.e-10


def inward(R):
    a,b,lo,hi,same = R
    l = np.where(same,-5.e-11,lo+U)
    h = np.where(same,5.e-11,hi-U)
    require(np.all(h>l),'Nonempty contracted bands')
    return np.vstack([np.exp(l[:,None])*b-a,a-np.exp(h[:,None])*b])


def distance(R,x):
    a,b,lo,hi,same = R
    if np.min(np.r_[a@x,b@x])<=0.:
        return -1.
    r = np.log((a@x)/(b@x))
    return float(np.min(np.minimum(r-lo,hi-r)[~same],initial=1.))


def single(c,x,R):
    eq,de,limit,dl,net = p.residual(c,x)
    lines = np.vstack([c['linear'],inward(R)])
    # Solve for deviations from x, in units of 1e-7. No earnings objective.
    A = np.vstack([lines[:,:32],-dl[:9,:32],-dl[9:,:32]])
    upper = np.r_[-(lines@x),net,limit[9:]]/U
    l1 = np.eye(32)
    C = np.column_stack([np.vstack((l1,-l1)),-np.ones(64)])
    rows = np.vstack([np.column_stack([A,np.zeros(len(A))]),C])
    rhs = np.r_[upper,np.zeros(64)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',
                                category=OptimizeWarning)
        trial = linprog(np.eye(33)[-1],A_ub=rows,b_ub=rhs,
            A_eq=np.column_stack([de[:,:32],np.zeros(3)]),b_eq=-eq/U,
            bounds=[(None,None)]*32+[(0.,STEP/U)],method='highs-ds',
            options={'threads':1,'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
    if not trial.success:
        return None,dict(status=int(trial.status),message=str(trial.message))
    y = x.copy()
    y[:32] += U*trial.x[:32]
    return y,dict(status=0,norm=float(abs(x-y).max()))


def assess(c,y):
    result = job.assess(c,y)
    edge = distance(ratio(c),y)
    return dict(post=result,distance=edge,inside=bool(result['strict'] and edge>T))


def source(lab,lane):
    a = read(prior.PUBLIC)
    prior.verify(a)
    folder = lab/job.FOLDER
    seal = folder/'paired.json'
    require(digest(seal)==a['archive'],'All paired #797 outcomes')
    path = folder/f'check{lane}.json'
    require(digest(path)==read(seal)['files'][path.name],'Incoming profile checks')
    ledger = read(path)
    require(ledger['source']==prior.code(),'Unchanged upstream')
    points = {}
    for name,h in ledger['files'].items():
        mode,e = name.split('_')
        file = folder/mode/(e+'.json')
        info = read(file)
        require(digest(file)==h and digest(file.with_suffix('.npz'))==info['proof'],
                'Unchanged nonlinear vectors')
        with np.load(file.with_suffix('.npz'),allow_pickle=False) as data:
            for k,vec in zip(info['records'],data['points'],strict=True):
                saved = ledger['records'][k][e[0]]
                require(not saved['trial'][0]['witness'],'No original LP start qualifies')
                if saved['trial'][1]['witness']:
                    points.setdefault(k,{})[e[0]] = (vec[1],saved['strict'])
    return points


def run(lab,lane):
    folder = lab/FOLDER
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Private directions')
    folder.mkdir(exist_ok=True)
    path = folder/f'check{lane}.json'
    require(not path.exists() and not path.with_suffix('.npz').exists(),'Single step retained')
    code = signature()
    points = source(lab,lane)
    trials,records,proof = {},{},{}
    for e in 'AB':
        for d,i,entry,r,ab,mask in p.run.products(lab,e,lane):
            for s,t in np.argwhere(mask):
                k = f'{d}_{i}_{s}_{t}'
                if k not in points:
                    continue
                c = p.make(entry,r,ab,i,int(s),int(t))
                for ed,(x,strict) in points[k].items():
                    v = job.assess(c,x)
                    require(v['witness'] and strict==v['strict'],'Original classification')
                    if e=='A':
                        y,state = single(c,x,ratio(c))
                        item = dict(original=strict,solver=state,archives={})
                        records.setdefault(k,{})[ed] = item
                        if y is not None:
                            trials[k,ed] = y
                            proof[k+'_'+ed] = y
                    if (k,ed) in trials:
                        records[k][ed]['archives'][e] = assess(c,trials[k,ed])
    require(records.keys()==points.keys() and code==signature(),'One tangent per enrolled witness')
    np.savez(path.with_suffix('.npz'),**proof)
    old.store(path,dict(id=801,source=code,lane=lane,records=records,proof=digest(path.with_suffix('.npz'))))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    run(**vars(cli.parse_args()))
