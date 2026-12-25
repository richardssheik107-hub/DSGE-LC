"""Finite-calendar moment diagnostic and blind recovery across local supply candidates.

No market observation sets a shock, covariance train/validation weights are
not reoptimized, and the real labels are not described as identified estimates.
"""
import argparse
from pathlib import Path

import numpy as np

from . import emp_calendar as cal, emp_supply as sp
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,mapped,months,
                     private_directory,read,require,write_json)

OUT = VERIFY/'lc_evidence_emp_screen_20261225.json'
FILES = list(dict.fromkeys([*sp.FILES,*cal.FILES,cal.OUT,Path(__file__).resolve()]))
P = sp.PLAN['inference']
N = P['replications']
B = P['burn']
H = P['sample_levels']
COLS = ('relative_sc','relative_mica','p_q','p_i','i_b_given_pq','prev_i_q',
        'q_sc_rest_corr','opposite','price_sd','output_sd','inventory_sd','basis_sd',
        'rel_sc_sd','rel_mica_sd')
SCALES = COLS[8:]
KEYS = [a[0] for a in sp.CASES]


def ratios(x):
    # x contains either observations, simulated deviations or impulse weights.
    return np.stack((x[...,0]-x[...,3],x[...,1]-x[...,2],x[...,4]),axis=-1)


def innovation_table(z,h):
    """Coefficient of each dated sign in the first h+B observations."""
    L = h+B
    v,g = z['W'],[]
    for _ in range(L):
        g.append(z['M']@v)
        v = z['T']@v
    g = np.stack(g)
    age = np.arange(B,L)[:,None]-np.arange(L)
    # Two relative log outputs, and total log output. No price inputs.
    u = ratios(g.transpose(0,2,1))
    return np.where((age>=0)[:,:,None,None],u[age],0.)


def targets(z,h):
    diff = np.diff(innovation_table(z,h),axis=0)
    sq = ((diff-diff.mean(0))**2).sum((0,1,2))/(h-2)
    require(sq.min()>0,'Identifying variation')
    return np.sqrt(sq[:2]/sq[2])


def signs():
    return np.random.default_rng(P['seed']).choice([-1.,1.],size=(N,B+max(H),8))


def simulate(z,index,tape):
    # Always use the same four original innovations, with the same indexes
    # for slots and receipts when comparing separate and combined designs.
    r = sp.PLAN['families'][KEYS[index]]
    active = [0,1,2,3]+[4+j for j in r]
    X = np.zeros((len(tape),len(z['T'])))
    panel = []
    for j in range(tape.shape[1]):
        X = X@z['T'].T+tape[:,j,active]@z['W'].T
        if j>=B:
            panel.append(X@z['M'].T)
    return np.stack(panel,axis=1)


def points(x):
    sd = np.std(np.diff(ratios(x),axis=1),axis=1,ddof=1)
    require(sd.min()>0 and np.isfinite(sd).all(),'Finite dispersions')
    return sd[:,:2]/sd[:,2:]


def loss(v,ref):
    return np.sum((np.log(v[:,None,:])-np.log(ref[None,:,:]))**2,axis=-1)


def correlation(x,y):
    a,b = x-x.mean(1,keepdims=True),y-y.mean(1,keepdims=True)
    den = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    require(np.min(den)>1.e-16,'Nonzero correlation denominator')
    return (a*b).sum(1)/den


def stats(x,stock=1):
    # Basis in log levels at the ending observation of each growth pair.
    d = np.diff(x,axis=1)
    a,b,q,p,i = (d[:,:,j] for j in (0,3,4,5,7+stock))
    h = x[:,1:,6]-x[:,1:,5]
    X = np.stack((np.ones_like(p),p,q),axis=2)
    r = np.stack((i,h),axis=2)
    require(np.all(np.linalg.matrix_rank(X)==3),'Independent controls')
    u = r-X@(np.linalg.pinv(X)@r)
    s = np.std(np.stack((p,q,i,h,a-b,d[:,:,1]-d[:,:,2]),axis=2),axis=1,ddof=1)
    v = np.column_stack([points(x),correlation(p,q),correlation(p,i),
        correlation(u[:,:,0],u[:,:,1]),correlation(i[:,:-1],q[:,1:]),correlation(a,b),
        np.mean(a*b<0,axis=1),s])
    require(v.shape==(len(x),len(COLS)) and np.isfinite(v).all(),'Comparable metrics')
    return v


def historic(root,kind,daily=False):
    dates = months(*cal.PLAN['periods'][kind])
    data = mapped(cal.source(root,'routes'),'month')
    q = cal.positive([[data[t][k+'_t'] for k in cal.ROUTES] for t in dates])
    if daily:
        q = q/cal.positive([data[t]['days'] for t in dates])[:,None]
    series = [q,q[:,1:].sum(1),q.sum(1)]
    if kind in ('prior','extended'):
        m = mapped(cal.source(root,'market'),'month')
        price = cal.positive([[m[t][k] for k in ('spot','close','cpi','mysteel')] for t in dates])
        series.extend([price[:,:2]/price[:,2:3],price[:,[3]*3]])
    return np.log(np.column_stack(series))[None]


def count_predictions(idx,z,tape,reference):
    panel = simulate(z,idx,tape)
    hist = []
    for h in H:
        features = points(panel[:,:h])
        score = loss(features,reference[h])
        winners = np.argmin(score,axis=1)
        count = [int(x) for x in np.bincount(winners,minlength=len(KEYS))]
        hist.append(dict(i=idx,levels=h,correct=count[idx],family=sum(
            n for j,n in enumerate(count) if KEYS[j]==KEYS[idx]),
            boundary=sum(n for j,n in enumerate(count) if j and sp.CASES[j][2] in
                         (sp.PLAN['sigma'][0],sp.PLAN['sigma'][-1])),counts=count))
    return hist,panel


def evaluate(root,folder):
    cal.validate(read(cal.OUT))
    tape = signs()
    stored = [sp.load(folder,i) for i in range(len(KEYS))]
    ref = {h:np.stack([targets(z,h) for _,z in stored]) for h in H}
    # Choice locked to 16 levels. Sensitivities never replace this decision.
    sample = points(historic(root,'calibration'))
    scores = loss(sample,ref[16])[0]
    chosen = int(np.argmin(scores))
    groups = ['prior','extended']
    real = {k:stats(historic(root,k))[0] for k in groups}
    views = {k:stats(historic(root,k,True))[0] for k in groups}
    local,checks,records,profiles = [],[],[],[]
    face = dict()
    for i,(audit,z) in enumerate(stored):
        checks.append({k:v for k,v in audit.items() if k!='sha256_lf'})
        recovery,panel = count_predictions(i,z,tape,ref)
        records.extend(recovery)
        for k,h in zip(groups,(22,26),strict=True):
            for v in (0,1,2):
                simulated = stats(panel[:,:h],v)
                quantiles = np.percentile(simulated,[5,50,95],axis=0)
                covered = ((real[k]>=quantiles[0])&(real[k]<=quantiles[2]))
                for j,field in enumerate(COLS):
                    local.append(dict(index=i,period=k,inventory=P['inventory'][v],field=field,
                                      p05=quantiles[0,j],median=quantiles[1,j],p95=quantiles[2,j],
                                      observed=real[k][j],daily=views[k][j],covered=int(covered[j])))
                if v==1:
                    profiles.append(dict(i=i,period=k,median=quantiles[1].tolist(),
                                         in_middle90=int(covered.sum())))
                    if i in (0,chosen):
                        face[str(i)+'_'+k] = quantiles.tolist()
        print(i,KEYS[i],recovery[0]['family'],recovery[0]['correct'],flush=True)
    summary = []
    for h in H:
        r = [w for w in records if w['levels']==h]
        summary.append(dict(levels=h,minimum_family=min(w['family'] for w in r),
                            minimum_joint=min(w['correct'] for w in r),
                            pass_family=sum(w['family']>=N*P['matched'] for w in r),
                            pass_joint=sum(w['correct']>=N*P['matched'] for w in r)))
    cert = dict(plan=sp.PLAN,sha256_lf=fingerprints(FILES),records=checks,
                training=sample[0].tolist(),daily=points(historic(root,'calibration',True))[0].tolist(),
                targets={str(h):u.tolist() for h,u in ref.items()},scores=scores.tolist(),chosen=chosen,
                labels=list(COLS),market={k:v.tolist() for k,v in real.items()},selected=face,
                recovery=summary,simulated=profiles,structural_estimation=False)
    replay = [{k:r[k] for k in ('i','levels','correct','family','boundary')}|
              {'as_'+str(j):n for j,n in enumerate(r['counts'])} for r in records]
    return cert,{'comparison.csv':local,'confusion.csv':replay}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==sp.PLAN and v['labels']==list(COLS) and len(v['records'])==37
            and len(v['simulated'])==74 and not v['structural_estimation'],'Scope')
    for i,r in enumerate(v['records']):
        require(r['index']==i and r['case']==list(sp.CASES[i])
                and r['branches']==2**(4+len(sp.PLAN['families'][KEYS[i]]))
                and r['margin']>0 and r['neutral']==3 and r['variance']>0
                and max(r['original'],r['linear'])<sp.PLAN['linear_gate']
                and r['portfolio_error']<sp.PLAN['price_gate'] and r['support']<1.e-10
                and r['covariance']<1.e-10 and r['steady']<1.e-10,'Candidate')
    a = np.asarray(v['targets']['16'])
    require(a.shape==(37,2) and int(np.argmin(v['scores']))==v['chosen'],'Selection')
    np.testing.assert_allclose(loss(np.array([v['training']]),a)[0],v['scores'],atol=1.e-13,rtol=0)
    require([r['levels'] for r in v['recovery']]==H and
            all(0<=r['minimum_joint']<=r['minimum_family']<=N and
                0<=r['pass_joint']<=r['pass_family']<=37 for r in v['recovery']),'Recovery')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','folder','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    info,tables = evaluate(args.root,args.folder)
    validate(finish(private_directory(args.out),info,tables))
    if args.publish:
        write_json(OUT,info)
    else:
        require(info==read(OUT),'Recovery replication')
    print(info['chosen'],info['recovery'])

