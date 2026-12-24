"""Continuous ownership weights in the fixed first-order call-off simulations."""
import argparse
from pathlib import Path

import numpy as np

from . import call_off_screen as sc
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_call_off_weight_20261224.json'
FILES = [*sc.FILES,sc.OUT,Path(__file__).resolve()]
FIELDS = ['pi','qi','partial_ib_pq','lag_qi','ib','sd_i']
PLAN = dict(screen=sc.PLAN,fields=FIELDS,primary=FIELDS[:4],domain=[0.,1.],half=.5,
            root_slack=1.e-11,sensitivity=1.e-7,
            scope='Local slopes only. One constant weight per window, varying across windows. '
                  'Market envelope by statistic, not one matched data source or an estimate.')


def check_source():
    d = sc.validate(read(sc.OUT))
    require(sc.NAMES[:4]==['spot','q','stock','forward'] and sc.NAMES[8]=='inv' and
            sc.PLAN['metrics']==['pq','pi','pb','qi','qb','ib','partial_ib_pq',
                                 'sd_p','sd_q','sd_i','sd_b'],'Observation columns')
    return d


def restore(level,anchor):
    """Only the half-weight inventory is in logs. Differentiate at the same anchor."""
    group = np.vstack([level[:,t:t+16] for t in sc.PLAN['starts']])
    p,q,h,f,i = [group[:,:,k] for k in [0,1,2,3,8]]
    free = anchor[8]
    half = np.exp(anchor[2])
    ready = 2*(half-free)
    di = np.diff(i)
    de = 2*(half*np.diff(h)-di)
    require(free>0 and ready>0 and np.isfinite(group).all() and
            min(i.min(),(ready+2*(half*(h-anchor[2])-(i-free))).min())>0,'Inventory levels')
    return np.diff(p),np.diff(q),(f-p)[:,1:],di,de,free,ready


def coefficients(p,q,b,di,de,free,ready):
    """Each varying statistic is (a+b*w)/sqrt(A+2*B*w+C*w*w), using inverse SD last."""
    def center(x):
        return x-x.mean(1,keepdims=True)

    def dot(x,y):
        return (x*y).sum(1)

    def row(x,u,v):
        norm = np.linalg.norm(x,axis=1)
        require(min(norm)>1.e-10,'Degenerate comparison')
        return np.stack([dot(x,u)/norm,dot(x,v)/norm,dot(u,u),dot(u,v),dot(v,v)],axis=1)

    p0,q0,b0,u,v = map(center,(p,q,b,di,de))
    design = np.stack([p0,q0],axis=2)
    require(np.linalg.cond(design).max()<1.e8,'Price and quantity rank')
    basis = np.linalg.qr(design)[0]
    z = np.stack([b0,u,v],axis=2)
    rb,ru,rv = (z-basis@(basis.swapaxes(1,2)@z)).transpose(2,0,1)
    c = np.stack([row(p0,u,v),row(q0,u,v),row(rb,ru,rv),
                  row(center(q[:,1:]),center(di[:,:-1]),center(de[:,:-1])),
                  row(b0,u,v),row(b0,u,v)],axis=1)
    c[:,5,:2] = np.sqrt(p.shape[1]-1)*np.array([free,ready])
    a,h,d = c[:,:,2:].transpose(2,0,1)
    vertex = np.clip(np.divide(-h,d,out=np.zeros_like(h),where=d>0),0.,1.)
    minimum = a+vertex*(2*h+vertex*d)
    require(np.isfinite(c).all() and min(minimum.ravel())>1.e-20,'Flat inventory in domain')
    return c


def roots(a,b,c):
    """Real roots in [0,1] of a*x^2+2*b*x+c. Non-real or external slots reduce to endpoints."""
    d = b*b-a*c
    # Tiny negative discriminants and genuine complex pairs can add evaluation points only.
    q = -b-np.copysign(np.sqrt(np.maximum(d,0.)),b)
    left = np.divide(q,a,out=np.zeros_like(q),where=a!=0)
    right = np.divide(c,q,out=np.zeros_like(q),where=q!=0)
    # Reject clearly imaginary roots. Tiny negative discriminants can come from roundoff.
    real = d>=-32*np.finfo(float).eps*(b*b+abs(a*c))
    return [np.clip(np.where(real,z,0.),0.,1.) for z in (left,right)]


def partition(coeff,limits):
    """Test endpoints, all boundary candidates (including tangencies) and every open cell."""
    a,b,A,B,C = coeff.transpose(2,0,1)
    candidates = [np.broadcast_to(np.array([0.,.5,1.]),(len(a),3))]
    for y in limits:
        candidates.extend(roots(b*b-y*y*C,a*b-y*y*B,a*a-y*y*A))
    # Include stationary points and sign changes even when a squared equation is constant.
    for u,v in ((a,b),(b*A-a*B,b*B-a*C)):
        candidates.append(np.clip(np.divide(-u,v,out=np.zeros_like(u),where=v!=0),0.,1.))
    knots = np.sort(np.hstack(candidates),axis=1)
    return np.sort(np.hstack([knots,.5*(knots[:,:-1]+knots[:,1:])]),axis=1)


def evaluate(coeff,w):
    a,b,A,B,C = coeff.transpose(2,0,1)[:, :, None, :]
    x = w[:,:,None]
    return (a+x*b)/np.sqrt(A+x*(2*B+x*C))


def bounds(data):
    lo,hi = np.asarray(data['range']['full'])
    lag = np.array(data['range']['lag'])[:,3]
    limits = np.column_stack([np.array([lo,hi])[:,[1,3,6]],lag,[lo[5],hi[5]],
                              [1/hi[9],1/lo[9]]])
    require(limits.shape==(2,6) and (limits[1]>limits[0]).all(),'Market intervals')
    return limits,lo,hi


def solve(coeff,limits,delta=0.):
    lo,hi = limits + np.array([[-delta],[delta]])
    w = partition(coeff,[lo,hi])
    val = evaluate(coeff,w)
    tol = PLAN['root_slack']
    ok = (lo-tol<=val)&(val<=hi+tol)
    return w,val,ok


def summarize(flags,extra):
    singles = flags.any(1)
    primary = flags[:,:,:4]
    joint = primary.all(2)
    every = flags[:,:,:5].all(2)&extra[:,None,:3].all(2)
    volume = every&flags[:,:,5]&extra[:,None,3:].all(2)
    count = lambda mask:int(mask.any(1).sum())
    return dict(individual=singles.sum(0).tolist(),separate=int(singles[:,:4].all(1).sum()),
                pair=[count(primary[:,:,[i,j]].all(2)) for i in range(4) for j in range(i+1,4)],
                omit=[count(np.delete(primary,j,axis=2).all(2)) for j in range(4)],
                common=count(joint),price_q=count(joint&extra[:,0,None]),
                correlations=count(every),all_metrics=count(volume))


def batch(level,anchor,ref,limits,lo,hi):
    fields = restore(level,anchor)
    coef = coefficients(*fields)
    w,v,ok = solve(coef,limits)
    half = evaluate(coef,np.full((len(ref),1),.5))[:,0]
    half[:,5] = 1/half[:,5]
    np.testing.assert_allclose(half,ref[:,[1,3,6,11,5,9]],atol=1.e-11,rtol=0)
    fixed = [0,2,4,7,8,10]
    extra = (ref[:,fixed]>=lo[fixed])&(ref[:,fixed]<=hi[fixed])
    result = summarize(ok,extra)
    joint = ok[:,:,:4].all(2)
    free = summarize(ok[:,:1],extra)['common']
    both = summarize(ok[:,-1:],extra)['common']
    result.update(n=len(level)*len(sc.PLAN['starts']),zero=free,one=both,
                  half=int(((half[:,:4]>=limits[0,:4])&(half[:,:4]<=limits[1,:4])).all(1).sum()),
                  independent=extra.sum(0).tolist(),max_sd_i=float((1/v[:,:,-1]).max()))
    for key,d in [('narrow',-PLAN['sensitivity']),('wide',PLAN['sensitivity'])]:
        test = solve(coef,limits,d)[2]
        result[key] = int(test[:,:,:4].all(2).any(1).sum())
        result[key+'_pair'] = int((test[:,:,0]&test[:,:,2]).any(1).sum())
    # Report the two main tradeoff indicators together and diagnose any surviving windows.
    result['minimum_pi'] = float(v[:,:,0].min())
    result['minimum_partial'] = float(v[:,:,2].min())
    result['separate_pair'] = int((ok[:,:,0].any(1)&ok[:,:,2].any(1)).sum())
    result['survivors'] = []
    paired = ok[:,:,0]&ok[:,:,2]
    for i in np.flatnonzero(paired.any(1)):
        weights = w[i,paired[i]]
        result['survivors'].append(dict(start=sc.PLAN['starts'][i//len(level)],path=int(i%len(level)),
                                        left=float(weights.min()),right=float(weights.max()),
                                        pq=float(ref[i,0]),qi=[float(v[i,:,1].min()),float(v[i,:,1].max())],
                                        lag=[float(v[i,:,3].min()),float(v[i,:,3].max())]))
    # Record extreme witnesses and total length, including disconnected compatible sets.
    first = np.where(joint,w,2.).min(1)
    last = np.where(joint,w,-1.).max(1)
    mid = evaluate(coef,.5*(w[:,1:]+w[:,:-1]))[:,:,:4]
    width = (np.diff(w)*((mid>=limits[0,:4])&(mid<=limits[1,:4])).all(2)).sum(1)
    details = [dict(start=t,path=i%len(level),mask=''.join(str(int(g)) for g in ok[i].any(0)),
                    common=int(first[i]<=1),left=float(first[i]) if first[i]<=1 else None,
                    right=float(last[i]) if last[i]>=0 else None,measure=float(width[i]),
                    price_q=int(extra[i,0]),all_corr=int(ok[i,:,:5].all(1).any() and extra[i,:3].all()))
               for i,t in enumerate(np.repeat(sc.PLAN['starts'],len(level)).tolist())]
    return result,details


def validate(v):
    check_hashes(v,FILES)
    d = check_source()
    require(v['plan']==PLAN and v['screen']==digest(sc.OUT,True) and
            len(v['cases'])==len(d['cases'])==15 and len(v['local_sha256']['support.csv'])==64,
            'Design and source')
    for original,case in zip(d['cases'],v['cases'],strict=True):
        require(all(case[k]==original[k] for k in ('s','kappa','sha256')) and len(case['samples'])==2,
                'Coefficient key')
        for idx,u in enumerate(case['samples']):
            n = sc.PLAN['paths'][idx]*len(sc.PLAN['starts'])
            require(n==u['n'] and len(u['individual'])==len(u['independent'])==len(u['pair'])==6 and
                    len(u['omit'])==4 and u['independent']==
                    [original['samples'][idx]['inside'][k] for k in [0,2,4,7,8,10]],'Window counts')
            require(0<=u['all_metrics']<=u['correlations']<=u['price_q']<=u['common']<=u['separate']
                    <=min(u['individual'][:4]) and max(u['zero'],u['one'],u['half'])<=u['common']
                    and u['narrow']<=u['common']<=u['wide'] and u['price_q']<=u['independent'][0] and
                    min(u['omit']+u['pair'])>=u['common'] and 0<u['max_sd_i'] and
                    all(0<=x<=n for x in u['omit']+u['pair']+u['individual']+u['independent']),
                    'Nested screens')
            require(0<=u['narrow_pair']<=u['pair'][1]==len(u['survivors'])<=u['wide_pair']<=n and
                    u['common']<=u['pair'][1]<=u['separate_pair']<=min(u['individual'][0],u['individual'][2]) and
                    u['separate']<=u['separate_pair'] and u['half']<=u['common'] and
                    all(a['start'] in sc.PLAN['starts'] and 0<=a['path']<sc.PLAN['paths'][idx]
                        and 0<=a['left']<=a['right']<=1 for a in u['survivors']),'Paired indicators')
    return v


def run(src,out,publish=False):
    private_directory(out)
    d = check_source()
    require(digest(src/'audit.json',True)==digest(sc.OUT,True),'Screen certificate')
    v = dict(plan=PLAN,screen=digest(sc.OUT,True),sha256_lf=fingerprints(FILES),cases=[])
    rows = []
    for ref in d['cases']:
        path = src/ref['file']
        require(digest(path)==ref['sha256'],'Local archive')
        rec = {k:ref[k] for k in ('s','kappa','sha256')}
        rec['samples'] = []
        with np.load(path,allow_pickle=False) as bank:
            for k,tape in enumerate(sc.tapes()):
                np.testing.assert_array_equal(bank[f'tape{k}'],tape)
                u,details = batch(bank[f'values{k}'],bank['base'],bank[f'windows{k}'],*bounds(d))
                rec['samples'].append(u)
                rows.extend(dict(s=ref['s'],kappa=ref['kappa'],batch=k,**x) for x in details)
        v['cases'].append(rec)
        print(ref['s'],ref['kappa'],[(x['separate'],x['common'],x['price_q']) for x in rec['samples']])
    result = finish(out,v,{'support.csv':rows})
    validate(result)
    if publish:
        write_json(OUT,result)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    run(args.src,args.out,args.publish)
