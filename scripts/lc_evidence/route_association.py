"""Separate volume reallocation from co-movement. Never perturb frozen decisions."""
import argparse
from pathlib import Path

import numpy as np

from . import neutral_routing as nr, panel_choice as pc
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, write_json)

fr, qa = nr.fr, pc.qa
OUT = VERIFY/'lc_evidence_route_association_20261223.json'
FILES = list(dict.fromkeys([*nr.FILES,nr.OUT,*pc.FILES,pc.OUT,Path(__file__).resolve()]))
KEY = 'same_all_peak_4_joint_direct'
PLAN = dict(calendar=qa.PERIODS, rules=pc.RULES, projection=['p','q'], linear=KEY,
            fixed=nr.PLAN['finite'], seed=pc.PLAN['seed'], original=pc.N, independent=2**16,
            counts=['half_scale','half_price','half_both','one_scale','one_price','one_both',
                    'possible_price','possible_both','half_short','half_long','one_short','one_long'],
            scope='Retrospective diagnostics. Exact enumeration conditional on 256 native tapes. '
                  'Last two counts are necessary conditions allowing arbitrary amplitudes, '
                  'not probabilities of model validity. No change to the frozen G6 rules.')


def components(x):
    """Use two unit-length regressors and an intercept, no cross-history pooling."""
    pq, pr, qr = (x[...,j] for j in (0,6,7))
    k = x[...,10]/x[...,11]
    r2 = (pr**2+qr**2-2*pq*pr*qr)/(1-pq**2)
    require(np.all((r2>=0)&(r2<=1)) and np.min(k)>0, 'Projection')
    return np.stack([k,k*np.sqrt(r2),k*np.sqrt(1-r2),r2],axis=-1)


def original(slope):
    """Convolve the four native innovations, including the original wealth transitions."""
    a = fr.fa.Access(*fr.CASES[KEY])
    _, all_y = fr.solve(a,fr.derivatives(a),fr.forcing())
    y = all_y[:,:4,:13]
    _, signal = nr.response(a)
    close(float(signal[0,11]-signal[0,10]),slope,1.e-11)
    require(nr.gap(signal[1:])<1.e-10 and nr.gap(y[:,3])<1.e-10, 'Zero loadings')
    s = a.m.eps[pc.wr.wr.tape().reshape(pc.N,69)]
    z = np.zeros((pc.N,69,13))
    for j,h in enumerate(y):
        z[:,j:] += s[:,:69-j]@h
    return z


def requirement(w, t, slope):
    """Population expectations of centered sample covariances. Do not average correlations."""
    lo,hi = qa.PERIODS[w]
    g = np.array(read(fr.OUT)['cases'][KEY]['windows'][w]['moments'])[:3].sum(axis=0)
    k = t[10]/t[11]
    v = k*k*g[qa.B]
    incr = 2*(1+1/(hi-lo))*slope*slope
    require(v>g[qa.R]>0 and incr>0, 'Variance target')
    return dict(baseline=float(np.sqrt(g[qa.R]/g[qa.B])), increment=float(incr),
                amplitude=float(np.sqrt((v-g[qa.R])/incr)), price=float(g[qa.PR]/np.sqrt(g[qa.P]*v)),
                quantity=float(g[qa.QR]/np.sqrt(g[qa.Q]*v)), target=[float(t[i]) for i in (6,7)])


def centered(x):
    return x-x.mean(1,keepdims=True)


def length(x):
    return np.sqrt((x*x).sum(1,keepdims=True))


def features(z, w, d, target):
    lo,hi = qa.PERIODS[w]
    v = z[:,lo-1:hi]
    p,q,r = (centered(np.diff(x,axis=1)) for x in [v[:,:,0],v[:,:,1],v[:,:,11]-v[:,:,10]])
    b = centered(v[:,1:,4]-v[:,1:,0])
    x = centered(d[:,:hi-lo])
    u = length(x).T
    lower = length(b)*target[10]/target[11]
    ratio = length(r)/lower
    require(np.max(ratio)<1 and np.min(length(p))>0 and np.min(length(q))>0,'Strict scale gap')
    # If |r+s*x| >= lower and s>=0, its angle to x cannot exceed asin(ratio).
    # A constant direction cannot bridge the gap. Use only necessary inequalities.
    def row(h,j):
        axis = np.sign(target[j])*h/length(h)
        c = abs(target[j])
        proj = axis@x.T
        limit = c*np.sqrt(1-ratio**2)-np.sqrt(1-c**2)*ratio
        return c,(axis*r).sum(1,keepdims=True),proj,(proj>=u*limit-1.e-13)&(u>0)
    return lower, length(r)**2, r@x.T, u*u, row(p,6), row(q,7)


def tally(panel, d, targets, slope):
    data = [features(panel,w,d,targets[w]) for w in qa.PERIODS]
    scope = (len(panel),len(d))
    out, single = [], []
    for s in PLAN['fixed']:
        a = s*slope
        scale,price,quantity = [np.ones(scope,dtype=bool) for _ in range(3)]
        for threshold,base,cross,norm,p,q in data:
            total = np.sqrt(np.maximum(0.,base+2*a*cross+a*a*norm))
            large = total>=threshold
            pr = p[1]+a*p[2]>=p[0]*total
            qr = q[1]+a*q[2]>=q[0]*total
            scale &= large
            price &= pr
            quantity &= qr
            single.append((large&pr&qr).sum(1))
        out.extend([scale,scale&price,scale&price&quantity])
    ep = data[0][4][3]&data[1][4][3]
    eq = data[0][5][3]&data[1][5][3]
    require(not any(np.any(mask&~top) for mask,top in
                    [(out[1],ep),(out[4],ep),(out[2],ep&eq),(out[5],ep&eq)]),'Upper bound')
    return np.column_stack([m.sum(1) for m in out+[ep,ep&eq]]+single)


def signs():
    x = (np.arange(2**16)[:,None]>>np.arange(16))&1
    return 2.*np.diff(x,axis=1)


def run(source,out):
    private_directory(out)
    prior = pc.validate(read(pc.OUT))
    neutral = nr.validate(read(nr.OUT))['cases'][KEY]['initial']
    slope = neutral[11]-neutral[10]
    targets = {w:a['monthly'] for w,a in pc.targets().items()}
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),slope=slope,cases={},market={},required={})
    grid = []
    for w,t in targets.items():
        v['market'][w] = components(t).tolist()
        v['required'][w] = requirement(w,t,slope)
    for k,pair in pc.wr.fw.inputs().items():
        meta,z = pc.wr.repack(source/k,k,pair[0])
        require(meta['valid'] and meta['rows']==read(pc.wr.OUT)['cases'][k]['rows'],'Pinned panel')
        v['cases'][k] = {}
        for w in targets:
            x,_ = pc.profiles(z,w,'physical')
            stats = components(x)
            np.testing.assert_allclose(pc.box(stats[:,0]),prior['cases'][k]['route_basis'][w][
                'primary']['simulation'],atol=1.e-11,rtol=0.)
            v['cases'][k][w] = [pc.box(col) for col in stats.T]
            for i,(total,fit,res,r2) in enumerate(stats):
                grid.append(dict(key=k,window=w,path=i,total=total,explained=fit,rest=res,r2=r2))
    z,d = original(slope),signs()
    count = np.vstack([tally(g,d,targets,slope) for g in np.array_split(z,16)])
    v.update(total=int(len(d)*len(z)),counts=count.sum(0).tolist(),by_path=[pc.box(c) for c in count.T])
    return finish(out,validate(v),{'projection.csv':grid,'signs.csv':[
        dict(path=i,**{'stat'+str(j):x for j,x in enumerate(row)}) for i,row in enumerate(count)]})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==pc.RULES and v['total']==pc.N*2**16,'Plans')
    neutral = read(nr.OUT)['cases'][KEY]['initial']
    close(v['slope'],neutral[11]-neutral[10],1.e-11)
    for w,obs in pc.targets().items():
        t = obs['monthly']
        np.testing.assert_allclose(v['market'][w],components(t),atol=1.e-11,rtol=0.)
        for name,expected in requirement(w,t,v['slope']).items():
            np.testing.assert_allclose(v['required'][w][name],expected,atol=1.e-12,rtol=1.e-11)
        for by in v['cases'].values():
            a = np.array(by[w])
            require(a.shape==(4,3) and np.all(np.diff(a,axis=1)>=0) and a.min()>=0 and
                    a[3,2]<=1 and np.all(a[1:3]<=a[0]),'Ranges')
    a,b,c,d,e,f,g,h,i,j,k,l = v['counts']
    require(0<=c<=b<=a<=v['total'] and 0<=f<=e<=d<=v['total'] and
            min(i,j)>=c and min(k,l)>=f and max(c,f)<=h<=g<=v['total'] and max(b,e)<=g,'Nested event counts')
    for n,(lo,med,hi) in zip(v['counts'],v['by_path'],strict=True):
        require(0<=lo<=med<=hi<=2**16 and lo*pc.N<=n<=hi*pc.N,'Pair coverage')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--src',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    cfg = cli.parse_args()
    result = run(cfg.src,cfg.out)
    if cfg.publish:
        write_json(OUT,result)
