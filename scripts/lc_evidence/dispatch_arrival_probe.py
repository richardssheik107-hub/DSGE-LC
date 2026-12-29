"""#814. Frozen, ordered material balances under one-period-known receipts."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import (dispatch_clock_path as clock, dispatch_dated_inputs as original,
               dispatch_dependence as dependence, dispatch_plan_support as support)
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_arrival_probe_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*original.FILES, *clock.FILES, *support.FILES, support.PUBLIC,
                            *dependence.FILES, dependence.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_arrival_probe.py']))
DAYS = support.DAYS
AXES = ('z_omega','z_m','z_pj')
SIGNS = ((np.arange(8)[:,None] & [4,2,1]) > 0)*2-1
MASKS = ((np.arange(1,8)[:,None] & [1,2,4]) != 0)
TERMS = ('demand','cost','demand_cost','investment','demand_investment',
         'cost_investment','all_three')
CHARACTERS = np.stack([np.prod(SIGNS[:,mask],axis=1) for mask in MASKS])
MEASURES = ('arrival','use','stock','rush_wedge','carry_gradient')
COUNT = dict(months=22,pairs=176,parents=232,branches=1856,windows=20,window_parents=216,
             paths=13824)
TOL = 1.e-10


def signature():
    spec = read(REG)
    require(spec['id']==814 and spec['counts']==COUNT and spec['axes']==list(AXES)
            and tuple(spec[k] for k in ('rule','arm','delayed','omitted'))
            == ('i1_near','both','2026-03','2025-04')
            and spec['bounds']==dict(sibling=TOL,stock=TOL,audit=TOL),
            'Unchanged preregistered roster and thresholds')
    return dependence.canonical(fingerprints(FILES))


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=TOL,equal_nan=False)


def weights(p,now,later,edition):
    require(edition in ('A','B') and later.shape==(len(now),8) and
            np.isfinite(now).all() and np.isfinite(later).all() and
            min(now.min(),later.min())>0.,'Positive producer consumption and eight outcomes')
    if edition=='A':
        d = p.beta*(now[:,None]/later)**p.gamma[1]
    else:
        u = -p.gamma[1]*np.log(later)
        d = np.exp(u-u.max(axis=1,keepdims=True))
    w = d/d.sum(axis=1,keepdims=True)
    require((w>0.).all(),'Positive normalized producer SDF weights')
    return w


def own_group(t,x,z,f,w,edition):
    m = t.m
    n = len(z['q'])
    shape = (n,8)
    a = f['raw_buy'][:,0].reshape(shape)
    use = f['raw_use'][:,0].reshape(shape)
    start = 1.+x[:,25].reshape(shape)
    end = 1.+f['raw_end'][:,0].reshape(shape)
    rush = f['raw_rho'][:,0].reshape(shape)/m.kR
    carry = m.kB/m.kR*(end-1.)
    same(x[:,25],f['raw_start'][:,0])
    same(start,np.broadcast_to((1.+z['raw_end'][:,0])[:,None],shape))
    same(use,(f['q_sc']-f['toll_sc']).reshape(shape)/m.feed0[0])
    same(f['raw_loss'][:,0],0.)
    same(a-1.,rush)
    same(start+a-use,end)
    require(all(np.isfinite(v).all() and (v>0.).all() for v in (a,use,start,end)),
            'Positive signed own ore receipts, use and physical stocks')
    b = np.stack((a,use,end,rush,carry),axis=-1)
    if edition=='B':
        # Independently derive own feed from source production and dedicated toll mix.
        raw = (f['q_sc']-f['toll']*m.mix[0]).reshape(shape)/m.feed0[0]
        same(use,raw)
        use = raw
    return start[:,0],b,use,np.sum(w*a,axis=1)


def replacement(first,second,edition):
    """Freeze use; carry the first lock's discrepancy through its actual descendants."""
    o1,b1,u1,a1 = first
    r1 = b1[...,0]
    n = len(o1)
    require(o1.shape==a1.shape==(n,) and b1.shape==(n,8,len(MEASURES)) and
            u1.shape==(n,8) and n>0 and edition in ('A','B'),
            'One common first procurement per eight actual successors')
    if edition=='A':
        end1 = b1[...,2]+a1[:,None]-r1
    else:
        end1 = o1[:,None]+a1[:,None]-u1
    need1 = np.maximum(0.,u1.max(axis=1)-o1)
    result = dict(original_first=b1[...,2],first=end1,need1=need1,
                  short_of_common_first=np.maximum(0.,need1-a1))
    if second is None:
        return result
    o2,b2,u2,a2 = second
    require(o2.shape==a2.shape==(n*8,) and u2.shape==(n*8,8)
            and b2.shape==(n*8,8,len(MEASURES)),'Actual second successors in parent-major order')
    same(o2,b1[...,2].ravel())
    if edition=='A':
        second_only = b2[...,2]+a2[:,None]-b2[...,0]
        end2 = (second_only+(a1[:,None]-r1).reshape(-1,1)).reshape(n,8,8)
    else:
        second_only = o2[:,None]+a2[:,None]-u2
        end2 = (end1.reshape(-1,1)+a2[:,None]-u2).reshape(n,8,8)
    implied_use = u1[:,:,None]+(u2-a2[:,None]).reshape(n,8,8)
    need_both = np.maximum(need1,implied_use.max(axis=(1,2))-o1)
    result.update(original_second=b2[...,2],second_only=second_only,second=end2,need_both=need_both,
                  short_of_common_both=np.maximum(0.,need_both-a1))
    same(np.maximum(0.,-np.minimum(end1.min(axis=1),end2.min(axis=(1,2)))),
         result['short_of_common_both'])
    return result


def effects(b,edition):
    """Factorial attribution of within-parent, equiprobable sibling movements."""
    require(b.ndim==3 and b.shape[1:]==(8,len(MEASURES)) and len(b)>0
            and np.isfinite(b).all() and edition in ('A','B'),'Complete outcome cube')
    x = b-b.mean(axis=1,keepdims=True)
    if edition=='A':
        beta = np.einsum('cs,nsv->ncv',CHARACTERS,x)/8.
    else:
        beta = np.stack([(b[:,c>0].mean(axis=1)-b[:,c<0].mean(axis=1))/2.
                         for c in CHARACTERS],axis=1)
    var = np.square(x).mean(1)
    same(np.square(beta).sum(1),var)
    spreads = np.ptp(b[...,0],axis=1)
    covariance = (x[:,:,0,None]*x).mean(axis=1)
    same(covariance[:,0],covariance[:,3])
    return dict(ranges=spreads,variance=var,coefficients=beta,covariance=covariance)


def counts_stock(a):
    return dict(n=int(a.size),min=float(a.min()),near=int((abs(a)<=TOL).sum()),
                below=int((a < -TOL).sum()),max_shortfall=float(max(0.,-a.min())),
                mean_shortfall=float(np.maximum(0.,-a).mean()))


def _rows(t,X,V,j,i,k,start,ledger,history,edition):
    two = history is not None
    n = 8**(j-1)
    m = t.m
    require(tuple(m.p.shock_names)==(*AXES,'z_kappa')
            and np.array_equal(m.eps[1::2,:3],SIGNS) and np.array_equal(t.prob,np.full(8,.125))
            and m.storage and m.kR>0. and m.kB>0. and m.feed0[0]>0.,
            'Native three-sign ordering and own ore storage')
    z = [t.allocation(X[l],V[l]) for l in range(j-1,j+1+two)]
    out = []
    for l in range(1,len(z)):
        before, after = z[l-1:l+1]
        a = j+l-2
        clock._transition(t,X[a],before,X[a+1],np.asarray(m.p.shock_scales),
                          np.asarray(m.p.shock_persistence))
        w = weights(m.p,before['consumption'][:,1],after['consumption'][:,1].reshape(-1,8),edition)
        if l==1:
            rows = slice(start,start+n)
            require((ledger['day'][rows]==DAYS[i]).all() and (ledger['pair'][rows]==k).all()
                    and np.array_equal(ledger['parent'][rows],np.arange(n)),'Exact #755 address')
            same(w,ledger['w'][rows])
            same(after['q'].reshape(n,8)/before['q'][:,None],ledger['q_base'][rows])
            same(before['planned']/before['q'],ledger['h_base'][rows])
        out.append(own_group(t,X[a+1],before,after,w,edition))
    if two:
        raw = dependence.seq.rows.extract(t,X,V,j)
        history.append(np.stack([raw[s] for s in dependence.seq.rows.MARKET],axis=-1))
    return out


def analyze(lab,edition):
    proof = read(support.PUBLIC)
    support.verify(proof)
    anchor = read(dependence.PUBLIC)
    dependence.verify(anchor)
    history = read(lab/'dependence811'/f'{edition}.json')
    starts = dependence.seq.pairs()
    require(dependence.canonical(history)==anchor['archive'] and
            history['months']==[DAYS[i] for i in starts], 'Unchanged #811 signed history')
    path = lab/'plan755'/f'{edition}.npz'
    with np.load(path,allow_pickle=False) as f:
        # All keys are used by the #755 public verifier, then only orig anchors retained.
        ledger = {k:f[k] for k in f.files}
    require(support.summarize(ledger)==proof,'Certified #755 controls including all 232 parents')
    study = lab.parent.parent
    base, root = study/'交付与存量_20261226',study/'交付与货权_20261227'
    observed = dependence.seq.obs.targets(base,root)
    truth = np.stack([observed[k] for k in dependence.seq.rows.MARKET],axis=1)
    stream = original.stream(base,root,edition,0,1)
    start = 0
    data = []
    seals = []
    for i,day in enumerate(DAYS):
        follow = [] if i in starts else None
        groups = []
        for k in range(8):
            d,pair,j,t,(X,V),seal,*_ = next(stream)
            require((d,pair,j,seal['arm'])==(day,k,2 if day=='2026-03' else 1,'both'),
                    'Original calendar and target layer')
            with original.solver.model.installed(t,'both'):
                groups.append(_rows(t,X,V,j,i,k,start,ledger,follow,edition))
            seals.append(seal)
            start += len(X[j-1])
        if follow is not None:
            h = dependence.law.cumulative(np.concatenate(follow))
            y = dependence.law.cumulative(truth[i:i+2])
            sha = hashlib.sha256(h.astype('<f8').tobytes()+y.astype('<f8').tobytes()).hexdigest()
            require(sha==history['panels'][starts.index(i)],'Exact #811 ordered two-date outcomes')
        levels = [tuple(np.concatenate(parts) for parts in zip(*g,strict=True))
                  for g in zip(*groups,strict=True)]
        first = levels[0]
        second = levels[1] if follow is not None else None
        data.append((first,second,replacement(first,second,edition)))
        print(edition,day,start,flush=True)
    require(next(stream,None) is None and (start,len(seals))==(232,176),
            'Complete signed #607 parent roster')
    return data, dict(source607=dependence.canonical(seals),support755=digest(path),sequence811=anchor['archive'])


def movements(arrays,edition):
    results = [effects(b,edition) for b in arrays]
    variances = np.stack([r['variance'].mean(0) for r in results]).mean(0)
    covariance = np.stack([r['covariance'].mean(0) for r in results]).mean(0)
    betas = np.stack([np.square(r['coefficients']).mean(0) for r in results]).mean(0)
    contrasts = 2.*np.stack([r['coefficients'].mean(0)[[0,1,3]] for r in results]).mean(0)
    spread = np.concatenate([r['ranges'] for r in results])
    require(variances[0]>0. or (betas[:,0]==0.).all(),'Finite factorial decomposition')
    share = betas[:,0]/variances[0] if variances[0]>0. else np.zeros(len(TERMS))
    rounded = dict(max=float(spread.max()),
                   median=float(np.median(spread)),nonconstant=int((spread>TOL).sum()),
                   parents=int(spread.size))
    rho = np.divide(covariance,np.sqrt(variances[0]*variances),out=np.zeros(len(MEASURES)),
                    where=variances[0]*variances>0.)
    return dict(spread=rounded,moving_months=sum(int((r['ranges']>TOL).any()) for r in results),
                contrasts={k:dict(zip(MEASURES,r.tolist(),strict=True))
                           for k,r in zip(AXES,contrasts,strict=True)},
                arrival_variance_share=dict(zip(TERMS,share.tolist(),strict=True)),
                arrival_rms=float(np.sqrt(variances[0])),
                within_parent_corr=dict(zip(MEASURES,rho.tolist(),strict=True)))


def _need(a):
    return dict(n=len(a),required_max=float(a[:,0].max()),
                lock_below=int((a[:,1]>TOL).sum()),max_excess_need=float(a[:,1].max()))


def aggregate(data,edition):
    two = [d for d in data if d[1] is not None]
    a = [d[0][1] for d in data]
    b = [d[1][1] for d in two]
    include = dict(original_first=data,first=data,original_second=two,second_only=two,second=two)
    stocks = {k:counts_stock(np.concatenate([d[2][k].ravel() for d in v]))
              for k,v in include.items()}
    path_bad = np.concatenate([((r['first'][:,:,None]<-TOL)|(r['second']<-TOL)).ravel()
                               for _,_,r in two])
    amounts = {}
    for excess,need,rows in (('short_of_common_first','need1',data),
                              ('short_of_common_both','need_both',two)):
        amounts[need] = _need(np.concatenate([np.column_stack((r[need],r[excess]))
                                             for _,_,r in rows]))
    return dict(first=movements(a,edition),second=movements(b,edition),stocks=stocks,
                paths_short=int(path_bad.sum()),required=amounts)


def verify(body):
    proof = read(support.PUBLIC)
    require(support.verify(proof)==proof['source'],'Signed #755 origin')
    dependence.verify(read(dependence.PUBLIC))
    require(set(body)=={'id','source','archive','counts','summary'} and
            body['id']==814 and body['source']==signature() and body['counts']==COUNT and
            len(bytes.fromhex(body['archive']))==32,'Portable source signature and frozen sample')
    q = body['summary']
    require(set(q)=={'first','second','stocks','paths_short','required'},'Aggregate quantities only')
    for k,n,months in (('first',232,22),('second',1728,20)):
        r = q[k]
        require(set(r)=={'spread','moving_months','contrasts','arrival_variance_share','arrival_rms',
                         'within_parent_corr'} and set(r['spread'])=={'parents','nonconstant','max','median'}
                and r['spread']['parents']==n and 0<=r['spread']['nonconstant']<=n
                and 0<=r['spread']['median']<=r['spread']['max'] and 0<=r['moving_months']<=months
                and (r['moving_months']==0)==(r['spread']['nonconstant']==0)
                and tuple(r['arrival_variance_share'])==TERMS and tuple(r['within_parent_corr'])==MEASURES
                and tuple(r['contrasts'])==AXES and all(tuple(v)==MEASURES for v in r['contrasts'].values())
                and r['arrival_rms']>=0. and 0<=min(r['arrival_variance_share'].values())
                and max(abs(x) for x in r['within_parent_corr'].values())<=1.+TOL,
                'Complete aggregate pressure and sibling statistics')
        same(sum(r['arrival_variance_share'].values()),float(r['arrival_rms']>0.))
        for x in r['contrasts'].values():
            require(np.isfinite(list(x.values())).all(),'Finite contrasts')
            same(x['arrival'],x['rush_wedge'])
    require(set(q['stocks'])=={'original_first','first','original_second','second_only','second'}
            and set(q['required'])=={'need1','need_both'} and 0<=q['paths_short']<=COUNT['paths'],
            'Frozen original, one lock and consecutive locks')
    for k,r in q['stocks'].items():
        n = COUNT['branches'] if k.endswith('first') else COUNT['paths']
        require(set(r)=={'n','min','near','below','max_shortfall','mean_shortfall'}
                and r['n']==n and r['near']>=0 and r['below']>=0 and r['near']+r['below']<=n
                and 0<=r['mean_shortfall']<=r['max_shortfall']
                and (r['below']>0)==(r['min'] < -TOL) and
                (not k.startswith('original') or r['min']>0.),'Closed stock arithmetic')
        same(r['max_shortfall'],max(0.,-r['min']))
    for k,n in (('need1',232),('need_both',216)):
        r = q['required'][k]
        require(set(r)=={'n','required_max','lock_below','max_excess_need'}
                and r['n']==n and 0<=r['lock_below']<=n
                and 0<=r['max_excess_need']<=r['required_max']
                and (r['lock_below']>0)==(r['max_excess_need']>TOL),
                'Minimax common quantity bound')
    require(q['paths_short']>=q['stocks']['second']['below'],'Path shortage includes final shortage')
    return dependence.canonical(body)


def compare(a,b):
    """Compare independently reconstructed quantities before publishing either archive."""
    if isinstance(a,dict):
        require(a.keys()==b.keys(),'Same private and aggregate fields')
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        require(isinstance(b,list) and len(a)==len(b),'Same archived array length')
        try:
            left = np.asarray(a)
        except ValueError:
            for left,right in zip(a,b,strict=True):
                compare(left,right)
        else:
            same(left,b)
    elif type(a) is float:
        same(a,b)
    else:
        require(a==b,'Same dates, source receipts, and classifications')


def run(lab,edition,publish):
    proof = signature()
    data, origins = analyze(lab,edition)
    folder = lab/'arrival814'/'verified'
    require(folder.resolve()==folder and not folder.is_relative_to(ROOT),'Private work area')
    detail = dict(origins=origins,records={
        day:dict(first=[x.tolist() for x in a],second=[x.tolist() for x in b] if b else [],
                 stocks={k:x.tolist() for k,x in r.items()})
        for day,(a,b,r) in zip(DAYS,data,strict=True)})
    body = dict(id=814,source=proof,archive=dependence.canonical(detail),counts=COUNT,
                summary=aggregate(data,edition))
    require(signature()==proof,'Stable verification fingerprint')
    verify(body)
    dependence.save(folder/f'details{edition}.json',detail)
    dependence.save(folder/f'summary{edition}.json',body)
    if edition=='B':
        prior, prior_body = read(folder/'detailsA.json'),read(folder/'summaryA.json')
        require(dependence.canonical(prior)==prior_body['archive'],'Sealed first edition')
        compare(prior,detail)
        compare(prior_body['summary'],body['summary'])
        verify(prior_body)
        if publish:
            dependence.save(PUBLIC,prior_body)
        if PUBLIC.exists():
            require(read(PUBLIC)==prior_body,'Public aggregate matches both editions')
        body = prior_body
    print(edition,verify(body),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--edition',choices=('A','B'))
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B')
            and (args.lab is None or (args.lab.is_dir() and not args.lab.is_relative_to(ROOT))),
            'An authorized work area and both original archives before publication')
    if args.lab:
        run(**vars(args))
    else:
        print('Portable aggregate',verify(read(PUBLIC)))

