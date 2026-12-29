"""#835–836. Joint construction and measurement restrictions on two routes."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_paths as old, dispatch_industry_invest as invest,
               dispatch_industry_overlap as overlap)
from .record import ROOT, VERIFY, digest, read, require, fingerprints

basis, scale, co = old.basis, old.scale, old.cohorts
REG = ROOT / 'references/lc_evidence_dispatch_industry_overlap_20261229.json'
FILES = list(dict.fromkeys([*old.FILES,*old.PUBLIC,*invest.FILES,*overlap.FILES,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_joint.py',
                            ROOT/'tests/test_lc_dispatch_industry_overlap.py']))
PUBLIC = [VERIFY/r.name for r in (invest.REG,REG)]
SIZES = dict(single29=29,early19=19,later11=11,full25=25,main21=21)
TOL = 1.e-8


def signature():
    require((read(invest.REG)['id'],read(REG)['id'])==(835,836),'Methods fixed')
    return basis.canonical(fingerprints(FILES))


def contrasts(lo,hi,months,rho):
    """Necessary bounds using only raw endpoint boxes, after inherited projects mature."""
    n = len(months)
    require(n>=6 and lo.shape==hi.shape==(n,2) and (lo>0).all() and (hi>=lo).all()
            and 0<rho<=1,'Positive observations')
    decay = rho**np.arange(n)[:,None]
    L,U = lo/decay, hi/decay
    bounds = dict(lower=0.,upper=1.,lower_pair=None,upper_pair=None)
    violations = (np.maximum.accumulate(L,axis=0)>U*(1+1.e-12)).any(0)
    bounds['individual_decline'] = violations.tolist()
    if violations.any():
        return bounds
    for t in range(5,n):
        for s in range(4,t):
            a,c = np.maximum(0.,L[t]-U[s])
            b,d = np.maximum(0.,U[t]-L[s])
            if a>0 and a/(a+d)>bounds['lower']:
                bounds.update(lower=float(a/(a+d)),lower_pair=[months[s],months[t]])
            if c>0 and b/(b+c)<bounds['upper']:
                bounds.update(upper=float(b/(b+c)),upper_pair=[months[s],months[t]])
    return bounds


def compare(lo,hi,params,months,ref):
    raw,summary = {},{}
    check = contrasts(lo,hi,months,params[0])
    for k in invest.MODES:
        detail,v = invest.solve(lo,hi,params,k)
        raw[k] = detail
        v['floor'] = 0.
        v['uncertified_attempts'] = len(detail['unresolved'])
        if old.valid(v):
            require(v['share_error']<=TOL,'Share recovery')
        summary[k] = v
    a,b,c = [summary[k] for k in ('independent','fixed','zero')]
    if all(i['ok'] for i in (a,b,c)):
        require(a['lower']<=b['upper']+TOL and b['lower']<=c['upper']+TOL,'Nested restrictions')
        lower,upper = [max(ref[k][edge] for k in ('sc','mica')) for edge in ('lower','upper')]
        require(lower<=a['upper']+TOL and upper+TOL>=a['lower'],'Independent route intervals reproduce')
        if b['zero_feasible']:
            require(not any(check['individual_decline']) and check['lower']<=check['upper']+TOL,
                    'Inherited-cohort-free increment bound')
            s = raw['fixed']['feasible']['share']
            require(s is None or check['lower']-TOL<=s<=check['upper']+TOL,'Common share in every interval')
    return raw,dict(cells=summary,increments=check)


def starts(lab,edition,params):
    raw,brief = {},{}
    proxy,proof = scale.tables.load(lab)
    direct,receipt = old.direct.load(lab.parent.parent,edition)
    first,second = map(read,old.PUBLIC)
    require(read(scale.PUBLIC)['source']==proof and second['source']==receipt,'Same denomination')
    for k,n in SIZES.items():
        p = proxy[k] if k in proxy else direct[k]
        require(len(p['month'])==n,'Fixed length')
        raw[k],brief[k] = {},{}
        for mode in scale.MODES:
            raw[k][mode],brief[k][mode] = {},{}
            for width in old.WIDE if k in proxy else ('rect',):
                if k in proxy:
                    lo,hi = scale.tables.limits(p,mode,scale.WIDTHS[width])
                    ref = first['spans'][k][mode][width]
                else:
                    div = np.asarray(p['days'])[:,None] if mode=='day' else 1.
                    lo,hi = p['lo']/div,p['hi']/div
                    ref = second['spans'][k][mode]['cohorts']
                data,res = compare(lo[:,:2],hi[:,:2],params,p['month'],ref)
                raw[k][mode][width],brief[k][mode][width] = data,res
    return raw,brief


def geometry(p,width):
    """Eliminate heights. Any two mixed lower terms sum to at most the chart centre
    total once the own-layer bounds hold. Hence only three pairs of bounds on
    alpha survive: one for each layer and one for their sum.
    """
    c = p['chart']
    r,C = c['r'],c['center']
    a,b = c['inverse_g_bounds']
    l,u = p['quo'][width]['lo'],p['quo'][width]['hi']
    require(l.shape==u.shape==C.shape and (C>r).all() and 0<a<=1<=b and
            (l>0).all() and (u>=l).all(),'Chart and rate boxes')
    def plus(v):
        return np.column_stack((v,v.sum(1)))
    lower = (plus(C)-r)/plus(u)
    upper = (plus(C)+r)/plus(l)
    A,B = float(lower.max()),float(upper.min())
    # e relaxes Q/U only, log(alpha) remains common.
    e = max(0.,np.log(A/b),np.log(a/B),.5*np.log(A/B))
    alpha = (max(a,A*np.exp(-e))+min(b,B*np.exp(e)))*.5
    L = np.maximum(C-r,l*alpha*np.exp(-e))
    U = np.minimum(C+r,u*alpha*np.exp(e))
    first = np.maximum(0.,C.sum(1)-r-L.sum(1))
    x = L.copy()
    z = np.minimum(first,np.maximum(0.,U[:,0]-L[:,0]))
    x[:,0] += z
    x[:,1] += first-z
    primal = max(0.,a-alpha,alpha-b,((L-x)/C).max(),((x-U)/C).max(),
                 ((np.abs((x-C).sum(1))-r)/C.sum(1)).max())
    require(primal<=TOL,'Constructive upper witness')
    rect = (c['hi']<l)|(u<c['lo'])
    layers = np.maximum(a,lower[:,:2].max(1))>np.minimum(b,upper[:,:2].min(1))+1.e-12
    shared = np.maximum(a,lower.max(1))>np.minimum(b,upper.min(1))+1.e-12
    require((rect.any(1)<=layers).all() and (layers<=shared).all(),'Nested measurement gates')
    data = dict(L=lower.tolist(),U=upper.tolist(),alpha=float(alpha),x=x.tolist(),
                rectangles=rect.tolist(),axis_by_month=layers.tolist(),shared_by_month=shared.tolist())
    return data,dict(months=len(C),independent=int(rect.any(1).sum()),axis=int(layers.sum()),
                     shared=int(shared.sum()),radius=float(e),primal=float(primal))


def chart_phase(p,width,e,params=None):
    """An independent linear check using a single chart axis and common edges."""
    c = p['chart']
    a,b = c['inverse_g_bounds']
    C,r = c['center']/c['axis_max'],c['r']/c['axis_max']
    l,u = (p['quo'][width][k]/c['axis_max'] for k in ('lo','hi'))
    n = len(C)
    G = np.eye(n) if params is None else co._design(n,params)
    m = G.shape[1]
    X = np.kron(G,np.eye(2))
    N = np.kron(np.eye(n),c['normals'])
    h = np.r_[np.zeros(2*m),1.]
    A = np.vstack((np.c_[N@X,np.zeros(len(N))], np.c_[-X,l.ravel()*np.exp(-e)],
                   np.c_[X,-u.ravel()*np.exp(e)],-h,h))
    rhs = np.r_[N@C.ravel()+r,np.zeros(4*n),-a,b]
    result = co._phase(A,rhs)
    if result.status==4 and 'HiGHS Status 0' in result.message:
        result = co._phase(A,rhs,single=False)
    if not result.success:
        return dict(feasible=None,status=int(result.status))
    v = np.maximum(0.,result.x[:-1])
    error = float(max(0.,(A@v-rhs).max()))
    if error<=1.e-10:
        if params:
            for i in range(2):
                K,_ = co._replay(n,v[i:-1:2],params)
                require(np.abs(K-(X@v[:-1])[i::2]).max()<=TOL,'Joint chart replay')
        return dict(feasible=True,primal=error,x=v.tolist())
    # Nonnegative separator with the +height rows and alpha upper row
    # absorbing round-off. All original columns are checked again.
    y = np.maximum(-result.ineqlin.marginals,0.)
    rows = np.r_[np.arange(0,6*n,6),np.arange(2,6*n,6),len(rhs)-1]
    cover = A[rows].sum(0)
    require((cover>0).all(),'Positive chart anchors')
    y[rows] += max(0.,float(((1.e-13-y@A)/cover).max()))
    y /= y.sum()
    if (y@A).min()>=0. and y@rhs< -1.e-12:
        return dict(feasible=False,weights=y.tolist(),separation=float(-y@rhs))
    return dict(feasible=None,status=int(result.status))


def bridge(lab,edition,params):
    data,proof = overlap.load(lab.parent.parent,lab,edition)
    raw,brief = {},{}
    for key,p in data.items():
        raw[key],brief[key] = {},{}
        for w in ('half','wide'):
            d,v = geometry(p,w)
            e = v['radius']
            d['zero'] = chart_phase(p,w,0.)
            require(d['zero']['feasible']==(e<=TOL),'Panel-wide common scale and common edges')
            if e>TOL:
                d['above'] = chart_phase(p,w,e+1.e-9)
                d['below'] = chart_phase(p,w,max(0.,e-5.e-7))
                require(d['above']['feasible'] is True and d['below']['feasible'] is False,'LP radius')
            else:
                d['paths'] = chart_phase(p,w,0.,params)
            v['path_test'] = 'skipped' if 'paths' not in d else str(d['paths']['feasible'])
            raw[key][w],brief[key][w] = d,v
        require(brief[key]['wide']['radius']<=brief[key]['half']['radius']+TOL,'Nested rate widths')
    return raw,dict(source=proof,spans=brief)


def compute(lab):
    sig = signature()
    home = basis.folder(lab)
    require(old.verify(list(map(read,old.PUBLIC)))['complete']==108,'Archive')
    params = invest.parameters()
    results = []
    for ed in 'AB':
        summary = []
        for name,fn,identifier in [('projects',starts,835),('common_chart',bridge,836)]:
            raw,v = fn(lab,ed,params)
            f = home/f'{name}{ed}.json'
            basis.seal(f,raw)
            summary.append(dict(id=identifier,code=sig,private=digest(f),
                                **(dict(spans=v) if identifier==835 else v)))
        basis.seal(home/f'matching{ed}.json',summary)
        results.append(summary)
    require(results[0]==results[1] and signature()==sig,'Paired checks and signatures')
    return results[0]


def verify(batch):
    a,b = batch
    require([v['id'] for v in batch]==[835,836] and a['code']==b['code']==signature()
            and all(len(bytes.fromhex(v['private']))==32 for v in batch),'Coverage')
    checked = []
    for key,n in SIZES.items():
        for mode in scale.MODES:
            for w in old.WIDE if key in ('single29','early19','later11') else ('rect',):
                r = a['spans'][key][mode][w]
                for k in invest.MODES:
                    v = r['cells'][k]
                    require((v['mode'],v['months'],v['routes'])==(k,n,2),'Route projection')
                    if old.valid(v):
                        require(v['share_error']<=TOL,'Witness')
                        checked.append(v)
                a1,a2,a3 = [r['cells'][k] for k in ('independent','fixed','zero')]
                if all(t['ok'] for t in (a1,a2,a3)):
                    require(a1['lower']<=a2['upper']+TOL and a2['lower']<=a3['upper']+TOL,
                            'Nested alternatives')
    bridges = []
    for k,(_,_,_,_,n) in overlap.MATCHES.items():
        for width in ('half','wide'):
            v = b['spans'][k][width]
            require(0<=v['independent']<=v['axis']<=v['shared']<=v['months']==n
                    and 0<=v['primal']<=TOL and v['radius']>=0
                    and (v['path_test']=='skipped')==(v['radius']>TOL),'Chart gates')
            bridges.append(v['path_test'])
    return dict(certified=len(checked),total=48,unresolved_attempts=sum(v['uncertified_attempts'] for v in checked),
                lp_calls=sum(v['lp_calls'] for v in checked),chart_paths=bridges)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Signed assets')
    rows = compute(a.lab) if a.lab else list(map(read,PUBLIC))
    print(verify(rows))
    if a.publish:
        for path,item in zip(PUBLIC,rows,strict=True):
            basis.seal(path,item)
