"""Joint observed one-step repricing envelope with identical signs at both maturities."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_timing as tim,live_news as news,live_curve as curve
from .record import (ROOT,VERIFY,check_hashes,fingerprints,require,read,rows,finish,private_directory,
                     write_json)

extra = ROOT/'references/lc_evidence_live_jointprice_20261225.json'
P = read(extra)
OUT = VERIFY/tim.DOC.name
sc = tim.score
FILES = list(dict.fromkeys([*tim.FILES,*news.FILES,news.OUT,*curve.FILES,curve.OUT,extra,
                            Path(__file__).resolve()]))


def prices(folder):
    universe = rows(folder/'strip.csv',read(curve.OUT)['local_sha256']['strip.csv'])
    x = [b for b in universe if int(b['rank'])==P['rank']][:max(P['dates'])]
    require(len(x)==26 and x[0]['month']=='2024-05' and x[-1]['month']=='2026-06'
            and all(a['code2']==b['code1'] and a['code1']==b['code0']
                    for a,b in zip(x,x[1:])),'Calendar and maturity identity')
    def log(k):
        return np.log([float(b[k]) for b in x])
    inflation = np.diff(log('cpi'))
    data = {}
    for p,q in product(P['series'],P['quotes']):
        spot,f,g = log(p),log(q+'1'),log(q+'2')
        a,b = spot[1:]-f[:-1]-inflation,f[1:]-g[:-1]-inflation
        np.testing.assert_allclose(b-a,(f-spot)[1:]-(g-f)[:-1],atol=1e-13,rtol=0)
        data[p,q] = np.column_stack((a,b))
    return data


def planes(w):
    # A 2D zonotope's edges run parallel to generators. Use both signs of
    # every nonzero normal. Normalize so that the supporting value is one.
    g = w[:,np.any(w!=0.,axis=0)].T
    require(np.linalg.matrix_rank(g)==2,'Non-collinear quote responses')
    axis = np.column_stack([-g[:,1],g[:,0]])
    axis /= abs(axis@g.T).sum(1)[:,None]
    return np.vstack([axis,-axis])


def joint(w,y):
    a = planes(w)
    values = y@a.T
    rhs = values.max(0)
    sol = linprog([0.,0.,1.],-np.column_stack([a,np.ones(len(a))]),-rhs,
                  bounds=[(None,None),(None,None),(0.,None)],method='highs')
    require(sol.success,'Joint hull with common shift')
    shift = sol.x[:2]
    scale = float(sol.x[-1])
    dual = -sol.ineqlin.marginals
    require(abs((values-shift@a.T).max()-scale)<1e-7 and
            max(abs(dual@a).max(),abs(dual.sum()-1),abs(dual@rhs-scale))<1.e-7
            and min(dual)>-1e-9,'Primal and dual support')
    projection = np.array([[1.,0.],[0.,1.],[-1.,1.]])
    width = abs(projection@w).sum(1)
    residual = y@projection.T
    outside = abs(residual)>width+1.e-10
    invalid = values.max(1)>1+1.e-9
    require(not np.any(outside.any(1)&~invalid),'Marginal vs joint')
    return dict(n=len(y),outside=outside.sum(0).tolist(),joint=int(invalid.sum()),
                marginal=int(outside[:,:2].any(1).sum()),shifted=scale,
                unshifted=float(values.max()),lower=float(max(np.ptp(residual,axis=0)/(2*width))),
                width=width.tolist())


def test_impulses(z,i,params):
    m = tim.model(i,params)
    sig = m.primitive[0]
    _,name,_ = tim.CASES[i]
    w = news.kernel(name)
    require(tuple(tim.P['designs'][name])==w and m.p.shock_persistence[0]==.8,'Original scenario')
    np.testing.assert_array_equal(z['signs'],m.signs)
    np.testing.assert_array_equal(z['W'],m.shock)
    a,b = z['M'][[5,6]]@z['T']
    np.testing.assert_allclose([a,b],z['M'][[6,-1]],rtol=0,atol=1.e-10)
    load = z['M'][[5,6]]@z['W']
    np.testing.assert_allclose(abs(z['signs']@load.T).max(0),abs(load).sum(1),rtol=0,atol=1.e-12)
    # Check every queue state over the first 46 months, all 2048 histories.
    v = sc.tape()[:,:,:4]
    state = np.zeros((len(v),3))
    ix = [0,23,24]
    E = z['T'][ix].copy()
    E[:,ix] = 0
    require(abs(E).max()<1.e-10,'Autonomous news')
    transition = z['T'][np.ix_(ix,ix)]
    scale = m.scale[ix]
    peak = 0.
    base = np.zeros(len(v))
    current = prior = np.zeros(len(v))
    for k in range(v.shape[1]):
        new = sig*v[:,k,0]
        pending = .8*base+w[1]*current+w[2]*prior
        base = pending+w[0]*new
        state = state@transition.T+v[:,k]@z['W'][ix].T
        error = state*scale-np.column_stack([base,pending,w[2]*current])
        peak = max(peak,float(abs(error).max()))
        prior,current = current,new
    require(peak<1e-10,'History-by-history timing')
    return load,peak


def run(study,root,parts,folder,dest):
    dest = private_directory(dest)
    benchmark = sc.verify(read(sc.OUT))
    panels = sc.ST.split.load(study)
    cfg = tim.sc.settings(study/'真实校准_20261225')
    market = tim.sc.cone.survey(panels[10],'spot','close')
    tape = sc.tape()
    data = prices(study/'实据校核_20261225/曲线A')
    scales = {k:news.scales(k) for k in tim.P['designs']}
    cases,quotes,summary = [],[],[]
    for j,(i,k,f) in enumerate(tim.CASES):
        r,z = tim.load(folder,j)
        if not r['ok']:
            cases.append(dict(ix=j,trial=r['trial'],ok=False,reason=r['reason']))
            continue
        parent = tim.sc.CASES[i]
        target = scales[k if f=='energy' else 'original'][parent[-1]]
        require(abs(r['sigma']-target)<1e-12,'Independent training calendar')
        if k=='original':
            old,t = tim.sc.load(root/str(i%parts),i)
            require(old['artifact']==benchmark['cases'][i]['artifact'],'Frozen parent')
            for key in z:
                np.testing.assert_allclose(z[key],t[key],atol=1.e-11,rtol=0)
        load,err = test_impulses(z,j,cfg)
        for (s,q),y in data.items():
            for n in P['dates']:
                v = joint(load,y[:n-1])
                quotes.append(dict(ix=j,n=n,spot=s,quote=q,spot_out=v['outside'][0],future_out=v['outside'][1],
                                   basis_out=v['outside'][2],joint=v['joint'],shift=v['shifted']))
        main = joint(load,data['spot','close'])
        path = sc.E.simulate(z,r['index'],tape)
        down = parent[1]!='none'
        gaps = sc.moments(z,market,1,down)
        med = {}
        for n in sc.WINDOW:
            a,keys = sc.dated_paths(path,1,down,n)
            quant,hits = sc.quantiles(a,keys,benchmark['observed'][str(n)])
            med[str(n)] = dict(median=dict(zip(keys,quant[:,1].tolist(),strict=True)),
                               outside=[key for key,flag in zip(keys,hits,strict=True) if not flag])
        record = dict(ix=j,trial=r['trial'],sigma=r['sigma'],ratio=r['ratio'],impulses=err,
                      ok=True,artifact=r['artifact'],direct=r['direct'],joint=main,moments=gaps,metrics=med)
        cases.append(record)
        summary.append(dict(ix=j,id=i,profile=k,scale=f,amplitude=r['sigma'],ratio=r['ratio'],
                            pass_raw=r['direct']['meets'],joint=main['joint'],dilation=main['shifted'],
                            shared=gaps['shared'],core=gaps.get('core',''),
                            **{name:med['17']['median'].get(name,'') for name in sc.COLS}))
        print(j,main['joint'],main['shifted'],gaps['shared'],flush=True)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),plan=tim.P,checks=P,targets=tim.TARGET,
                            snapshots=len(quotes),cases=cases,estimated=False),
                  {'summary.csv':summary,'pairs.csv':quotes})


def validate(x):
    check_hashes(x,FILES)
    require(x['plan']==tim.P and x['checks']==P and not x['estimated'] and
            x['targets']==tim.TARGET and [tuple(z['trial']) for z in x['cases']]==tim.CASES,
            'Plans and complete sample')
    ok = [z for z in x['cases'] if z['ok']]
    require(x['snapshots']==len(ok)*12,'All clock variants')
    for z in ok:
        a = z['joint']
        require(a['n']==25 and 0<=a['marginal']<=a['joint']<=25 and
                a['lower']-1.e-7<=a['shifted']<=a['unshifted']+1.e-7 and
                z['direct']['children']==16 and z['impulses']<=1.e-10,'Simultaneous support')
    return x


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('study','root','folder','dest'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    x = validate(run(**args))
    if public:
        write_json(OUT,x)
