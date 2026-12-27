"""#643. Distinguish initial demand, target-month demand and across-date moments."""
from pathlib import Path
import argparse
import numpy as np
from . import (dispatch_price_timing as timing, dispatch_demand_panel as panel,
               dispatch_clock_bound as bound, dispatch_clock_path as path, dispatch_clock_inputs as inputs)
from .record import ROOT, read, digest, fingerprints, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_demand_clock_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_demand_clock_20261228.json'
FILES = list(dict.fromkeys([*timing.FILES,*panel.FILES,*bound.FILES,*path.FILES,*inputs.FILES,
                            timing.PUBLIC,panel.PUBLIC,REG,Path(__file__).resolve()]))
EPS = read(REG)['threshold']
ARMS = panel.ARMS
RULES = timing.pool.RULES


def stamp():
    f = fingerprints(FILES)
    return dict(files=len(f),sha256_lf=timing.prior.hash_object(f))


def cross(x,y):
    require(x.shape==y.shape and x.ndim==1 and len(x)>1 and np.isfinite([x,y]).all(),
            'Covariance of aligned observations')
    return float((x-x.mean())@(y-y.mean())/len(x))


def endpoint(levels):
    """Rows: lagged, current log P. Columns: lagged, current log Q. Include subtraction signs."""
    require(levels.shape==(22,2,2),'Parent, child and two log levels')
    a,b = levels[:,:,0],levels[:,:,1]
    c = np.array([[(-1)**(i+j)*cross(a[:,i],b[:,j]) for j in range(2)] for i in range(2)])
    total = cross(a[:,1]-a[:,0],b[:,1]-b[:,0])
    require(abs(c.sum()-total)<1.e-11,'Endpoint covariance identity')
    return dict(dated=total,parts=c.tolist(),price=c.sum(1).tolist(),quantity=c.sum(0).tolist())


def difference(d):
    signs = panel.directions(d)
    return dict(mean=d.mean(0).tolist(),positive=(signs>0).sum(0).tolist(),
                negative=(signs<0).sum(0).tolist(),
                price_and_output_up=int(np.all(signs[:,:2]>0,axis=1).sum()),
                price_down_output_up=int(((signs[:,0]<0)&(signs[:,1]>0)).sum()))


def separate(cells):
    require(cells.shape==(22,2,2,4) and np.isfinite(cells).all(), 'Two-by-two demand design')
    a = (cells[:,1]-cells[:,0]).mean(1)
    b = (cells[:,:,1]-cells[:,:,0]).mean(1)
    ab = cells[:,1,1]+cells[:,0,0]-cells[:,1,0]-cells[:,0,1]
    y = cells.mean((1,2))
    z = cells-y[:,None,None,:]
    terms = np.stack([v[:,0]*v[:,1] for v in (a/2,b/2,ab/4)],axis=1)
    within = (z[:,:,:,0]*z[:,:,:,1]).mean((1,2))
    np.testing.assert_allclose(within,terms.sum(1),atol=1.e-12,rtol=0.)
    total = cross(cells[:,:,:,0].ravel(),cells[:,:,:,1].ravel())
    require(abs(total-cross(y[:,0],y[:,1])-within.mean())<1.e-12,'Two sources of covariance')
    return dict(opening=difference(a),target=difference(b),interaction=difference(ab),
                within=float(within.mean()),terms=terms.mean(0).tolist(),combined=total)


def analyze(cells,levels,actual,reference,r):
    dated = cells.mean((1,2))
    np.testing.assert_allclose(dated,reference,atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(dated[:,:2],levels[:,1]-levels[:,0],atol=1.e-11,rtol=0.)
    require(abs(timing.corr(dated[:,0],dated[:,1])-r)<1.e-10, 'Same correlation as #642')
    return dict(endpoints=endpoint(levels),signs=separate(cells),bounds=bound.check(cells,actual))


def recover(base,root,rule):
    days = list(timing.pool.DATES)
    table = np.empty((2,22,8,2,4))
    levels = np.empty((2,22,8,2,2))
    schedule = [(i,k,d) for i,d in enumerate(days) for k in range(8)]
    cases = inputs.generate(base,root,rule)
    for (i,k,d),(day,index,j,t,first,second) in zip(schedule,cases,strict=True):
        require((day,index)==(d,k) and j in (1,2) and t.lam==1., 'All original targets exactly once')
        for h,(arm,trees) in enumerate(zip(ARMS,(first,second),strict=True)):
            with panel.depth.model.installed(t,arm):
                table[h,i,k],levels[h,i,k] = path.extract(t,k,j,*trees)
    return table.reshape(2,22,2,4,2,4).mean(3),levels.mean(2)


def project(base,root):
    saved = stamp()
    ref = read(timing.PUBLIC)
    timing.verify(ref)
    panel.verify(read(panel.PUBLIC))
    d = read(root/'pool625.json')
    require(d['sha256_lf']==fingerprints(timing.pool.FILES),'Same #625 archives')
    results = {}
    market = timing.src
    panels = [market.old.score.seq.market.panel(base.parent,ed) for ed in ('A','B')]
    x,y = [market.market.observed(z,timing.pool.DATES,'steel') for z in panels]
    np.testing.assert_array_equal(x,y)
    for rule in RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(d['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Matched reference scores')
        q = read(g)
        require(q['sha256_lf']==fingerprints(market.FILES),'Same #608 code')
        cells,levels = recover(base,root,rule)
        for i,arm in enumerate(ARMS):
            key = arm+'_'+rule
            expected = q['means'] if arm=='both' else q['references']['571']
            rr = ref['series'][key]['full']['pearson']
            mean = np.asarray([expected[d] for d in timing.pool.DATES])
            results[key] = analyze(cells[i],levels[i],x[:,0],mean,rr)
        print(rule,'both arms verified',flush=True)
    require(saved==stamp(),'Stable data procedures')
    return dict(id=643,source=saved,dates=22,series=results)


def verify(report):
    timing.verify(read(timing.PUBLIC))
    panel.verify(read(panel.PUBLIC))
    require(EPS==1.e-10 and report['id']==643 and report['source']==stamp() and report['dates']==22
            and set(report['series'])=={a+'_'+r for a in ARMS for r in RULES},'All arms')
    for z in report['series'].values():
        e,s = z['endpoints'],z['signs']
        c = np.asarray(e['parts'])
        require(c.shape==(2,2) and np.isfinite(c).all() and abs(e['dated']-c.sum())<1.e-11
                and len(s['terms'])==3 and abs(sum(s['terms'])-s['within'])<1.e-11 and
                abs(s['combined']-s['within']-e['dated'])<1.e-11,'Price and production covariance split')
        np.testing.assert_allclose(c.sum(1),e['price'],atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(c.sum(0),e['quantity'],atol=1.e-12,rtol=0.)
        for k in ('opening','target','interaction'):
            q=s[k]
            require(len(q['mean'])==len(q['positive'])==len(q['negative'])==4
                    and np.isfinite(q['mean']).all() and all(0<=min(a,b) and a+b<=22
                         for a,b in zip(q['positive'],q['negative'],strict=True))
                    and 0<=q['price_and_output_up']<=q['positive'][0] and
                    0<=q['price_down_output_up']<=q['negative'][0] and
                    q['price_down_output_up']+q['price_and_output_up']<=q['positive'][1],
                    'Signed contrasts at all dates')
        require(set(z['bounds'])=={'opening','target','joint'},'Both timing margins and joint')
        for name,b in z['bounds'].items():
            require(len(b['witness'])==(4 if name=='joint' else 2) and
                    0<=b['build_possible']<=22 and np.isfinite([b['lower'],b['upper']]).all()
                    and all(b['lower']-1.e-11<=v<=b['upper']+1.e-11 for v in [e['dated'],*b['witness']]),
                    'All retrospective witnesses and original mean covered')
    return timing.prior.hash_object(report)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(bool(a.base)==bool(a.private),'Both private archives together')
    data = project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    body = read(PUBLIC)
    if data is not None:
        require(data==body,'Same timing moments')
    print('Verified private comparison' if data else 'Portable checks',verify(body))
