"""Joint pre-comparison scale stresses. Reprice portfolios on isolated copies only."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import numpy as np

from . import live_cone as cone,live_demand as demand,emp_costscale as cost
from .record import ROOT,VERIFY,read,require,private_directory,digest,fingerprints,write_json

stats = cone.stats
b = stats.buf
s = b.supply
DOC = ROOT/'references/lc_evidence_live_scale_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*cone.FILES,*demand.FILES,demand.OUT,*cost.FILES,cost.OUT,
                            DOC,Path(__file__).resolve()]))
CASES = list(product(P['controls'],P['stock'],P['cost'],P['demand']))


def settings(run):
    bench = cost.validate(read(cost.OUT))['settings']
    raw,_ = cost.scales(run)
    require(bench==raw,'Pre-window quote innovations')
    shock = demand.scales()
    r = stats.validate(read(stats.OUT))
    chosen = {(a['index'],a['scale']):b.CASES[a['chosen']][2] for a in r['ranking']}
    require(len(chosen)==12 and set(P['demand'])==set(shock),'All presets')
    return {k:v['sigma'] for k,v in bench.items()},shock,chosen


def model(case,params):
    i,kind,price,signal = case
    prices,volatility,chosen = params
    if kind=='none':
        core = m = s.Local(i)
    else:
        m = b.Buffer(i,kind,chosen[i,kind])
        core = m.base
    line = core.core.base_model
    a,c = volatility[signal],prices[price]
    line.primitive = (a,c,*line.primitive[2:])
    line.p = replace(line.p,shock_scales=(line.now*a,c,*line.p.shock_scales[2:]))
    line.p.validate()
    core.shock[:2,:2] = np.diag(np.asarray(line.p.shock_scales[:2])/line.scale[:2])
    if kind!='none':
        m.shock[:-1] = core.shock
    require(m.p.shock_scales[0]==.25*a and m.p.shock_scales[1]==c and
            m.primitive[0]==a and (m.now,m.later,m.end)==(.25,.50,.25),'Installments')
    return m


def child(m,sol,vector,extra):
    x,z = s.evaluate(m,sol,vector)
    if extra:
        acc,floor = b.ledger_check(m,x,z)
    else:
        d = np.zeros(4)
        d[m.active] = x[0,s.D:]
        a = b.ledger.detail(m.core,x[:,:s.D],z,d)
        acc,floor = a['peak'],float(a['floor'].min())
    require(np.isfinite(floor) and np.isfinite(acc).all() and
            all(np.isfinite(v).all() for v in z.values()),'Finite successor')
    return z,float(abs(acc).max()),floor


def radius(m,sol,extra):
    # Hold the local risky positions fixed. This is a diagnostic of the
    # embedding into nonlinear equations, not a second-order solution.
    a,z = s.evaluate(m,sol,np.zeros(m.ns))
    y = m.successors(a,z)[0]
    shock = (y-s.center(m,sol['holdings']))/m.scale
    np.testing.assert_allclose(shock,m.signs@m.shock.T,atol=1e-11,rtol=0.)
    np.testing.assert_allclose(4*(y[:,0]-y[:,23]),m.primitive[0]*m.signs[:,0],atol=1e-13)
    future = []
    errors = []
    slack = []
    exceptions = []
    for j,u in enumerate(shock):
        try:
            zz,e,x = child(m,sol,u,extra)
            future.append(zz)
            errors.append(e)
            slack.append(x)
        except (ValueError,ArithmeticError,RuntimeWarning) as err:
            exceptions.append([j,type(err).__name__,str(err)[:200]])
    count = len(exceptions)
    peak = row = None
    if not count:
        f = {k:np.stack([c[k] for c in future],axis=1) for k in z}
        e = m.conditions(a,z,f,False)
        require(np.isfinite(e).all(),'Finite raw conditions')
        peak = float(abs(e).max())
        row = int(abs(e).argmax())
    low = min(slack,default=None)
    high = max(errors,default=None)
    return dict(domain=dict(children=len(y),exceptions=count,nonpositive=sum(x<=0 for x in slack),
                    minimum=low,budget=high,raw=peak,row=row,meets=(count==0 and low>0 and
                    max(high,peak)<=P['gate']['raw'])),exceptions=exceptions)


def solve(case,params):
    extra = case[1]!='none'
    m = model(case,params)
    sol,info = m.select()
    if extra:
        g,tests = b.derivatives(m,sol)
        check = b.directions(m,sol,g)
    else:
        g,tests = s.screens(m,sol)
        g = np.vstack([g,g[6]@sol['transition']])
        check = {}
    diag = radius(m,sol,extra)
    z = dict(G=sol['policy'],T=sol['transition'],W=m.shock,M=g,h=sol['holdings'],signs=m.signs)
    return dict(ok=True,volatility=list(m.primitive),**info,**tests,**check,**diag),z


def load(out,i):
    file = out/f'p{i:03}.json'
    r = read(file)
    require(r['sha256_lf']==fingerprints(FILES) and r['id']==i and r['settings']==list(CASES[i]),
            'Version and design')
    if not r['ok']:
        return r,None
    source = file.with_suffix('.npz')
    require(r['artifact']==digest(source),'Local coefficients')
    with np.load(source,allow_pickle=False) as k:
        z = dict(k)
    require(all(np.isfinite(v).all() for v in z.values()),'Finite policy')
    return r,z


def work(run,out,part,parts):
    require(0<=part<parts and len(CASES)%parts==0,'Partition')
    folder = private_directory(out/str(part))
    config = settings(run)
    for i in range(part,len(CASES),parts):
        file = folder/f'p{i:03}.json'
        case = CASES[i]
        try:
            with np.errstate(all='raise',under='ignore'):
                rec,z = solve(case,config)
        except (ValueError,ArithmeticError,RuntimeError,AssertionError,RuntimeWarning,np.linalg.LinAlgError) as err:
            rec = dict(ok=False,exception=type(err).__name__,detail=str(err))
        if rec['ok']:
            source = file.with_suffix('.npz')
            with source.open('xb') as f:
                np.savez_compressed(f,**z)
            rec['artifact'] = digest(source)
        write_json(file,dict(sha256_lf=fingerprints(FILES),id=i,settings=list(case),**rec))
        row,_ = load(folder,i)
        print(i,case,row['ok'],row.get('domain',row.get('detail','')[:180]),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['run','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--part',type=int,required=True)
    p.add_argument('--parts',type=int,required=True)
    work(**vars(p.parse_args()))
