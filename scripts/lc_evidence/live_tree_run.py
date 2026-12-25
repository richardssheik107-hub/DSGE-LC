"""Convergence, stage accounts and hard feasibility gates at every distinct node."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as tr
from .record import ROOT,read,require,fingerprints,write_json,digest,private_directory

FILES = [*tr.FILES,Path(__file__).resolve()]
P = tr.P
EPS = tr.STOP


def books(tree,x,z):
    e = tree.extra
    m = tree.m.base if e else tree.m
    detail = tr.scale.b.ledger.detail(m,x[:,:27],z,np.zeros(4))
    errors = detail['errors']
    floor = detail['floor']
    if e:
        b = z['down']
        u = z['ds']+x[:,-1]-b
        fee = .5*tree.m.K*(b-x[:,-1])**2
        errors['E33.budget_D'] += fee
        errors['bond_ledger'] += fee
        errors['E38.final_resources_redundant_audit'] -= fee
        errors['throughput'] = (z['q']+m.p.inventory_survival*x[:,18]+m.e*x[:,19]+x[:,-1]
                                -z['use']-x[:,19]-z['physical']-b)
        errors['use'] = u-z['use']
        floor = np.minimum(floor,np.minimum(u,b))
    else:
        u = z['ds']
        b = 1.
    p = m.p
    errors['tech'] = (z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*
                      u**p.alpha_s*x[:,19]**p.alpha_c*(b/tree.m.B)**tree.m.kappa) if e else (
                      z['yb']-p.ab*p.fixed_factor**p.phi*z['nd']**p.labor_share*u**p.alpha_s*x[:,19]**p.alpha_c)
    errors['labor'] = z['w']*z['nd']-p.labor_share*z['pb']*z['yb']
    errors['flex'] = z['spot']*u-p.alpha_s*z['pb']*z['yb']
    settle = abs(errors['settlement_zero'])
    return np.max(abs(np.column_stack(list(errors.values()))),axis=1),floor,settle


def review(t,x,v):
    errors = t.errors(x,v)
    stages = []
    for j,u in enumerate(v):
        status = dict(nodes=len(u),raw=errors['raw'][j],scaled=errors['score'][j],
                      ledger=0.,minimum=1.e100,settlement=0.,bad=0,nonpositive=0,first=None)
        for start in range(0,len(u),2048):
            sl = slice(start,start+2048)
            y,w = x[j][sl],u[sl]
            z = t.allocation(y,w)
            acc,floor,pay = books(t,y,z)
            require(all(np.isfinite(item).all() for item in (acc,floor,pay)),'Nonfinite accounts')
            status['ledger'] = max(status['ledger'],float(acc.max()))
            if floor.min()<status['minimum']:
                status.update(minimum=float(floor.min()),tight=start+int(floor.argmin()))
            status['settlement'] = max(status['settlement'],float(pay.max()))
            fail = (acc>EPS['raw'])|(pay>EPS['settlement'])|(floor<=0)
            status['nonpositive'] += int((floor<=0).sum())
            status['bad'] += int(fail.sum())
            if fail.any() and status['first'] is None:
                status['first'] = start+int(np.flatnonzero(fail)[0])
            if not start and j==0:
                root = {k:np.asarray(z[k][0]).tolist() for k in P['observables'] if k in z}
                root['discount'] = float(z['bond_price'][0])
            if not start and j==1:
                for k in ['spot','q','forward','inv','physical','down','use','ds']:
                    if k in z:
                        root[k+'_branches'] = z[k].tolist()
                root['premium'] = float(z['spot'].mean()-root['forward'])
                if t.extra:
                    a = z['consumption'][:,2]**(-t.m.p.gamma[2])
                    root['expected_change'] = float(a@(z['down']-root['down'])/a.sum()/root['down'])
        status['passed'] = bool(status['raw']<=EPS['raw'] and status['scaled']<=EPS['normalized']
                                and not status['bad'])
        stages.append(status)
    return stages,root


def load(t,folder,depth):
    meta = read(folder/'audit.json')
    require(meta['sha256_lf']==fingerprints(FILES) and meta['case']==t.id and meta['depth']==depth and
            meta['policy']==t.artifact and meta['closure']==t.closure,'Matching version')
    require(digest(folder/'solution.npz')==meta['artifact'],'State archive')
    with np.load(folder/'solution.npz',allow_pickle=False) as a:
        v = [a[f'v{j}'] for j in range(depth+1)]
    return meta,v


def run(run,local,out,parts,id,closure,last,resume=False):
    t = tr.Tree(run,local,parts,id,closure)
    parent = out/f'c{id:03}'/closure
    v = None
    for depth in range(1,last+1):
        folder = parent/f'd{depth}'
        if resume and (folder/'audit.json').exists():
            meta,v = load(t,folder,depth)
        else:
            private_directory(folder)
            print('Start',id,closure,depth,flush=True)
            try:
                with np.errstate(all='raise',under='ignore'):
                    x,v = t.solve(depth,v)
                    status,root = review(t,x,v)
            except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as e:
                write_json(folder/'failure.json',dict(case=id,depth=depth,closure=closure,
                    error=type(e).__name__,detail=str(e),trace=t.trace,sha256_lf=fingerprints(FILES)))
                print('Failure retained',id,closure,depth,str(e),flush=True)
                return
            source = folder/'solution.npz'
            with source.open('xb') as f:
                np.savez_compressed(f,**{k+str(j):u for k,a in [('x',x),('v',v)] for j,u in enumerate(a)})
            meta = dict(sha256_lf=fingerprints(FILES),case=id,depth=depth,closure=closure,trace=t.trace,
                        artifact=digest(source),policy=t.artifact,levels=status,root=root,
                        passed=all(r['passed'] for r in status))
            write_json(folder/'audit.json',meta)
            load(t,folder,depth)
        print('Recorded',id,closure,depth,meta['passed'],meta['trace'][-1]['limit'],
              min(u['minimum'] for u in meta['levels']),meta['root']['spot'],flush=True)
        if not meta['passed']:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['run','local','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--id',type=int,choices=P['ids'],nargs='+',required=True)
    p.add_argument('--closure',choices=P['closure'],required=True)
    p.add_argument('--last',type=int,choices=range(1,7),default=5)
    p.add_argument('--resume',action='store_true')
    args = vars(p.parse_args())
    fn = run
    for case in args.pop('id'):
        fn(id=case,**args)
