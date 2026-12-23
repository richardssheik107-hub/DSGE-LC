"""Factorial stock and liquid-wealth stresses without altering goods ownership in transit."""
from pathlib import Path
import numpy as np

from . import robust_read as rr
from .record import (check_hashes,digest,fingerprints,private_directory,read,require,write_json)

rc,jc,cr,hs,ot = rr.rc,rr.jc,rr.cr,rr.hs,rr.ot
wp,st = rc.wp,rc.st
FILES = [*rr.FILES,rr.OUT,Path(__file__).resolve()]
PLAN = dict(base=rc.PLAN,stocks=[0,2],transfer=.36,steps=16,
            offset='At opening value move P* times .36 Q* of old liquid claims from I to D. '
                   'No change to aggregate finance, old hedges, custody and capacity. '
                   'Compare both goods amounts at each transfer. No inferred sale or invoice.')


def initial(m,sign,i):
    x = ot.parent.exp.setup(m,'base',sign)[0].copy()
    x[18] += hs.PLAN['amounts'][i]*m.c0.q
    value = PLAN['transfer']*m.c0.q*m.c0.spot
    x[12] -= value
    x[13] += value
    return x,value


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    parent = read(path/'solve.json')
    check_hashes(parent,rc.br.sb.FILES)
    require(parent['role']==role and parent['sign']==sign and parent['plan']==rc.br.sb.PLAN and
            parent['policy']==digest(path/'centred.npz')==read(rr.OUT)['jobs'][key]['parent'],'Parent')
    m,f = st.c.load(root,hs.PLAN['roles'][role])
    rule = st.c.tangent_policy(m,f,3)
    rec = dict(plan=PLAN,role=role,sign=sign,sha256_lf=fingerprints(FILES),
               parent=parent['policy'],cases={},curves={})
    store = {}
    with np.load(path/'centred.npz',allow_pickle=False) as d:
        for i in PLAN['stocks']:
            x,value = initial(m,sign,i)
            ref = d[f'i{i}_t24_control']
            X,V,H,log = wp.extend(m,rule,x,ref[:-1],steps=PLAN['steps'])
            require(max(log[-1])<1.e-10,'Reference iteration')
            graph = X,V,H
            bank,fit = rc.centres(m,graph,rc.PLAN['step'])
            cols = [f'i{i}_'+k for k in ('state','value','slope','square')]
            store.update(dict(zip(cols,bank,strict=True)))
            store[f'i{i}_opening'] = x
            rec['curves'][str(i)] = dict(log=log,fit=fit,transfer=value)
            seed = np.vstack(st.seed(m,graph,3))
            for scenario in rc.PLAN['regimes']:
                tag = f'i{i}_{scenario}'
                mat,trace = jc.solve(m,graph,bank,jc.case(scenario,3),seed)
                require(np.isfinite(mat).all(),'Finite')
                rec['cases'][tag] = dict(trace=trace,curve=cols)
                store[tag] = mat
                print(key,tag,len(trace),max(trace[-1]['raw']),flush=True)
    path = folder/'funding.npz'
    with path.open('xb') as stream:
        np.savez(stream,**store)
    rec['policy'] = digest(path)
    write_json(folder/'solve.json',rec)


if __name__=='__main__':
    a = hs.cli()
    run(a.root,a.src,a.out,a.role,a.sign)
