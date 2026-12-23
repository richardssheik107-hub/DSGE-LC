"""High opening inventories with moving stochastic forecast centres.

Keep state-contingent dated decisions and terminal approximations separately.
Never call the solver while verifying an archived rule.
"""
import argparse
from pathlib import Path

import numpy as np

from . import transient as st, duration_solve as ds
from .record import digest, fingerprints, private_directory, require, write_json


FILES = list(dict.fromkeys([*st.FILES,*ds.FILES,Path(__file__).resolve()]))
PLAN = dict(roles=ds.PLAN['roles'],signs=ds.PLAN['signs'],limits=ds.PLAN['limits'],
            amounts=[.0,.20,.36,.50,.60],steps=12,designs=[
                [24,3,'price'],[24,4,'price'],[24,4,'wage'],[48,4,'price']],
            funding='Uncompensated opening endowment, no other state change.',
            scope='Finite stochastic equilibrium subject to stated terminal forecasts. '
                  'Test the dynamic error of those forecasts separately. No steady-state inference.')


def tag(index,T,depth,method):
    return f'i{index}_t{T}_h{depth}_{method}'


def run(root,role,sign,out):
    folder = out/f'{role}_{sign}'
    private_directory(folder)
    m,f = st.c.load(root,PLAN['roles'][role])
    rec = dict(plan=PLAN,role=role,sign=sign,sha256_lf=fingerprints(FILES),cases={},centres={})
    bank = {}
    for T in sorted({row[0] for row in PLAN['designs']}):
        gen = st.wp.trial(m,f,sign,PLAN['amounts'],T,steps=PLAN['steps'])
        for i,(X,V,H,path) in enumerate(gen):
            name = f'i{i}_t{T}'
            rec['centres'][name] = path
            for key,a in zip(('state','control','slope'),(X,V,H),strict=True):
                bank[name+'_'+key] = a
            for length,depth,mode in PLAN['designs']:
                if T!=length:
                    continue
                label = tag(i,T,depth,mode)
                values,log = st.quick(m,(X,V,H),depth,mode)
                stack = np.vstack(values)
                require(np.isfinite(stack).all(),'Finite tree controls')
                rec['cases'][label] = dict(centre=name,trace=log)
                bank[label] = stack
                print(role,sign,label,path[-1],len(log),max(log[-1]['raw']),flush=True)
    file = folder/'centred.npz'
    with file.open('xb') as stream:
        np.savez(stream,**bank)
    rec['policy'] = digest(file)
    write_json(folder/'solve.json',rec)


def cli():
    p = argparse.ArgumentParser()
    for k in ('root','src','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--role',choices=PLAN['roles'])
    p.add_argument('--sign',type=int,choices=PLAN['signs'])
    p.add_argument('--publish',action='store_true')
    return p.parse_args()


if __name__=='__main__':
    arg = cli()
    run(arg.root,arg.role,arg.sign,arg.out)
