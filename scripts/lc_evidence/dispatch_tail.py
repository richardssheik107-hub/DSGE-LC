"""Pointwise stress attribution only. Never feed modified states back into simulations."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import dispatch_runs as dr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_dispatch_tail_20261222.json'
FILES = [*dr.FILES,dr.OUT,Path(__file__).resolve()]
PLAN = dict(tag='matched',period=68,slots=[11,12,13],limit=dr.PLAN['limit'],
            tests=['original','without_bond_drift','only_bond_drift'],
            note='All constant-sign terminal states. Only original states represent histories. '
                 'The last two probes neither replace decisions nor repair failed runs.')


def probes(states,center):
    out = states.copy()
    only = np.broadcast_to(center,states.shape).copy()
    out[:,11:14] = center[11:14]
    only[:,11:14] = states[:,11:14]
    return states,out,only


def check(name,root,old,prior):
    tab = rows(root/'压力'/name/'rows.csv',prior['local_sha256']['rows.csv'])
    terminal = sorted([w for w in tab if w['tag']==PLAN['tag'] and int(w['t'])==PLAN['period']],
                      key=lambda a:int(a['path']))
    require([int(w['sign']) for w in terminal]==[int(w['path']) for w in terminal]==list(range(16)),
            'Missing terminal state')
    mod = dr.driver(name)
    m,_,sha = mod.frozen(name,root/'政策',old)
    require(sha==prior['policy'],'Policy')
    f = mod.oi.op.au.rat.Frozen(m,False)
    x = np.array([json.loads(w['state']) for w in terminal])
    close(abs(m.base[11:14]-m.p.anchor_bonds[:3]).max(),0.)
    details = []
    result = {'policy':sha,'max_bond_distance':float(abs(x[:,11:14]-m.base[11:14]).max())}
    for key,points in zip(PLAN['tests'],probes(x,m.base)):
        recs = list(mod.au.replay().au.audit(m,points,f))
        summary = []
        for i,z in enumerate(recs):
            peak = z['peak']
            debt = max(abs(value) for k,value in z['raw'].items() if k.startswith('E35.'))
            if key=='original':
                close(peak,float(terminal[i]['peak']),1.e-13)
            positive = z['floor']>0 and z['settlement']<=dr.PLAN['settlement']
            info = dict(name=name,key=key,path=i,peak=peak,e35=debt,slack=z['floor'],
                        positive=positive,valid=positive and peak<=PLAN['limit'])
            summary.append(info)
            details.append(info)
        result[key] = dict(peak=max(r['peak'] for r in summary),
                           minimum_slack=min(r['slack'] for r in summary),
                           failed=[i for i,r in enumerate(summary) if not r['valid']],
                           bond_failed=[i for i,r in enumerate(summary) if r['e35']>PLAN['limit']])
    return result,details


def validate(v):
    check_hashes(v,FILES)
    prior = dr.validate(read(dr.OUT))
    require(v['plan']==PLAN and list(v['cases'])==dr.NAMES,'Design')
    for name,z in v['cases'].items():
        group = prior['cases'][name]
        require(z['policy']==group['policy'] and z['max_bond_distance']>0,'Identity')
        require(z['original']['peak']<=group['groups'][PLAN['tag']]['peak']+1.e-13,'Peak')
        for key in PLAN['tests']:
            a = z[key]
            require(set(a['bond_failed'])<=set(a['failed'])<=set(range(16)) and
                    (a['peak']<=PLAN['limit'] or len(a['failed'])>0),'Counts')
    return v


def run(root,old,out):
    private_directory(out)
    prior = dr.validate(read(dr.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    detail = []
    for name in dr.NAMES:
        v['cases'][name],z = check(name,root,old,prior['cases'][name])
        detail.extend(z)
    return finish(out,validate(v),{'points.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','old','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    value = run(args.root,args.old,args.out)
    if args.publish:
        write_json(OUT,value)
