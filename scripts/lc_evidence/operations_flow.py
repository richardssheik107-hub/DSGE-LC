"""Matched first-decision innovations at each initial stock, exact sign decomposition."""
import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import operations_start as pair
from .record import (VERIFY,check_hashes,close,read,rows,require,fingerprints,write_json)

OUT = VERIFY/'lc_evidence_operations_flow_20261220.json'
FILES = [*pair.FILES,pair.OUT,Path(__file__).resolve()]
COLUMNS = ('spot','q','I','sales','planned','C','forward')


def decompose(y,signs):
    require(y.shape==(16,len(COLUMNS)) and np.isfinite(y).all(),'Full support')
    require(np.array_equal(signs,np.array(list(product([-1.,1.],repeat=4)))),'Kernel order')
    basis = np.column_stack([signs[:,k].prod(axis=1) for n in range(5) for k in combinations(range(4),n)])
    require(np.array_equal(basis.T@basis,np.eye(16)*16),'Orthogonality')
    coeff = basis.T@y/16
    close(abs(y-basis@coeff).max(),0,1e-12)
    for i in range(4):
        direct = y[signs[:,i]>0].mean(axis=0)-y.mean(axis=0)
        close(abs(direct-coeff[i+1]).max(),0,1e-12)
    close(abs(coeff[1:,3]-coeff[1:,1]+coeff[1:,2]).max(),0,1e-12)
    r = np.corrcoef(y.T)[0,1]
    s = coeff[1:,0]*coeff[1:,1]/(y[:,0].std()*y[:,1].std())
    close(s.sum(),r,1e-10)
    return dict(mean=coeff[0].tolist(),response=coeff[1:5].tolist(),contribution=s[:4].tolist(),
                interactions=float(s[4:].sum()),impact_corr=float(r),
                stock_fraction=float(-coeff[1,2]/coeff[1,3]))


def validate(v):
    check_hashes(v,FILES)
    old = pair.validate(read(pair.OUT))
    require(v['columns']==list(COLUMNS) and len(v['groups'])==5,'Support')
    for t,b in zip(v['groups'],old['groups'],strict=True):
        close(t['ratio'],b['ratio'])
        close(sum(t['contribution'])+t['interactions'],t['impact_corr'],1e-10)
        for p,q,i,d,*_ in t['response']:
            close(q-i,d,1e-12)
        r = np.array(t['response'])
        close(-r[0,2]/r[0,3],t['stock_fraction'])
        require(b['first_low']<=t['mean'][2]<=b['first_high'],'Stock')
    return v


def run(folder):
    known = pair.validate(read(pair.OUT))
    t = rows(folder/'raw.csv',known['local_sha256']['raw.csv'])
    m = pair.risk.jets.op.Operations(**list(pair.risk.jets.op.designs())[10])
    groups = []
    for g in known['groups']:
        start = [r for r in t if float(r['form'])==g['ratio'] and int(r['time'])==-1]
        require([int(r['path']) for r in start]==list(range(16)) and
                all(float(r['peak'])<=1e-8 and float(r['settlement'])<=1e-12 for r in start),'First gate')
        a = np.array([[float(r[k]) for k in COLUMNS] for r in start])
        close(max(abs(a[:,3]-a[:,1]+a[:,2]-m.p.inventory_survival*g['inherited'])),0,1e-12)
        groups.append(dict(ratio=g['ratio'],**decompose(a,m.eps)))
    return validate(dict(sha256_lf=fingerprints(FILES),columns=list(COLUMNS),groups=groups))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.folder,'Recompute first')
    rec = run(opt.folder) if opt.folder else validate(read(OUT))
    if opt.publish:
        write_json(OUT,rec)
    for g in rec['groups']:
        print(g['ratio'],g['stock_fraction'],g['impact_corr'],g['contribution'],g['interactions'])
