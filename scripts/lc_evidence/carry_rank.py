"""Partial identification of three storage coefficients with and without matched physical flows."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import carry_summary as cs
from .record import (HERE, VERIFY, digest, check_hashes, fingerprints, finish, private_directory, read,
                     require, write_json)

SCOPE = HERE/'carry_rank_scope.json'
PLAN = read(SCOPE)
OUT = VERIFY/'lc_evidence_carry_rank_20261220.json'
FILES = [*cs.FILES, cs.OUT, SCOPE, Path(__file__).resolve()]
LABELS = ('linear', 'quadratic', 'survival')


def cases(summary, parent):
    empty = []
    for v in parent['grid']:
        if v['passed']:
            empty.append(dict(P=v['P'], Q=v['Q'], F=v['F'], rate=1/v['discount'],
                              stock=0., opening=v['opening'], D=v['used'], draw=v['draw']))
    active = [z for z in summary['joint'] if z['passed']]
    require(not { (v['draw'],v['opening']) for v in active }.intersection(
        (v['draw'],v['opening']) for v in empty), 'Duplicate accepted regimes')
    all_rows = empty+active
    return dict(empty=empty, center=[v for v in all_rows if v['draw'] is None], all=all_rows,
                three_date=[v for v in summary['tree']+summary['signs'] if v['passed']])


def matrix(rows, qbar, bp, material):
    # Each inequality uses a nonnegative parameter vector. Include the physical survival ceiling.
    x = np.asarray([[1.,v['stock']/qbar,-v['F']/v['rate']] for v in rows])
    y = -np.asarray([v['P'] for v in rows])
    tau = PLAN['raw']-y*bp*1.e-4
    pos = x[:,1]>0
    A, b = [-x,x[pos],np.array([[0.,0.,1.]])], [-y+tau,y[pos]+tau[pos],np.ones(1)]
    if material:
        u = np.asarray([[0.,0.,v['opening']] for v in rows])
        required = np.asarray([v['D']+v['stock']-v['Q'] for v in rows])
        tol = PLAN['raw']+qbar*bp*1.e-4
        A.extend([u,-u])
        b.extend([required+tol, -required+tol])
    return np.vstack(A), np.concatenate(b), x[pos], y[pos]


def witness(A,b,objective,truth):
    require(np.max(A@truth-b)<1.e-11, 'Known feasible parameter vector')
    which = int(np.argmax(abs(objective)))
    ray = np.eye(3)[which]
    if objective[which] < 0 and max(A@ray)<=0:
        return None,0.,0.,list(ray)
    eps = PLAN['lp']
    ans = linprog(objective,A,b,bounds=(0,None),method='highs-ds',
                  options=dict(dual_feasibility_tolerance=eps, primal_feasibility_tolerance=eps))
    require(ans.success, 'Storage LP '+ans.message)
    dual = ans.ineqlin.marginals
    vio = max(0.,max(A@ans.x-b),max(-ans.x),max(dual),max(A.T@dual-objective))
    gap = abs(ans.fun-b@dual)
    require(max(vio,gap) < PLAN['duality'], 'Storage projection primal/dual check')
    return float(ans.x[which]), float(gap), float(vio), ans.x.tolist()


def compute(panels, truth, qbar):
    summary, rows, certs = [], [], []
    scales = [1.,qbar,1.]
    for panel in PLAN['panels']:
        cases_here = panels[panel]
        _, _, X, y = matrix(cases_here,qbar,0,False)
        rank = int(np.linalg.matrix_rank(X)) if len(X) else 0
        info = dict(panel=panel, n=len(cases_here), active=len(X), rank=rank)
        if rank == 3:
            theta = np.linalg.lstsq(X,y,rcond=None)[0]
            info.update(condition=float(np.linalg.cond(X)), exact=(theta/scales).tolist(),
                        peak=float(max(abs(X@theta-y))))
        summary.append(info)
        for physical in (False,True):
            for bp in PLAN['bp']:
                A,b,_,_ = matrix(cases_here,qbar,bp,physical)
                for i,label in enumerate(LABELS):
                    r = dict(panel=panel, n=len(cases_here), flow=physical, bp=bp, parameter=label,
                             truth=float(truth[i]/scales[i]), gap=0., violation=0.)
                    for side,sign in (('low',1.),('high',-1.)):
                        x,gap,vio,point = witness(A,b,np.eye(3)[i]*sign,truth)
                        r[side] = x/scales[i] if x is not None else None
                        r['gap'],r['violation'] = max(gap,r['gap']),max(vio,r['violation'])
                        certs.append(dict(panel=panel,flow=physical,bp=bp,parameter=label,side=side,
                                          ray=x is None,s=point[0],chi_Q=point[1],alpha=point[2]))
                    rows.append(r)
    return summary, rows, certs


def inputs(lab, summary):
    parent = read(cs.old.OUT)['summary']
    for v in parent['grid']:
        folder = lab/'初始过渡'/(v['stage']+'_audit')
        require(digest(folder/'index.json')==parent['archives'][v['stage']][1], '35c archive')
        name = cs.d.name(v['draw'],v['ratio'])
        case = cs.old.read_case(folder,name,read(folder/'index.json'))['current']
        u = case['choice']
        v['discount'] = 1/u['gross_rate']
        v['used'] = u['flexible']+case['state']['commitment_prev']
    return cases(summary,parent)


def validate(rec):
    check_hashes(rec,FILES)
    require(rec['plan']==PLAN and len(rec['rows'])==6*len(PLAN['panels'])*len(PLAN['bp']), 'Scope')
    require([r['panel'] for r in rec['rank']]==PLAN['panels'] and
            rec['rank'][0]['active']==rec['rank'][0]['rank']==0, 'Regimes')
    previous = {}
    for r in rec['rows']:
        low,high = r['low'],r['high']
        require(low <= r['truth']+1.e-7 and max(r['gap'],r['violation'])<PLAN['duality'], 'Lower bound')
        if high is None:
            require(r['panel']=='empty' and r['parameter']!='survival', 'Unbounded storage direction')
        else:
            require(high+1.e-7>=r['truth'], 'Upper bound')
        key = (r['panel'],r['flow'],r['parameter'])
        if key in previous:
            l,h = previous[key]
            require(low<=l+1.e-7 and (high is None or high>=h-1.e-7), 'Nested ranges')
        previous[key] = (low,high)
    return rec


def run(lab,out):
    sig = fingerprints(FILES)
    summary = cs.validate(read(cs.OUT))
    qbar = summary['Q_anchor']
    truth = np.array([summary['linear'],qbar*summary['quadratic'],summary['alpha']])
    rank, rows, certs = compute(inputs(lab,summary),truth,qbar)
    rec = validate(dict(sha256_lf=sig,plan=PLAN,rank=rank,rows=rows))
    return finish(private_directory(out),rec,{'identified_sets.csv':rows,'witnesses.csv':certs})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('lab','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.lab or a.out:
        require(a.lab and a.out,'Need both arguments')
        result = run(a.lab,a.out)
        if a.publish:
            write_json(OUT,result)
    else:
        require(not a.publish,'No full run')
        result = validate(read(OUT))
    print(result['rank'])
