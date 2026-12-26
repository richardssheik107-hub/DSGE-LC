"""#602. LP and interval hitting-set cross-check on the approved #600 means."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import delivery_lag_calendar as study
from .record import ROOT, read, require


REG = ROOT/'references/lc_evidence_delivery_lag_crosscheck_20261226.json'
BAND = study.chain.EPS


def feasible(rows,kind):
    """One variable per calendar boundary, plus a common strict slack."""
    require(kind in ('direction','level') and len(rows)>0,'Known comparison and nonempty window')
    n = len(rows)
    mat,rhs = [],[]
    for j,(h,r0,r1,b) in enumerate(rows):
        row = np.zeros(n+2)
        row[j:j+2] = (r0,-r1)
        if kind=='direction' and abs(b)>BAND:
            sign = np.sign(b)
            a = -sign*row
            a[-1] = 1.
            mat.append(a)
            rhs.append(sign*h-BAND)
        else:
            center = b if kind=='level' else 0.
            mat.extend([row,-row])
            rhs.extend([BAND+center-h,BAND-center+h])
    c = np.zeros(n+2)
    c[-1] = -1.
    result = linprog(c,A_ub=mat,b_ub=rhs,bounds=(0.,1.),method='highs',
                     options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})
    require(result.status in (0,2),'LP must settle without numerical errors')
    if result.status==2:
        return False
    require(np.max(np.array(mat)@result.x-np.array(rhs))<=1.e-10,'Original window inequalities')
    return bool(result.x[-1]>0.)


def panel(values,sizes,kind):
    require(len(values)==sum(sizes) and min(sizes)>0,'Complete calendar partitions')
    longest = independent = passed = missed = start = 0
    for size in sizes:
        last = start-1
        for stop in range(start,start+size):
            for begin in range(start,stop+1):
                ok = feasible(values[begin:stop+1],kind)
                independent += int(ok and begin==stop)
                if ok:
                    longest = max(longest,stop-begin+1)
                    passed += int(begin==start and stop==start+size-1)
                elif begin>last:
                    # The earliest ending uncovered interval must contain a skipped month.
                    missed += 1
                    last = stop
        start += size
    return dict(independent=independent,segments=passed,longest=longest,
                max_months=len(values)-missed,all=int(missed==0))


def verify(base):
    root = base.resolve()
    require(root.is_dir() and not root.is_relative_to(ROOT) and read(REG)['id']==602,
            'Authorized independent calendar check')
    signed = read(study.PUBLIC)
    study.portable(signed)
    src = read(study.lag.PUBLIC)
    require(np.array_equal(np.flatnonzero(~study.links(study.lag.DAYS)),[0,8]),
            'Two original calendar spells')
    for i,m in study.lag.DESIGNS:
        k = f'i{i}_{m}'
        a = study.rebuild(root,i,m,'A',src['groups'][k])
        for arm,v in a.items():
            for kind in ('direction','level'):
                require(panel(v,(8,14),kind)==signed['groups'][k][arm][kind],
                        'Independent linear programs and hitting sets agree')
        print('Checked #602',k,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    verify(cli.parse_args().base)
