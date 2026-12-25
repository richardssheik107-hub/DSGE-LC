"""Re-solve G6 at pre-window production shares. No policy or shock is inferred from prices."""
import argparse
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from . import joint_adjust as ja
from .record import ROOT, digest, months, read, require, rows

DOC = ROOT/'references/lc_evidence_emp_anchor_20261225.json'
PLAN = read(DOC)
FILES = [*ja.FILES, DOC, Path(__file__).resolve()]
NAMES = tuple(PLAN['variants'])


def verify_source():
    file = ROOT/'data/recovered/core_monthly_panel_2020-01_2025-09.csv'
    data = rows(file, PLAN['source_sha256'])
    window = months('2023-01', '2024-04')
    use = [row for row in data if row['month'] in window]
    require([row['month'] for row in use] == window, 'Exact pre-window calendar')
    tones = np.array([[float(row['lc_output_'+key+'_t'])
                       for key in ('spodumene','lepidolite','brine')] for row in use])
    require(np.isfinite(tones).all() and tones.min()>0, 'Production must be positive')
    np.testing.assert_allclose(tones.sum(0)/tones.sum(), PLAN['shares'], atol=2e-15, rtol=0)
    return digest(file)


def spec(name):
    return dict(name=name, s=4, label='separate', rho=0., source=ja.sr.key_of(4),
                shares=PLAN['shares'], exposure=PLAN['variants'][name])


class Empirical(ja.Joint):
    def __init__(self, case):
        require(case == spec(case['name']), 'Frozen opportunity set')
        super().__init__(case)
        b = self.base_model
        require(np.allclose(b.slopes,b.curve,atol=1e-13,rtol=0.) and self.link==0.,
                'Keep the same own-processing curvature')
        b.shares = np.asarray(case['shares'],float)
        b.other = b.shares-b.ded*b.mix
        require(abs(sum(b.shares)-1)<1.e-14 and min(b.other)>0.,'Admissible fleet')
        # Keep toll quantities, total own hours and the derivative of the bill
        # with respect to the common input shock fixed at reference output.
        incidence = np.asarray(case['exposure'],float)
        b.expo = incidence*(b.other.sum()/(b.other@incidence))
        b.H = float((b.other/b.slopes).sum())
        b.load = float(b.other@(b.expo/b.slopes)/b.H)
        b.dispersion = float(np.sum(b.other*(b.expo-b.load)**2/b.slopes))
        b.mean_load = float(b.other@b.expo)
        self.feed0 = b.other[:2]*b.c0.q
        require(abs(b.mean_load+b.ded-1)<1.e-13 and abs(b.load-1)<1.e-13,
                'Own and toll derivatives')
        ja.sr.check(self,4)


def engine(name):
    e = ja.engine(4,'separate')
    e.CASE,e.FILES = spec(name),FILES
    e.sr = SimpleNamespace(Starts=Empirical)
    cfg = ja.fj.configure
    # Local, isolated factory following stock_refit. The parent recursion
    # reads all plant and ore vectors from its policy instance.
    configure = FunctionType(cfg.__code__, dict(cfg.__globals__,model=Empirical))
    e.Coordinates.__init__ = lambda obj:configure(obj,e)
    return e


def series(root,name,order=6):
    e = engine(name)
    file = root/'series'/name/f'order{order}.npz'
    m = e.load(file)
    rec = read(file.with_suffix('.json'))
    require([r['degree'] for r in rec['history']]==list(range(2,order+1))
            and rec['order']==order and rec['case']==spec(name),'Degree history')
    ja.sr.check(m,4)
    return e,m,digest(file)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--case',choices=NAMES,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--order',type=int,choices=range(2,7),default=PLAN['orders'])
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    print(verify_source(),spec(a.case),flush=True)
    engine(a.case).solve(a.root/'series'/a.case,a.order,a.resume)

