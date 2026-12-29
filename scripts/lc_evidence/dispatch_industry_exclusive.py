"""#840. Exact date exclusions for starts of two separate construction queues.

Check a zero restriction by removing the cohort column. A feasible exclusive
schedule needs one common history per line, not one fit for each tested date.
All dates and certificate arrays stay in the private return object.
"""
from pathlib import Path

import numpy as np

from . import dispatch_industry_invest as invest
from .record import ROOT, require

REG = ROOT/'references/lc_evidence_dispatch_industry_exclusive_20261229.json'
FILES = list(dict.fromkeys([*invest.FILES, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_exclusive.py']))
parameters = invest.parameters
cohorts = invest.cohorts
LIMIT = 4096
TOL = invest.TOL


def _check(G, lo, hi, scale, params, zeros):
    """LP in line-normalized units. Exclusions apply only to in-window starts."""
    n, k = G.shape
    keep = np.ones(k, dtype=bool)
    for j in zeros:
        keep[5+j] = False
    A = np.vstack((-G[:, keep], G[:, keep]))
    b = np.r_[-lo, hi]/scale
    result = cohorts._phase(A, b)
    if result.status == 4 and 'HiGHS Status 0' in result.message:
        result = cohorts._phase(A, b, single=False)
    if result.success:
        proof = cohorts._separator(A, b, -result.ineqlin.marginals, 1)
        if proof is not None:
            return dict(feasible=False, **proof)
        x = np.zeros(k)
        x[keep] = np.maximum(result.x[:-1], 0.)
        raw = x*scale
        stock, _ = cohorts._replay(n, raw, params)
        if np.isfinite(stock).all() and stock.min() > 0. and not raw[~keep].any():
            recursion = float(abs(stock/scale-G@x).max())
            error = float(max(0., recursion, (A@x[keep]-b).max(), np.log(lo/stock).max(),
                              np.log(stock/hi).max()))
            if np.isfinite(error) and error <= 1.e-10:
                return dict(feasible=True, cohorts=raw.tolist(), stock=stock.tolist(),
                            primal=error, recursion=recursion)
    return dict(feasible=None, solver_status=int(result.status))


class _Search:
    """Cache by line and set of exact zeros. No scoring or MILP decisions."""

    def __init__(self, lo, hi, params, limit):
        self.lo, self.hi = lo, hi
        self.params = params
        self.G = cohorts._design(len(lo), params)
        self.scales = np.median(lo, axis=0)
        self.cache = {}
        self.detail = dict(scales=self.scales.tolist(), checks=[], roots=[], singles=[],
                           forced=[], tree=None, witness=None)
        self.summary = dict(ok=False, months=len(lo), visible=self.G.shape[1]-5,
                            independent=None, exclusive=None, forced=[None, None], both=None,
                            status='unresolved', calls=0, limit=limit, cache_hits=0,
                            screening_calls=0, recursive_calls=0, branches=0, leaves=0,
                            primal=0., recursion=0., dual=0., separation=None)

    def query(self, line, zeros, recursive=False):
        key = line, tuple(sorted(zeros))
        s, records = self.summary, self.detail['checks']
        if key in self.cache:
            s['cache_hits'] += 1
            return self.cache[key]
        if recursive and s['recursive_calls'] >= s['limit']:
            return None
        result = _check(self.G, self.lo[:, line], self.hi[:, line],
                        self.scales[line], self.params, key[1])
        index = self.cache[key] = len(records)
        records.append(dict(line=line, zeros=list(key[1]), **result))
        s['calls'] += 1
        s['recursive_calls' if recursive else 'screening_calls'] += 1
        if result['feasible'] is True:
            for k in ('primal', 'recursion'):
                s[k] = max(s[k], result[k])
        if result['feasible'] is False:
            s['dual'] = max(s['dual'], result['dual'])
            s['separation'] = min(s['separation'] or np.inf, result['separation'])
        return index

    def visit(self, zeros):
        """Cover both ways to clear a strictly positive overlap at a single date."""
        s, records = self.summary, self.detail['checks']
        ids = []
        for i in range(2):
            idx = self.query(i, zeros[i], recursive=True)
            if idx is None:
                return None, dict(kind='limit', checks=ids)
            ids.append(idx)
            trial = records[idx]
            if trial['feasible'] is None:
                return None, dict(kind='unresolved', checks=ids)
            if not trial['feasible']:
                s['leaves'] += 1
                return False, dict(kind='excluded', checks=ids, proof=idx)
        starts = np.asarray([records[j]['cohorts'][5:] for j in ids])
        overlap = np.flatnonzero((starts > 0.).all(0))
        if not len(overlap):
            s['leaves'] += 1
            self.detail['witness'] = ids
            return True, dict(kind='witness', checks=ids)
        # An already forced date gives a cached excluded child. Break ties
        # chronologically. No start is deemed zero solely because it is small.
        forced = self.detail['forced']
        date = next((int(j) for j in overlap if any(forced[j])), int(overlap[0]))
        require(all(date not in group for group in zeros), 'Each split adds an exact zero')
        node = dict(kind='split', checks=ids, date=date, children=[])
        s['branches'] += 1
        for line in range(2):
            child = list(zeros)
            child[line] = child[line] | {date}
            answer, trace = self.visit(child)
            node['children'].append(trace)
            if answer is not False:
                return answer, node
        return False, node

    def run(self):
        s, d = self.summary, self.detail
        records = d['checks']
        d['roots'] = [self.query(i, ()) for i in range(2)]
        root_ok = [records[j]['feasible'] for j in d['roots']]
        if None in root_ok:
            return
        s['independent'] = all(root_ok)
        if not s['independent']:
            s.update(ok=True, status='independent_infeasible')
            return
        for j in range(s['visible']):
            ids = [self.query(i, (j,)) for i in range(2)]
            d['singles'].append(ids)
            d['forced'].append([None if records[k]['feasible'] is None
                                else not records[k]['feasible'] for k in ids])
        if any(None in row for row in d['forced']):
            return
        s['forced'] = [sum(row[i] for row in d['forced']) for i in range(2)]
        s['both'] = sum(all(row) for row in d['forced'])
        if s['both']:
            # The paired one-date Farkas certificates directly cover both
            # alternatives, even if the recursive search budget is zero.
            j = next(j for j,row in enumerate(d['forced']) if all(row))
            d['tree'] = dict(kind='forced_both', date=j, checks=d['singles'][j])
            s.update(ok=True, exclusive=False, status='forced_both')
            return
        answer, d['tree'] = self.visit([frozenset(), frozenset()])
        if answer is not None:
            s.update(ok=True, exclusive=answer,
                     status='exclusive_feasible' if answer else 'exclusive_infeasible')


def solve(lo, hi, params, limit=LIMIT):
    """Return private proof records and public counts for one two-line window.

    The bound counts new recursive line LPs, excluding the two unconditional
    and 2*(n-3) single-date tests. Cached certificates have no additional cost.
    A False exclusive result requires a pair of forced starts or a complete
    separation tree. None means not applicable or unresolved; see status.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    require(lo.ndim == 2 and lo.shape == hi.shape and len(lo) > 0 and lo.shape[1] == 2
            and np.isfinite(lo).all() and np.isfinite(hi).all()
            and (lo > 0.).all() and (hi >= lo).all(), 'Positive two-line observation boxes')
    rho, w1, w2 = params
    require(0. < rho <= 1. and 0. < w1 <= w2 <= 1. and
            type(limit) is int and 0 <= limit <= LIMIT, 'Original technology and finite budget')
    search = _Search(lo, hi, params, limit)
    search.run()
    return search.detail, search.summary
