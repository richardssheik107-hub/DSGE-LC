"""Dated, independent checks of the production coverage and inventory bridge.

python -B -X utf8 -W error -m tests.test_lc_output_scope --local BASE NIGHT OUT
The local test reads original Mysteel notices via the independent section 259 tests.
All dated changes and the domestic decomposition use rational arithmetic before scoring.
"""
from datetime import date
from fractions import Fraction as F
from itertools import combinations, product
from math import log, sqrt
from pathlib import Path
from statistics import correlation
import sys
import unittest

import numpy as np

from scripts.lc_evidence import output_scope as scope
from scripts.lc_evidence.record import mapped, read, require, rows
from tests import test_lc_execution as releases, test_lc_recent_four as bridge
from tests.test_lc_quote_split import period, shift


DATES = period('2024-05','2026-06')
WINDOWS = {'early':DATES[2:16],'primary':DATES[16:]}
MODES = ['monthly','per_day']
ROUTES = ['sc','mica','salt','recycle']
NAMES = ['domestic','primary','four',*ROUTES,'gap']


def near(a,b):
    np.testing.assert_allclose(a,b,atol=2.e-12,rtol=0.,equal_nan=False)


def public():
    require(scope.OUT.is_file(),'Published output scope required')
    v = scope.validate(read(scope.OUT))
    spec = v['plan']
    require(spec['measures']==MODES and spec['routes']==ROUTES and v['names']==NAMES
            and spec['windows']==[[k,d[0],d[-1]] for k,d in WINDOWS.items()]
            and set(v['local_sha256'])=={'paired.csv'}
            and len(bytes.fromhex(v['local_sha256']['paired.csv']))==32,'Fixed scope')
    execution = read(scope.ex.OUT)['panels']
    for (mode,tag),case in zip(product(MODES,WINDOWS),v['cases'],strict=True):
        require((case['measure'],case['window'])==(mode,tag) and case['n']==len(WINDOWS[tag])
                and case['omissions']==len(WINDOWS[tag])+2,'All monthly deletions')
        full,lo,hi = (case[k] for k in ('full','low','high'))
        require(all(abs(r)<=1.+1.e-12 for row in (full,lo,hi) for r in row[:3])
                and sum(lo[3:])<=lo[0]+1.e-12 and sum(hi[3:])>=hi[0]-1.e-12,
                'Correlation and additive ranges')
        near(full[0],sum(full[3:]))
        if mode=='monthly':
            raw = execution[tag]['raw']
            near(full[0],raw['plan']+raw['miss'])
    return v


def support(t):
    previous = shift(t,-1)
    return t,previous,shift(previous,-1)


def deletions(tags):
    touched = {t:set(support(t)) for t in tags}
    return {month:[t for t in tags if month not in touched[t]]
            for month in sorted(set.union(*touched.values()))}


def duration(t):
    return (date.fromisoformat(shift(t,1)+'-01')-date.fromisoformat(t+'-01')).days


def observation(t,mode,levels,stocks):
    """Level tuples are domestic and four independent route totals, in tonnes."""
    _,u,v = support(t)
    def amount(month):
        base = duration(month) if mode=='per_day' else 1
        return [F(value)/base for value in levels[month]]
    old,new = amount(u),amount(t)
    x = F(stocks[u],stocks[v])-1
    own = [new[0]/old[0]-1,sum(new[1:4])/sum(old[1:4])-1,sum(new[1:])/sum(old[1:])-1]
    items = [(new[j]-old[j])/old[0] for j in range(1,5)]
    unexplained = ((new[0]-sum(new[1:]))-(old[0]-sum(old[1:])))/old[0]
    require(sum(items)+unexplained==own[0], 'Domestic total identity')
    return (x,*own,*items,unexplained)


def statistics(records):
    # Covariances by pair differences. The final five share one and the same domestic scale.
    contrasts = [tuple(x-y for x,y in zip(a,b,strict=True)) for a,b in combinations(records,2)]
    dx,*dy = zip(*contrasts)
    def dot(a,b):
        return sum(x*y for x,y in zip(a,b,strict=True))
    denom = [sqrt(float(dot(dx,dx)*dot(d,d))) for d in dy[:3]]
    values = [float(dot(dx,d))/denom[j if j<3 else 0] for j,d in enumerate(dy)]
    near(values[0],sum(values[3:]))
    return values


def compare(report,tags,table):
    cuts = deletions(tags)
    require(len(cuts)==report['omissions']==len(tags)+2 and report['n']==len(tags),'Support counts')
    require(sorted(len(tags)-len(a) for a in cuts.values())==[1,1,2,2]+[3]*(len(tags)-2),
            'Delete each touched triple including both boundaries')
    scores = [statistics([table[t] for t in kept]) for kept in cuts.values()]
    near(report['full'],statistics([table[t] for t in tags]))
    near(report['low'],np.min(scores,axis=0))
    near(report['high'],np.max(scores,axis=0))


def reconstruct(base,night):
    domestic = releases.production(base,night)
    stock_text = releases.inventory(base,night)
    first,late = bridge.quantities(base,night)
    require(set(first)&set(late)=={'2026-02'} and first['2026-02']==late['2026-02'],
            'February bridge for quantities and inventory')
    raw = {**first,**late}
    stocks = {t:r[1] for t,r in raw.items()}
    require(set(stocks)==set(DATES) and min(stocks.values())>0 and
            all(stocks[t]==stock_text[t][0] for t in DATES[:-1]),'Original factory stock in tonnes')
    name = '联合观察.csv'
    file = base/'第一阶段_产业依据与方程检验/研究复核/第一阶段交付_20261217'/name
    signature = read(scope.costs.em.PRIOR)['local_sha256'][name]
    require(signature==read(scope.costs.em.OUT)['summary']['private_panels'][name],'Original panel hash')
    earlier = mapped(rows(file,signature),'month')
    middle = mapped(bridge.archive(night/'后期核验A','levels.csv',scope.rf.prod.F236),'month')
    final = mapped(bridge.archive(night/'产量延续A/核验','levels.csv',scope.rf.prod.OUT),'month')
    require(set(earlier)&set(middle)=={'2025-09'} and set(middle)&set(final)=={'2026-02'},
            'Two handoffs')
    levels = {}
    for t in DATES:
        def route(r,suffix=''):
            return tuple(F(r[t][k+suffix]) for k in ROUTES)
        a = route(earlier,'_t') if t<'2025-09' else route(middle) if t<='2026-02' else route(final)
        require(min(a)>0 and sum(a[:3])==F(str(raw[t][0])),'Three primary routes without recycling')
        if t in final:
            require(a==route(final) and sum(a)==F(final[t]['total']),'Final four routes')
        if t in domestic:
            q = domestic[t]['q'][0]
            require(q>0,'Domestic production')
            levels[t] = (q,*a)
    require(set(levels)==set(DATES[1:]),'All 25 output levels')
    # Independently match the old log-change summaries on their own, separate samples.
    # The four-change sample yields only three eligible lags. No cross-handoff pair.
    ref = read(scope.rf.OUT)['summary']
    for period_name,tags in [('prior',DATES[:22]),('followup',DATES[21:])]:
        q,i = zip(*(raw[t] for t in tags))
        dq,di = [[log(y/x) for x,y in zip(z,z[1:])] for z in (q,i)]
        near(correlation(di[:-1],dq[1:]),ref[period_name]['primary'][-1])
    return levels,stocks


def local(base,night,out):
    v = public()
    require(read(out/'audit.json')==v,'Local and public summaries')
    table = rows(out/'paired.csv',v['local_sha256']['paired.csv'])
    recorded = {(r['mode'],r['month']):r for r in table}
    require(len(recorded)==len(table)==48 and list(table[0])==['month','mode','prior_stock',*NAMES],
            'Two complete sets of 24 distinct targets')
    levels,stocks = reconstruct(base,night)
    for case in v['cases']:
        mode = case['measure']
        tags = WINDOWS[case['window']]
        panel = {t:observation(t,mode,levels,stocks) for t in tags}
        for t,expected in panel.items():
            row = recorded.pop((mode,t))
            near([float(row[k]) for k in ['prior_stock',*NAMES]],list(map(float,expected)))
        compare(case,tags,panel)
    require(not recorded,'No unmatched pairs')
    print('25 domestic outputs, 26 primary-route and inventory levels, 48 paired rows, '
          '56 source-month deletions, 4 covariance decompositions and two earlier log lag checks')


class OutputScope(unittest.TestCase):
    def test_public(self):
        public()

    def test_no_bridge(self):
        tags = WINDOWS['primary']
        dropped = deletions(tags)
        self.assertEqual(dropped['2025-07'],tags[1:])
        self.assertEqual(dropped['2025-08'],tags[2:])
        self.assertEqual(dropped['2025-12'],tags[:3]+tags[6:])
        self.assertEqual(dropped['2026-06'],tags[:-1])

    def test_days_gap_and_omissions(self):
        rng = np.random.default_rng(20261225279)
        levels = {t:tuple(map(int,rng.integers([75,12,14,16,5],[130,27,35,34,25]))) for t in DATES}
        stocks = {t:100+7*j+j%5 for j,t in enumerate(DATES)}
        for tag,mode in product(WINDOWS,MODES):
            tags = WINDOWS[tag]
            initial = shift(tags[0],-1)
            months = [initial,*tags]
            panel = {t:observation(t,mode,levels,stocks) for t in tags}
            scale = np.array([duration(t) if mode=='per_day' else 1 for t in months])
            values = np.array([levels[t] for t in months])/scale[:,None]
            y = scope.components(values[:,0],values[:,1:])
            truth = np.array([panel[t] for t in tags],dtype=float)
            near(y,truth[:,1:])
            compare(scope.summarize(truth[:,0],y),tags,panel)
        self.assertEqual(duration('2026-02'),28)
        self.assertEqual(duration('2024-02'),29)
        self.assertRaises(ValueError,scope.components,np.ones(3),np.ones((3,3)))
        self.assertRaises(ValueError,scope.components,np.ones(3),np.zeros((3,4)))
        self.assertRaises(ValueError,scope.scores,np.ones(3),np.ones((3,8)))

    def test_different_denominators(self):
        levels = {'2025-01':(100,10,20,20,10),'2025-02':(90,20,20,20,5)}
        stocks = {'2024-12':80,'2025-01':88}
        monthly = observation('2025-02','monthly',levels,stocks)
        self.assertEqual(monthly,(F(1,10),-F(1,10),F(1,5),F(1,12),F(1,10),0,0,-F(1,20),-F(3,20)))
        daily = observation('2025-02','per_day',levels,stocks)
        self.assertEqual(daily[0],monthly[0])
        self.assertEqual(daily[1],F(90*31,100*28)-1)
        self.assertEqual(sum(daily[4:]),daily[1])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
