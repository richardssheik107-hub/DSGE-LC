from unittest import TestCase
from unittest.mock import call, patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_stock as job


class DeferralStockTests(TestCase):
    def setUp(self):
        self.base = job.prior.market.ROOT.parent/'synthetic_archive'
        stock = np.repeat([.02,-.02],11)
        self.truth = np.column_stack((np.full(22,.02),np.full(22,.03),
                                      np.log1p(stock/.5),np.full(22,.04)))
        self.panel = {day:dict(spot=p,steel=q,stock=h,basis=f,cover=(.5+a)/np.exp(q))
                      for day,(p,q,h,f),a in zip(job.prior.market.DATES,self.truth,stock,strict=True)}
        self.old = [np.tile(row,(n,1)) for row,n in zip(self.truth,[64,512]+[64]*20,strict=True)]
        self.new = [a.copy() for a in self.old]
        self.a = [np.full(len(r),size) for r,size in zip(self.old,stock,strict=True)]
        self.b = [a.copy() for a in self.a]

    def set_branch(self, i, j, previous, current):
        self.a[i][j], self.b[i][j] = previous,current
        self.old[i][j,2],self.new[i][j,2] = np.log1p(np.array([previous,current])/.5)

    def evaluate(self, panel_b=None):
        loader = job.prior.market.old.score.seq.market
        with patch.object(loader,'panel',side_effect=[self.panel,self.panel if panel_b is None else panel_b]) as read:
            result = job.evaluate(self.base,self.old,self.new,self.truth,self.a,self.b)
        self.assertEqual(read.call_args_list,[call(self.base.parent,'A'),call(self.base.parent,'B')])
        return result

    def test_strict_crossing_and_hit_are_distinct_on_equal_weighted_dates(self):
        self.set_branch(0,0,.01,.03)
        self.set_branch(0,1,.01,.02)
        self.set_branch(0,2,.03,.01)
        self.set_branch(1,0,.01,.03)
        self.set_branch(21,0,-.03,-.01)
        self.new[1][0,0] += .011
        result = self.evaluate()
        build = result['build']['stock']
        self.assertEqual(result['build']['n'],11)
        self.assertEqual(result['all']['n'],22)
        self.assertEqual(build['cross_up'],dict(support=2,mass=1/64+1/512))
        self.assertEqual(build['cross_down'],dict(support=1,mass=1/64))
        self.assertEqual(build['reaches']['gain'],dict(support=2,mass=2/64+1/512))
        self.assertEqual(build['exact']['gain'],dict(support=1,mass=1/64))
        self.assertEqual(build['cross_up_joint_market'],dict(support=1,mass=1/64))
        self.assertEqual(result['all']['stock']['cross_up']['support'],3)

    def test_stock_and_net_exit_can_disagree(self):
        self.set_branch(0,0,.005,.018)
        self.new[0][0,1] = np.log(np.exp(self.truth[0,1])+.03)
        result = self.evaluate()['build']
        self.assertEqual(result['stock']['error']['improved'],dict(support=1,mass=1/64))
        self.assertEqual(result['stock']['mean_error']['improved'],dict(support=1,mass=1.))
        self.assertEqual(result['net_exit']['worsened'],dict(support=1,mass=1/64))
        self.assertEqual(result['market']['output']['worsened'],dict(support=1,mass=1/64))

    def test_disjoint_market_hit_cannot_support_stock_crossing(self):
        self.set_branch(0,0,.01,.03)
        self.new[0][0,3] = .06
        result = self.evaluate()['build']
        self.assertEqual(result['joint_close']['candidate']['support'],11)
        self.assertEqual(result['stock']['cross_up']['support'],1)
        self.assertEqual(result['stock']['cross_up_joint_market'],dict(support=0,mass=0.))

    def test_sources_disagree_or_mismatch_observed_outcomes(self):
        day = job.prior.market.DATES[0]
        with self.assertRaisesRegex(ValueError,'physical survey agrees'):
            self.evaluate(dict(self.panel,**{day:dict(self.panel[day],cover=.7)}))
        with self.assertRaisesRegex(ValueError,'observed market outcomes'):
            self.evaluate(dict(self.panel,**{day:dict(self.panel[day],steel=.7)}))

    def test_missing_branches_or_wrong_stock_scale_rejected(self):
        self.old.pop()
        with self.assertRaisesRegex(ValueError,'22-date window'):
            job.evaluate(self.base,self.old,self.new,self.truth,self.a,self.b)
        self.old.append(self.new[-1].copy())
        hold = self.b[0]
        self.b[0] = self.b[0][:-1]
        with self.assertRaisesRegex(ValueError,'Aligned normalized physical stock'):
            job.evaluate(self.base,self.old,self.new,self.truth,self.a,self.b)
        self.b[0] = hold
        self.b[0][0] *= 2.
        with self.assertRaisesRegex(ValueError,'Common inherited stock and production scale'):
            self.evaluate()
