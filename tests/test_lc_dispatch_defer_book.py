from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_defer_book as report
from tests.test_lc_dispatch_accounts import synthetic


class DeferralLedgerTests(TestCase):
    def fixture(self):
        p = SimpleNamespace(inventory_survival=.99, storage_linear=.03, beta=.95,
                            ab=1., fixed_factor=1., phi=.1, labor_share=.5,
                            alpha_s=.25, alpha_c=.25, omega_bar=.5, epsilon=1.,
                            a0=1., al=2., collateral_bar=.5, debt_floors=(-.5,-.5,-.5))
        m = SimpleNamespace(p=p, late=.25, e=.25, tau=.5, pickup_r=.09375,
                            flex_k=.4, c0=SimpleNamespace(flexible=1.5))
        t = SimpleNamespace(m=m, extra=False, mode='near', volume=1.)
        x = np.zeros((2,27))
        x[:,5] = x[:,19] = 4.
        x[:,18] = 3.
        x[:,11:14] = -.1
        x[:,16] = 1.
        defer, backlog = np.array([.5,0.]), np.array([0.,.5])
        ones = np.ones(len(x))
        early = ones/p.inventory_survival
        fresh = 3.+backlog-defer
        batch = early+fresh
        held = ones*.375
        picked = 4.-.01*held+backlog-defer
        q, inv = 8.*ones, 2.*ones
        ds = q+p.inventory_survival*x[:,18]-inv-batch
        excess = ds-1.5
        flex_price = 1.+.4*excess
        bill = .03*held+.2*excess**2
        turnover = flex_price*ds/.25
        nd = .5*turnover
        yb = nd**.5*ds**.25*picked**.25
        pb = turnover/yb
        output = 2.*turnover
        y0 = .5*output
        nw = nd+y0+q/2.
        next_bonds = np.zeros((len(x),4))
        next_bonds[:,0],next_bonds[:,3] = -.05,.05
        point, advance = 1.05*ones, 1.08*ones
        invoice = ds+point*fresh+advance*early
        physical = inv+early
        shadow_due = ones*.8
        ac = np.zeros(len(x))
        costs = ones*.02
        bonds = np.column_stack((x[:,11:14], -x[:,11:14].sum(1)))
        inflow = np.column_stack((nw, invoice-.03*early-5.*costs-q/2.,
                                  turnover-invoice-bill-nd, np.zeros(len(x))))
        z = dict(defer=defer, backlog=backlog, due=4.*ones, due_next=4.*ones, c=4.*ones,
                 q=q, inv=inv, batch_new=batch, toll=.5*batch, committed_own=.5*batch,
                 own=q-.5*batch, unassigned=q-batch, ds=ds, picked=picked, held=held,
                 held_old=held.copy(), earmarked=.5*early, client=.5*early,
                 physical=physical, physical_delivery=ds+picked, plant_stock=physical+held,
                 gate_out=ds+picked, flex_price=flex_price, dispatch_bill=bill,
                 shadow_due=shadow_due, queue_shadow=shadow_due+.95*.99*.09375/.25*.25*turnover/picked,
                 omega=.5*ones, p0=ones, nd=nd, nw=nw, pb=pb, output=output, yb=yb, y0=y0,
                 n0=y0, spot=ones, w=ones, bond_price=.95*ones, cq=costs, cj=costs,
                 extra=costs, adjustment=costs, storage=costs, ac=ac, point_price=point,
                 advance_price=advance, h=np.zeros((len(x),3)), collateral=.5*ones,
                 next_bonds=next_bonds, consumption=bonds+inflow-.95*next_bonds)
        return t,x,z

    def audit(self, t, x, z):
        # The dedicated #605 book tests cover the six cells. Keep both real
        # financial reconstructions here and observe the old book's inputs.
        bill = z['dispatch_bill'].copy()
        old = dict(errors=dict(tech=np.zeros(len(x)), flex=np.zeros(len(x)),
                              invoice=np.zeros(len(x)),
                              **{'E33.budget_D':-bill,'bond_ledger':-bill,
                                 'E38.final_resources_redundant_audit':bill}),
                   margins=dict(urgency=np.ones(len(x)), inv=z['inv'],
                                debt_D=z['next_bonds'][:,2]+.5, positive=np.ones(len(x))))
        before = x.copy()
        with patch.object(report.book,'detail',return_value=old) as original:
            residuals, margins = report.audit(t,x,z)
        _, proxy, entry = original.call_args.args
        np.testing.assert_allclose(proxy[:,19], before[:,19]+(z['backlog']-z['defer'])/.75)
        np.testing.assert_allclose(entry['due'], proxy[:,19])
        np.testing.assert_allclose(entry['physical_delivery'], z['ds']+proxy[:,19])
        np.testing.assert_array_equal(x,before)
        np.testing.assert_array_equal(old['errors']['E38.final_resources_redundant_audit'], bill)
        return residuals,margins

    def test_arrival_and_deferral_reconcile(self):
        t,x,z = self.fixture()
        residuals,margins = self.audit(t,x,z)
        self.assertLess(max(residuals.values()), 1.e-12)
        self.assertGreater(min(margins.values()), 0.)
        self.assertEqual(set(margins), {'collateral','wealth','strict','consumption_cap','dispatch_strict'})
        z['h'][:,0],z['h'][:,1] = 1.1,-1.1
        self.assertAlmostEqual(self.audit(t,x,z)[0]['volume'], .1)
        t.mode = 'free'
        self.assertFalse({'volume','old_limit'} & self.audit(t,x,z)[0].keys())

    def test_unadjusted_invoice_breaks_actual_credit_and_budget(self):
        t,x,z = self.fixture()
        z['consumption'][:,2] -= z['point_price']*(z['defer']-z['backlog'])
        residuals,_ = self.audit(t,x,z)
        self.assertAlmostEqual(residuals['budget'], .525)
        self.assertAlmostEqual(residuals['defer_credit'], .525)
        self.assertLess(residuals['defer_gate'], 1.e-12)

    def test_real_plant_book_nests_and_rejects_changed_invoice_or_cost(self):
        t,x,v,_ = synthetic(n=4)
        z = dict(t.allocation(x,v),defer=0.,backlog=0.)
        residuals,margins = report.audit(t,x,z)
        self.assertLess(max(residuals.values()), 1.e-12)
        self.assertGreater(min(margins.values()), 0.)
        for field in ('point_price','cq','toll','client','raw_end'):
            with self.subTest(field=field):
                changed = dict(z, **{field:z[field]+.01})
                self.assertGreater(report.audit(t,x,changed)[0]['ledger'], .005)

    def test_distinguishes_due_pickup_batch_and_bounds(self):
        t,x,z = self.fixture()
        z['due'][0] += .3
        z['picked'][0] += .4
        z['toll'][0] += .2
        z['defer'][0] = 2.5
        residuals,_ = self.audit(t,x,z)
        self.assertAlmostEqual(residuals['defer_due'], .3)
        self.assertAlmostEqual(residuals['defer_pickup'], 2.4)
        self.assertGreater(residuals['defer_batch'], .2)
        self.assertAlmostEqual(residuals['defer_bounds'], .25)

    def test_rejects_malformed_deferral(self):
        t,x,z = self.fixture()
        for invalid in (np.zeros((2,1)), [0.,np.nan], [0.,1.j]):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, 'Finite real deferral'):
                    report.audit(t,x,dict(z,defer=invalid))
        with self.assertRaisesRegex(ValueError, 'One finite real value per node for due'):
            report.audit(t,x,dict(z,due=z['due'][:,None]))
