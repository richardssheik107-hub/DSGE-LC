"""#632. Small synthetic LP witnesses and exclusions, with no survey files."""
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_restrict as audit


def one_month(order, reference, stock=(1., 1.), half=0.):
    q = np.array([[1., 0.], [1., 0.]])
    i = np.column_stack((stock, [half, half]))
    estimates = {j: [(order, 1., 0.)] for j in (-2, -1, 0)}
    return np.array([0]), q, i, estimates, np.array([reference])


def across_gap(second_old):
    # The April output of .05 is too small for April's own fresh batches.
    # It is only an observed denominator for May. No April flow is scored.
    dates = ['2025-03', '2025-05']
    levels, raw = {}, dict(survey={}, fields={})
    for d, prev, old in zip(dates, (1., .05), (.2, second_old), strict=True):
        near = recent = .2
        due = .25*old + .75*near
        new, earlier = .09375*near, .09375*old
        next_due = .25*near + .75*recent
        ref = .99 - due + .125*(due - next_due/.99)
        levels[d] = [prev, 0., 1., 0., 1., 0., 1., 0.]
        raw['survey'][d] = [1./prev, 0.]
        raw['fields'][d] = dict(due=due/prev, picked=(due-new+.99*earlier)/prev,
                                held=(new-earlier)/prev, replenished=.25*next_due/(.99*prev),
                                flexible=ref/prev)
    return audit.lookup(dates, levels, raw)


class RestrictLP(unittest.TestCase):
    def certified(self, result, expected):
        self.assertEqual(result['status'], 'positive' if expected > 0 else 'zero')
        self.assertLessEqual(result['check'], audit.EPS)
        for key in ('opt', 'dual'):
            self.assertAlmostEqual(result[key], expected, places=8)

    def test_stock_can_fund_receipts_but_not_new_production(self):
        # With no paid delay, receipts = .99*3 + 1 - 1 - 2 = .97.
        # Both stocks cover the reserve .5/.99. New batches still require
        # 1.5 + .5/.99 of today's production, which is only 1.
        inputs = one_month(2., .97, stock=(3., 1.))
        broad = audit.solve(inputs, False, 0, False, False)
        self.certified(broad['plant'], 0.)
        self.certified(broad['both'], 0.)
        batch = audit.solve(inputs, False, 0, True, False)
        self.certified(batch['plant'], .5+.5/.99)
        self.assertEqual(set(batch), {'plant'})
        self.certified(audit.solve(inputs, False, 0, True, True)['plant'], 0.)

    def test_one_march_contract_links_march_and_may_without_an_april_flow(self):
        compatible = audit.solve(across_gap(.2), True, 0, True, False)
        self.certified(compatible['both'], 0.)
        inputs = across_gap(1.8)
        idx, _, _, orders, flex = inputs
        self.assertEqual(idx.tolist(), [0, 2])
        np.testing.assert_allclose([w*u for w,u,_ in orders[0]], [.2, 1.8], atol=1.e-12, rtol=0.)
        # Either reference is attainable alone. March's target requires
        # C_Mar=.2 and May's requires C_Mar=1.8. Minimize the worst
        # normalized shortfall/excess by equating the two affine errors.
        left = .125*.75/.99 / flex[0]
        right = .875*.25 / (.05*flex[1])
        both = audit.solve(inputs, True, 0, True, False)
        self.certified(both['plant'], 0.)
        self.certified(both['up'], 0.)
        self.certified(both['down'], 0.)
        self.certified(both['both'], 1.6*left*right/(left+right))

    def test_paid_lots_cancel_when_survey_excludes_customer_goods(self):
        inputs = one_month(.4, .63)
        # Including all goods permits H_old=0 and H_new=.04, below .075.
        self.certified(audit.solve(inputs, False, 0, True, False)['both'], 0.)
        # Excluding both paid lots and customer reserve leaves no timing lever.
        sales = .99 - .4 + .125*(.4-.4/.99)
        titled = audit.solve(inputs, True, 0, True, False)
        self.certified(titled['up'], 0.)
        for key in ('down', 'both'):
            self.certified(titled[key], (.63-sales)/.63)

    def test_rounded_stock_box_gives_nested_exact_shortfalls(self):
        inputs = one_month(.4, .63, half=.01)
        groups = audit.evaluate(inputs, True)
        sales = .99 - .4 + .125*(.4-.4/.99)
        for name in ('batch', 'broad'):
            for span in (0, 1, 4):
                # Raise the opening by .01 and lower the closing by .01 per step.
                expected = max(0., (.63-sales-.0199*span)/.63)
                r = groups[name][str(span)]
                self.certified(r['both'], expected)
                self.certified(r['down'], expected)
                self.certified(r['up'], 0.)
                self.certified(groups['free'][str(span)]['both'], 0.)
