"""230. Independent one-sided value and physical-account tests, including all stored branches."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import pickup_option as op
from scripts.lc_evidence.record import digest,read,require


def derivative(d,fee):
    # Change only physical use and the client's custody bill, holding prices,
    # other inputs and discount factors fixed at the boundary allocation.
    a,b = d['now_due'],d['next_due']
    R = d['now_yb']*d['now_pb']
    S = d['next_yb']*d['next_pb']
    w = .99*(d['now_consumption'][:,:,None]/d['next_consumption'])**2
    def loss(x):
        cost = -R*np.expm1(.1*np.log1p(-x/a))+fee*x
        gain = S*np.expm1(.1*np.log1p(.99*x[:,:,None]/b))
        return (cost-(w*gain).mean(-1))/x
    step = 1.e-5*a
    return 2*loss(step/2)-loss(step)


class TestPickupOption(unittest.TestCase):
    def test_sign_fee_and_timing(self):
        d = dict(now_v=np.array([[1.]]),next_v=np.array([[[2.,1.]]]),
                 weight=np.array([[[.02,.98]]]))
        score = op.gaps(d)[:,0,0]
        self.assertLess(score[0],0.)
        self.assertGreater(score[1],0.)
        self.assertAlmostEqual(score[0],1-.99*(.04+.98))
        self.assertAlmostEqual(score[1]-score[0],.02)

    def test_storage_is_not_extra_delivery(self):
        # Current award from old storage, new award, and additional carry
        # are three distinct dates. One old lot cannot be deferred twice.
        L,Ip,I,Ep,E,Bp,B,X = .085,.012,.01,.25*.085/.99,.021,.013,.005,.116
        q = X+.75*L+E+I-.99*Ip
        contract = L-B+.99*Bp
        self.assertAlmostEqual(q+.99*(Ip+Ep+Bp),X+contract+I+E+B)
        self.assertGreater(.25*L,B)

    def test_portable_report(self):
        v = op.validate(read(op.OUT))
        self.assertEqual(sum(c['points'] for c in v['cases']),5760)
        self.assertEqual(sum(c['children'] for c in v['cases']),92160)
        for c in v['cases']:
            zero,fee = c['terms']
            self.assertAlmostEqual(zero['minimum']+.02,fee['minimum'])
            self.assertLessEqual(fee['failures'],zero['failures'])
            self.assertEqual(zero['minimum_at'],fee['minimum_at'])

    def test_reject_altered_scope(self):
        v = read(op.OUT)
        for field,value in [('children',30719),('replay_error',1.e-6),('minimum_capacity',0.)]:
            altered = deepcopy(v)
            altered['cases'][0][field] = value
            with self.assertRaises(ValueError):
                op.validate(altered)


def local(base,folder):
    report = op.validate(read(folder/'audit.json'))
    require(report==read(op.OUT),'Published archive')
    work = base/'库存与交货核验_20261224'
    tape = op.ext.tape()
    for r in report['cases']:
        s = r['factor']
        path = folder/str(s)/'branches.npz'
        require(digest(path)==r['file'],'Panel digest')
        with np.load(path) as bank:
            d = dict(bank)
        np.testing.assert_array_equal(d['tape'],tape)
        x,z,_ = op.history(work/'延长对照A'/str(s),s)
        np.testing.assert_array_equal(x,d['x'])
        for k in ('spot','q','inv','c','client','earmarked','physical'):
            np.testing.assert_allclose(d['now_'+k],z[k].T,atol=1.e-12,rtol=0.)
        for k in ('v','point_price','due','consumption','advance_price','c','q','physical','spot'):
            chosen = d['next_'+k][np.arange(119)[:,None],np.arange(16),tape[:,1:].T]
            np.testing.assert_allclose(chosen,d['now_'+k][1:],rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(d['now_due'],x[:,:,19],atol=1.e-13,rtol=0.)
        # All 16 alternatives, including terminal children with no next path row.
        nxt = .75*d['now_c']+.25*x[:,:,5]
        np.testing.assert_allclose(d['next_due'],np.repeat(nxt[:,:,None],16,2),atol=1.e-13,rtol=0.)
        for k in ('v','point_price','spot','consumption'):
            require(np.isfinite(d['next_'+k]).all() and d['next_'+k].min()>0.,'Positive branches')
        np.testing.assert_allclose(d['next_point_price'],d['next_spot']+.5*d['next_charge'],
                                   atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(d['now_point_price'],d['now_spot']+.5*d['now_charge'],
                                   atol=1.e-12,rtol=0.)
        # Re-route 1/20 of the mature prepaid quantity for one month at
        # unchanged other physical flows. Check accounting, not equilibrium.
        carry = .05*.25*d['now_due']
        ship = d['now_ds']+d['now_due']-carry
        lhs = d['now_q']+.99*x[:,:,18]+.25*d['now_due']
        np.testing.assert_allclose(lhs,ship+d['now_physical']+carry,atol=1.e-12,rtol=0.)
        opening = .99*(d['now_physical']+carry)
        np.testing.assert_allclose(d['next_q']+opening[:,:,None],d['next_ds']+
                                   d['next_due']+.99*carry[:,:,None]+d['next_physical'],
                                   atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(.99*d['now_earmarked']+.99*d['now_client'],
                                   .25*(.75*d['now_c']+.25*x[:,:,5]),atol=1.e-13,rtol=0.)
        weight = .99*(d['now_consumption'][:,:,None]/d['next_consumption'])**2/16.
        np.testing.assert_allclose(weight,d['weight'],atol=1.e-14,rtol=0.)
        # Independent flexible-input FOC rather than Cobb-Douglas revenue.
        def value(k):
            return (2/3)*d[k+'spot']*d[k+'ds']/d[k+'due']
        direct = value('now_')-.99*np.einsum('tij,tij->ti',weight,value('next_'))
        for j,h in enumerate((0.,.02)):
            u = derivative(d,h)
            np.testing.assert_allclose(u,d['slack'][j],rtol=0.,atol=1.e-10)
            np.testing.assert_allclose(u,direct+h,rtol=0.,atol=1.e-10)
            t,i = np.unravel_index(u.argmin(),u.shape)
            rec = r['terms'][j]
            require([t,i]==rec['minimum_at'] and (u < -1.e-8).sum()==rec['failures'] and
                    (u<0).sum()==rec['negative'],'Worst node and failures')
            np.testing.assert_allclose([u.min(),u.max(),np.median(u)],
                                       [rec[k] for k in ('minimum','maximum','median')],
                                       atol=1.e-10,rtol=0.)
        np.testing.assert_array_equal(d['failures'],np.argwhere(d['slack'] < -1.e-8))
        print(s,'1920 one-sided derivatives and 30720 successor values checked')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
