"""Synthetic coverage for the private #789 procurement input contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_commit_inputs as case


def panel(n=8):
    """Construct a steady contract ledger and price its two dated Euler steps."""
    a, beta, late, e, pickup = .99, .95, .25, .25, .09375
    linear, quad, free, charge, tau = .005, .01, .1, .1, .5
    q_advance, q_point, flex = e/a, 1.-e, .2
    q = q_advance+q_point+flex+(1.-a)*free
    c = dict(adjustment_c=.15,beta=beta,gamma_I=2.,gamma_D=3.,loss=a,late=late,advance_share=e,
             share=.5,pickup_r=pickup,flex_star=flex,flex_k=0.,u=0.,k_stock=.001,
             storage_linear=linear,storage_quadratic=quad,alpha_c=.3,alpha_s=.4,
             tau=tau,qref=1.,pref=1.,spotref=1.)
    data = {key:np.full(n,c[key]) for key in case.CONSTANT}
    data.update(pair=np.repeat(np.arange(8,dtype=float),n//8),
                parent=np.tile(np.arange(n//8,dtype=float),8),lag=np.full(n,1. if n==8 else 2.))
    prices = [1.]
    for _ in range(2):
        prices.insert(0,beta*a*prices[0]-linear-quad*free)
    picked = 1.-(1.-a)*pickup
    R, values = [.2], [1.]
    for d in range(2):
        future_point = prices[d+1]+tau*charge
        advance = prices[d]+tau*charge+linear
        marginal_picked = ((R[d]+e/a*advance)/beta+(1.-e)*future_point)/(1.+a*pickup/late)
        values.append(marginal_picked)
        B = -pickup-(1.-late)*a*pickup/late
        R.append((-(1.-late)*R[d]/beta-B*marginal_picked+pickup*linear)/late)
    for d,s in enumerate(case.SUFFIXES):
        shape = (n,)+(8,)*d
        point = prices[d]+tau*charge
        node = dict(P=prices[d],F=prices[d],fee=prices[d]+charge,charge=charge,point=point,
                    advance=point+linear,planned=q,U=0.,C=1.,Cprev=1.,due=1.,due_next=1.,
                    q_point=q_point,q_advance=q_advance,picked=picked,batch=q_point+q_advance,
                    reserve=q_advance,held=pickup,Q=q,flex=flex,free=free,free_prev=free,
                    stock=free+pickup+q_advance,pb=1.,yb=values[d]*picked/c['alpha_c'],
                    queue_shadow=R[d],adjustment=0.,flex_price=prices[d])
        data.update({k+s:np.full(shape,v) for k,v in node.items()})
        data['cons'+s] = np.ones((*shape,4))
        if d<2:
            for key in ('E05','E20','E18'):
                data[key+s] = np.zeros(shape)
            for key,val in (('M_I',beta),('M_D',beta),('prob',.125)):
                data[key+s] = np.full((*shape,8),val)
    return {k:data[k] for k in case.ORDER}


class CommitInputsTest(TestCase):
    def test_shape_and_units(self):
        self.assertTrue(case.signature())
        a = case.validate(panel(),case.DAYS[0])
        b = case.validate(panel(64),'2026-03')
        self.assertEqual(a['cons2'].shape,(8,8,8,4))
        self.assertEqual(b['M_D1'].shape,(64,8,8))
        self.assertEqual(b['Q2'].shape,(64,8,8))
        self.assertEqual(a['q_point'][0],.75)
        self.assertAlmostEqual(a['q_advance'][0],.25/.99)

    def test_checks_distinguish_kernel_and_charge_terms(self):
        for key,msg in (('point1','point price'),('advance1','advance price'),('M_D1','kernel D'),
                        ('q_advance2','advance lot'),('U2','urgency'),('E05','native E05'),
                        ('E201','native E20'),('E18','carry gradient')):
            with self.subTest(key=key):
                data = panel()
                data[key].flat[0] += .05
                with self.assertRaisesRegex(ValueError,msg):
                    case.validate(data,case.DAYS[0])

    def test_excluded_window_and_wrong_layer(self):
        with self.assertRaisesRegex(ValueError,'Exact'):
            case.validate(panel(),'2025-04')
        data = panel()
        data['cons2'] = data['cons2'][:,:,:,0]
        with self.assertRaisesRegex(ValueError,'correct layer cons2'):
            case.validate(data,case.DAYS[0])
        data = panel()
        data['pair'][0] = 1.
        with self.assertRaisesRegex(ValueError,'pair order'):
            case.validate(data,case.DAYS[0])

    def test_manifest_local_file_roundtrip(self):
        with TemporaryDirectory() as temp, patch.object(case,'DAYS',(case.DAYS[0],)):
            day = case.DAYS[0]
            data = panel()
            lab = Path(temp)
            fake = {str(i):'a'*64 for i,_ in case.ARCHIVES}
            with (patch.object(case,'signature',return_value='b'*64),
                  patch.object(case,'upstream',return_value=fake),
                  patch.object(case,'stream',return_value=iter(((day,data),)))):
                case.build(lab,lab,'A')
                self.assertEqual(len(list(case.load(lab,'A'))),1)
                path = case.directory(lab,'A')/(day+'.npz')
                with path.open('ab') as f:
                    f.write(b'x')
                with self.assertRaisesRegex(ValueError,'Signed #789 panel'):
                    list(case.load(lab,'A'))


if __name__=='__main__':
    main()

