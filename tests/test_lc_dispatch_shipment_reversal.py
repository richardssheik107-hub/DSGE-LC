import unittest
import numpy as np
from scipy.optimize import OptimizeWarning
from warnings import catch_warnings,filterwarnings

from scripts.lc_evidence import dispatch_shipment_reversal as m
from tests.test_lc_dispatch_parent_stock import sample


class Reversal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # HiGHS has one process-wide worker pool, even across test modules.
        try:
            from scipy.optimize._highspy._core import _Highs
        except ImportError:
            return
        reset=getattr(_Highs,'resetGlobalScheduler',None)
        if reset is not None:
            reset(True)
            cls.addClassCleanup(reset,True)


    def test_eight_state_hinges(self):
        z=sample()
        z['mass']=.93
        p=m.planes(z)
        self.assertEqual(p.shape,(512,10))
        for x in (.02,.18,.39,.7):
            f=np.linspace(.01,.99,8)*(z['a']*x+z['Q2']-z['batch2'])
            gap=m.parent.gradient(z,x,f,z['value'])
            self.assertAlmostEqual(gap,(p@np.r_[x,f,1.]).min())

    def test_catchup_uses_tonnes_not_sdf(self):
        z=sample()
        x=.3
        f=z['flex2']+np.linspace(-.02,.02,8)
        witness=np.r_[x,f,1.]
        self.assertGreater(z['w']@(f-z['flex2']),0.)
        a=m.requirements(z,.28,.4,True,'return')
        b=m.requirements(z,.28,.4,True,'clear')
        self.assertLessEqual((a@witness).max(),1.e-12)
        self.assertGreater((b@witness).max(),.04)
        witness[1:9]+=.99*.05
        self.assertLessEqual((b@witness).max(),1.e-12)
        c=m.requirements(z,.28,.4,True,'path')
        self.assertGreater((c@witness).max(),.01)

    def test_earlier_advance_is_reverse(self):
        z=sample()
        a=m.requirements(z,.14,.2,False,'path')
        witness=np.r_[.15,z['flex2']-.099,1.]
        self.assertLessEqual((a@witness).max(),1.e-12)
        witness[2]+=.02
        self.assertGreater((a@witness).max(),.01)

    def test_hypograph(self):
        u,c=np.eye(2)
        rows=np.array([u-c,-u])
        planes=np.array([u+.5*c,-u+c])
        with catch_warnings():
            filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
            self.assertAlmostEqual(m.extreme(rows,planes,False),.75)
            self.assertAlmostEqual(m.extreme(rows,planes,True),0.)

    def test_uniform_prices_do_not_shift_physical_weights(self):
        z=sample()
        p=m.planes(z)
        z['value']+=.004
        q=m.planes(z)
        np.testing.assert_allclose(q[:,:9],p[:,:9])
        np.testing.assert_allclose(q[:,-1]-p[:,-1],-.004*z['mass']*z['a'])

    def test_no_chosen_direction_for_controls(self):
        z=sample()
        with self.assertRaises(ValueError):
            m.solve(z,(.4,.5))
