import unittest
import numpy as np
from scripts.lc_evidence.dispatch_industry_buyer_order import screen,check_mass


class Order(unittest.TestCase):
    def setUp(self):
        self.A = np.zeros((5,8))
        self.b = np.zeros(5)

    def test_zero_vertex(self):
        self.A[0] = 1.
        self.assertEqual(check_mass(self.A,self.b,0.,1.,np.zeros(8))['status'],'kept')

    def test_floor(self):
        args = self.A,self.b,.6,1.,1.e-8,-.5,1.,np.ones(9),np.full(8,.125),.99,2.
        self.assertEqual(screen(*args,True)['status'],'cash')
        self.assertEqual(screen(*args,False)['status'],'kept')

    def test_floor_price(self):
        rooms = np.r_[1.,np.full(8,.5)]
        args = self.A,self.b,.2,1.,1.e-8,-.5,1.,rooms,np.full(8,.125),.99,2.
        self.assertEqual(screen(*args,True)['status'],'mass')

    def test_direction(self):
        self.A[2] = 1.
        self.assertEqual(check_mass(self.A,self.b,.9,1.,np.zeros(8))['status'],'excluded')

    def test_incompatible_rows(self):
        self.A[0,0] = 1.
        self.A[2,1:] = 1.
        self.b[0] = self.b[2] = .49
        self.assertEqual(check_mass(self.A,self.b,1.,1.,np.full(8,.02))['status'],'excluded')
        self.b[0] += .02
        self.assertEqual(check_mass(self.A,self.b,1.,1.,np.full(8,.02))['status'],'kept')
