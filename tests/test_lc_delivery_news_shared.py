"""#565. Synthetic checks for a common two-dimensional historical shift."""
from fractions import Fraction
import unittest

from scripts.lc_evidence import delivery_news_shared as shared


I = [[1,0],[0,1]]
B = [1,1]


class TestCommonHistory(unittest.TestCase):
    def test_shared_corner(self):
        J = I+[[1,1],[1,-1]]
        self.assertEqual(shared.system(J,[1,-1,0,2],B),((1,-1),None))
        result = shared.inspect(J,[1,-1,0,2],B)
        self.assertTrue(all(all(pair) for r in result.values() for pair in r.values()))

    def test_distinct_witnesses_and_three_row_obstruction(self):
        J,g = I+[[1,1],[1,-1]],[0,0,1,0]
        result = shared.inspect(J,g,B)
        for key in ('first','later'):
            self.assertEqual(result[key]['box'],(True,True))
        self.assertEqual(result['shared']['unbounded'],(False,False))
        point,w = shared.system(J,g,tolerance=shared.EPS)
        self.assertIsNone(point)
        self.assertEqual(sum(map(bool,w)),3)
        self.assertEqual([sum(a*b for a,b in zip(w,col)) for col in zip(*J)],[0,0])
        self.assertGreater(abs(sum(a*b for a,b in zip(w,g))),shared.EPS*sum(map(abs,w)))

    def test_pure_box_obstruction(self):
        result = shared.inspect(I*2,[2,0]*2,B)['shared']
        self.assertEqual(result,dict(box=(False,False),unbounded=(True,True)))
        point,w = shared.system(I,[2,0],B)
        self.assertIsNone(point)
        self.assertTrue(w[2])
        self.assertEqual(w[0],-w[2])
        self.assertEqual(shared.system(I,[2,0],[2,1]),((2,0),None))

    def test_strips_and_zero_rows(self):
        self.assertEqual(shared.system([[1,-1],[-2,2]],[3,-6]),
                         ((Fraction(3,2),Fraction(-3,2)),None))
        self.assertEqual(shared.system([[0,0]],[0]),((0,0),None))
        self.assertEqual(shared.system([[0,0]],[1]),(None,(1,)))
        point,w = shared.system([[0,1],[0,-2]],[1,3])
        self.assertIsNone(point)
        self.assertTrue(all(w))

    def test_closed_tolerance(self):
        t = shared.EPS
        J = [[1,0]]*2
        self.assertEqual(shared.system(J,[0,2*t],B,t),((t,0),None))
        self.assertIsNone(shared.system(J,[0,2*t+t*t],B,t)[0])
        result = shared.inspect(J*2,[0,2*t]*2,B)
        self.assertEqual(result['shared']['box'],(False,True))
        self.assertFalse(shared.box.inspect(J,[0,2*t],B)['within_tolerance'])

    def test_nearly_parallel(self):
        p = Fraction(1,10**100)
        J = [[1,1],[1,1+p]]
        self.assertEqual(shared.system(J,[0,p],B),((-1,1),None))
        self.assertIsNone(shared.system(J,[0,2*p],B)[0])

    def test_invalid_input(self):
        for bad in (([],[],B),(I,[0],B),(I,[0,0],[1,0]),(I,[True,0],B),
                    (I,[0,float('inf')],B),(I,[0,0],B,-1)):
            with self.assertRaises(ValueError):
                shared.system(*bad)
        with self.assertRaises(ValueError):
            shared.inspect(I,[0,0],B)
        with self.assertRaises(ValueError):
            shared.inspect(I*2,[0]*4,None)

    @staticmethod
    def synthetic():
        rows = [{str(j):dict(level=[k,0],J=[[j,0],[0,j]]) for j in (1,2)}
                for k in range(8)]
        records = []
        for j in (1,2):
            J,g = [[j,0],[0,j]],[j,0]
            records.append(dict(unchanged=[3.5,0],request=[3.5+j,0],gap=g,radii=B,
                                slope=J,response=shared.box.inspect(J,g,B)))
        return rows,records

    def test_authenticated_weights_and_dates(self):
        rows,records = self.synthetic()
        self.assertEqual(shared.from_rows(rows,records)['shared']['box'],(True,True))
        for batch,dates in [(rows,records[::-1]),(rows[:-1],records),
                            (rows,[records[0],dict(records[1],radii=[2,2])]),
                            (rows,[records[0],dict(records[1],response=records[0]['response'])]),
                            (rows,[records[0],dict(records[1],request=[0,0])])]:
            with self.assertRaises(ValueError):
                shared.from_rows(batch,dates)
        rows[-1]['2']['level'][0] += 1
        with self.assertRaises(ValueError):
            shared.from_rows(rows,records)


if __name__ == '__main__':
    unittest.main()
