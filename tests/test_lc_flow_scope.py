"""Independent checks on the calendar and one-use transfer constraints."""
from datetime import date,timedelta
import unittest
import copy
import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import flow_scope as flow
from scripts.lc_evidence.record import read


def dates(*days):
    return [date(2024,1,1)+timedelta(days=i) for i in days]


def explicit(s,q,R,moves,cost,tol,opened):
    """Every column inserted. Flows per month and resource, no edge mapping."""
    n = len(s)
    m = len(R)
    g = len(moves)
    dim = m+n+(n-1)*g+n
    B = np.eye(dim)
    model = q[:,None]*(R.T@B[:m])
    remainder = B[m:m+n]
    allowance = B[-n:-1]
    peak = B[-1]
    change = np.diff(remainder,axis=0)
    matrix = [model+remainder,-model-remainder,allowance-peak]
    rhs = [s+tol,tol-s,np.zeros(n-1)]
    for j,(_,_,sign,limit,allowed) in enumerate(moves):
        start = m+n+j*(n-1)
        grant = B[start:start+n-1]
        change -= sign*grant
        matrix.extend([grant.sum(axis=0),grant])
        rhs.extend([[limit],[limit if i in allowed else 0. for i in range(n-1)]])
    for i in range(n-1):
        if i not in opened:
            matrix.extend([change[i]-allowance[i],-change[i]-allowance[i]])
            rhs.append([0.,0.])
    goal = allowance.mean(axis=0) if cost=='mean' else peak
    result = linprog(goal,A_ub=np.vstack(matrix),b_ub=np.concatenate(rhs),method='highs-ipm')
    if not result.success:
        raise ValueError(result.message)
    return result.fun


class TestScope(unittest.TestCase):
    def test_delayed_receipt_and_prior_release(self):
        calendar = dates(0,7,14,21,28,35)
        balances = np.array([[10,8],[8,8],[8,8],[8,8],[8,12],[8,12]])
        endpoints = dates(7,21,35)
        same = flow.ledger(calendar,endpoints,balances,'both',0)
        self.assertEqual(same,[('2024-01-29',1,-1,4.,[1])])
        shift = flow.ledger(calendar,endpoints,balances,'both',7)
        self.assertEqual(shift,[('2024-01-08',0,1,2.,[0]),('2024-01-29',1,-1,4.,[0,1])])
        self.assertEqual(flow.ledger(calendar,endpoints,balances,'dispatch',7),shift[1:])
        self.assertEqual(flow.ledger(calendar,endpoints,balances,'both',6),[shift[0],*same])

    def test_missing_week_is_one_report(self):
        calendar = dates(0,7,21)
        x = np.array([[2.,4.],[5.,4.],[3.,3.]])
        z = flow.ledger(calendar,dates(0,21),x,'both',0)
        self.assertEqual(len(z),3)
        self.assertEqual([a[0] for a in z],['2024-01-08','2024-01-22','2024-01-22'])
        self.assertEqual(flow.ledger(calendar,dates(0,21),x,'monthly',0),
                         [('2024-01-22',0,-1,1.,[0]),('2024-01-22',1,1,1.,[0])])

    def test_netting_and_one_use(self):
        x = np.array([[1.,2.],[2.,1.]])
        self.assertEqual(flow.ledger(dates(0,1),dates(0,1),x,'pooled',0),[])
        s = np.array([4.,3.,2.])
        movements = [('d',0,-1,1.,[0,1])]
        for objective in ['mean','peak']:
            record,data = flow.optimize(s,np.ones(3),np.ones((1,3)),movements,objective)
            self.assertAlmostEqual(record['value'],.5)
            self.assertAlmostEqual(sum(t[-1] for t in data[5]),1.)
        # A source-side increase cannot explain a plant increase.
        z,_ = flow.optimize(s[::-1],np.ones(3),np.ones((1,3)),movements,'peak')
        self.assertAlmostEqual(z['value'],1.)

    def test_direct_program(self):
        rng = np.random.default_rng(2026122274)
        for j in range(6):
            n = j+3
            s = rng.uniform(.4,1.5,n)
            q = rng.uniform(.6,2.3,n)
            R = rng.uniform(.05,.8,(30,n))
            opening = [0] if j%2 else []
            tol = .01 if j%3==0 else 0.
            moves = [(str(i),i%2,1-2*(i%2),.1+.04*i,[i,i+1]) for i in range(n-2)]
            for cost in ['peak','mean']:
                a,_ = flow.optimize(s,q,R,moves,cost,tol,opening)
                b = explicit(s,q,R,moves,cost,tol,opening)
                self.assertAlmostEqual(a['value'],b,places=7)
                self.assertAlmostEqual(a['lower'],b,places=7)

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            flow.ledger(dates(1,0),dates(0,1),np.ones((2,2)),'both',0)
        with self.assertRaises(ValueError):
            flow.ledger(dates(0,7),dates(0,1),np.ones((2,2)),'monthly',0)
        with self.assertRaises(ValueError):
            flow.ledger(dates(0,7),dates(0,7),np.ones((2,2)),'pooled',3)

    def test_summary(self):
        v = flow.validate(read(flow.OUT))
        self.assertEqual(sum(map(len,v['results'].values())),368)
        z = copy.deepcopy(v)
        z['results']['weekly_last'][0]['lower'] += .5
        with self.assertRaises(ValueError):
            flow.validate(z)
        for panel in flow.PLAN['panels']:
            a = {(q['case']['mode'],q['case']['days']):q['value']
                 for q in v['results'][panel] if q['case']['view']=='mix'
                 and q['case']['n']==27 and q['case']['cost']=='peak'}
            self.assertGreater(a['dispatch',56],.20)
            self.assertGreater(a['enlarge',56],.03)
            self.assertLess(a['both',0],a['monthly',0])


if __name__=='__main__':
    unittest.main()
