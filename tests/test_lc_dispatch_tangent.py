"""Local Schur checks using a dense affine reference and one synthetic #607 step."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_model, dispatch_tangent as tangent
from tests.test_lc_dispatch_defer_problem import factory


class Affine:
    ns = nu = 1

    def __init__(self):
        self.theta = np.zeros(3)
        self.shocks = np.linspace(-.2,.2,8)
        self.weights = np.arange(1.,9.)/36.

    def allocation(self,x,v):
        return dict(x=x[:,0],v=v[:,0])

    def move(self,x,z):
        flow = .7*z['x']+.2*z['v']+self.theta[0]
        return (flow[:,None]+self.shocks)[...,None]

    def equations(self,x,z,f,scaled):
        continuation = (.3*f['x']+.1*f['v']).reshape(-1,8)@self.weights
        return (z['v']-.4*z['x']-continuation-self.theta[1])[:,None]

    def residual(self,x,v):
        return v-.6*x-self.theta[2]


def dense(tree,opening):
    """Two transitions, solving directly for every state and control together."""
    n = 1+8+64
    a, b = np.eye(2*n), np.zeros(2*n)
    b[0] = opening
    for j in range(n):
        if j>=9:
            a[n+j,j], b[n+j] = -.6,tree.theta[2]
            continue
        a[n+j,j], b[n+j] = -.4,tree.theta[1]
        for k, (p,eps) in enumerate(zip(tree.weights,tree.shocks,strict=True)):
            i = 8*j+k+1
            a[i,j], a[i,n+j], b[i] = -.7,-.2,eps+tree.theta[0]
            a[n+j,i], a[n+j,n+i] = -.3*p,-.1*p
    levels = np.linalg.solve(a,b)
    return tuple(list(np.split(w[:,None], [1,9])) for w in np.split(levels,2))


def forcing(t,x,v,parameter,h):
    try:
        t.theta[parameter] = h
        plus = tangent.residual(t,x,v)
        t.theta[parameter] = -h
        minus = tangent.residual(t,x,v)
    finally:
        t.theta[parameter] = 0.
    return tangent.central(plus,minus,h)


class Tangent(TestCase):
    def test_joint_elimination_matches_explicit_re_solutions_at_both_scales(self):
        t = Affine()
        x,v = dense(t,.3)
        axes = [(k,h) for h in (1.e-4,5.e-5) for k in range(3)]
        cols = [forcing(t,x,v,k,h) for k,h in axes]
        initial = np.array([[.14],[0.],[-.3]]*2)
        with patch.object(np.linalg,'solve',wraps=np.linalg.solve) as solve:
            answers = tangent.solve(t,x,v,cols,initial)
        # A single batched factorization per layer for all six columns.
        self.assertEqual(solve.call_count,3)
        self.assertEqual(len(answers),len(cols))
        for i,(k,h) in enumerate(axes):
            dx,dv = answers[i]
            report = tangent.check(t,x,v,cols[i],dx,dv,initial[i])
            self.assertLess(report['limit'],1.e-13)
            self.assertEqual((len(report['eq']),len(report['transition'])),(3,2))
            t.theta[k] = h
            plus = dense(t,.3+h*initial[i,0])
            t.theta[k] = -h
            minus = dense(t,.3-h*initial[i,0])
            t.theta[k] = 0.
            for result,p,m in zip((dx,dv),plus,minus,strict=True):
                for a,b,c in zip(result,p,m,strict=True):
                    np.testing.assert_allclose(a,(b-c)/(2*h),atol=1.e-10,rtol=0.)

    def test_fixed_opening_multiple_affine_columns_and_replay_failure(self):
        t = Affine()
        x,v = dense(t,-.2)
        d = forcing(t,x,v,0,.01)
        self.assertTrue(all(np.all(a==0.) for a in d.eq))
        for s in d.transition:
            np.testing.assert_allclose(s,-1.)
        single, = tangent.solve(t,x,v,[d])
        many = tangent.solve(t,x,v,[d]*18)
        self.assertEqual(len(many),18)
        for dx,dv in many:
            self.assertEqual(dx[0][0,0],0.)
            for a,b in zip(dx+dv,single[0]+single[1],strict=True):
                np.testing.assert_allclose(a,b,atol=1.e-13)
        single[0][1][2] += .1
        report = tangent.check(t,x,v,d,*single,dx0=[.3])
        self.assertAlmostEqual(report['transition'][0],.1)
        self.assertAlmostEqual(report['opening'],.3)
        self.assertGreater(report['eq'][0],0.)

    def test_no_broadcast_of_malformed_columns_or_openings(self):
        t = Affine()
        x,v = dense(t,.1)
        base = tangent.residual(t,x,v)
        for h in (0.,-1.,np.inf,np.nan,True):
            with self.subTest(h=h), self.assertRaises(ValueError):
                tangent.central(base,base,h)
        bad = tangent.Residual(base.eq,base.transition[:1])
        for cols,initial in (([],None),([base]*19,None),([base],[1.]),([base],[[np.nan]]),([bad],None)):
            with self.assertRaises(ValueError):
                tangent.solve(t,x,v,cols,initial)
        with self.assertRaises(ValueError):
            tangent.central(base,bad,.1)

    def test_original_both_schur_step_matches_multicolumn_residual_response(self):
        t = factory()
        with dispatch_model.installed(t,'both'):
            x = [t.s[None].copy()]
            v = [t.start(x[0])]
            x.append(t.move(x[0],t.allocation(x[0],v[0])).reshape(-1,t.ns))
            v.append(t.start(x[1]))
            r = tangent.residual(t,x,v)
            # At a transition-consistent point, using F itself as partial
            # residual gives the original Newton correction in exact arithmetic.
            # The artificial almost flat leaf creates a poorly conditioned
            # direction. Compare its vector norm and check every equation.
            original = t.eliminate(x,v)
            (dx,dv), = tangent.solve(t,x,v,[r])
            g,h = original[1]
            reference = [original[0][0],g+np.einsum('nas,ns->na',h,dx[1])]
            for a,b in zip(dv,reference,strict=True):
                self.assertLess(abs(a-b).max()/max(1.,abs(b).max()),1.e-6)
            self.assertLess(tangent.check(t,x,v,r,dx,dv)['limit'],1.e-10)
