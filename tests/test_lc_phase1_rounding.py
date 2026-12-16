"""Checks of sign moments, adjacent Gaussian differences, and the release-score audit."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT/'scripts/lc_phase1'
CHECKS = ROOT/'docs/validation'


def invoke(script):
    subprocess.run([sys.executable,'-B','-X','utf8','-c','from rounding_projection import *\n'+script],
                   cwd=LIB,check=True,timeout=60)


class QuantizerTests(unittest.TestCase):
    def test_sign_mixture_without_dividing_by_cosine(self):
        invoke("""
from itertools import product
v = np.array([[np.pi/2,.3,-.8], [np.pi/2, np.pi/2, -.4], [.3,-.7,.9]])
x = np.asarray(list(product([-1.,1.],repeat=3)))
assert np.allclose(sin_moments(v,np.ones(3,dtype=bool)),np.sin(v@x.T)@x/len(x),atol=1e-13)
assert np.allclose(phi(v,np.ones(3,dtype=bool)),np.cos(v@x.T).mean(axis=1),atol=1e-13)
""")

    def test_rounded_cross_moment_with_shared_measurement_error(self):
        invoke("""
from scipy.special import ndtr
from scipy.integrate import quad
# Two consecutive changes share a measurement error with opposite sign.
# Condition on its value and the single signed shock. The remaining terms
# are independent normals, so integer-cell probabilities factor directly.
q=np.array([[.45,-.55,.55,0.],[-.3,0.,-.55,.55]])
sign=np.array([True,False,False,False])
steps=np.array([1.,2.])
mixed,squared=rounding_terms(q,steps,sign,22)
cross=mixed@q.T
cov=q@q.T+cross+cross.T+squared
def mean(mu,step):
    b=step*(np.arange(25)+.5)
    return step*sum(ndtr((mu-b)/.55)-ndtr((-mu-b)/.55))
def conditional(z):
    return sum(mean(.45*shock+.55*z,1.)*mean(-.3*shock-.55*z,2.) for shock in (-1,1))/2
v=quad(lambda z:conditional(z)*np.exp(-z*z/2)/np.sqrt(2*np.pi),-10,10,epsabs=1e-13,epsrel=1e-13)[0]
assert abs(cov[0,1]-v)<1e-12
assert abs(q[0,0]+mixed[0,0]-sum(ndtr((.45-(np.arange(25)+.5))/(np.sqrt(2)*.55))-ndtr((-.45-(np.arange(25)+.5))/(np.sqrt(2)*.55))))<1e-12
""")

    def test_both_negative_estimates_are_preserved(self):
        doc = json.loads((CHECKS/'lc_phase1_integrated_20261216.json').read_text(encoding='utf8'))
        for rel,h in doc['sha256_lf'].items():
            b=(ROOT/rel).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(b).hexdigest(),h,rel)
        r=doc['public_run']
        self.assertFalse(r['nonlinear_gate_passed'] or r['structural_parameters_estimated'])
        self.assertTrue(r['designed_after_negative_results'])
        self.assertEqual(len(r['earlier_negative_cells']),2)
        for x in r['earlier_negative_cells']:
            self.assertLess(x['original_mc'],0.)
            self.assertLess(x['original_weights_expected_score'],0.)
            self.assertGreater(x['integrated_score'],0.)
            self.assertAlmostEqual(x['original_weights_expected_score']+x['excess_error'],x['integrated_score'],places=10)
        self.assertLess(r['max_score_mode_gap'],1e-9)
        with (CHECKS/'lc_phase1_integrated_scores_20261216.csv').open(encoding='utf-8-sig') as fh:
            results=list(csv.DictReader(fh))
        self.assertEqual(len(results),r['tested_scores'])
        self.assertTrue(all(-1e-12<=float(row['integrated_score'])<=1+1e-12 for row in results))
