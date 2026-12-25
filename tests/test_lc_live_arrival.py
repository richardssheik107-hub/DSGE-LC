import unittest
from copy import deepcopy

from scripts.lc_evidence import live_arrival_report as q


class TimedBoundary(unittest.TestCase):
    def test_fixed_energy(self):
        data = q.validate(q.read(q.s.OUT))
        self.assertTrue(data['extension'])
        d = deepcopy(data)
        d['cases'][0]['scale'] *= 2.
        with self.assertRaises(ValueError):
            q.validate(d)

    def test_gate(self):
        z = deepcopy(q.validate(q.read(q.s.OUT)))
        z['cases'][0]['verification']['branches'] -= 1
        with self.assertRaises(ValueError):
            q.validate(z)
        c = deepcopy(q.read(q.s.OUT))
        c['cases'][0]['passed'] = not c['cases'][0]['passed']
        with self.assertRaises(ValueError):
            q.validate(c)

    def test_queue(self):
        self.assertLessEqual(q.verify.threshold('queue'),1.e-11)
        self.assertLessEqual(q.verify.threshold('shock'),1.e-11)
        self.assertLessEqual(q.verify.threshold('raw'),1.e-8)
