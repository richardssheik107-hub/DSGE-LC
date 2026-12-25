import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import live_inventory_offset as inv


class OmittedStock(unittest.TestCase):
    def test_path_and_gap(self):
        low = np.array([6.,1.,9.,10.,2.])
        high = low+np.array([3.,3.,0.,1.,1.])
        for mask in [[1,1,1,1],[1,0,1,1],[1,1,0,1]]:
            include = np.asarray(mask,dtype=bool)
            path = np.array(list(product(*(np.arange(a,b+1) for a,b in zip(low,high)))))
            delta = np.diff(path,axis=1)[:,include]
            want = [abs(delta).sum(1).min(),np.maximum(-delta,0.).sum(1).min()]
            np.testing.assert_allclose(inv.linked_variation(low,high,include),want)

    def test_free_component(self):
        cases = [
            ([10,11,8],[11,12,9],[1.,2.,3.],False),
            ([10,11,8],[11,12,9],[1.,2.,3.],True),
            ([7,10,13],[8,11,14],[1.,2.,3.],True)]
        # Elimination is exercised with a deterministic substitute for the LP.
        from unittest.mock import patch
        from types import SimpleNamespace
        for i,(lo,hi,x,offset) in enumerate(cases):
            feasible = i==2
            outcome = SimpleNamespace(status=0 if feasible else 2,success=feasible,x=np.array([4.,3.]))
            with patch.object(inv,'linprog',return_value=outcome):
                self.assertEqual(inv.plane(*map(np.array,(lo,hi,x,x)),offset),feasible)

    def test_public(self):
        r = deepcopy(inv.validate(inv.read(inv.OUT)))
        r['groups']['all']['paired_steel_matched']['links'] += 1
        with self.assertRaises(ValueError):
            inv.validate(r)
