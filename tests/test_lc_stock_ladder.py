"""Continuation is validated on the original child conditions, not the optimizer flag."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import stock_ladder as sl
from scripts.lc_evidence.record import check_hashes, digest, read, require


def verify(folder):
    v = sl.validate(read(sl.OUT))
    for role,rec in v['roles'].items():
        d = folder/'增库复核A'/role
        src = folder/'增库求解A'/role/'frozen.json'
        require(rec==read(d/'audit.json') and digest(src)==rec['frozen'] and
                digest(d/'nodes.json')==rec['nodes'] and
                all(digest(d/k)==h for k,h in rec['local_sha256'].items()),'Archive')
        parent = read(src)
        check_hashes(parent,sl.FILES)
        require(parent['source']==digest(folder/('求解A_'+role)/'policy.npz'),'Prior root')
        nodes = read(d/'nodes.json')
        for point,data,row in zip(parent['samples'],nodes,rec['results'],strict=True):
            require([point[k] for k in ('sign','financed','amount')]==data['key']==
                    [row[k] for k in ('sign','financed','amount')],'Affected state')
            require(point['scaled']<2.e-13 and np.isfinite(point['controls']).all(),'Reduced residual')
            group = [data['current'],*data['branches']]
            require(len(group)==17 and max(z['peak'] for z in group[1:])==row['following']
                    and group[0]['peak']==row['current'] and min(z['floor'] for z in group)==row['slack']
                    and max(z['settlement'] for z in group)==row['settlement'],'Conditional residuals')
            for z in group:
                require(z['binding']!='domain_stop' and abs(z['raw'][z['binding']])==
                        z['peak']==max(map(abs,z['raw'].values())),'Binding condition')
        print(role,len(nodes),max(r['scaled'] for r in parent['samples']))


class Tests(unittest.TestCase):
    def test_original_grid(self):
        v = sl.validate(read(sl.OUT))
        for role,n in [('reference',12),('alternative',9)]:
            g = v['roles'][role]['results']
            self.assertEqual(len(g),60)
            self.assertEqual(sum(z['valid'] for z in g),n)
            self.assertTrue(all(z['consumption']>0 and z['slack']>0 for z in g))
            self.assertTrue(all(z['valid'] for z in g if z['amount']<=.005))
            self.assertTrue(all(not z['valid'] for z in g if z['amount']>=.02))
            self.assertEqual([z['amount'] for z in g if z['rush_gap']<=0],[.2,.24,.27]*4)

    def test_nonpositive_consumption_protection(self):
        v = np.linspace(-.99,1.,52).reshape(2,26)
        np.testing.assert_allclose(sl.transform(sl.invert(v)),v,rtol=1.e-13)
        w = np.zeros((1,26))
        w[:,7:11] = -8.
        self.assertTrue((1.+sl.transform(w)[:,7:11]>0.).all())

    def test_failure_is_not_optional(self):
        v = read(sl.OUT)
        for action in ('drop','flip'):
            obj = copy.deepcopy(v)
            g = obj['roles']['reference']['results']
            if action=='drop':
                g.pop()
            else:
                g[-1]['valid'] = True
            with self.assertRaises(ValueError):
                sl.validate(obj)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        verify(Path(sys.argv[2]))
    else:
        unittest.main()
