"""Portable algebra and optional local post-check of the #414 witness bundle."""
import argparse
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_roll_gap as r
from scripts.lc_evidence.record import read, require, check_hashes, digest


class TestRollGap(unittest.TestCase):
    def test_symmetric_split_all_signs(self):
        a = np.linspace(.4,1.6,16)
        b = a.copy()
        b[14] += .3
        u = np.arange(16.)/9
        v = u.copy()
        v[[2, 14]] += [.1,.4]
        p, d = r.split(a,b,u,v)
        self.assertAlmostEqual(p+d, (b@v-a@u)/16)
        self.assertAlmostEqual(d, .3*(u[14]+.2)/16)
        np.testing.assert_allclose(r.split(b,a,v,u), [-p,-d])

    def test_projection_handles_nonorthogonal_wealth(self):
        T = np.eye(27)*.7
        T[11:14,11:14] = np.eye(3)
        T[2,11] = -.1
        T[13,19] = .06
        proj, _ = r.projector(T)
        self.assertGreater(abs(proj[13,19]),.1)
        np.testing.assert_allclose(proj,np.linalg.matrix_power(T,160),rtol=0.,atol=1.e-11)
        T[11,11] = .8
        with self.assertRaises(ValueError):
            r.projector(T)

    def test_distinct_futures_conditions(self):
        self.assertEqual(len(r.labels('near')),32)
        self.assertEqual(r.labels('near')[11:13],['position_I','position_D'])
        self.assertEqual(r.labels('free')[11:13],['D_I','F_I'])
        self.assertEqual(r.labels('free')[7:9],['I','D'])
        self.assertEqual(r.labels('near')[19],'storage')

    def test_incomplete_and_common_prefix(self):
        n = dict(prefix='',status='complete',state='same',controls='same',rows=[],
                 changes={},flows={},tail={})
        self.assertEqual(r.unique([n,dict(n),dict(status='rejected'),dict(status='unreached')]),[n])
        with self.assertRaises(ValueError):
            r.unique([n,dict(n,state='wrong')])

    def test_reject_bad_sign(self):
        a = {(7,'discount'):(np.ones(16),-np.ones(16))}
        b = {(7,'discount'):(np.full(16,1.05),-np.ones(16))}
        correct = np.zeros(32)
        correct[7] = -.05
        r.decompose(a,b,correct)
        with self.assertRaises(AssertionError):
            r.decompose(a,b,-correct)

    def test_no_partial_publication(self):
        with self.assertRaises(ValueError):
            r.compute(None,None,'B',['413:0'],Path('unused'),True)


def validate(case):
    first = [a for a in case['nodes'] if a['tape']==0]
    second = [a for a in case['nodes'] if a['tape']==1]
    for i, tape in enumerate([first,second]):
        require([x['step'] for x in tape] == [0,3,6,9,12,15], 'Prespecified dates')
        stop = case['tapes'][i]['stop']
        for n in tape:
            require((n['status']=='unreached') == (stop is not None and n['step']>=stop),
                    'Retain truncations')
            if n['status']=='unreached':
                continue
            keys = {k for k,b in n['visited'].items() if b=='ok'}
            require(keys==set(n['revisions']) and len(n['visited'])==8, 'All siblings recorded')
            require(n['realized']==n['revisions'].get(str(n['selected'])), 'Selected branch')
            require((len(keys)==8)==(n['status']=='complete'), 'All or no expectation')
            if n['status']!='complete':
                require('rows' not in n and 'tail' not in n, 'No partial average')
                continue
            rows=n['rows']
            require([e['row'] for e in rows]==list(range(32)), 'All equations')
            for kind in ('raw','scaled'):
                values = np.abs([e[kind] for e in rows])
                require(max(abs(e['old_'+kind]) for e in rows)<1.e-8, 'As-solved equations')
                require(int(values.argmax())==n[kind+'_peak'] and
                        abs(values.max()-n['after'][kind])<1.e-10, 'Reconstructed peak')
            delta=np.asarray([e['new_underlying']-e['old_underlying'] for e in rows])
            split=np.zeros(32)
            for label, pair in n['changes'].items():
                split[int(label.split('.')[0])] += pair['payoff']+pair['discount']
            np.testing.assert_allclose(split, delta, atol=3.e-11, rtol=0.)
            for name in ('flows','tail'):
                parts=np.array(list(n[name]['gap'].values()))
                np.testing.assert_allclose(parts.sum(0),delta[6:10],atol=2.e-10,rtol=1.e-10)
            # E24 substitution uses q instead of EM_I. Away from equilibrium
            # its discrepancy is exactly a*F*|q-EM_I|. This is not another shock.
            require(abs(n['after']['gap']-rows[19]['new_underlying'])<=1.e-10, 'Original inventory price')
            require(abs(n['after']['eta']-rows[8]['new_underlying'])<=1.e-10, 'Underlying D multiplier')
    require(first[0]['state']==second[0]['state'] and first[0]['controls']==second[0]['controls'],
            'Shared initial state and choice')


def verify(directory):
    obj=read(directory/'audit.json')
    record=obj['record']
    check_hashes(record, r.FILES)
    n=0
    for name, key in record['local_sha256'].items():
        require(digest(directory/name)==key, 'Archive integrity')
        if name.startswith('ledger_'):
            validate(read(directory/name))
            n+=1
    require(n==len(record['cases']) and n>=1, 'Case inventory')
    print('Independent totals',n,'cases, archive',obj['version'],'matched',obj['matched'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--directory',type=Path,required=True)
    verify(cli.parse_args().directory)
