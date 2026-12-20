"""Portable checks of the two single-change designs. No policy solve or private arrays."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import separated_check as sc, separated_policy as sep


def fixture(engine):
    """A tiny, well-shaped order-two file to exercise the actual frozen-policy reader."""
    m = engine.sr.Starts(engine.CASE)
    buf = BytesIO()
    np.savez(buf, base=m.center, widths=m.scale, y1=np.zeros((20, 18)),
             y2=np.zeros((20, 171)), h1=np.zeros((2, 18)))
    meta = dict(case=engine.CASE, order=2, policy_sha256=sha256(buf.getvalue()).hexdigest(),
                sha256_lf=sc.fingerprints(engine.FILES))
    return buf.getvalue(), meta


def load(engine, content, meta):
    # Only redirect I/O. The actual case, hash, array shape and read-only checks run.
    path = Path('order2.npz')
    original = np.load
    with patch.object(engine, 'read', return_value=meta), \
            patch.object(engine, 'digest', return_value=sha256(content).hexdigest()), \
            patch.object(engine.np, 'load', side_effect=lambda _, **kw: original(BytesIO(content), **kw)):
        return engine.load(path)


class SeparatedPolicyTests(unittest.TestCase):
    def test_engines_are_isolated_and_costs_are_mutually_exclusive(self):
        original = deepcopy(sep.original.CASE)
        a, b = sep.engine('100'), sep.engine('010')
        self.assertIsNot(a.js, b.js)
        self.assertIsNot(a.js, sep.original.js)
        self.assertEqual(a.CASE, dict(original, friction=4, project=0, known=[]))
        self.assertEqual(b.CASE, dict(original, friction=0, project=1, known=[]))
        line, start = a.sr.Starts(a.CASE), b.sr.Starts(b.CASE)
        self.assertGreater(line.chi, 0.)
        self.assertEqual(line.change, 0.)
        self.assertEqual(start.chi, 0.)
        self.assertGreater(start.change, 0.)
        np.testing.assert_array_equal(line.center, start.center)
        np.testing.assert_array_equal(line.eps, start.eps)
        self.assertEqual(sep.original.CASE, original)
        for wrong in ('000', '001', '110', '111', 'R116', '10'):
            with self.assertRaisesRegex(ValueError, 'Only separated decisions'):
                sep.engine(wrong)

    def test_cross_loaded_policy_and_changed_weights_rejected(self):
        a, b = sep.engine('100'), sep.engine('010')
        for current, other in ((a, b), (b, a)):
            data, meta = fixture(current)
            m = load(current, data, meta)
            self.assertEqual((len(m.real), len(m.hedges)), (2, 1))
            self.assertFalse(m.prepared.flags.writeable)
            with self.assertRaisesRegex(ValueError, 'Frozen policy'):
                load(other, data, meta)
            with self.assertRaisesRegex(ValueError, 'Frozen policy'):
                load(current, data+b'changed', meta)
            with self.assertRaisesRegex(ValueError, 'Frozen policy'):
                load(current, data, dict(meta, sha256_lf={}))

    def test_tangent_uses_both_windows_and_catches_other_reference(self):
        # Simple dated responses with S(t) = expected Q(t+1). Opposite price loadings.
        loads, references = {}, {}
        for name, slope in [('100', 2.), ('010', -2.)]:
            a = np.zeros((69, 21, 4))
            q = .5**np.arange(69)
            a[:, 0, 0], a[:, 1, 0], a[:, 4, 0] = slope*q, q, .5*q
            a[:, 15:18, 0] = q[:, None]*[.1, .4, .5]
            loads[name] = a
            stats = {k: sc.fac.stats(a, sc.fac.make(name), dates)
                     for k, dates in sc.PLAN['windows'].items()}
            self.assertAlmostEqual(stats['three']['now_Q'], np.sign(slope))
            references[name] = dict(stats=stats)
        for name, other in [('100', '010'), ('010', '100')]:
            with patch.object(sc.direct, 'derivatives', return_value=loads[name]):
                self.assertEqual(sc.tangent(None, name, references[name]), 0.)
                with self.assertRaisesRegex(ValueError, 'Different linear policy'):
                    sc.tangent(None, name, references[other])
                for w in ('three', 'national'):
                    wrong = deepcopy(references[name])
                    wrong['stats'][w]['lag_Q'] += 1e-6
                    with self.assertRaisesRegex(ValueError, 'Different linear policy'):
                        sc.tangent(None, name, wrong)


class SeparatedCheckTests(unittest.TestCase):
    def test_one_run_per_case_uses_t6_and_same_reproducible_tapes(self):
        expected = np.random.default_rng(202612205301).integers(16, size=(32, 69))
        for name in ('100', '010'):
            policy = object()
            model = SimpleNamespace(real=[None]*6, hedges=[None]*5)
            hits = []
            def follow(m, f, tag, initial, tape, data, direct):
                self.assertIs(m, model)
                self.assertIs(f, policy)
                self.assertEqual(initial, 1.)
                hits.append((tag, tape.copy()))
                data.append(dict(valid=False, error='', binding='inventory', raw={'inventory': 2e-8}))
                return dict(requested=tape.size)
            def capture(_, report, tables):
                self.assertEqual([json.loads(r['signs']) for r in tables['tapes.csv']], expected.tolist())
                return report
            engine = SimpleNamespace(load=lambda p: model)
            with patch.object(sc, 'private_directory'), patch.object(sc, 'digest', return_value=name*21+'0'), \
                    patch.object(sc, 'finish', side_effect=capture), patch.object(sc, 'tangent', return_value=0.), \
                    patch.object(sep, 'engine', return_value=engine) as selected, \
                    patch.object(sc.core.op, 'replay', return_value=SimpleNamespace(follow=follow)), \
                    patch.object(sc.core.op.au.rat, 'Frozen', return_value=policy) as frozen:
                v = sc.one(Path('.'), name, Path('unused'))
                selected.assert_called_once_with(name)
                frozen.assert_called_once_with(model, False)
                self.assertEqual(v['name'], name)
                self.assertEqual(v['failed_by'], {'inventory': 2})
                self.assertEqual([k for k, _ in hits], ['impact', 'fresh'])
                np.testing.assert_array_equal(hits[0][1], np.arange(16)[:, None])
                np.testing.assert_array_equal(hits[1][1], expected)
                for degrees in [(5, 4), (7, 6), (6, 6)]:
                    model.real, model.hedges = ([None]*n for n in degrees)
                    with self.assertRaisesRegex(ValueError, 'Order'):
                        sc.one(Path('.'), name, Path('unused'))
                self.assertEqual(len(hits), 2)

    def test_merge_cannot_substitute_a_policy_or_shift_the_tape(self):
        # Verify the archive-to-policy link before any pooling or output is possible.
        hashes = {k: sha256(k.encode()).hexdigest() for k in ('100', '010')}
        meta = dict(name='100', plan=sc.PLAN, policy=hashes['100'],
                    sha256_lf=sc.fingerprints(sc.FILES), local_sha256={'tapes.csv': 'test'})
        tape = sc.core.draw()
        tape[1, 3] = (tape[1, 3]+1) % 16
        inputs = [dict(path=i, signs=json.dumps(t.tolist())) for i, t in enumerate(tape)]
        with patch.object(sc, 'private_directory'), patch.object(sc, 'read', return_value=meta), \
                patch.object(sc, 'digest', return_value=hashes['100']), \
                patch.object(sc, 'rows', return_value=inputs) as reader:
            meta['policy'] = hashes['010']
            with self.assertRaisesRegex(ValueError, 'Version'):
                sc.merge(Path('.'), Path('unused'))
            reader.assert_not_called()
            meta['policy'] = hashes['100']
            with self.assertRaisesRegex(ValueError, 'Tapes'):
                sc.merge(Path('.'), Path('unused'))

    def test_scope_failure_counts_and_no_windows_for_failed_case(self):
        def complete(n):
            return dict(requested=n, attempted=n, after_stop=0, passed=n, failed_rows=0,
                        minimum_slack=.1, settlement=1e-12, peak=1e-8)
        cases = {}
        for name in sc.PLAN['cases']:
            failed = dict(complete(2208), passed=2207, failed_rows=1, peak=2e-8)
            cases[name] = dict(name=name, link=0., policy=sha256(name.encode()).hexdigest(),
                               impact=complete(16), fresh=failed, failed_by={'stock': 1})
        v = dict(plan=deepcopy(sc.PLAN), sha256_lf=sc.fingerprints(sc.FILES), cases=cases)
        sc.validate(v)
        for path, value in [(('name',), '010'), (('windows',), {}), (('failed_by',), {}),
                            (('fresh', 'passed'), 2208), (('impact', 'settlement'), 2e-12),
                            (('impact', 'peak'), 1.01e-8), (('impact', 'minimum_slack'), 0.),
                            (('link',), 1e-8)]:
            bad = deepcopy(v)
            r = bad['cases']['100']
            if len(path) == 2:
                r = r[path[0]]
            r[path[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                sc.validate(bad)
        for wrong in (dict(v, cases={'100': cases['100']}), dict(v, plan=dict(v['plan'], order=7))):
            with self.assertRaisesRegex(ValueError, 'Scope'):
                sc.validate(wrong)


    def test_published_pair_has_distinct_weights_and_complete_histories(self):
        pair = sc.validate(sc.read(sc.OUT))['cases']
        self.assertEqual(len({r['policy'] for r in pair.values()}), 2)
        self.assertEqual(len({r['archive'] for r in pair.values()}), 2)
        for name, v in pair.items():
            self.assertEqual(len(v['policy']), 64)
            for key, count in [('impact',16), ('fresh',2208)]:
                a = v[key]
                self.assertEqual((a['audited'],a['attempted'],a['passed']), (count,)*3)
                self.assertEqual((a['after_stop'],a['domain_stops'],a['failed_rows']), (0,0,0))
                self.assertEqual(a['failed_paths'], [])
            self.assertEqual(set(v['windows']), set(sc.PLAN['windows']))
            for window in v['windows'].values():
                p = window['pooled']
                self.assertAlmostEqual(p['now_K'] + p['now_R'],p['now_Q'], places=10)
                self.assertAlmostEqual(p['lag_K'] + p['lag_R'],p['lag_Q'], places=10)


if __name__ == '__main__':
    unittest.main()
