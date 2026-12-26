"""#581 regression tests with in-memory receipts only."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts.lc_evidence import delivery_worker_reconcile as r
from tests.test_lc_delivery_worker_market import fixture as market_fixture
from tests.test_lc_delivery_lag_physical import fixture as stock_fixture


def row(j):
    return dict(month=j, n=8**j, worker_nodes=8**j, min_debt=.1, net=.1, gross=.2, over=0,
                binding=0, nonpositive=0, zero=0, worker_binding=0, worker_over=0, worker_old_over=0,
                worker_negative=0, worker_positive=0, worker_min_slack=.1, worker_min_gap=0.,
                worker_max_gap=0., worker_kind='absorption' if j == 4 else 'multiplier')


def signed(k, bad=None, high=False, bind=False):
    low = bad or {}
    limit = 2*r.RAW if high else 1.e-12
    margins = [row(j) for j in range(5)]
    if bind:
        for j in (1, 4):
            margins[j].update(worker_binding=1, worker_min_slack=0.)
    scan = dict(raw=limit, scaled=1.e-13, initial=0., branches=9360, plan_inherited=0.,
                worker_dynamic_error=0., worker_leaf_error=0., worker_dynamic_binding=int(bind),
                worker_leaf_binding=int(bind), bad=low, minimum=min(low.values(), default=.1),
                failed={'raw':limit} if high else {})
    return dict(scan=scan, sign=k, margins=margins, limit=limit, passed=not (low or high))


def trial(limit, first=None):
    def step(value, initial):
        return dict(alpha=0. if initial else .5, step=0. if initial else .125,
                    raw=[value]*5, score=[value/2]*5, limit=value, merit=value)
    if first:
        data = [step(first, True), step(limit, False)]
        counters = dict(blocks=49, checked=2, parents=61)
    else:
        data = [step(limit, True)]+[step(limit, False) for _ in range(18)]
        counters = dict(blocks=882, checked=25, parents=1098)
    return dict(preserved=False, sign=3, limit=limit, trace=data, counters=counters)


def pair(a, **kwargs):
    checks = [signed(3, **kwargs), signed(2)]
    b = dict(checks=checks, passed=a['limit'] <= r.RAW and all(c['passed'] for c in checks))
    return a, b, r.gate(a, b, 3)


def study():
    passed = pair(dict(limit=1.e-12, sign=3, preserved=True))
    capped = pair(trial(2*r.RAW), high=True, bad={'collateral':-.1})
    repaired = pair(trial(1.e-12, 2*r.RAW), bind=True)
    other = pair(dict(limit=1.e-12, sign=3, preserved=False),
                 bad={'wealth':-.1, 'collateral':-.2, 'strict':-.2})
    rows = {k:(passed, None) for k in r.w.pairs(0)+r.w.pairs(1)}
    rows[r.w.pairs(0)[0]] = capped, repaired
    rows[r.w.pairs(0)[1]] = other, None
    old = [a[:2] for a, _ in rows.values()]
    public = dict(audit=r.report.stats(old),
                  market=dict(id=576, family=575, targets=22, common_months=21, missing_months=1),
                  stock=dict(expected=22, covered=21, missing=1, diagnostics=None))
    extra = r.ext.summarize([(a[:2], b[:2] if b else None) for a, b in rows.values()])
    return rows, public, extra


class Reconcile(TestCase):
    def test_full_lane_with_one_restart_and_duplicate_or_swapped_records(self):
        root = r.ROOT.parent/'example'
        old, primary, extra = r.ext.folders(root, 1, 'free', 0)
        history = dict(id=558, ix=1, mode='free', origin='input', local='tangent', sha256_lf={})
        proofs = {k:{} for k in (574, 575, 577)}
        data = {}
        originals, first, reviewed, extensions, checks = [], [], [], [], []
        keys = r.w.pairs(0)
        for j, (d, k) in enumerate(keys):
            prior, source, more = [p/d/f'pair{k}' for p in (old, primary, extra)]
            month, layer = r.report.market.market.opening(d)
            meta = dict(original=str(prior/'audit.json'), day=d, sign=2*k+1,
                        preserved=j != 0, seed=str(prior/'direct.npz'))
            key = dict(**history, month=month, layer=layer-1, day=d, sign=2*k+1)
            steps = [dict(label='direct', artifact=meta['seed'],
                          checks=[dict(sign=h, passed=j != 0) for h in (2*k+1, 2*k)])]
            if not j:
                steps.append(dict(label='half', failure='invalid'))
            data[prior/'audit.json'] = dict(key=key, passed=j != 0, steps=steps)
            originals.append(dict(day=d, pair=k, passed=j != 0, receipt=str(prior/'audit.json')))
            first.append(dict(day=d, pair=k, preserved=j != 0, receipt=str(source/'audit.json')))
            reviewed.append(dict(day=d, pair=k, passed=j != 0, receipt=str(source/'check.json')))
            if j:
                data[source/'audit.json'] = dict(meta, limit=0., artifact=meta['seed'])
                data[source/'check.json'] = dict(passed=True, checks=[signed(2*k+1), signed(2*k)])
                continue
            for p, record, start, high in (
                    (source, trial(.1), meta, True),
                    (more, trial(1.e-12, .1), dict(meta, original=str(source/'audit.json'), seed=None), False)):
                data[p/'audit.json'] = dict(record, **start, artifact=str(p/'worker.npz'))
                data[p/'check.json'] = dict(passed=not high,
                                            checks=[signed(h, high=high) for h in (2*k+1, 2*k)])
                data[p/'worker.npz'] = 'opaque'
            extensions.append(dict(day=d, pair=k, receipt=str(more/'audit.json')))
            checks.append(str(more/'check.json'))
        data[old/'index.json'] = dict(**history, lane=0, items=originals)
        data[old/'review.json'] = dict(first=str(old/'index.json'), edition='B', accepted=87)
        data[primary/'index.json'] = dict(id=575, history=history, lane=0, items=first, sha256_lf={})
        data[primary/'review.json'] = dict(first=str(primary/'index.json'), edition='B', sha256_lf={}, items=reviewed)
        data[extra/'index.json'] = dict(id=577, source=str(primary/'index.json'), sha256_lf={}, items=extensions)
        data[extra/'review.json'] = dict(first=str(extra/'index.json'), checks=checks)
        with patch.object(r, 'digest', side_effect=str), patch.object(r, 'read', side_effect=data.__getitem__), \
                patch.object(r.Path, 'is_file', lambda p:p in data), patch.object(r.Path, 'exists', lambda p:p in data):
            def load():
                return r.lane_rows(root, 1, 'free', 0, history, proofs)
            rows = load()
            self.assertEqual(len(rows), 88)
            self.assertEqual(rows[keys[0]][1][2], 'accepted')
            first[0], first[1] = first[1], first[0]
            with self.assertRaises(ValueError):
                load()
            first[0], first[1] = first[1], first[0]
            extensions.append(extensions[0])
            checks.append(checks[0])
            with self.assertRaises(ValueError):
                load()
            extensions.clear()
            checks.clear()
            with self.assertRaises(ValueError):
                load()

    def test_worker_flags_do_not_substitute_for_checks(self):
        a, b, _ = pair(dict(limit=0., sign=3, preserved=True))
        for mutate in (
            lambda z:z.update(limit=.5),
            lambda z:z['scan'].update(failed={'worker_dynamic_error':.4}, worker_dynamic_error=.4),
            lambda z:z['scan'].update(bad={'strict':-.5}, minimum=-.5),
            lambda z:z['margins'][1].update(worker_negative=1, worker_min_gap=-.2),
            lambda z:z['margins'][2].update(worker_old_over=1),
            lambda z:z['margins'][3].update(worker_nodes=7),
            lambda z:z['scan'].update(worker_leaf_binding=1),
            lambda z:z['scan'].update(raw=float('nan')),
        ):
            bad = deepcopy(b)
            mutate(bad['checks'][1])
            self.assertTrue(r.w.accepted(a, bad['checks']))
            with self.assertRaises(ValueError):
                r.gate(a, bad, 3)
        with self.assertRaises(ValueError):
            r.gate(a, dict(b, checks=b['checks'][::-1]), 3)
        with self.assertRaises(ValueError):
            r.gate(dict(a, failure='aborted'), b, 3)

    def test_continuation_compares_entire_initial_vector(self):
        a, b = trial(.1), trial(1.e-12, .1)
        r.trace(a)
        r.trace(b, a)
        for mutate in (
            lambda z:z['trace'][0]['score'].__setitem__(2, 0.),
            lambda z:z['trace'][1].update(step=1.1),
            lambda z:z['trace'][1].update(alpha=2.**-11),
            lambda z:z['counters'].update(parents=62),
        ):
            wrong = deepcopy(b)
            mutate(wrong)
            with self.assertRaises(ValueError):
                r.trace(wrong, a)
        with self.assertRaises(ValueError):
            r.trace(dict(a, trace=a['trace'][:-1]))
        with self.assertRaises(ValueError):
            r.trace(dict(a, trace=a['trace']*2))
        self.assertFalse(r.eligible(dict(a, limit=r.RAW)))
        self.assertFalse(r.eligible(dict(a, failure='abort')))

    def test_account_each_pair_after_exactly_one_permitted_restart(self):
        rows, p, e = study()
        r.public_group(p, e)
        z = r.summarize(rows, p, e)
        self.assertEqual((z['accepted'], z['other_checks'], z['continued'], z['rescued']), (175, 1, 1, 1))
        self.assertEqual((z['dynamic_pairs'], z['terminal_pairs'], z['either_pairs']), (1, 1, 1))
        self.assertEqual(z['financial'], dict(collateral=1, wealth=1, both=1, neither=0, other_evidence=0))
        r.check_final(z, p, e)
        for key in ('accepted', 'either_pairs', 'complete_months', 'branches', 'continued'):
            with self.assertRaises(ValueError):
                r.check_final(dict(z, **{key:z[key]-1}), p, e)
        for key in (r.w.pairs(0)[0], r.w.pairs(0)[1]):
            a, b = rows[key]
            with self.assertRaises(ValueError):
                r.summarize({**rows, key:(a, None if b else a)}, p, e)

    def test_exclude_numerical_failures_and_detect_additional_evidence(self):
        rows, p, e = study()
        key = r.w.pairs(0)[0]
        capped, _ = rows[key]
        rows[key] = capped, capped
        extra = r.ext.summarize([(a[:2], b[:2] if b else None) for a, b in rows.values()])
        z = r.summarize(rows, p, extra)
        self.assertEqual((z['numerical'], z['financial']['collateral']), (1, 1))
        replay = pair(dict(limit=0., sign=3, preserved=False), high=True, bad={'collateral':-.1})
        rows[key] = capped, replay
        extra = r.ext.summarize([(a[:2], b[:2] if b else None) for a, b in rows.values()])
        z = r.summarize(rows, p, extra)
        self.assertEqual((z['replay_over'], z['financial']['collateral']), (1, 1))
        r.check_final(z, p, extra)
        f = r.financial([signed(3, {'strict':-.2, 'collateral':-.1}), signed(2, {'wealth':-.1})])
        self.assertTrue(f['both'] and f['other_evidence'])
        self.assertTrue(r.financial([signed(3, {'strict':-.2}), signed(2)])['neither'])

    def test_public_contract_and_parent_identity(self):
        rows, p, e = study()
        z = r.summarize(rows, p, e)
        public = [dict(groups={name:x for name in r.RULES}) for x in (p, e)]
        output = dict(id=581, sha256_lf={}, groups={name:z for name in r.RULES})
        with patch.object(r, 'check_hashes'), patch.object(r, 'comparisons', return_value=public):
            r.portable(output)
            e['combined']['accepted'] -= 1
            with self.assertRaises(ValueError):
                r.portable(output)
        p['market']['early_clock'] = dict(months=6, price_up_output_down=888)
        with self.assertRaises(ValueError):
            r.public_group(p, e)

    def test_full_public_shapes_and_aggregate_bounds(self):
        scored, terms = market_fixture()
        flags = {d:i < 6 for i, d in enumerate(r.w.src.DAYS)}
        with patch.object(r.report.market.timing, 'private_flags', return_value=flags):
            market = r.report.market.summarize(r.ROOT.parent/'example', 1, 'free', scored, terms)
        stock = r.report.relabel(r.report.flows.summary(*stock_fixture()))
        p = dict(market=market, stock=stock, audit=dict(accepted=176, failed=0))
        e = dict(original=dict(accepted=176, numerical=0, other_checks=0))
        r.public_group(p, e)
        market['early_clock']['arms']['575']['price_up_output_down'] = 7
        with self.assertRaises(ValueError):
            r.public_group(p, e)
        market['early_clock']['arms']['575']['price_up_output_down'] = 0
        stock['diagnostics'] = {}
        with self.assertRaises(ValueError):
            r.public_group(p, e)
