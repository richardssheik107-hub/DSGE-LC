import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import dispatch_titles_release as release


PAIRS = (('S', 'D'), ('A', 'D'), ('A', 'S'), ('A', 'A0'), ('A0', 'D'))
BUILD = (np.arange(22) >= 5) & (np.arange(22) < 16)


def fixture():
    # Endpoints on the original D parent-output scale, before title deductions.
    base = {
        'D': [[10., 8., 6., 4.], [11., 9., 7., 5.]],
        'S': [[10., 8., 6., 4.], [11.5, 9.5, 7., 4.5]],
        'A': [[10., 7., 5.5, 4.], [12., 8., 6.25, 4.5]],
        'A0': [[10., 7., 5.5, 4.], [11., 7., 5.625, 4.25]],
    }
    data, scales, means = {}, {}, {}
    for arm, levels in base.items():
        data[arm], scales[arm] = [], []
        offset = np.array([[2.], [4.]]) if arm in ('A', 'A0') else np.zeros((2, 1))
        means[arm] = np.array(levels) + offset/22
        for month in range(22):
            n = 512 if month == 12 else 64
            endpoint = np.array(levels) + (offset if month == 12 else 0.)
            # Model rows store each arm's own parent scale. Scaling the
            # branch means later would be incorrect for the announced arms.
            scale = np.linspace(0.5, 2., n) if arm in ('A', 'A0') else np.ones(n)
            data[arm].append(np.column_stack((endpoint.ravel()/scale[:, None], np.full(n, 50.))))
            scales[arm].append(scale)
    return data, scales, means


def public_fixture():
    data, scales, means = fixture()
    hits = dict(D=1, S=2, A=3, A0=4)
    score = {arm: {key: dict(n=n, titles={title: dict(
        mean=dict.fromkeys(release.scoring.METRICS, count),
        branch={metric: dict(support=count, mass=count/n) for metric in release.scoring.METRICS})
        for title in release.scoring.TITLES}) for key, n in (('all', 22), ('build', 11))}
        for arm, count in hits.items()}
    effects, build_effects, prior_effects = {}, {}, {}
    for arm, ref in PAIRS:
        key = f'{arm}_minus_{ref}'
        effects[key] = release.delta(data, scales, arm, ref)
        build_effects[key] = release.delta(data, scales, arm, ref, build=BUILD)
        opening, closing = means[arm] - means[ref]
        stock, less_paid, less_client, free = map(float, closing)
        prior_effects[key] = dict(all=dict(mean=dict(stock=stock, held=stock-less_paid,
                                                    client=less_paid-less_client,
                                                    earmarked=less_client-free, free=free,
                                                    prev_move=float(opening[0]-opening[1])/.09375,
                                                    stock_change=stock-float(opening[0]))))
    earlier = {name: dict(same_sign_close=n) for name, n in hits.items()}
    sources = {
        release.REG: dict(id=668),
        release.joint.PUBLIC: dict(baseline=earlier['D'], revised=earlier['S'],
                                   impact=prior_effects['S_minus_D']),
        release.advance.PUBLIC: dict(assessment=earlier['A'], A_minus_D=prior_effects['A_minus_D'],
                                     A_minus_S=prior_effects['A_minus_S']),
        release.revoke.PUBLIC: dict(assessment=earlier['A0'], A0_minus_D=prior_effects['A0_minus_D'],
                                    A_minus_A0=prior_effects['A_minus_A0']),
    }
    body = dict(id=668, source='fixture', columns=list(release.scoring.TITLES), score=score,
                effects=effects, build_effects=build_effects)
    return body, sources


class TitlesReleaseTests(unittest.TestCase):
    def test_delta_scales_each_announced_branch_before_averaging_and_keeps_titles(self):
        data, scales, _ = fixture()
        a = release.delta(data, scales, 'A', 'D')
        np.testing.assert_allclose(a['opening'], np.array([0., -1., -0.5, 0.]) + 2/22)
        np.testing.assert_allclose(a['closing'], np.array([1., -1., -0.75, -0.5]) + 4/22)
        np.testing.assert_allclose(a['change'], np.array([1., 0., -0.25, -0.5]) + 2/22)
        no_option = release.delta(data, scales, 'A', 'A0')
        np.testing.assert_allclose(no_option['opening'], np.zeros(4), atol=1.e-12)
        np.testing.assert_allclose(no_option['closing'], [1., 1., 0.625, 0.25])
        with self.assertRaisesRegex(ValueError, 'Two distinct registered cases'):
            release.delta(data, scales, 'A', 'A')

    def test_build_effects_use_eleven_dates_and_the_same_baseline_parent(self):
        data, scales, _ = fixture()
        effects = release.delta(data, scales, 'A', 'D', build=BUILD)
        np.testing.assert_allclose(effects['opening'], np.array([0., -1., -0.5, 0.]) + 2/11)
        np.testing.assert_allclose(effects['closing'], np.array([1., -1., -0.75, -0.5]) + 4/11)
        np.testing.assert_allclose(effects['change'], np.array([1., 0., -0.25, -0.5]) + 2/11)
        with self.assertRaisesRegex(ValueError, 'Eleven measured accumulation'):
            release.delta(data, scales, 'A', 'D', build=BUILD & (np.arange(22) != 12))

    def test_project_selects_builds_from_unchanged_observations(self):
        data, scales, _ = fixture()
        truth = np.zeros((22, 4))
        truth[BUILD, 2] = 0.1
        truth[0, 2] = release.scoring.EPS/2
        unsigned = dict.fromkeys(release.ARMS)
        with (patch.object(release, 'signature', return_value='fixture'),
              patch.object(release, 'inputs', return_value=(unsigned, scales)),
              patch.object(release.advance.trace, 'load', return_value=(truth, None)),
              patch.object(release, 'gather', return_value=data),
              patch.object(release.scoring, 'score', return_value={}),
              patch.object(release, 'verify'), patch.object(release.advance, 'persist') as persist):
            body = release.project('fixture_base', 'fixture_root')
            persist.assert_called_once_with('fixture_root', 668, data, body)
        self.assertEqual(body['effects']['A_minus_D'], release.delta(data, scales, 'A', 'D'))
        self.assertEqual(body['build_effects']['A_minus_D'], release.delta(data, scales, 'A', 'D', build=BUILD))

    def test_same_opening_and_paid_lots_are_checked_before_averaging(self):
        for arm, ref in (('S', 'D'), ('A', 'A0')):
            for column in (0, 4):
                with self.subTest(arm=arm, column=column):
                    data, scales, _ = fixture()
                    # Offset two branches with opposite sign. The mean still
                    # closes and all four stock buckets still add up.
                    data[arm][12][:2, column] += np.array([0.25, -0.25])/scales[arm][12][:2]
                    with self.assertRaises(AssertionError):
                        release.delta(data, scales, arm, ref, build=BUILD)

    def test_verify_bridges_to_physical_and_held_client_ledgers(self):
        body, sources = public_fixture()
        with (patch.object(release, 'read', side_effect=sources.__getitem__),
              patch.object(release, 'signature', return_value='fixture'),
              patch.object(release.revoke, 'verify') as verify_parent):
            self.assertEqual(release.verify(body), release.advance.hash_object(body))
            verify_parent.assert_called_once_with(sources[release.revoke.PUBLIC])

            # An internally consistent inventory identity can still get the
            # bridge wrong by treating customer stock as paid-awaiting-pickup.
            wrong = deepcopy(body)
            effect = wrong['effects']['A_minus_A0']
            effect['closing'][1], effect['closing'][2] = effect['closing'][2], effect['closing'][1]
            effect['change'] = (np.asarray(effect['closing']) - effect['opening']).tolist()
            with self.assertRaises(AssertionError):
                release.verify(wrong)

            # Dropping the new/old parent-output ratio is a different error.
            wrong = deepcopy(body)
            data, scales, _ = fixture()
            scales['A'] = scales['D']
            wrong['effects']['A_minus_D'] = release.delta(data, scales, 'A', 'D')
            with self.assertRaises(AssertionError):
                release.verify(wrong)

    def test_verify_rejects_build_only_bridge_drift(self):
        body, sources = public_fixture()
        with (patch.object(release, 'read', side_effect=sources.__getitem__),
              patch.object(release, 'signature', return_value='fixture'),
              patch.object(release.revoke, 'verify')):
            wrong = deepcopy(body)
            del wrong['build_effects']
            with self.assertRaisesRegex(ValueError, 'Complete full and build contrasts'):
                release.verify(wrong)

            wrong = deepcopy(body)
            effect = wrong['build_effects']['S_minus_D']
            effect['closing'][0] += 0.25
            effect['change'][0] += 0.25
            with self.assertRaises(AssertionError):
                release.verify(wrong)

            # Every stage remains internally balanced with paid unchanged,
            # but the A/D contrast no longer equals the two paired pieces.
            wrong = deepcopy(body)
            effect = wrong['build_effects']['A_minus_A0']
            for stage in ('closing', 'change'):
                effect[stage] = (np.asarray(effect[stage])+0.25).tolist()
            with self.assertRaises(AssertionError):
                release.verify(wrong)

    def test_verify_keeps_physical_score_and_checks_mass(self):
        body, sources = public_fixture()
        with (patch.object(release, 'read', side_effect=sources.__getitem__),
              patch.object(release, 'signature', return_value='fixture'),
              patch.object(release.revoke, 'verify')):
            wrong = deepcopy(body)
            wrong['score']['A']['all']['titles']['physical']['mean']['joint_close'] += 1
            with self.assertRaisesRegex(ValueError, 'Physical comparison unchanged'):
                release.verify(wrong)
            wrong = deepcopy(body)
            wrong['score']['A0']['build']['titles']['less_paid_client']['branch']['stock_close']['mass'] = 1.
            with self.assertRaisesRegex(ValueError, 'Conditional versus branch hits'):
                release.verify(wrong)


if __name__ == '__main__':
    unittest.main()
