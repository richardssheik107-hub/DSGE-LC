from contextlib import nullcontext
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch, sentinel

from scripts.lc_evidence import dispatch_warm_release as release


def attempt(pair):
    return dict(pair=pair, route='resolved' if pair in release.group.WARM else 'rechecked',
                passed=True, peak=0., bound=2, strict_min=.5, worker=0.)


def replay(pair):
    worker = dict(nodes=299593, transitions=299592, leaves=8**6,
                  previous=3, retained=1, freed=2, still_below=0, bound=2, added=1,
                  dynamic_min=.1, dynamic_nonpositive=0, leaf_min=0., leaf_breaches=0)
    worker.update(dict.fromkeys(release.ERR, 0.))
    init = dict(nodes=8**6, initial=.1, steps=[.5,1.], active=[4,2,0],
                limit=1.e-11, converged=True, stop='internal')
    return dict(pair=pair, initialization=init, limits=[.02,1.e-11], steps=[1.],
                internal=True, worker=worker)


class WarmReleaseTests(TestCase):
    def setUp(self):
        self.source = dict(files=7, sha256_lf='portable fingerprint')
        attempts = [attempt(pair) for pair in range(8)]
        self.interior = dict(attempts=[a for a in attempts if a['pair'] not in release.group.WARM])
        self.body = dict(id=655, source=self.source, signs_per_pair=2, edges_per_sign=599184,
                         attempts=attempts, passed=8, replay=[replay(k) for k in release.group.WARM],
                         uniform=dict(signs=[[1,0,-1,1]]*3, draws=[0,4,8], changes=[[0.]*4]*2))
        self.root = release.ROOT.parent/'synthetic-warm-release'

    def verify(self, body=None):
        with (patch.object(release, 'read', return_value=deepcopy(self.interior)) as read,
              patch.object(release.group.prior, 'verify') as prior,
              patch.object(release, 'signature', return_value=self.source)):
            result = release.verify(self.body if body is None else body)
        read.assert_called_once_with(release.group.prior.INTERIOR)
        prior.assert_called_once_with(self.interior, interior_only=True)
        return result

    def test_public_projection_requires_every_pair_sign_and_census(self):
        self.assertEqual(self.verify(), release.hash_object(self.body))
        for field, value in (('signs_per_pair',1), ('edges_per_sign',299592), ('passed',7),
                             ('source',dict(files=8,sha256_lf='wrong')),
                             ('attempts',self.body['attempts'][:-1]), ('replay',self.body['replay'][:1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(dict(self.body, **{field:value}))
        swapped = dict(self.body, replay=self.body['replay'][::-1])
        with self.assertRaisesRegex(ValueError,'initialization gates'):
            self.verify(swapped)

    def test_signed_failure_kept_separately_and_never_pooled(self):
        rejected = deepcopy(self.body)
        k = release.group.WARM[0]
        rejected['attempts'][k] = dict(pair=k, route='resolved', passed=False)
        rejected['passed'] = 7
        row = rejected['replay'][0]
        row.update(worker=None, limits=[.02,.001], internal=False)
        with self.assertRaisesRegex(ValueError,'No pooling failed pairs'):
            self.verify(rejected)
        rejected['uniform'] = None
        self.assertEqual(self.verify(rejected), release.hash_object(rejected))
        row['worker'] = dict(replay(k)['worker'], freed=1, still_below=1, leaf_breaches=1,
                             dynamic_min=0.,dynamic_nonpositive=1,leaf_min=-.01,floor_error=.01)
        self.assertEqual(self.verify(rejected), release.hash_object(rejected))
        with self.assertRaisesRegex(ValueError,'Missing signed policy'):
            self.verify(dict(self.body, replay=[dict(self.body['replay'][0],worker=None),self.body['replay'][1]]))

    def test_census_boundary_accounting_and_signed_numeric_gate(self):
        nominal = self.body['replay'][0]
        verdict = self.body['attempts'][nominal['pair']]
        for field, value in (('nodes',299592), ('transitions',299591), ('leaves',8**6-1),
                             ('previous',2), ('added',0), ('leaf_breaches',8**6),
                             ('floor_error',1.e-12), ('dynamic_nonpositive',8**6),
                             ('budget_error',float('inf'))):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'Complete worker census'):
                release.validate(dict(nominal,worker=dict(nominal['worker'],**{field:value})), verdict)
        for field,value in (('dynamic_min',0.), ('face_error',1.01e-8), ('transition_error',1.01e-8)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'Independent worker check'):
                release.validate(dict(nominal,worker=dict(nominal['worker'],**{field:value})), verdict)
        edge = dict(nominal['worker'],face_error=1.e-8,leaf_min=-1.e-8,floor_error=1.e-8)
        release.validate(dict(nominal,worker=edge), verdict)

    def test_census_uses_b_and_checks_warm_trace_and_twin_addresses(self):
        k = release.group.WARM[0]
        folder = self.root/'runs654'/f'pair{k}'
        origin = self.root/'runs636'/f'pair{k}'
        diagnosis = self.root/f'violation637_{k}.json'
        row = self.body['replay'][0]
        old_header = {'pair':k}
        head = dict(initialization=dict(row['initialization'],control_sha='private'),
                    first=dict(limit=.02), offending=2)
        trial = dict(trace=[dict(alpha=0.,limit=.02),dict(alpha=1.,limit=1.e-11)],sha='private')
        twin = [dict(issues=dict(debt_W={'6':dict(rows=[3,47])})) for _ in range(2)]
        files = {origin/'registration.json':old_header, folder/'registration.json':head,
                 folder/'trial.json':trial, diagnosis:dict(results=twin)}
        with (patch.object(release.group.old.run, 'prepare', return_value=(sentinel.t,sentinel.key,None,old_header)) as prepare,
              patch.object(release, 'read', side_effect=files.__getitem__),
              patch.object(release.six, 'load', return_value=(sentinel.x,sentinel.v)) as load,
              patch.object(release.six.d5.model, 'installed', return_value=nullcontext()),
              patch.object(release.run.tp, 'terminal', return_value=nullcontext()),
              patch.object(release.worker, 'audit', return_value=row['worker']) as worker):
            self.assertEqual(release.census(sentinel.base,self.root,k), row)
            prepare.assert_called_once_with(sentinel.base,self.root,k,'B')
            load.assert_called_once_with(folder/'tree.npz','private')
            worker.assert_called_once_with(sentinel.t,sentinel.key,sentinel.x,sentinel.v,[3,47])
            load.reset_mock()
            worker.reset_mock()
            twin[1]['issues']['debt_W']['6']['rows'] = [3,48]
            with self.assertRaisesRegex(ValueError,'Complete old violation addresses'):
                release.census(sentinel.base,self.root,k)
            trial.pop('sha')
            self.assertEqual(release.census(sentinel.base,self.root,k), dict(row,worker=None))
            load.assert_not_called()
            worker.assert_not_called()
            trial['trace'][0]['limit'] += .001
            with self.assertRaisesRegex(ValueError,'No silent continuation'):
                release.census(sentinel.base,self.root,k)

    def test_project_checks_original_rank_zero_and_rejects_partial_private_mean(self):
        projected = {k:v for k,v in self.body.items() if k not in ('source','replay')}
        private_means = [[1.,2.,3.,4.],[4.,3.,2.,1.]]
        original = dict(cases=[dict(means=private_means)])
        original_header = {k:dict(mean=m) for k,m in zip(('four','five'),private_means,strict=True)}
        files = {release.REG:dict(id=655), self.root/'high636.json':original,
                 release.group.prior.INTERIOR:self.interior}
        with (patch.object(release, 'read', side_effect=files.__getitem__),
              patch.object(release, 'signature', return_value=self.source),
              patch.object(release.group.prior, 'verify'),
              patch.object(release.group, 'pool', return_value=(dict(projected),[1.,1.,1.,1.])) as pool,
              patch.object(release.group.old.run, 'prepare', return_value=(None,None,None,original_header)),
              patch.object(release, 'census', side_effect=[*self.body['replay']]*3) as census):
            self.assertEqual(release.project(sentinel.base,self.root), self.body)
            self.assertEqual([c.args[-1] for c in census.call_args_list], list(release.group.WARM))
            pool.return_value = (dict(projected,passed=7,uniform=None),[1.,1.,1.,1.])
            with self.assertRaisesRegex(ValueError,'No partial means'):
                release.project(sentinel.base,self.root)
            original['cases'][0]['means'] = private_means[::-1]
            with self.assertRaisesRegex(ValueError,'rank zero'):
                release.project(sentinel.base,self.root)
