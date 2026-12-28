import json
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch, sentinel

import numpy as np

from scripts.lc_evidence import dispatch_renew_release as release, dispatch_renew_solve as solve


def child_report(**changes):
    return dict(dict(passed=True,warm=True,steps=2,parity=0.,errors=[],maximum=1.e-12,
                     edges=2*599184,terminal_binding=[2,2],changed=.2),**changes)


class RenewReleaseTests(TestCase):
    def setUp(self):
        self.root = release.ROOT.parent/'synthetic670'
        self.summary = dict(stage='root_rejected',signs_passed=0,original_raw=1.e-12,
                            original_scaled=1.e-12,renewed_raw=.02,renewed_scaled=.03,
                            raw_by_row=[0.]*31+[.02],scaled_by_row=[0.]*31+[.03],
                            bounds={name:dict(low=.01,high=.02,stage='excluded')
                                    for name in ('bond','sc','mica','salt','lines','joint')})
        self.body = dict(id=670,source='pin',passed=8,children=[child_report() for _ in range(8)],
                         root=self.summary)

    def verify(self, body):
        with (patch.object(release,'read',return_value={'id':670}),
              patch.object(release,'signature',return_value='pin')):
            return release.verify(body)

    def test_public_summary_checks_eight_children_two_signs_and_all_root_rows(self):
        self.assertEqual(self.verify(json.loads(json.dumps(self.body,allow_nan=False))),release.canonical(self.body))
        for field,value in (('children',self.body['children'][:-1]),('passed',7),('source','other')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,'Eight signed attempts'):
                self.verify(dict(self.body,**{field:value}))
        for field,value,reason in (('passed',1,'Eight signed attempts'),('warm',1,'Eight signed attempts'),
                                   ('edges',599184,'Full two-sign'),('terminal_binding',[2],'Full two-sign'),
                                   ('errors',['ledger'],'Full two-sign'),('maximum',1.,'Full two-sign')):
            changed = deepcopy(self.body)
            changed['children'][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,reason):
                self.verify(changed)
        invalid_bounds = dict(self.summary['bounds'],joint=dict(low=.02,high=.05,stage='excluded'))
        for field,value in (('signs_passed',2),('raw_by_row',[.02]*31),
                            ('renewed_scaled',.01),('bounds',invalid_bounds)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(dict(self.body,root=dict(self.summary,**{field:value})))

    def test_rejects_json_type_substitution_and_unregistered_output_keys(self):
        for field,value in (('steps',2.),('parity',False),('edges',1198368.),('terminal_binding',[True,2]),
                            ('changed',True),('maximum',False),('errors',''),('date','private')):
            changed = deepcopy(self.body)
            changed['children'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(json.loads(json.dumps(changed)))
        with self.assertRaises(ValueError):
            self.verify(dict(self.body,passed=8.))
        with self.assertRaises(ValueError):
            self.verify(dict(self.body,root=dict(self.summary,signs_passed=False)))
        for bounds in (dict(self.summary['bounds'],salt=dict(low=.01,high=.02,stage='compatible')),
                       {k:v for k,v in self.summary['bounds'].items() if k!='mica'}):
            with self.assertRaises(ValueError):
                self.verify(dict(self.body,root=dict(self.summary,bounds=bounds)))

    def test_signed_exception_and_constraint_failure_do_not_renew_root(self):
        failure = dict(passed=False,warm=False,steps=0,parity=0.,error='FloatingPointError')
        reports = [failure,child_report(passed=False,errors=['strict'],maximum=.001),
                   *[child_report() for _ in range(6)]]
        body = dict(self.body,children=reports,passed=6,root=None)
        self.assertEqual(self.verify(body),release.canonical(body))
        with self.assertRaisesRegex(ValueError,'Never select successors'):
            self.verify(dict(body,root=self.summary))
        with self.assertRaisesRegex(ValueError,'No dropped failures'):
            self.verify(dict(body,children=[dict(failure,passed=True),*reports[1:]],passed=7))
        with (patch.object(release,'signature',return_value='pin'),
              patch.object(release,'fingerprints',return_value={}),
              patch.object(release.src,'prepare',return_value=(sentinel.t,sentinel.x,sentinel.v,sentinel.parent)),
              patch.object(release,'check_child',side_effect=[(a,None) for a in reports]) as check,
              patch.object(release,'read',return_value={'id':670}),
              patch.object(release.renewal,'audit') as audit,patch.object(release,'write_json') as write):
            self.assertEqual(release.project(sentinel.base,self.root),body)
        self.assertEqual([c.args[1] for c in check.call_args_list],list(range(8)))
        audit.assert_not_called()
        write.assert_not_called()

    def test_check_child_binds_parent_token_and_local_array_and_inherited_state(self):
        k = 2
        folder,place = self.root/'runs670/child2',self.root/'leaf670/child2'
        x,v = [np.zeros((1,27)),np.ones((8,27))],[None,np.ones((8,32))]
        opening = x[1][k].copy()
        token = dict(child=k,opening_sha='opening',seed_sha='seed')
        parent = dict(children=[None,None,token],source='signed parent')
        first = dict(limit=.01)
        initial = dict(child=token,parent=parent,first=first,sha256_lf={'code':'local'},
                       initializer=str(place/'initial.json'),report=dict(converged=True,parity=0.))
        head = dict(id=670,sha256_lf={'code':'solve'},initial=initial,first=first)
        trial = dict(sha='synthetic',trace=[dict(alpha=0.,**first),dict(alpha=1.,limit=0.)])
        checks = [dict(sign=s,passed=True,limit=0.,branches=599184,failed={},bad={},worker_binding=2)
                  for s in (9,8)]
        audit = dict(passed=True,checks=checks)
        item = dict(source=str(place/'source.json'),array=str(place/'terminal.npy'),report=initial['report'])
        registered = dict(parent=parent,child=token,sha256_lf=initial['sha256_lf'],leaf='a'*64)
        files = {folder/'registration.json':head,folder/'trial.json':trial,place/'initial.json':item,
                 place/'source.json':registered}
        y,w = [opening[None].copy()],[np.full((1,32),1.25)]
        with (patch.object(release,'read',side_effect=files.__getitem__),
              patch.object(release,'fingerprints',return_value={'code':'local'}),
              patch.object(release,'digest',side_effect=str),patch.object(solve.init,'folder',return_value=place),
              patch.object(release.src,'child',return_value=(opening,None,token)),
              patch.object(release.six,'trace'),patch.object(solve,'checkpoints') as checkpoints,
              patch.object(release.six,'signed',return_value=audit),
              patch.object(release.six,'load',return_value=(y,w)) as load):
            def run():
                return release.check_child(self.root,k,x,v,parent,{'code':'solve'})

            report,control = run()
            self.assertEqual(report,child_report(steps=1,changed=.25,maximum=0.))
            np.testing.assert_array_equal(control,w[0][0])
            checkpoints.assert_called_once_with(folder,self.root/'steps670/child2',head)
            for obj,change in ((initial,{'child':dict(token,child=3)}),
                               (initial,{'parent':dict(parent,source='other')}),(item,{'array':'other'}),
                               (head,{'sha256_lf':{'code':'other'}}),(registered,{'parent':{'source':'other'}})):
                with patch.dict(obj,change), self.assertRaisesRegex(ValueError,'Bound inherited state|Same signed parent'):
                    run()
            y[0][0,0] += .01
            with self.assertRaises(AssertionError):
                run()
            load.reset_mock()
            trial.pop('sha')
            trial['error'] = 'FloatingPointError'
            audit.update(passed=False,error='FloatingPointError')
            self.assertEqual(run(),(dict(passed=False,warm=True,steps=1,parity=0.,error='FloatingPointError'),None))
            load.assert_not_called()

    def test_inspect_exception_and_checkpoint_input_are_preserved(self):
        folder,backup = self.root/'runs670/child1',self.root/'steps670/child1'
        point = dict(alpha=0.,limit=.01)
        trace = [point]
        trial = dict(error='FloatingPointError',trace=trace)
        files = {folder/'trial.json':trial,folder/'kernel.json':dict(counts=dict(updates=0,parity_blocks=0)),
                 backup/'step00.json':dict(step=0,sha=str(backup/'step00.npz'),trace=trace,
                                            source=str(folder/'registration.json'))}
        with (patch.object(solve,'read',side_effect=files.__getitem__),patch.object(solve,'digest',side_effect=str),
              patch.object(solve.six,'trace') as check_trace,patch.object(solve.six,'load') as load,
              patch.object(Path,'glob',side_effect=lambda glob:[backup/glob.replace('*','00')])):
            bad = solve.inspect(sentinel.t,folder)
            self.assertFalse(bad['passed'])
            self.assertEqual(bad['error'],'FloatingPointError')
            check_trace.assert_called_once_with(trial)
            load.assert_not_called()
            solve.checkpoints(folder,backup,dict(first=dict(limit=.01)))
            with patch.dict(files[backup/'step00.json'],source='wrong'), self.assertRaisesRegex(ValueError,'Newton input'):
                solve.checkpoints(folder,backup,dict(first=dict(limit=.01)))
