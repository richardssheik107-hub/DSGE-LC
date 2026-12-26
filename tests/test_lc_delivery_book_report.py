"""Portable #480 and #483 tests using synthetic trial receipts."""
from copy import deepcopy
from math import isfinite
from string import hexdigits
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_book_report as report, delivery_tail as tail
from scripts.lc_evidence.record import digest, fingerprints, read, require, write_json

b = report.b


def validate_receipts(r):
    """Stricter structural checks against synthetic and published aggregate receipts."""
    report.validate(r['scope'],r)
    reasons = {'ok','conditions','economic','controls','ValueError','RuntimeWarning',
               'FloatingPointError','ArithmeticError','OverflowError','ZeroDivisionError',
               'LinAlgError','AssertionError'}
    for case in r['cases']:
        rule = r['rules'][case['name']]
        deep = r['rules'][report.tag(case['ix'],case['mode'],5)]
        require(all(rule[k]==deep[k] for k in ('actual_rule','timing_source','origin')),
                'Common inherited seed and position rule')
        ids = [case['index'],*case['local_sha256'].values(),rule['timing_source'],rule['origin'],
               rule['actual_rule'],*rule['receipts']]
        require(all(len(h)==64 and all(c in hexdigits for c in h) for h in ids),'Hexadecimal receipts')
        status, reasons_count = case['status'],case['trials_by_reason']
        require(set(status)<={'accepted','failed','blocked'} and set(reasons_count)<=reasons and
                all(type(n) is int and n>0 for n in [*status.values(),*reasons_count.values()]),
                'Known status and failure totals')
        require(isfinite(case['min_room']) and case['min_room']>0.,'Finite positive economic margin')
        extra = case['scored_branches']-8*status['accepted']
        require(extra in ({0} if r['scope']=='tail' else {0,56,112,168}),'Complete delayed branch blocks')
    return r


class BookReport(unittest.TestCase):
    def test_frozen_calendars_and_two_directions(self):
        self.assertEqual(len(b.DATES),22)
        self.assertNotIn('2025-04',b.DATES)
        self.assertIn('2026-03',b.DATES)
        self.assertEqual(tail.DATES,['2026-07','2026-08','2026-09','2026-10','2026-11'])
        data = {'high':dict(opening=.85),'middle':dict(opening=.75),'low':dict(opening=.65)}
        self.assertEqual(tail.schedule(data,.70),[['middle','high'],['low']])
        seen = []

        def solve(name,cover,sign,prior):
            seen.append((name,round(cover,8),sign,prior))
            return name

        result = tail.replay(data,.70,'original',solve)
        self.assertEqual(seen[0],('base',.70,0,'original'))
        self.assertEqual(seen[-3],('low/start00',.65,0,'base'))
        self.assertEqual(seen[4],('high/start00',.85,0,'middle/start00'))
        self.assertEqual(set(result['low']['keep']),{'0','-1','1'})

    def test_continuation_replay_retains_failed_and_blocked_targets(self):
        tree = SimpleNamespace(ix=1,mode='free',depth=4,names={'test':'fixture'},
                               origin='a'*64,artifact='b'*64)
        data = {'2024-08':dict(opening=.60,layer=0,month='2024-06'),
                '2024-09':dict(opening=.65,layer=0,month='2024-07')}
        replay = []

        def trial(t,path,cover,offset,seed,source):
            failed = cover>=.61 or path.name=='shift-1'
            row = dict(passed=not failed,error='ValueError' if failed else None,
                       trace=[{'limit':1.e-12}],margins=[{'over':0,'nonpositive':0}])
            path.mkdir(parents=True)
            if not failed:
                (path/'solution.npz').write_bytes(path.name.encode('ascii'))
                row.update(artifact=digest(path/'solution.npz'),
                           scan=dict(raw=1.e-12,scaled=1.e-12,initial=0.,branches=9360,minimum=.1,
                                     bad={},failed={}))
            write_json(path/'audit.json',row)
            return row,None if failed else [path.name]

        def load(t,path,cover,offset,source=None,recheck=False):
            replay.append(recheck)
            r = read(path/'audit.json')
            return r,[path.name] if r['passed'] else None

        with TemporaryDirectory() as tmp, patch.object(b,'construct',return_value=(tree,['initial'])), \
             patch.object(b,'inventory_anchor',return_value=.5), patch.object(b,'vintages',return_value=data), \
             patch.object(b,'one',trial), patch.object(b,'read_trial',load), \
             patch.object(report,'collect',return_value=(dict(root_q=1.),[dict(branch=0)])):
            archive = Path(tmp)
            b.run(archive,archive,1,'free',4,False,None)
            path = b.group(archive,1,'free',4)
            original = report.inspect(tree,path,data,'A')
            self.assertTrue(replay and not any(replay))
            replay.clear()
            self.assertEqual(report.inspect(tree,path,data,'B'),original)
            self.assertTrue(replay and all(replay))
            failures,scenarios,branches = original
            self.assertEqual([r['status'] for r in scenarios],
                             ['accepted','accepted','accepted','failed','blocked','blocked'])
            self.assertEqual(scenarios[1]['trial'],'2024-08/shift-1_retry')
            self.assertEqual(len(branches),3)
            self.assertTrue(any(r['reason']=='ValueError' and r['trial']=='2024-08/shift-1' for r in failures))
            write_json(path/'extra'/'audit.json',{'passed':False})
            with self.assertRaisesRegex(ValueError,'untracked'):
                report.inspect(tree,path,data,'B')

    def test_replica_receipt_checks_the_actual_file_and_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = (1,'free',4)
            for v in 'AB':
                loc = b.group(root/v,*key)
                receipt = loc/'audit.json'
                write_json(receipt,{'ok':True})
                write_json(loc/'replica.json',dict(version=v,recheck=v=='B',actual_rule='a'*64,
                           timing_source='b'*64,origin='c'*64,certificate=digest(receipt)))
            self.assertEqual(report.replicas(root/'A',root/'B',key)['actual_rule'],'a'*64)
            with self.assertRaisesRegex(ValueError,'Independent paths'):
                report.replicas(root/'A',root/'A',key)
            b_receipt = b.group(root/'B',*key)/'audit.json'
            b_receipt.write_text('{"ok": false}',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Fresh rebuild'):
                report.replicas(root/'A',root/'B',key)

    def test_portable_certificate_rejects_changed_totals_tolerance_and_sources(self):
        scope = 'tail'
        hashes = fingerprints(report.FILES)
        cases,rules = [],{}
        for ix,mode,d in report.designs():
            key = report.tag(ix,mode,d)
            cases.append(dict(scope=scope,ix=ix,mode=mode,depth=d,name=key,index='a'*64,
                              trials=16,checked=16,no_scan=0,witness_no_scan=0,
                              all_branches=16*16*(8**d-1)//7,over_internal=0,limit=1.e-12,
                              trials_by_reason={'ok':16},max_steps=4,peaks=dict(raw=1.e-12,scaled=1.e-12,
                              initial=1.e-13),min_room=.1,targets=15,status={'accepted':15},
                              solved_by_offset=[5,5,5],distinct=5,scored_branches=120,
                              local_sha256={n:'b'*64 for n in report.NAMES}))
            rules[key] = dict(actual_rule=f'{ix+(4 if mode=="near" else 0):064x}',timing_source='b'*64,
                              origin='c'*64,receipts=['d'*64,'e'*64])
        totals = {k:sum(c[k] for c in cases) for k in
                  ('trials','checked','all_branches','targets','scored_branches')}
        certificate = dict(id=483,scope=scope,sha256_lf=hashes,cases=cases,rules=rules,
                           totals=totals,accepted=120)
        self.assertEqual(validate_receipts(certificate),certificate)
        for key,value in [('scored_branches',121),('checked',15),('limit',2.e-8),
                          ('solved_by_offset',[5,5,4]),('min_room',0.),('name','foreign')]:
            with self.subTest(key=key):
                bad = deepcopy(certificate)
                bad['cases'][0][key] = value
                with self.assertRaises(ValueError):
                    report.validate(scope,bad)
        bad = deepcopy(certificate)
        bad['sha256_lf'].pop(next(iter(hashes)))
        with self.assertRaisesRegex(ValueError,'Portable check'):
            report.validate(scope,bad)
        bad = deepcopy(certificate)
        bad['totals']['targets'] -= 1
        with self.assertRaisesRegex(ValueError,'Coverage'):
            report.validate(scope,bad)

        for key,value in [('index','z'*64),('min_room',float('inf')),
                          ('trials_by_reason',{'ok':16,'unknown':0}),
                          ('status',{'accepted':15,'failed':-1,'blocked':0,'other':1}),
                          ('local_sha256',{k:'z'*64 for k in report.NAMES})]:
            with self.subTest(enhanced=key):
                bad = deepcopy(certificate)
                bad['cases'][0][key] = value
                with self.assertRaises(ValueError):
                    validate_receipts(bad)
        for key in ('timing_source','origin'):
            bad = deepcopy(certificate)
            bad['rules'][bad['cases'][0]['name']][key] = 'f'*64
            with self.assertRaisesRegex(ValueError,'Common inherited'):
                validate_receipts(bad)

    @unittest.skipUnless(b.OUT.is_file() and tail.OUT.is_file(),'#480/#483 public certificates pending')
    def test_published_certificates_when_present(self):
        for scope in ('book','tail'):
            self.assertGreater(validate_receipts(read(report.SOURCES[scope].OUT))['accepted'],0)


if __name__=='__main__':
    unittest.main()
