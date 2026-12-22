"""Consistency across the two independent published readings of each archive."""
import unittest

from scripts.lc_evidence import policy_calendar as pc
from scripts.lc_evidence.record import read


class CalendarEvidence(unittest.TestCase):
    def test_shared_histories(self):
        reference=pc.validate(read(pc.OUT['m']))
        for group in ['p','q']:
            full=pc.sc.validate(read(pc.sc.OUT[group]))
            fixed=pc.validate(read(pc.OUT[group]))
            self.assertEqual(list(full['cases']),list(fixed['cases']))
            self.assertEqual(fixed['market'],reference['market'])
            common=next(iter(reference['cases'].values()))['batches']
            for k,record in full['cases'].items():
                other=fixed['cases'][k]
                for field in ['policy','archive','accepted','metadata','direct']:
                    self.assertEqual(record[field],other[field])
                self.assertEqual(record['local_sha256'],other['local'])
                for tag,item in record['groups'].items():
                    batch=other['batches'][tag]
                    for field in ['requested','passed','failed_rows','after_stop','settlement',
                                  'peak','minimum_slack','resource']:
                        self.assertEqual(item[field],batch[field])
                    if tag!='second' or group=='p':
                        self.assertEqual(batch['shock_hash'],common[tag]['shock_hash'])
                    if not record['accepted']:
                        continue
                    if tag=='impact':
                        self.assertEqual(item['score'],batch['results']['impact'])
                        continue
                    for period in batch['results']['periods'].values():
                        a,b=[period[h]['count'] for h in ('linear','nonlinear')]
                        self.assertEqual((period['flips']-abs(a-b))%2,0)
                        n=period['nonlinear']['n']
                        self.assertEqual(item['score']['cash']['count'],n*67)

    def test_different_plans(self):
        v=read(pc.OUT['q'])
        v['cases']['same_all_equal_1']['batches']['second']['shock_hash']='0'*64
        with self.assertRaises(ValueError):
            pc.validate(v)
