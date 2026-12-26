import unittest

from scripts.lc_evidence import delivery_events as events


class DeliveryEventsTests(unittest.TestCase):
    def synthetic_screen(self):
        dates = events.PLAN['target_months']
        cover = [{'观察月': t, '中国矿到达指定盐厂并有日期': events.NO_PLANT_RECEIPT} for t in dates]
        entry = {'观察月': dates[0], '事件族': 'synthetic', '证据状态': 'planned', '来源键': 'original'}
        ledger = [entry.copy() for _ in range(events.PLAN['counts']['evidence_entries'])]
        return cover, ledger

    def test_portable_scope_keeps_registered_ten_months(self):
        report = events.public_record()
        self.assertEqual(len(report['target_months']), 10)
        self.assertEqual(report['target_months'][0], '2024-08')
        self.assertEqual(report['target_months'][-1], '2025-06')
        self.assertNotIn('2025-04', report['target_months'])
        self.assertTrue(report['authorized_archive_required_for_source_replay'])

    def test_replay_rejects_month_substitution_and_claimed_receipt(self):
        cover, ledger = self.synthetic_screen()
        self.assertEqual(events.verify_rows(cover, ledger, {'original'}), 10)
        new_month = [row.copy() for row in cover]
        new_month[-2]['观察月'] = '2025-04'
        with self.assertRaisesRegex(ValueError, 'Window changed'):
            events.verify_rows(new_month, ledger, {'original'})
        cover[-1]['中国矿到达指定盐厂并有日期'] = 'synthetic receipt'
        with self.assertRaisesRegex(ValueError, 'receipt coverage changed'):
            events.verify_rows(cover, ledger, {'original'})

    def test_unverified_source_cannot_enter_event_registry(self):
        cover, ledger = self.synthetic_screen()
        ledger[0]['来源键'] = 'original,blocked'
        with self.assertRaisesRegex(ValueError, 'Missing or failed source'):
            events.verify_rows(cover, ledger, {'original'})

    def test_paths_do_not_leave_evidence_root(self):
        signed = events.DESIGN.relative_to(events.ROOT).as_posix()
        self.assertEqual(events.local_path(events.ROOT, signed), events.DESIGN)
        for malicious in ('../outside.pdf', r'..\outside.pdf', 'C:/outside.pdf'):
            with self.assertRaises(ValueError):
                events.local_path(events.ROOT, malicious)

    def test_first_output_and_formal_start_are_distinct(self):
        milestones = events.public_record()['production_milestones']
        self.assertEqual(tuple(x['state'] for x in milestones), events.MILESTONES)
        dates = [x['date'] for x in milestones]
        self.assertEqual(dates, sorted(set(dates)))
        self.assertEqual(events.public_record()['causality'], 'not identified')


if __name__ == '__main__':
    unittest.main()

