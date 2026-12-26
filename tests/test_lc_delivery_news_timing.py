"""Synthetic date, metadata and disclosure checks for #567."""

from datetime import date
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lc_evidence import delivery_news_timing as timing


def sample(announcement_safe):
    show = dict.fromkeys(timing.FIELDS, date(2026, 5, 1))
    show['target_announcement'] = date(2026, 6, 4)
    show['realized_steel'] = show['target_stock'] = date(2026, 7, 3)
    safe = dict(show, target_announcement=announcement_safe)
    return dict(printed=show, safe=safe, d0=date(2026, 5, 10), eve=date(2026, 6, 3),
                score=date(2026, 6, 14), root_tenth=date(2026, 5, 12))


class NewsTimingTests(unittest.TestCase):
    def test_timing_counts_and_private_mask_are_separate(self):
        records = {
            'first-private-month': sample(date(2026, 6, 5)),
            'second-private-month': sample(date(2026, 6, 14)),
            'third-private-month': sample(None),
        }
        with patch.object(timing, 'snapshot', return_value=records):
            study = Path('synthetic-study')
            output = timing.run(study)
            self.assertEqual(timing.private_flags(study), {
                'first-private-month': True, 'second-private-month': False, 'third-private-month': False,
            })
        self.assertEqual(output['complete_fit_before_target_tenth'],
                         dict(before=1, at_or_after=1, label_only=1))
        self.assertEqual(output['conservative_vs_target_tenth']['target_announcement'],
                         dict(before=1, same_day=1, after=0, label_only=1))
        data = json.dumps(output)
        for private in ('private-month', '2026-', 'sha256', 'timestamp'):
            self.assertNotIn(private, data)

    def test_a_late_input_marks_the_full_fit_non_early_even_if_another_is_unknown(self):
        item = sample(None)
        item['safe']['opening_plan'] = date(2026, 6, 16)
        self.assertEqual(timing.fit_status(item), 'at_or_after')
        item['safe']['opening_plan'] = date(2026, 6, 13)
        self.assertEqual(timing.fit_status(item), 'label_only')

    def test_eve_and_target_quote_order_cannot_be_relaxed(self):
        item = sample(date(2026, 6, 5))
        item['eve'] = item['printed']['target_announcement']
        with self.assertRaisesRegex(ValueError, 'strict quote'):
            timing.fit_status(item)

    def test_visible_stamp_is_not_a_conservative_publication_bound(self):
        raw = '<html><body><p>2026-06-04 15:20</p></body></html>'
        self.assertIsNone(timing.archived_day('https://example.invalid/a/26060415/test.html',
                                              '2026-06-04 15:20', raw))
        with self.assertRaisesRegex(ValueError, 'visible stamp'):
            timing.archived_day('https://example.invalid/a/26060415/test.html', '2026-06-05 15:20', raw)

    def test_max_clock_preserves_later_metadata_not_first_publication(self):
        raw = '''<html><head>
        <meta name="publish" content="published at 2026-06-07 13:30:00 from archive">
        <meta name="publish" content="published at 2026-06-08 13:30:00 from archive">
        <script type="application/ld+json">{"dateModified":"2026-06-10T21:30:00-04:00"}</script>
        </head><body><span class="publish-time">2026-06-04 15:20</span></body></html>'''
        self.assertEqual(timing.archived_day('https://example.invalid/a/26060415/test.html',
                                             '2026-06-04 15:20', raw), date(2026, 6, 11))

    def test_disagreeing_editions_refuse_the_aggregate_and_mask(self):
        sample_a = sample(date(2026, 6, 5))
        sample_b = sample(date(2026, 6, 6))
        with patch.object(timing, 'series', side_effect=[{'x': sample_a}, {'x': sample_b}]):
            with self.assertRaisesRegex(ValueError, 'copies agree'):
                timing.snapshot(timing.ROOT.parent / 'no-private-files-needed')


if __name__ == '__main__':
    unittest.main()
