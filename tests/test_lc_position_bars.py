"""Portable timing and coverage checks, plus an optional read-only local replay."""
import io
import sys
import unittest
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import position_bars as pb
from scripts.lc_evidence.record import read, require, rows


class ObservationTests(unittest.TestCase):
    def test_signed_updates_and_zero_trades(self):
        payload = ','.join(pb.TAPE_FIELDS)+'\n'
        for t, vol, change in [('14:59:59', 8, 8), ('15:00:00', 2, -1), ('15:01:10', 0, -3)]:
            payload += f'lc2502,2025-02-14 {t},10,{vol},0,{change},9,11,1,1\n'
        with patch.object(Path, 'open', return_value=io.BytesIO(payload.encode())):
            s = pb.snapshots(Path('test.csv'), 'LC2502', '2025-02-14')['2025-02-14']
        self.assertEqual((s.n, s.vol, s.delta, s.late_vol, s.late_delta), (3, 10, 4, 0, -3))
        self.assertEqual((s.zero_events, s.last_active, s.last_change), (1, '15:00:00', '15:01:10'))
        for bad in ('-2', '1.5', 'nan', 'inf'):
            with self.assertRaises(ValueError):
                pb.lots(bad)

    def test_bar_grid(self):
        self.assertEqual(len(pb.BAR_TIMES), 45)
        content = ','.join(pb.BAR_FIELDS)+'\n'+''.join(
            f'lc2502,2025-02-14 {t},1,1,1,1,1,1,-1\n' for t in pb.BAR_TIMES)
        with patch.object(Path, 'open', return_value=io.StringIO(content)):
            a = pb.bars(Path('test.csv'), 'LC2502', '2025-02-14')['2025-02-14']
        self.assertEqual((a.n, a.vol, a.delta), (45, 45, -45))
        with patch.object(Path, 'open', return_value=io.StringIO(content.replace('15:00:', '14:55:'))):
            with self.assertRaises(ValueError):
                pb.bars(Path('test.csv'), 'LC2502', '2025-02-14')

    def test_no_daily_reset_or_filling(self):
        sym = 'LC2502'
        tape = {'d1': pb.Session(n=1, vol=15, delta=12),
                'd2': pb.Session(n=1, vol=0, delta=-8, late_delta=-8),
                'd3': pb.Session(n=1, vol=5, delta=-1)}
        bar = {'d1': tape['d1'], 'd3': tape['d3']}
        daily = {(sym, 'd1'): (11, 15), (sym, 'd3'): (3, 5)}
        x = list(pb.history(sym, list(tape), daily, tape, bar))
        self.assertEqual([r['tick_total'] for r in x], [12, 4, 3])
        self.assertEqual([r['bar_total'] for r in x], [12, None, 11])
        self.assertIsNone(x[1]['oi'])
        self.assertFalse(any(r['matched'] for r in x))
        tape['d2'].delta = tape['d2'].late_delta = 0
        daily[sym, 'd3'] = 11, 5
        x = list(pb.history(sym, list(tape), daily, tape, bar))
        self.assertTrue(x[-1]['joint'])
        with self.assertRaises(ValueError):
            list(pb.history(sym, ['d1', 'd3'], daily, tape, bar))

    def test_release(self):
        v = pb.validate(read(pb.OUT))
        self.assertEqual((v['coverage']['tick_rows'], v['coverage']['bar_rows']), (42442168, 221805))
        self.assertEqual(v['coverage']['bar_tick_difference'], 0)
        self.assertEqual(v['coverage']['all_days']['cells'], 4936)
        self.assertEqual(v['coverage']['all_days']['daily'], 4929)
        self.assertEqual(v['supported'], dict(next_supported=15, all_supported=15, next_ten=15, all_ten=14,
                                              next_no_late=11, all_no_late=8))
        self.assertEqual(v['exceptions'], [dict(contract='LC2504', date='2024-09-02', lead=7, session=1)])
        self.assertEqual(v['incomplete_full'], ['2024-09'])
        self.assertEqual((v['max_abs_lot_gap'], v['max_abs_volume_gap']), (1, 1))
        self.assertEqual(v['control'], dict(missing_days=6, silent=6, late_reduction=6,
                                            missing_tenth=2, still_open=4, final_zero=15))
        t = v['windows']['strip']['tenth']
        self.assertEqual((t['joint'], t['early_match'], t['odd'], t['final_positive']), (165, 157, 77, 161))
        self.assertEqual((v['odd_months'], v['windows']['next']['tenth']['odd']), (15, 8))
        self.assertEqual(v['windows']['next']['tenth']['late_without_trade'], 4)
        self.assertEqual(v['cutoff_gap_percent'], dict(near_cutoff_gap=5.7768, total_cutoff_gap=.1624))
        bad = deepcopy(v)
        bad['windows']['strip']['tenth']['cross'] -= 1
        with self.assertRaises(ValueError):
            pb.validate(bad)


def verify_local(base, private):
    """Reconstruct the board directly from the signed daily counters and Sina payloads."""
    v = pb.validate(read(pb.OUT))
    require(v == read(private/'audit.json'), 'Private receipt')
    audit = {k: rows(private/k, sha) for k, sha in v['local_sha256'].items()}
    src = audit['sources.csv']
    require(len({(r['contract'], r['frequency']) for r in src}) == 52, 'Registered sources')
    dates, counters, grouped = set(), {}, defaultdict(int)
    for r in audit['history.csv']:
        k, day = r['contract'], r['date']
        require((k, day) not in counters, 'Duplicate')
        dates.add(day)
        grouped[k] += int(r['tick_delta'])
        require(grouped[k] == int(r['tick_total']), 'Daily seed or dropped update')
        counters[k, day] = (grouped[k], int(r['tick_vol']), int(r['late_delta']))
    raw = pb.raw_daily(base/'第一阶段_产业依据与方程检验/研究复核', max(dates))
    missed, close_next, close_board, zero = [], [], [], 0
    quote = {r['month']: r for r in audit['monthly.csv']}
    for m in pb.SAMPLE:
        front = int(m[:4])*12 + int(m[-2:])
        days = sorted(d for d in dates if d.startswith(m))[:10]
        for date in days:
            values = []
            for i in range(12):
                y, t = divmod(front+i-1, 12)
                key = f'LC{y%100:02d}{t+1:02d}', date
                amount, volume, after = counters[key]
                if not i:
                    zero += int(not volume and key not in raw and after < 0)
                    continue
                if raw.get(key) != (amount, volume):
                    missed.append(key)
                values.append((amount, after))
            if date == days[-1]:
                r = quote[m]
                require(date == r['date'] and values[0][0] == int(r['near_lots']) and
                        sum(x for x, _ in values) == int(r['strip_lots']), 'Maturity alignment')
                close_next.append(values[0][1] == 0)
                close_board.append(not any(a for _, a in values))
    require(missed == [('LC2504', '2024-09-02')] and zero == 6, 'Exceptions')
    require(sum(close_next) == 11 and sum(close_board) == 8, 'Cutoff')
    print('Verified raw daily matches, all 15 boards, timing and missing sessions.')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--local':
        verify_local(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
