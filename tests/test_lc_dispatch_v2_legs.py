"""#818. Synthetic same-date contracts and independent tenor cross-checks."""
from datetime import date
from math import log
import unittest

from scripts.lc_evidence import dispatch_v2_legs as legs


def sample(first=11):
    month = '2024-12'
    calendar = {month:[f'{month}-{k:02d}' for k in range(1,10)]+[f'{month}-{first:02d}']}
    for m in ('2025-01', '2025-02'):
        calendar[m] = [f'{m}-{k:02d}' for k in range(1,11)]
    day = calendar[month][-1]
    raw = {}
    tape = dict(month=month, rank='10', day=day, spot='96')
    check = dict(active=True, settle_range=True,
                 terms=[(date(2025,k,10)-date.fromisoformat(day)).days for k in (1,2)])
    for k, code, close, settle in ((1,'LC2501',100,106),(2,'LC2502',110,99)):
        raw[code] = {day:dict(o=102, h=112, l=94, c=close, v=61, p=34, s=settle)}
        tape.update({key+str(k):str(v) for key,v in dict(code=code, close=close, settle=settle,
                                                       vol=61, interest=34, in_range=1).items()})
    for key, x, y in (('close',100,110), ('settle',106,99)):
        check[key] = legs.tenor.tenor(96, x, y, *check['terms'])
    return month, tape, check, calendar, raw


class TestTwoLegs(unittest.TestCase):
    def test_spreads_on_all_three_clocks(self):
        for day, left, bracket in ((10,31,False), (11,30,True), (12,29,True)):
            args = sample(day)
            mapping, record = legs._pair(*args)
            self.assertEqual(record['terms'][0], left)
            self.assertEqual([z['code'] for z in record['legs']], ['LC2501','LC2502'])
            self.assertEqual(mapping, dict(close=log(110/100), settle=log(99/106), bracket=bracket))

    def test_exact_day_uses_independently_observed_far_quote(self):
        args = sample()
        _, tape, check, _, raw = args
        self.assertEqual(check['close']['low'], check['close']['high'])
        self.assertTrue(check['close']['exact'])
        raw['LC2502'][tape['day']]['c'] = 95
        with self.assertRaises(ValueError):
            legs._pair(*args)
        tape['close2'] = '95'
        result, _ = legs._pair(*args)
        self.assertEqual(result['close'], log(95/100))
        del raw['LC2502'][tape['day']]
        with self.assertRaises(ValueError):
            legs._pair(*args)

    def test_calendar_and_contract_rejections(self):
        for field in ('code1', 'code2', 'rank', 'day', 'term', 'expiry', 'group', 'exact'):
            args = sample()
            _, tape, check, calendar, _ = args
            if field == 'term':
                check['terms'][1] += 1
            elif field == 'expiry':
                calendar['2025-02'].pop()
            elif field == 'group':
                check['settle']['group'] = 'spot_bridge'
            elif field == 'exact':
                check['close']['exact'] = False
            else:
                tape[field] = 'wrong'
            with self.subTest(field=field), self.assertRaises(ValueError):
                legs._pair(*args)

    def test_ineligible_or_inconsistent_quotes(self):
        for k, code in ((1,'LC2501'),(2,'LC2502')):
            for rawkey, tape_key, val in (('v','vol',0), ('p','interest',0), ('s','settle',113)):
                args = sample()
                _, tape, _, _, raw = args
                raw[code][tape['day']][rawkey] = val
                tape[tape_key+str(k)] = str(val)
                if rawkey == 's':
                    tape['in_range'+str(k)] = '0'
                with self.subTest(k=k,key=rawkey), self.assertRaises(ValueError):
                    legs._pair(*args)
        for field in ('near','target','low','high'):
            args = sample(12)
            args[2]['settle'][field] += .001
            with self.subTest(field=field), self.assertRaises(ValueError):
                legs._pair(*args)


if __name__ == '__main__':
    unittest.main()
