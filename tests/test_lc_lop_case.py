"""Evidence for an annual service envelope, with the site's own production definitions."""
import unittest
from calendar import monthrange
from datetime import date

from scripts.lc_evidence import lop_case as case


class TestProject(unittest.TestCase):
    def test_whole_year(self):
        self.assertAlmostEqual(sum(case.yearly('2024-01',2024,0,(),True)),1.)
        self.assertEqual(case.yearly('2025-01',2024,0,(),True),[0.]*12)
        self.assertAlmostEqual(sum(case.yearly('2024-02',2024,0,(),True)),335/366)

    def test_vintage(self):
        p=case.Parameters()
        _,data=case.study()
        for row in data['capacity.csv']:
            first=date.fromisoformat(row['first']+'-01')
            for yr,key in [(2024,'capacity24'),(2025,'capacity25_no_new')]:
                counters=0.
                for j in range(row['months_after_start'],40):
                    year,month=divmod(8+j,12)
                    if year+2022!=yr:
                        continue
                    age=(yr-first.year)*12+month+1-first.month
                    power=1
                    for _ in range(age):
                        power *= 1-row['exit_rate']
                    if row['mode']=='synthetic' and age<2:
                        power *= p.ramp_weights[age]
                    weight=monthrange(yr,month+1)[1]/(366 if yr==2024 else 365) if row['days'] else 1/12
                    counters += weight*power*5000
                self.assertAlmostEqual(counters,row[key])

    def test_record(self):
        a=case.validate(case.read(case.OUT))
        self.assertEqual(a['source_difference'],39)
        self.assertEqual(a['start_to_trial'],15)
        self.assertEqual(a['start_to_operation'],18)
        self.assertAlmostEqual(a['other_ratio'],1.1143)
        self.assertAlmostEqual(a['annual_envelope'][0],1.1221)
        self.assertFalse(a['monthly_output_observed'])
