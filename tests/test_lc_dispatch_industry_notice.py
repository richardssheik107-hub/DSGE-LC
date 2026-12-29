import unittest
from math import log

from scripts.lc_evidence import dispatch_industry_notice as n


def sample():
    amounts = ((100,200),(102,209),(105,218),(110,224))
    return {d:[dict(code=k,close=v,settle=v+1,vol=7,interest=11,in_range=1)
               for k,v in zip(n.CODES,pair)] for d,pair in zip(n.DAYS,amounts)}


class NoticeChecks(unittest.TestCase):
    def test_days(self):
        dates = [f"2025-12-{i:02d}" for i in range(1,10)]+list(n.DAYS[:2])
        dates.extend(f"2026-01-{i:02d}" for i in (5,6,7,8,9,12,13,14,15,16))
        self.assertEqual(n.calendar(dates)["first"],1)
        for other in (dates[1:], dates[:11]+["2026-01-02"]+dates[11:], dates[::-1]):
            with self.assertRaises(ValueError):
                n.calendar(other)

    def test_signed_overlap(self):
        v = n.decompose(sample(),"close")
        self.assertAlmostEqual(v["whole"]["common"],(log(1.10)+log(1.12))/2)
        self.assertAlmostEqual(v["whole"]["shape"],log(224/220))
        z = n.summarize(v)
        self.assertLess(z["shape"]["rest"]["share"],0.)
        for term in n.TERMS:
            shares = {k:x["share"] for k,x in z[term].items()}
            self.assertAlmostEqual(shares["first"]+shares["rest"],shares["post"])
            self.assertAlmostEqual(shares["pre"]+shares["post"],1.)

    def test_zero_denominator(self):
        x = sample()
        x[n.DAYS[3]][1]["close"] = 220
        z = n.summarize(n.decompose(x,"close"))
        self.assertTrue(all(v["share"] is None for v in z["shape"].values()))
        self.assertEqual(z["shape"]["whole"]["direction"],0)
        self.assertEqual(z["shape"]["pre"]["direction"],1)

    def test_bad_intermediate_settlement_only(self):
        x = sample()
        x[n.DAYS[1]][0]["in_range"] = 0
        self.assertTrue(all(n.decompose(x,"close").values()))
        settle = n.decompose(x,"settle")
        self.assertEqual({k for k,v in settle.items() if v}, {"whole","rest"})

    def test_no_replacement(self):
        for field in ("interest","vol","missing"):
            x = sample()
            leg = x[n.DAYS[2]][1]
            if field == "missing":
                for k in leg.keys()-{"code"}:
                    leg[k] = ""
            else:
                leg[field] = 0
            for mark in n.strip.MARKS:
                v = n.decompose(x,mark)
                self.assertEqual({k for k,z in v.items() if z is None},{"first","rest"})

    def test_no_rotation_or_invalid_mark(self):
        for field,value in (("code","LC2604"),("interest",-1),("close",0),
                            ("vol",""),("settle",float("inf"))):
            x = sample()
            x[n.DAYS[0]][0][field] = value
            with self.assertRaises(ValueError):
                n.decompose(x,"close")
        with self.assertRaises(ValueError):
            n.decompose(sample(),"spot")
