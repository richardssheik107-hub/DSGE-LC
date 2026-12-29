import unittest
from scripts.lc_evidence import dispatch_industry_basis as b


class TestSources(unittest.TestCase):
    def test_restricted_inputs(self):
        with self.assertRaises(ValueError):
            b.folder(b.ROOT)
        with self.assertRaises(ValueError):
            b.canonical({'missing':float('nan')})
        self.assertEqual(b.canonical({'a':1,'b':2}),b.canonical({'b':2,'a':1}))

    def test_calendar_and_overlap(self):
        months = tuple(b.official.build())
        self.assertEqual((len(months),months[54],months[-1]),(69,'2024-07','2025-09'))
        overlap = tuple(d for d in months[55:] if d!='2025-04')
        self.assertEqual(tuple(b.bridge.DAYS),overlap)
        self.assertEqual([sum(x[k] for x in b.official.build().values()) for k in ('days','work','spring')],
                         [2100,1435,47])
