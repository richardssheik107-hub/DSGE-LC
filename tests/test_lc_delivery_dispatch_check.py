import unittest
import numpy as np
from scripts.lc_evidence import delivery_dispatch_check as d


class Cases(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((8,8))
        self.track = np.zeros((64,2))
        self.events = {}
        for key in d.LABELS:
            self.events[key] = dict(lower=self.x-1.,upper=self.x+1.,gap=self.x.copy(),
                                    status=np.full((8,8),'compatible',object),valid=self.x==0)
        self.events.update(actual=self.x,wedge=dict(eligible=self.x==0,signed=self.x-1.,lower_bound=self.x+.9))

    def test_wedge(self):
        self.assertEqual(d.metric(self.events,self.track)['wedge']['direction'],'lower')
        self.events['wedge']['signed'][0,1] = 1.
        self.assertEqual(d.metric(self.events,self.track)['wedge']['direction'],'mixed')
        self.events['wedge']['lower_bound'][0,2] = 0.
        self.assertEqual(d.metric(self.events,self.track)['wedge']['direction'],'unresolved')

    def test_malformed_envelope(self):
        self.events[d.LABELS[2]]['upper'][0,2] = .5
        with self.assertRaises(ValueError):
            d.metric(self.events,self.track)

    def test_no_amputation(self):
        for key in d.LABELS:
            rec = self.events[key]
            rec['gap'][:] = .4
            rec['valid'][0,1] = False
            rec['status'][:] = 'separated'
            rec['status'][0,1] = 'uncertain'
            rec['gap'][0,1] = np.nan
        self.events['wedge']['eligible'][:] = False
        result = d.metric(self.events,self.track)
        self.assertEqual(result['wedge']['direction'],'unresolved')
        self.assertEqual(result[d.LABELS[0]]['status'],'uncertain')
        self.assertEqual(result[d.LABELS[0]]['counts'],dict(uncertain=1,separated=63))
