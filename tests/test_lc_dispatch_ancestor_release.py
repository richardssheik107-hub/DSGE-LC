from unittest import TestCase

from scripts.lc_evidence import dispatch_ancestor_release as check


class InheritedHistory(TestCase):
    def test_address_encoding(self):
        for d in (2,3,4):
            for k in (4,5,6,7):
                for idx in (0,1,789,12345,32767):
                    first,*rest=check.path(k,idx,d)
                    self.assertEqual(k,first)
                    self.assertEqual(6-d,len(rest))
                    address=0
                    for value in rest:
                        self.assertIn(value,range(8))
                        address=8*address+value
                    self.assertEqual(address,idx//8**(d-1))

    def test_nonregistered_ancestor(self):
        for case in ((3,1,3),(4,32768,2),(5,123,5)):
            with self.assertRaises(ValueError):
                check.path(*case)
