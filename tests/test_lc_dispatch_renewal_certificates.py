from copy import deepcopy
import unittest
from scripts.lc_evidence import dispatch_six_release as six, dispatch_activation as activity
from scripts.lc_evidence import dispatch_row_support as support


class RenewalCertificatesTest(unittest.TestCase):
    def test_signed_diagnostics(self):
        for module,pin in [
            (six,'7d33047aa7c22edecc62f6e02fe00d8760f3a4f893c5b1a7f8048cfe1c260863'),
            (activity,'4805b716ab28be878a884e6c8021fcd9bb71eb9e70c3304f0abe181d3d489fa3'),
            (support,'9e1f2a7ff0482770b2f4c0df41908389474db9f4a1817b359a52fcf5a5c4059a')]:
            obj=module.read(module.PUBLIC)
            self.assertEqual(module.verify(obj),pin)
        for arm,r in obj['summary'].items():
            for depth,value in r.items():
                n=value['n']
                for tag in support.LABELS:
                    self.assertEqual(value['all'][tag]['stages'],[n,0,0])
                for tag in ('lines','joint'):
                    self.assertEqual(value['all'][tag]['stages'],[0,n,0])
            self.assertTrue(r['six']['high_inventory']['positive'])
            self.assertTrue(r['six']['high_inventory']['interior'])
        for arm in activity.read(activity.PUBLIC)['summary'].values():
            for depth in arm.values():
                for group in depth.values():
                    for entry in [group['inventory'],*group['routes'].values()]:
                        self.assertLessEqual(set(entry),{'discount','payoff','covariance','tie'})

    def test_no_omitted_renewal_or_reclassified_equation(self):
        a=deepcopy(six.read(six.PUBLIC))
        a['arms']['identity']['children']['accepted']=7
        b=deepcopy(activity.read(activity.PUBLIC))
        b['summary']['both']['six']['all']['scaled_peak']={'[7]':1}
        c=deepcopy(support.read(support.PUBLIC))
        c['summary']['both']['six']['all']['lines']['stages']=[1,0,0]
        for mod,bad in [(six,a),(activity,b),(support,c)]:
            with self.assertRaises(ValueError):
                mod.verify(bad)
