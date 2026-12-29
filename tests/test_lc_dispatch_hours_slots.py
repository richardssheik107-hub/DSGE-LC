"""Synthetic physical bounds and portable attestation for #898."""

import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_slots as slots
from scripts.lc_evidence.record import read


def plant():
    return dict(days=(31,30), active=np.ones((8,3)), installed=np.full((8,3),1.25),
                other=np.ones(3), reserved=np.full(3,.5), toll=np.tile([.2,.1,.1],(8,1)),
                batch=np.full(8,.8), q=np.full(8,1.3), free=np.full(8,.3),
                own=np.full((8,3),.3), ore=np.full((8,2),2.),
                w=np.full(8,1/8), h0=np.array(1.3),
                units=dict(invbase=[1.,1.], q=[1.1,1.4], h=[1.18,1.42]))


class HoursSlotsTest(unittest.TestCase):
    def bound(self, info, spec):
        a = slots.lp(info,0,spec)
        b = slots.project(info,0,spec)
        if a["d"] is None:
            self.assertIsNone(b["d"])
        else:
            self.assertAlmostEqual(a["d"],b["d"],places=7)
            self.assertLessEqual(max(a["primal"],a["dual"],a["gap"]),slots.TOL)
        return a["d"]

    def bounds(self, info, mode="common_plan", supply="enabled_book", clock="monthly"):
        return self.bound(info,slots.specification(info,0,mode,supply,clock))

    def test_toll_limit_is_a_finite_physical_cap(self):
        self.assertAlmostEqual(self.bounds(plant()),.6)
        self.assertAlmostEqual(self.bounds(plant(),supply="installed_book"),.68)

    def test_common_loss_cannot_take_the_realization_only_toll_cap(self):
        p = plant()
        p["toll"][1,0] = .45
        self.assertAlmostEqual(self.bounds(p,mode="actual_only"),.6)
        self.assertAlmostEqual(self.bounds(p,mode="common_actual"),.1)
        self.assertAlmostEqual(self.bounds(p),.1)

    def test_calendar_caps_only_enabled_and_respects_installed(self):
        p = plant()
        self.assertAlmostEqual(self.bounds(p,clock="calendar_slots"),1-.4*30/31)
        self.assertAlmostEqual(self.bounds(p,supply="installed_book",clock="calendar_slots"),.68)
        p["installed"][:] = 1.
        self.assertAlmostEqual(self.bounds(p,clock="calendar_slots"),.6)

    def test_release_flexibility_preserves_contract_floor(self):
        p = plant()
        p["free"][:] = 0.
        p["units"]["q"] = [1.0,1.1]
        self.assertIsNone(self.bounds(p,mode="actual_only",supply="installed_ore_free"))
        self.assertAlmostEqual(self.bounds(p,mode="actual_only",supply="installed_batch"),.68)
        p["batch"][:] = 1.2
        self.assertIsNone(self.bounds(p,mode="actual_only",supply="installed_batch"))

    def test_realization_and_plan_share_one_observed_base(self):
        p = plant()
        cap = np.tile([1.,0.,0.],(8,1))
        p["units"] = dict(invbase=[.8,1.2],q=[1.18,1.22],h=[.88,.92])
        spec = [cap,np.ones_like(cap),np.ones(8),np.zeros_like(cap),np.ones(8),None,"reported"]
        # A shared inverse base cannot convert 1.0 to both survey ratios.
        self.assertIsNone(self.bound(p,spec))
        spec[-1] = None
        self.assertEqual(self.bound(p,spec),0.)

    def test_only_true_aggregate_survives_portable_verification(self):
        body = read(slots.PUBLIC)
        self.assertEqual(slots.verify(body)["checked"],5120)
        item = body["aggregate"]["windows"]["2026-01"]["monthly|enabled_book|common_plan"]
        self.assertEqual(item["physical"],20)
        item["physical"] += 1
        with self.assertRaisesRegex(ValueError,"Aggregate-only"):
            slots.verify(body)


if __name__ == "__main__":
    unittest.main()
