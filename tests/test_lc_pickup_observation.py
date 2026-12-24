"""Independent checks for vintage weights, delayed reports, daily arithmetic and partial correlations."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import pickup_observation as po
from scripts.lc_evidence.record import read, require


def independent(frame):
    """Compute least squares through normal equations; do not use the primary QR projection."""
    y = frame-frame.mean(axis=1, keepdims=True)
    c = y.transpose(0, 2, 1)@y
    sd = np.sqrt(c.diagonal(axis1=1, axis2=2))
    r = c/sd[:, :, None]/sd[:, None, :]
    k = c[:, 2:, 2:]-c[:, 2:, :2]@np.linalg.solve(c[:, :2, :2], c[:, :2, 2:])
    part = k[:, 0, 1]/np.sqrt(k[:, 0, 0]*k[:, 1, 1])
    return np.column_stack([r[:, *np.triu_indices(4, 1)], part, sd/np.sqrt(14)])


class TestPickupObservation(unittest.TestCase):
    def test_windows(self):
        a = np.arange(1600).reshape(16, 100)
        grid = po.windows(a)
        for i in (0, 7, 15):
            for j in (0, 15, 16, 84):
                np.testing.assert_array_equal(grid[i*85+j], a[i, j:j+16])
        self.assertEqual([len(po.selected(t)) for t in po.PLAN["starts"].values()], [32, 48, 1360])

    def test_cohort_ledger(self):
        orders = np.array([[1., 1.4, 1.6, 2., 1.6]])
        x = np.zeros((1, 3, 20))
        x[..., 5] = orders[:, 1:-1]
        x[..., 18] = .2
        due = .75*orders[:, 1:]+.25*orders[:, :-1]
        x[..., 19] = due[:, :-1]
        e = due*.25/.99
        stock = e[:, 1:]+.2
        exits = due[:, :-1]+.5
        z = dict(physical=stock, inv=stock-e[:, 1:], q=stock+exits-.99*(.2+e[:, :-1]))
        d, err = po.ledger(z, x, orders[:, :-2])
        self.assertLess(err, 1.e-12)
        for left, right in ((d["exits"], exits), (d["spot_issue"], .5),
                            (d["new"], .25*.75*orders[:, 2:]/.99),
                            (d["old"], .25*.25*orders[:, 1:-1]/.99)):
            np.testing.assert_allclose(left, right, atol=1.e-12, rtol=0.)
        with self.assertRaises(ValueError):
            po.ledger(z, x, orders[:, :-2]+.01)

    def test_continuous_bound(self):
        g = np.random.default_rng(2026122401)
        x = g.normal(0., .003, (32, 15, 4))
        x[:, :, 3] = x[:, :, 2]+.15*x[:, :, 3]
        stand = np.exp(np.cumsum(np.column_stack((np.zeros(len(x)), x[:, :, 2])), axis=1))
        blocks = [stand]+[stand*g.uniform(.99, 1.01, stand.shape) for _ in range(3)]
        bound, corner = po.certificate(x, blocks)
        self.assertGreater(bound.max(), .2)
        self.assertTrue((bound <= corner+1.e-12).all())
        for w in g.uniform(size=(80, 3)):
            current = sum((a*b for a, b in zip(w, blocks[1:])), start=stand)
            x[:, :, 2] = np.diff(np.log(current))
            self.assertTrue((independent(x)[:, 6]+1.e-10 >= bound).all())

    def test_public(self):
        data = po.validate(read(po.OUT))
        self.assertEqual(sum(d["rolling"]["failure"]["direct"] for d in data["batches"].values()), 15)
        self.assertEqual(sum(d["early_fixed"]["failure"]["direct"] for d in data["batches"].values()), 0)

    def test_calendar(self):
        x = np.random.default_rng(991).normal(size=(12, 15, 4))
        result = po.net_days(x)
        for row, act in zip(x, result):
            length = np.diff(np.log([31,30,31,31,30,31,30,31,31,28,31,30,31,30,31,31]))
            design = np.column_stack([np.ones(15), row[:, :2], length])
            y = row[:, 2:]
            residual = y-design@np.linalg.lstsq(design, y, rcond=None)[0]
            self.assertAlmostEqual(np.corrcoef(residual.T)[0, 1], act, places=12)


def verify(base, out, report):
    """Rebuild profiles using delivery-weighted stock and direct projection, starting from raw lots."""
    path = base/"高库存持续降载_20261223/货权核对A/orders.csv"
    from datetime import date, timedelta
    orders = po.rows(path, po.read(po.ts.OUT)["local_sha256"]["orders.csv"])
    lengths = np.array([(date.fromisoformat(m+"-28").replace(day=28)+timedelta(days=4)).replace(day=1)
                        for m in report["plan"]["months"]])
    n = np.array([(d-timedelta(days=1)).day for d in lengths])
    dt = np.array([(date.fromisoformat(r["accept"])-date.fromisoformat(r["send"])).days for r in orders])
    share = np.array([int(r["tonnes"]) for r in orders], float)
    share /= share.sum()
    require(read(out/"audit.json") == report, "Local and public consistency")
    for k, item in report["batches"].items():
        with np.load(out/(k+".npz"), allow_pickle=False) as d:
            h = sha256()
            for name in sorted(d):
                h.update(name.encode())
                h.update(d[name].tobytes())
            require(h.hexdigest() == report["private"][k], "Local numerical content")
            z = {k: np.stack([d[k][i, j:j+16] for i in range(16) for j in range(85)])
                 for k in ("spot", "forward", "q", "inv", "new", "old", "client", "spot_issue")}
            phys = z["old"]+z["new"]+z["inv"]
            dispatch = 2*z["client"]+z["spot_issue"]
            np.testing.assert_allclose(dispatch[:, 1:], .99*phys[:, :-1]+z["q"][:, 1:]-phys[:, 1:],
                                       atol=2.e-11, rtol=0.)
            cal = np.diff(np.log(n))
            controls = np.stack([np.ones_like(dispatch[:, 1:]), np.diff(np.log(z["spot"])),
                                 np.diff(np.log(z["q"])), np.tile(cal, (len(phys), 1))], axis=-1)
            projection = np.linalg.pinv(controls)
            for name, metric in item["rolling"]["views"].items():
                base_views = {"half": .5*(phys+z["inv"]), "physical": phys,
                              "old_only": z["old"]+z["inv"], "new_only": z["new"]+z["inv"]}
                if name in base_views:
                    stock = base_views[name]
                else:
                    side, mode, kind = name.split("_")
                    days = n if mode == "calendar" else np.full(16, 30)
                    waits = dt if kind == "peer" else np.full(len(dt), 7)
                    # Batch enumeration: dispatch on day j still open if j + wait > month end.
                    share_late = np.array([sum(share@(j+waits > total) for j in range(1, total+1))/total
                                          for total in days])
                    issued = dict(client=z["client"], seller=dispatch-z["client"], all=dispatch)[side]
                    stock = phys+issued*share_late
                x = np.stack([*controls.transpose(2, 0, 1)[1:3], np.diff(np.log(stock)),
                              (np.log(z["forward"])-np.log(z["spot"]))[:, 1:]], axis=-1)
                y = x[:, :, 2:]
                u = y-controls@(projection@y)
                r = (u[:, :, 0]*u[:, :, 1]).sum(1)/np.linalg.norm(u, axis=1).prod(axis=1)
                result = np.column_stack((independent(x), (stock/z["q"]).mean(1), r))
                np.testing.assert_allclose(result, d["profile_"+name], rtol=0., atol=1.e-9)
                for field, origins in report["plan"]["starts"].items():
                    ix = [85*j+t-20 for j in range(16) for t in origins]
                    part = result[ix]
                    rec = item[field]["views"][name]
                    np.testing.assert_allclose(np.median(part, axis=0), rec["median"], rtol=0., atol=1.e-9)
                    dayslo, _, dayshi = report["obs"]["net_days"]
                    same = (part[:, :11] >= report["obs"]["low"]) & (part[:, :11] <= report["obs"]["high"])
                    checks = dict(partial=same[:, 6], net_days=(part[:, 12]>=dayslo) & (part[:, 12]<=dayshi),
                                  negative_pi=part[:, 1]<0., inside_pi=same[:, 1],
                                  negative_pi_scale=(part[:, 1]<0.) & (part[:, 11]>=min(report["obs"]["scale"])),
                                  joint_ib_pi=same[:, [1, 5, 6]].all(1),
                                  all_stock=same[:, [1, 3, 5, 6, 9]].all(1), partial_qb=same[:, [4, 6]].all(1))
                    require(all(int(a.sum()) == rec[key] for key, a in checks.items()), "Window count mismatch")
            for j, days in enumerate([7, 18, 23]):
                direct = ((phys+dispatch*days/n)/z["q"]).mean(1)
                np.testing.assert_allclose(direct, d["ceilings"][:, j], rtol=0., atol=1.e-11)
            for j, target in enumerate(report["obs"]["scale"]):
                req = (target-(phys/z["q"]).mean(1))/(dispatch/z["q"]/n).mean(1)
                np.testing.assert_allclose(req.min(), item["rolling"]["necessary_days"][j], rtol=0., atol=1.e-10)
        print(k, "checked all 16 profiles for 1,360 windows")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--local":
        folder = Path(sys.argv[3])
        verify(Path(sys.argv[2]), folder, po.validate(read(folder/"audit.json")))
    else:
        unittest.main()
