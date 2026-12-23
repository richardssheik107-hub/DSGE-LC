"""Portable geometry tests and separate authorized audit of G6 and market records."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import market_joint as mj
from scripts.lc_evidence.record import close, read, require, rows


def partial(z):
    a = np.column_stack((np.ones(len(z)), z[:, :2]))
    b = z[:, 2:]
    residuals = b-a@np.linalg.lstsq(a, b, rcond=None)[0]
    return np.corrcoef(residuals.T)[0, 1]


class TestMarketJoint(unittest.TestCase):
    def test_record(self):
        record = mj.validate(read(mj.OUT))
        self.assertEqual(set(record["local_sha256"]), set(mj.TABLES))
        main = record["windows"]["matched"]
        self.assertLess(min(main["observed"]), 0.)
        self.assertGreater(max(main["observed"]), 0.)
        for role in mj.main.ROLES:
            for width in (0, 1, 2):
                self.assertEqual(main["omissions"][role+"/"+str(width)]["above"], 256)
            self.assertLess(record["windows"]["post_label"]["omissions"][role+"/0"]["grid_above"], 256)
        main["omissions"]["reference/0"]["margin"] += .1
        with self.assertRaises(ValueError):
            mj.validate(record)

    def test_partial(self):
        x = np.random.default_rng(111).normal(size=(8, 15, 4))
        expected = [partial(z) for z in x]
        np.testing.assert_allclose(mj.profiles(x)[:, 6], expected, atol=1.e-12)
        x[:, :, 1] = x[:, :, 0]
        with self.assertRaises(ValueError):
            mj.profiles(x)

    def test_off_grid(self):
        rng = np.random.default_rng(301)
        i = np.exp(.03*rng.normal(size=(4, 13)))
        e = .6*np.exp(.02*rng.normal(size=i.shape))
        scale = np.sqrt(i.min(1)*(i+e).max(1))
        n = 9
        vertices, error = mj.surface(dict(inv=i, physical=i+e), n)
        g = vertices.reshape(4, 12, n+1, n+1)
        eps = error.reshape(4, 12, n, n)
        x = rng.normal(size=(4, 12, 4))
        x[:, :, 3] = np.diff(np.log(i))+.01*x[:, :, 3]
        floor, _ = mj.bound(x, vertices, error)
        self.assertGreater(min(floor), 0.)
        r = np.linspace(0., 1., n+1)
        lam = r**1.3
        for a in range(n):
            for b in range(n):
                u, v = rng.uniform(.15, .85, 2)
                share = (1-u)*lam[a]+u*lam[a+1]
                w = (1-v)*r[b]+v*r[b+1]
                const = scale[:, None]*(1/w-1)
                x[:, :, 2] = np.diff(np.log(i+share*e+const))
                interp = ((1-u)*((1-v)*g[:, :, a, b]+v*g[:, :, a, b+1])+
                          u*((1-v)*g[:, :, a+1, b]+v*g[:, :, a+1, b+1]))
                self.assertTrue((abs(interp-x[:, :, 2]/w) <= eps[:, :, a, b]+1.e-12).all())
                self.assertTrue((np.array([partial(z) for z in x]) >= floor-1.e-12).all())

    def test_masks_and_distances(self):
        for w, (a, b) in mj.WINDOWS.items():
            masks = list(mj.omissions(w))
            self.assertEqual(len(masks), 1 if w == "post_label" else 2*(b-a))
            for width, _, keep in masks:
                gap = sorted(set(range(a, b))-set(keep))
                self.assertEqual(len(gap), width)
                if width == 2:
                    self.assertEqual(gap[1], gap[0]+1)
        close(mj.needed(.8, .6), .28)
        close(mj.needed(.5, .7), 0.)


def local(base, folder):
    record = mj.validate(read(folder/"audit.json"))
    if mj.OUT.exists():
        require(record == read(mj.OUT), "Independent archive mismatch")
    calendar, table, bounds, sensitivity = [
        rows(folder/name, record["local_sha256"][name]) for name in mj.TABLES]
    require(len(calendar) == 204 and len(table) == 4*(48+6*256), "Full local observations")
    require(len(bounds) == 85*512 and len(sensitivity) == 85*48, "Full sensitivity grid")
    # Reconstruct every observed clock with log differences and independent least squares.
    observed = {}
    for label in mj.LABELS:
        stock, method, slot = label.lower().split("/")
        cal = [u for u in calendar if u["slot"] == slot]
        require([u["month"] for u in cal] == mj.DATES, "Full dates")
        require([u["contract"] for u in cal] == ["LC"+t[2:].replace("-", "") for t in
                mj.DATES[1:]+["2025-10"]], "No front-contract switch")
        p, cpi, q, i, f = np.log([[float(u[k]) for u in cal] for k in
                                   ("spot", "cpi", "q", stock, method)])
        observed[label] = np.column_stack([np.diff(p-cpi), np.diff(q), np.diff(i), (f-p)[1:]])
    masks = {(w, str(j), start): keep for w in mj.WINDOWS for j, start, keep in mj.omissions(w)}
    for row in sensitivity:
        keep = masks[row["window"], row["width"], row["start"]]
        close(partial(observed[row["clock"]][keep]), float(row["partial"]), 1.e-10)
    previous = mj.main.pc.targets()
    for tag, orig in (("short", "short"), ("matched", "extended")):
        w = record["windows"][tag]
        for j, source in enumerate(("common_last", "monthly")):
            x = np.array(w["primary"][j])
            np.testing.assert_allclose([x[0], x[1], x[2], w["future"], x[3], x[10]/x[7]],
                                       previous[orig][source][[0, 1, 2, 3, 5, 11]], atol=1.e-10, rtol=0.)
    # Complete paths, direct archive read, no call to the production profile routine.
    known = read(mj.wr.OUT)["cases"]
    for role, key in mj.main.ROLES.items():
        raw = rows(base/"夜间推进_20261223"/"双窗实物B"/key/"rows.csv", known[key]["rows"])
        levels = np.full((256, 69, 5), np.nan)
        for r in raw:
            levels[int(r["path"]), int(r["t"])] = [float(r[k]) for k in
                ("spot", "q", "inv", "physical", "forward")]
        require(levels.min() > 0, "No missing or flat-filled rows")
        p, q, i, y, f = levels[:, 52:].transpose(2, 0, 1)
        for view, lam in mj.SHARES.items():
            h = np.log((1-lam)*i+lam*y)
            x = np.stack([np.diff(np.log(p)), np.diff(np.log(q)), np.diff(h),
                          (np.log(f)-np.log(p))[:, 1:]], axis=2)
            for u in table:
                if u["group"] != role+"/"+view:
                    continue
                a, b = mj.WINDOWS[u["window"]]
                z = x[int(u["index"]), a:b]
                expected = [*np.corrcoef(z.T)[np.triu_indices(4, 1)], partial(z), *z.std(0, ddof=1)]
                np.testing.assert_allclose(expected, [float(u[k]) for k in mj.METRICS], atol=2.e-10, rtol=0.)
        # Evaluate a non-grid composition and a positive background at every omitted-date mask.
        c = np.median(i, axis=1)[:, None]
        x[:, :, 2] = np.diff(np.log(.69*i+.31*y+c))
        for u in bounds:
            if u["group"] == role:
                keep = masks[u["window"], u["width"], u["start"]]
                score = partial(x[int(u["path"]), keep])
                require(score+1.e-10 >= float(u["floor"]), "Bound fails away from vertices")
    print("48 observations per mask, two G6 roles, 256 paths each, 85 masks and off-grid checks agree")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--local":
        local(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
