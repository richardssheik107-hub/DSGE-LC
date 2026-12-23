"""Separate deterministic geometry, origin, full-tape and authorized raw-row checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import matched_windows as mw
from scripts.lc_evidence.record import read, require, rows


def direct(z):
    """Least-squares calculation on one sequence, no production QR helper."""
    p, q, i, y, f = z.T
    controls = np.column_stack((np.ones(len(p)-1), np.diff(np.log(p)), np.diff(np.log(q))))
    variables = np.column_stack((np.diff(np.log(i)), np.diff(np.log((i+y)/2)), np.diff(np.log(y)),
                                 np.diff(np.log(.27*i+.73*y+i.mean())), np.log(f[1:])-np.log(p[1:])))
    r = variables-controls@np.linalg.lstsq(controls, variables, rcond=None)[0]
    unit = r/np.linalg.norm(r, axis=0)
    return unit[:, :-1].T@unit[:, -1]


class TestMatchedWindows(unittest.TestCase):
    def test_origins(self):
        self.assertEqual(mw.origins(69), [4, 20, 36, 52])
        for t, n in ((69, 4), (96, 5), (120, 7)):
            used = [j for start in mw.origins(t) for j in range(start, start+16)]
            self.assertEqual(len(set(used)), 16*n)
            self.assertLess(max(used), t)

    def test_independent_profiles(self):
        rng = np.random.default_rng(2174)
        z = np.exp(.01*rng.normal(size=(5, 37, 5)))
        z[:, :, 3] += z[:, :, 2]
        x, full = mw.evaluate(dict(zip(mw.FIELDS, z.transpose(2, 0, 1))))
        self.assertEqual(x.shape, (5, 22, 5))
        for k, series in enumerate(z):
            np.testing.assert_allclose(full[k], direct(series)[:3], atol=1.e-11, rtol=0.)
            for j in range(22):
                d = direct(series[j:j+16])
                np.testing.assert_allclose(x[k, j, :3], d[:3], atol=1.e-11, rtol=0.)
                self.assertLessEqual(x[k, j, 3], min(d)+1.e-10)

    def test_episodes_do_not_count_as_paths(self):
        x = np.array([[-.6, -.1, .2, .4], [.8, .8, .8, .8]])
        q = mw.count(x, [-.1, .2])
        self.assertEqual((q["inside"], q["fraction"], q["paths"]), (2, .25, 1))

    def test_report(self):
        v = mw.validate(read(mw.OUT))
        for role, details in v["exploratory"].items():
            self.assertEqual(details["within_qb"], 0)
            self.assertEqual({r["path"] for r in details["cases"]}, {213})
            self.assertEqual([r["start"] for r in details["cases"] if r["constant"] == -1],
                             [5, 6, 7, 8])
            self.assertGreater(v["cases"][role]["panel"]["rolling"]["views"]["free"]["inside"], 0)
        d = v["cases"]["reference"]["panel"]["disjoint"]
        self.assertEqual(d["windows"], 4)
        d["views"]["half"]["above"] -= 1
        with self.assertRaises(ValueError):
            mw.validate(v)


def local(base, out):
    v = mw.validate(read(out/"audit.json"))
    if mw.OUT.exists():
        require(v == read(mw.OUT), "Different public summary")
    data, paths = [rows(out/name, v["local_sha256"][name]) for name in mw.TABLES]
    night = base/"夜间推进_20261223"
    x = mw.mj.observations(base, night)[0][:, :15]
    actual = [np.corrcoef(row[:, 1], row[:, 3])[0, 1] for row in x]
    size = 0
    for role, key in mw.main.ROLES.items():
        old, fresh = mw.main.fw.inputs()[key]
        for group, summary in v["cases"][role].items():
            if group == "panel":
                directory = "双窗实物B"
                sha = read(mw.wr.OUT)["cases"][key]["rows"]
            else:
                directory, ref = ("投影扩展", fresh) if group == "fresh" else ("原料投影冻结", old)
                sha = ref["local"]["rows.csv"]
            levels = np.full((summary["paths"], summary["length"], 5), np.nan)
            for r in rows(night/directory/key/"rows.csv", sha):
                if r.get("tag", "panel") == group:
                    levels[int(r["path"]), int(r["t"])] = [float(r[k]) for k in
                                                          ["spot", "q", "inv", "physical", "forward"]]
            require(levels.min() > 0, "No missing archived levels")
            if group == "panel":
                check = v["exploratory"][role]
                np.testing.assert_allclose(check["qb_range"], [min(actual), max(actual)], atol=1.e-11)
                for u in check["cases"]:
                    j = u["start"]
                    p, q, i, y, f = levels[u["path"], j:j+16].T
                    qb = np.corrcoef(np.diff(np.log(q)), np.log(f[1:]/p[1:]))[0, 1]
                    np.testing.assert_allclose(qb, u["qb"], rtol=0., atol=1.e-11)
            def match(r):
                return r["role"] == role and r["group"] == group
            by_key = {(int(r["path"]), int(r["start"])): r for r in data if match(r)}
            whole = {int(r["path"]): r for r in paths if match(r)}
            per_path = []
            for k, z in enumerate(levels):
                np.testing.assert_allclose([float(whole[k][view]) for view in mw.VIEWS], direct(z)[:3],
                                           atol=1.e-10, rtol=0.)
                primaries = []
                for start in range(len(z)-15):
                    u = by_key[k, start]
                    d = direct(z[start:start+16])
                    require(max(abs(float(u[view])-d[i]) for i, view in enumerate(mw.VIEWS)) < 1.e-10
                            and float(u["floor"]) <= min(d)+1.e-10, "Wrong statistic or bound")
                    require((u["primary"] == "True") == (start % 16 == 4), "Origin mask")
                    if start % 16 == 4:
                        primaries.append(d[:3])
                    size += 1
                per_path.append(primaries)
            x = np.array(per_path)
            a, b = v["envelope"]
            inside = (a <= x) & (x <= b)
            for i, view in enumerate(mw.VIEWS):
                q = summary["disjoint"]["views"][view]
                require(q["inside"] == inside[:, :, i].sum() and
                        q["paths"] == inside[:, :, i].any(1).sum(), "Frequency mismatch")
    require(size == len(data) and len(paths) == 656, "Every realization")
    print(f"Independent least squares on {size} overlapping origins and {len(paths)} whole histories agrees")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--local":
        local(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
