"""Independent covariance, minimax and date-mask checks for the four paired panels."""
import csv
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import panel_choice as p
from scripts.lc_evidence.record import digest, read, require, rows


def series(z, n, stock):
    """No call to the production metric functions."""
    a = z[:, 52:53+n]
    def x(k):
        return a[:,:,p.wr.fo.pc.KEYS.index(k)]
    price, quantity, inventory = [np.diff(np.log(x(k)),axis=1) for k in ("spot","q",stock)]
    basis = np.log(x("forward")[:,1:]/x("spot")[:,1:])
    route = np.diff(np.log(x("q_mica")/x("q_sc")),axis=1)
    following = np.diff(np.log(z[:,53:54+n,0]),axis=1)
    previous = np.diff(np.log(z[:,51:52+n,0]),axis=1)
    return np.stack([price,quantity,inventory,basis,following,previous,route],axis=1)


def stats(seq):
    sd = np.std(seq,axis=2,ddof=1)
    indices = ([0,0,0,4,5,1,0,1],[1,2,3,3,1,2,6,6])
    corr = [np.corrcoef(row)[indices] for row in seq]
    return np.column_stack([corr,sd[:,[1,2,6,3]]/sd[:,[0]],sd[:,0]])


class TestPanel(unittest.TestCase):
    def test_saved(self):
        v = p.validate(read(p.OUT))
        for key,case in v["cases"].items():
            for w,r in case["route_basis"].items():
                with self.subTest(key=key,w=w):
                    self.assertEqual(r["primary"]["under"],256)
                    self.assertGreater(min(g["matched_lower"] for g in r["sensitivity"].values()),2.)
            self.assertEqual(case["switches"]["route_size"],0)

    def test_sample(self):
        levels = np.exp(np.random.default_rng(517).normal(size=(6,69,13)))
        for window,n in [("short",11),("extended",15)]:
            for scope in ("inv","physical"):
                actual,_ = p.profiles(levels,window,scope)
                expected = stats(series(levels,n,scope))
                np.testing.assert_allclose(actual,expected,atol=2.e-13,rtol=0.)
                same = p.paired(actual,actual,actual.mean(0))
                self.assertEqual(same["all_a"],len(levels))
                self.assertEqual(sum(same["a"])+sum(same["b"]),0)

    def test_common_multiple(self):
        tgt = np.ones(13)
        v = np.ones((3,13))
        v[:,8] = [4.,4.,.25]
        v[:,10] = [.25,2.,.5]
        # Endpoints 4 and 1/4 need a fourfold tolerance. Ratios on one
        # side of unity must be compared to the reference SD as well.
        np.testing.assert_allclose(p.scale_interval(v,tgt,[8,10]),[4.,2.,2.])
        self.assertEqual([len(list(p.omit(i))) for i in [11,15]], [22,30])


def local(base):
    """Read every simulation and compare the matched-mask ratios independently."""
    archive = read(p.OUT)
    temp = base/"夜间推进_20261223"
    ctl = read(p.wr.OUT)
    br = p.qa.bridge
    prices,b,physical = br.load(base,base/"排产时点_20261220/库存口径/正式",
                                br.tp.validate(read(br.tp.OUT)))
    cov = rows(temp/"合约终值_D/contracts.csv",read(p.ep.ct.OUT)["local_sha256"]["contracts.csv"])
    panel = {}
    for key,case in archive["cases"].items():
        pf = temp/"双窗实物B"/key/"rows.csv"
        require(digest(pf)==ctl["cases"][key]["rows"],"Unchanged archive")
        z = np.full((256,69,13),np.nan)
        with pf.open(encoding="utf-8-sig",newline="") as f:
            for row in csv.DictReader(f):
                z[int(row["path"]),int(row["t"])] = [float(row[k]) for k in p.wr.fo.pc.KEYS]
        require(np.isfinite(z).all() and np.min(z)>0.,"Global path coverage")
        for w,n in (("short",11),("extended",15)):
            data_r = physical[1,:n]
            data_b = b[5:5+n].T
            real = [r for r in cov if "2024-06"<=r["start"][:7]<=("2025-04" if n==11 else "2025-08")]
            cash = [np.log(float(r["settle10"]))-np.log(float(r["spot10"])) for r in real]
            quotes = np.vstack([data_b,cash])
            g = series(z,n,"physical")
            rb = case["route_basis"][w]
            for label,drops in [("all",[[]]),("single",[[j] for j in range(n)]),
                                ("adjacent",[[j,j+1] for j in range(n-1)])]:
                gap=[]
                for drop in drops:
                    def ratio(r,b):
                        return np.std(np.delete(r,drop,axis=-1),axis=-1)/np.std(np.delete(b,drop,axis=-1),axis=-1)
                    empirical = ratio(data_r,quotes)
                    model = ratio(g[:,6],g[:,3])
                    gap.append(min(empirical)/max(model))
                    if not drop:
                        np.testing.assert_allclose(np.percentile(model,[0,50,100]),rb["primary"]["simulation"])
                np.testing.assert_allclose(min(gap),rb["sensitivity"][label]["matched_lower"],rtol=1.e-10)
            for scope in ("physical","inv"):
                sample = stats(series(z,n,scope))
                for source,stock in (("monthly",physical[3,:n]),("common_last",physical[2,:n])):
                    v = np.diff(prices[:,-1])
                    obs = np.array([[v[5:5+n],physical[0,:n],stock,data_b[9],v[6:6+n],v[4:4+n],data_r]])
                    target = stats(obs)[0]
                    np.testing.assert_allclose(target,archive["targets"][w][source],atol=2.e-11)
                    error = abs(sample-target)
                    error[:,8:] = abs(np.log(sample[:,8:])-np.log(target[8:]))
                    panel[key,w,scope,source] = error
                    rec=case["results"][w][scope]["survey"][source]
                    np.testing.assert_allclose(error.mean(0),rec["mae"],atol=2.e-11)
    for pair,groups in archive["pairs"].items():
        i,j=map(int,pair.split("_"))
        for w,by in groups.items():
            for scope,block in by.items():
                for source,r in block.items():
                    a,b = [panel[p.RULES[k],w,scope,source] for k in [i,j]]
                    np.testing.assert_equal(((a-b)<-1.e-12).sum(0),r["a"])
                    np.testing.assert_equal(((a-b)>1.e-12).sum(0),r["b"])
                    require(sum(np.all(a<=b+1.e-12,axis=1))==r["all_a"] and
                            sum(np.all(b<=a+1.e-12,axis=1))==r["all_b"],"Paired dominance")
    print("Four independent panel reconstructions and all paired errors agree.")


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--local":
        local(Path(sys.argv[2]))
    else:
        unittest.main()
