"""#410. Test economic signs and read approved controls without solving or allocating."""
import argparse
from itertools import product
from math import exp, fsum, log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_ore_pricing as price
from scripts.lc_evidence.record import check_hashes, digest, read, require, rows


class Pricing(unittest.TestCase):
    def test_covariance_and_basis(self):
        # Fair forward is 99, mean spot 100, current price 90.
        future = np.tile([90.,110.],8)
        sdf = np.tile([[1.1]*3,[.9]*3],(8,1))
        r,err = price.prices(90.,99.,1.,[-1.,0.,1.],future,sdf)
        self.assertAlmostEqual(r['growth'],10./90.)
        self.assertAlmostEqual(r['basis'],9./90.)
        self.assertAlmostEqual(r['premium'],1./90.)
        self.assertAlmostEqual(r['D_risk'],1./90.)
        self.assertAlmostEqual(r['I_wedge'],0.)
        self.assertLess(max(err.values()),1.e-11)

    def test_short_and_long(self):
        # I would sell more below the short limit, F would buy more.
        future = np.repeat([90.,110.],8)
        sdf = np.repeat([[1.2,1.,.8],[.8,1.,1.2]],8,axis=0)
        args = [100.,100.,1.,[-.5,0.,.5],future,sdf]
        row,_ = price.prices(*args,size=.5)
        self.assertAlmostEqual(row['I_risk'],.02)
        self.assertAlmostEqual(row['I_wedge'],-.02)
        self.assertAlmostEqual(row['F_wedge'],.02)
        self.assertEqual(row['I_active'],-1)
        self.assertEqual(row['F_active'],1)
        with self.assertRaises(ValueError):
            price.prices(*args)
        for h in ([.5,0.,-.5],[-.4,0.,.4],[-.5,.1,.5],[-.6,0.,.6]):
            with self.assertRaises(ValueError):
                price.prices(*args[:3],h,future,sdf,size=.5)

    def test_distinct_mean_and_zero_reference(self):
        future = np.full(16,2.)
        x,_ = price.prices(2.,2.,.9,[0.,0.,0.],future,np.full((16,3),.9))
        self.assertAlmostEqual(x['premium'],0.)
        y = np.array([-.05,.03,.001])
        s = price.paired(y,np.zeros(3),y)
        self.assertEqual(s['wins'],3)
        np.testing.assert_allclose(s['relative'],[1.,0.])
        with self.assertRaises(ValueError):
            price.paired(np.zeros(3),y,y)

    def test_portable(self):
        r = read(price.OUT)
        check_hashes(r,price.FILES)
        cases = [(g['index'],g['pair']) for g in r['runs']]
        self.assertEqual(r['missing'],[list(k) for k in price.CASES if k not in cases])
        self.assertEqual(r['roots']*16,r['branches'])
        self.assertEqual(r['clock']['same'],1)
        self.assertEqual(r['clock']['lag_earlier'],14)
        self.assertEqual(r['clock']['current_earlier'],0)
        self.assertEqual(r['clock']['before'],0)
        for g in r['runs']:
            for k,v in g['errors'].items():
                self.assertLessEqual(v,1.e-12 if k in ('transfer','clearing') else 1.e-8)
            self.assertEqual(all(b['n']==14 for b in g['results']), g['comparison'] is not None)
            if g['comparison'] is not None:
                for u in g['results']:
                    model = u['model']
                    self.assertAlmostEqual(model['growth']['mean'],
                                           model['premium']['mean']+model['basis']['mean'])
                    self.assertGreater(model['min_room'],0.)
                    for actor in model['owners'].values():
                        self.assertAlmostEqual(actor['valuation_gap']['mean']+
                                               actor['covariance_component']['mean'],model['premium']['mean'])
        first = price.overview(r)[3]
        self.assertEqual((first['approved'],first['complete_pairs'],first['views']),(168,6,48))
        self.assertEqual(first['near']['short']['I'],84)
        self.assertEqual(first['below_one'],0)


def local(study,folder):
    """From v[0:2], with 8 economic children and independent consumption-ratio arithmetic."""
    archive = study/'实据校核_20261225/两矿成本A'
    public = read(price.OUT)
    info = read(folder/'audit.json')
    check_hashes(info,price.FILES)
    require(all(r in public['runs'] for r in info['runs']),'Uncertified replay')
    keys = info['local_sha256']
    tables = {k:rows(folder/k,d) for k,d in keys.items()}
    calendar = tables['calendar.csv']
    roots,children = tables['roots.csv'],tables['branches.csv']
    require(len(children)==16*len(roots)==info['branches'],'Local node count')
    stamp = read(folder/'edition.json')['version']
    label = {r['month']:r['early']=='1' for r in calendar}
    panel = price.src.baseline.news.replay.data.panel(study)[3:]
    require([x['month'] for x in panel]==list(label),'Monthly dates')
    models = {}
    worst = 0.
    for i,r in enumerate(roots):
        index,name,t = int(r['index']),r['design'],r['month']
        if index not in models:
            original = price.scenario(study,stamp,index)
            models[index] = original.m
        m = models[index]
        path = archive/f'c{index}'/name/f'm{price.src.TIMES.index(t):02}'
        # First successful full dose is either the direct solution or the
        # final scheduled continuation. Do not replace a rejected direct root.
        step = 0 if read(path/'s0/audit.json')['numeric'] else 4
        a = path/f's{step}'
        require(digest(a/'solution.npz')==read(a/'audit.json')['artifact'],'Original archive')
        with np.load(a/'solution.npz',allow_pickle=False) as file:
            v,sons = file['v0'][0],file['v1']
        levels = m.positive_anchor[:11]*np.exp(v[:11])
        p,f,b = levels[4:7]
        mean = fsum(exp(x[4])*m.positive_anchor[4] for x in sons)/8.
        values = [p,f,b,mean,(mean-f)/p,(mean-p)/p,f/p-1.]
        stored = [float(r[k]) for k in ('spot','future','bond','expected','premium','growth','basis')]
        worst = max(worst,max(abs(a-b) for a,b in zip(values,stored,strict=True)))
        for j,k in enumerate('IDF'):
            pathwise = children[16*i:16*i+16]
            h = [v[24],v[25],-v[24]-v[25]][j]
            weights,discounted = [],[]
            for u,item in enumerate(pathwise):
                q = sons[u//2]
                spot = exp(q[4])*m.positive_anchor[4]
                weight = m.p.beta*exp(m.p.gamma[j+1]*(v[j+8]-q[j+8]))
                weights.append(weight)
                discounted.append(weight*spot)
                worst = max(worst,abs(float(item['price'])-spot),abs(float(item[k+'_sdf'])-weight),
                            abs(float(item[k+'_pay'])-h*(spot-f)))
            result = fsum(discounted)/fsum(weights)
            worst = max(worst,abs(float(r[k+'_valuation'])-result),abs(float(r[k+'_risk'])-(mean-result)/p),
                        abs(float(r[k+'_wedge'])-(result-f)/p),abs(float(r[k+'_sdf'])-fsum(weights)/16))
    for g in info['runs']:
        if g['comparison'] is None:
            continue
        for spot,q in product(('spot','wind'),('close1','settle1')):
            for window in ('all','earlier'):
                check = g['comparison']['marks'][spot+'_'+q][window]
                actual = {r['month']:(r[q]-r[spot])/r[spot] for r in panel if
                          window=='all' or label[r['month']]}
                for side,case in enumerate(g['results']):
                    estimates = {x['month']:float(x['basis']) for x in roots
                                 if x['design']==case['name'] and int(x['index'])==g['index']}
                    ratio = (fsum((estimates[k]-y)**2 for k,y in actual.items())
                             /fsum(y*y for y in actual.values()))**.5
                    worst = max(worst,abs(check['relative'][side]-ratio))
    require(worst<1.e-11,'Direct valuation from archived controls')
    print(stamp,len(roots),'roots',len(children),'branches. Largest discrepancy',worst)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path,nargs=2)
    args,rest = cli.parse_known_args()
    if args.local:
        local(*args.local)
    else:
        unittest.main(argv=[__file__,*rest])
