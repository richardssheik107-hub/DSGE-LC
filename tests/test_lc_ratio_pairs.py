"""Compare both numerical representations without using the comparison's window functions."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import ratio_pairs as rp
from scripts.lc_evidence.record import digest,read,require,rows


def public(horizon):
    v = rp.validate(read(rp.certificate(horizon)))
    require(v['horizon']==horizon,'Certificate')
    if horizon=='short':
        short = rp.jc.validate(read(rp.jc.certificate('ratio')),rp.jc.groups('ratio'))
        origin = read(rp.VERIFY/'lc_evidence_rule_coverage_20261225.json')['original']
        for result in v['cases']:
            pair = next(r for r in short['cases'] if r['design']==result['key'])
            require(all(pair[k]==w for k,w in result['ratio'].items()) and
                    result['peak'][1]==pair['peak'] and result['failed'][1]==pair['failures'] and
                    result['flagged'][1]==pair['market']['bad'],'Ratio sample')
            if result['key']=='first':
                require(all(origin[k]==w for k,w in result['ordinary'].items()) and
                        result['peak'][0]==origin['peak'] and result['failed'][0]==origin['failures'],'Original')
            else:
                prev = read(rp.ext.OUT)['cases'][0]
                require(prev['source']==result['ordinary']['archive'] and
                        prev['periods']['full']['peak']==result['peak'][0],'Earlier archive')
    return v


def windows(z,starts):
    a = []
    stock = (z['physical']+z['inv'])/2
    for start in starts:
        w = slice(start,start+16)
        for i in range(len(z['q'])):
            p,q,k = [np.diff(np.log(r[i,w])) for r in (z['spot'],z['q'],stock)]
            b = np.log(z['forward'][i,w]/z['spot'][i,w])[1:]
            mat = np.stack([p,q,np.ones(15)]).T
            left = np.eye(15)-mat@np.linalg.pinv(mat)
            a.append([np.corrcoef(x,y)[0,1] for x,y in
                      ((p,q),(p,k),(left@k,left@b),(k[:-1],q[1:]))])
    return np.array(a)


def levels(home,meta,original=False):
    require(digest(home/'audit.json')==meta['archive'],'Archive')
    v = read(home/'audit.json')
    keys = rp.PLAN['fields']
    if original:
        data = rows(home/'paths.csv',v['local_sha256']['paths.csv'])
        return {k:np.array([float(r[k]) for r in data]).reshape(120,16).T for k in keys+['sign']}
    blocks = []
    for block in v['blocks']:
        path = home/('t%d.npz'%block['time'])
        require(digest(path)==block['sha'],'Block')
        with np.load(path,allow_pickle=False) as a:
            blocks.append({k:a[k] for k in keys+['sign']})
    return {k:np.vstack([t[k] for t in blocks]).T for k in blocks[0]}


def local(old,root,out,horizon):
    v = public(horizon)
    require(v==read(out/'audit.json'),'Public summary')
    merged = rows(out/'window_differences.csv',v['local_sha256']['window_differences.csv'])
    for r in v['cases']:
        key = r['key']
        orig = key=='reference'
        home = old.parent/'延长对照A'/'4' if orig else root/'paths'/'s4_separate'/key
        z = levels(home,r['ordinary'],orig)
        y = levels(root/'ratio_paths'/'s4_separate'/key,r['ratio'])
        np.testing.assert_array_equal(z['sign'],y['sign'])
        np.testing.assert_array_equal(r['max_level'],[abs(z[k]-y[k]).max() for k in rp.PLAN['fields']])
        start = [20,36,60,76,92]+([116,132,148,164,180,196,212] if horizon=='long' else [])
        a,b = windows(z,start),windows(y,start)
        rows0 = [m for m in merged if m['key']==key]
        require([int(q['i']) for q in rows0]==list(range(len(a))),'Window order')
        np.testing.assert_allclose(b-a,[[float(q[f]) for f in rp.PLAN['metrics']] for q in rows0],
                                   rtol=0.,atol=2.e-11)
        np.testing.assert_allclose(abs(b-a).max(0),r['max_window'],rtol=0.,atol=2.e-11)
        print(key,len(rows0),'paired windows checked')


class PairAudit(unittest.TestCase):
    def test_common_model(self):
        v = public('short')
        for k in ('ordinary','ratio'):
            self.assertEqual(len({r[k]['correction'] for r in v['cases']}),1)
        self.assertEqual(v['cases'][0]['failed'][0],18)

    def test_offsets(self):
        a = np.random.default_rng(268).normal(size=(2,16,4))
        p,q,i,b = np.exp(a.T.transpose(0,2,1))
        r = windows(dict(spot=p,q=q,inv=i,physical=i,forward=b*p),[0])
        self.assertAlmostEqual(r[1,3],np.corrcoef(np.diff(a[1,:,2])[:-1],np.diff(a[1,:,1])[1:])[0,1])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:5]),sys.argv[5])
    else:
        unittest.main()
