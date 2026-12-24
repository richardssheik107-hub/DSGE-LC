"""Independent vintage, forecast and scoring checks, without policy solves.

python -B -m tests.test_lc_due_news --local ROOT SOURCE OUT
The two archive readers are independent test helpers, not production reducers.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import due_news as dn
from scripts.lc_evidence.record import read, require, rows
from tests import test_lc_joint_comparison as histories
from tests import test_lc_plan_branch_read as branches


CASES = list(product((4,1), ('separate','plus','minus')))
DATES = [21,30,37,46,61,70,77,86,93,102]
EPS = np.array(list(product((-1.,1.),repeat=4)))
SHOCKS = ['z_omega','z_m','z_pj','z_kappa']
NAMES = ['total','unmade_due_change','other_expected_change','innovation']
PAIRS = ['expected_next','remaining_due','rest_next','today','planned']
WEIGHTS = [.5,0.,1.]
KEYS = ['c','client','earmarked','physical','inv','planned','expected_miss','q']


def close(a, b, tol=2.e-12):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)


def public():
    require(dn.OUT.is_file(), 'Published due-work certificate required')
    v = dn.validate(read(dn.OUT))
    plan = v['plan']
    require((plan['t0'],plan['t1'],plan['weights'],plan['zero'])==(20,238,WEIGHTS,1.e-12)
            and v['names']==NAMES and v['pairs']==PAIRS and set(v['local_sha256'])=={'omit.csv'}
            and len(bytes.fromhex(v['local_sha256']['omit.csv']))==32, 'Protocol or omission table')
    groups = read(dn.br.OUT)['groups']
    panel = read(dn.rj.OUT)['cases']
    for (s,l),a,g,f,h in zip(CASES,v['cases'],groups,panel[:6],panel[6:],strict=True):
        record = g['audit']
        require((a['s'],a['label'])==(s,l) and list(record['dates'])==list(map(str,DATES))
                and record['history']=={k:x for k,x in f.items() if k!='market'}
                and record['plan']['shocks']==SHOCKS, 'Time or grid identity')
        close(record['order'],EPS,0.)
        for r,d,n,t in [(f,'first',16,120),(h,'long',32,240)]:
            require(histories.key(r)==('ratio',s,l,d) and (r['paths'],r['points'])==(n,n*t)
                    and all(f[k]==r[k] for k in ['policy','correction','training','metadata','ratio']),
                    'Ratio rule or path design')
        grid, long = a['grid'],a['long']
        require(grid['flags']==sum(x['bad'] for x in record['dates'].values())
                and long['flags']==h['failures'] and long['n']==32*219
                and list(grid['changes'])==SHOCKS, 'Missing flags, dates or shocks')
        for b,d,w in zip(grid['breakdown'],long['breakdown'],WEIGHTS,strict=True):
            require(b['weight']==w==d['weight'], 'Inventory exposure')
            for name in ('pooled','conditional','inherited'):
                close(b[name][3],0.,0.)
            for y in (b['pooled'],b['conditional'],b['inherited'],d['full']):
                require(len(y)==4 and abs(y[0])<=1.+1.e-12, 'Scale or length')
                close(y[0],sum(y[1:]))
            lo, hi = np.array([d['low'],d['high']])
            require(lo.shape==(4,) and np.isfinite([lo,hi]).all() and (lo<=hi).all()
                    and -1.<=lo[0]<=hi[0]<=1., 'Whole-path omissions')
        for r in grid['changes'].values():
            require(set(r)=={'up','down','min','mean','max'} and all(len(x)==5 for x in r.values()),
                    'Signal fields')
            for lo,m,hi,u,d in zip(*(r[k] for k in ('min','mean','max','up','down')),strict=True):
                require(np.isfinite([lo,m,hi]).all() and lo-1.e-14<=m<=hi+1.e-14 and
                        type(u) is int and type(d) is int and 0<=u<=1280-d<=1280 and
                        (u>0)==(hi>1.e-12) and (d>0)==(lo< -1.e-12) and
                        (u==1280)==(lo>1.e-12) and (d==1280)==(hi< -1.e-12), 'Direction counts')
            close(r['mean'][0],r['mean'][1]+r['mean'][2])
    return v,groups,panel


def reserve(z):
    close(z['client'],z['earmarked'])
    booked = z['client']+z['earmarked']
    close(z['physical'],z['inv']+booked)
    return booked


def reconstruct(z, old, two, actual=None):
    """Use two dated orders and subtract surviving advance production, both months."""
    now = (3*old['c']+two)/4
    later = (3*z['c']+old['c'])/4
    u = now-.99*reserve(old)
    v = later-.99*reserve(z)
    close(u,.75*now)
    close(v,.75*later)
    q = z['q']
    expected = z['expected_miss']+z['planned']
    require(min(u.min(),v.min(),(q-u).min(),(expected-v).min())>0.,'Ledger positivity')
    nxt = expected if actual is None else actual
    due = (v-u)/q
    growth = np.stack([nxt/q-1,due,expected/q-1-due,(nxt-expected)/q],axis=-1)
    close(growth[...,0],growth[...,1:].sum(-1))
    levels = np.stack([expected,v,expected-v,q,z['planned']],axis=-1)
    return growth,levels


def inventory(z,old,w):
    a,b = (r['inv']+w*reserve(r) for r in (z,old))
    require(min(a.min(),b.min())>0.,'Positive stock')
    return (a-b)/b


def contributions(x,y,grid=False):
    """Centered sums of products. Keep the pooled denominator in both subgroups."""
    dx = x-x.mean()
    dy = y-y.reshape(-1,4).mean(0)
    scale = np.linalg.norm(dx)*np.linalg.norm(dy[...,0])
    require(scale>0., 'Nondegenerate panel')
    def project(a,b):
        return a.ravel()@b.reshape(-1,4)/scale
    full = project(dx,dy)
    close(full[0],np.corrcoef(x.ravel(),y[...,0].ravel())[0,1])
    if not grid:
        return full
    mx,my = dx.mean(1,keepdims=True),dy.mean(1,keepdims=True)
    between = x.shape[1]*project(mx,my)
    within = project(dx-mx,dy-my)
    close(full,between+within)
    return dict(pooled=full,conditional=within,inherited=between)


def pair_check(levels, previous, eps, reported):
    # Group by the other three signs, independent of the archive's column order.
    for j,name in enumerate(SHOCKS):
        other = np.delete(eps,j,axis=1)
        changes = []
        for signs in product((-1.,1.),repeat=3):
            idx = np.flatnonzero((other==signs).all(1))
            low,high = idx[np.argsort(eps[idx,j])]
            close(eps[[low,high],j],[-1.,1.],0.)
            changes.append((levels[:,high]-levels[:,low])/previous)
        sample = np.vstack(changes)
        require(sample.shape==(1280,5),'Every sign pair')
        close(sample[:,0],sample[:,1]+sample[:,2])
        r = reported[name]
        for k,f in [('mean',np.mean),('min',np.min),('max',np.max)]:
            close(r[k],f(sample,axis=0))
        close(r['up'],(sample>1.e-12).sum(0),0.)
        close(r['down'],(sample< -1.e-12).sum(0),0.)


def grid_check(root,source,r,group,published):
    """Read all archive blocks incl. flags, then all 16 x 16 contemporaneous outcomes."""
    folder = f"s{r['s']}_{r['label']}"
    first = root/'ratio_paths'/folder/'first'
    archive = read(first/'audit.json')
    here = source/folder
    audit = read(here/'audit.json')
    require(audit==group['audit'], 'Branch archive identity')
    history,_ = histories.archive(root,r)
    blocks,flags = [],0
    for t in DATES:
        # inspect() checks all stored residuals, the realized child and the full sign transition.
        z,prev,checks,issues = branches.inspect(first,here,t,archive)
        require(checks==audit['dates'][str(t)],'Date identity')
        for k in KEYS:
            close(prev[k][:,0],history[k][t-1])
        close(history['due'][t],.75*history['c'][t-1]+.25*history['c'][t-2])
        close(z['q'].mean(1),history['planned'][t-1]+history['expected_miss'][t-1])
        flags += len(issues)
        blocks.append(z)
    z = {k:np.concatenate([b[k] for b in blocks]) for k in KEYS}
    t = np.array(DATES)
    old = {k:history[k][t-1].reshape(-1,1) for k in KEYS}
    require(z['q'].shape==(160,16) and published['flags']==flags,'Unfiltered grid')
    y,levels = reconstruct(z,old,history['c'][t-2].reshape(-1,1))
    pair_check(levels,old['q'],EPS,published['changes'])
    for w,row in zip(WEIGHTS,published['breakdown'],strict=True):
        for k,expected in contributions(inventory(z,old,w),y,True).items():
            close(row[k],expected,2.e-11)


def history_check(root,r,published,omissions):
    data,flags = histories.archive(root,r)
    t = np.arange(20,239)
    z = {k:data[k][t] for k in KEYS}
    old = {k:data[k][t-1] for k in KEYS}
    for i in (t,t+1):
        close(data['state'][i,:,19],.75*data['c'][i-1]+.25*data['c'][i-2])
    y,_ = reconstruct(z,old,data['c'][t-2],data['q'][t+1])
    require(y.shape==(219,32,4) and published['flags']==len(flags),'Long path coverage')
    for w,row in zip(WEIGHTS,published['breakdown'],strict=True):
        x = inventory(z,old,w)
        close(row['full'],contributions(x,y),2.e-11)
        deleted = []
        for omit in range(32):
            score = contributions(np.delete(x,omit,axis=1),np.delete(y,omit,axis=1))
            close(score,omissions.pop((r['s'],r['label'],w,omit)),2.e-11)
            deleted.append(score)
        close(row['low'],np.min(deleted,axis=0),2.e-11)
        close(row['high'],np.max(deleted,axis=0),2.e-11)


def local(root,source,out):
    v,groups,panel = public()
    require(v==read(out/'audit.json'),'Local summary')
    table = rows(out/'omit.csv',v['local_sha256']['omit.csv'])
    omissions = {(int(a['s']),a['label'],float(a['weight']),int(a['omit'])):
                 [float(a[k]) for k in NAMES] for a in table}
    require(len(omissions)==len(table)==576,'All path omissions unique')
    for a,g,f,h in zip(v['cases'],groups,panel[:6],panel[6:],strict=True):
        histories.metadata(None,None,root,f)  # The ratio rule uses only ROOT.
        grid_check(root,source,f,g,a['grid'])
        history_check(root,h,a['long'],omissions)
    require(not omissions,'All omissions checked')
    print('6 rules, 15360 grid decisions, 30720 paired contrasts, 42048 long observations, '
          '576 path omissions verified. Uses stored successor residuals, no new policy solves.')


def fixture():
    rng = np.random.default_rng(7723)
    eps = EPS[rng.permutation(16)]
    a,b,c,d = eps.T
    history = np.linspace(-1.,1.,160)[:,None]
    two,prev = 2.+.4*history,1.5-.3*history
    def row(now,past,stock,q,plan,miss):
        half = (.75*now+.25*past)/(.99*8)
        return dict(c=now,inv=stock,physical=stock+2*half,client=half,earmarked=half,
                    q=q,planned=plan,expected_miss=miss)
    old = row(prev,two,1.+.2*history,3.+.5*history,None,None)
    z = row(2.+.2*a-.1*b+.08*history,prev,1.2-.1*history+.03*d,
            3.5+.2*history-.1*b+.04*d*a,4.+.15*history+.3*a+.17*c*b,
            .08-.1*history-.09*d+.03*b)
    return z,old,two,eps


class DueNews(unittest.TestCase):
    def test_public(self):
        public()

    def test_vintages_and_survival(self):
        z,old,two,_ = fixture()
        u,v,e = dn.ledger(z,old)
        close(u,.75*(.75*old['c']+.25*two))
        close(v,.75*(.75*z['c']+.25*old['c']))
        close(e,z['planned']+z['expected_miss'])
        # Wrong vintage, no depreciation, or subtracting all prior reserves twice.
        self.assertRaises(AssertionError,reconstruct,z,old,old['c'])
        bad = dict(z,physical=z['inv']+.25*(.75*z['c']+.25*old['c']))
        self.assertRaises(AssertionError,dn.ledger,bad,old)
        self.assertRaises(ValueError,dn.ledger,dict(z,q=.1*z['q']),old)

    def test_timing_and_scale(self):
        z,old,two,_ = fixture()
        for actual in (None,4.1+.2*z['c']-.1*z['inv']):
            expected,_ = reconstruct(z,old,two,actual)
            close(dn.parts(z,old,actual),expected)
            if actual is None:
                close(expected[...,3],0.,0.)
            else:
                self.assertGreater(np.max(abs(expected[...,3])),.01)
            for w in WEIGHTS:
                x = inventory(z,old,w)
                close(dn.measure(z,old,w),x)
                budget = contributions(x,expected,True)
                close(dn.scores(x,expected),budget['pooled'])
                close(dn.scores(x,expected,True),budget['conditional'])
        self.assertRaises(ValueError,dn.scores,np.ones_like(x),expected)

    def test_sign_pairs(self):
        z,old,two,eps = fixture()
        _,levels = reconstruct(z,old,two)
        reported = dn.signals(z,old,eps)
        pair_check(levels,old['q'],eps,reported)
        self.assertEqual(reported['z_pj']['up'][1]+reported['z_pj']['down'][1],0)
        self.assertEqual(reported['z_pj']['up'][0],640)
        self.assertEqual(reported['z_pj']['down'][0],640)
        self.assertRaises(AssertionError,pair_check,levels,z['q'][:,:1],eps,reported)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
