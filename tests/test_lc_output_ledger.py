"""Rebuild observed physical flows from commitments and stocks without running the policy."""
from copy import deepcopy
import csv
from itertools import islice, product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import output_ledger as ol
from scripts.lc_evidence.record import digest, read, require, rows
from tests import test_lc_joint_comparison as history
from tests import test_lc_plan_branch_read as branches


CASES = list(product((4,1),('separate','plus','minus')))
DATES = np.array([21,30,37,46,61,70,77,86,93,102])
WEIGHTS = [.5,0.,1.]
COLS = ('total due spot advance free rest expected_rest innovation '
        'expected_free expected_spot_advance').split()
KEYS = 'q c inv physical delivered planned expected_stock expected_miss'.split()
EPS = 1.e-12


def near(x,y):
    np.testing.assert_allclose(x,y,atol=2.e-11,rtol=0.,equal_nan=False)


def public(v):
    ol.validate(v)
    p = v['plan']
    require((p['first_t'],p['last_t'],p['zero'])==(20,238,EPS) and
            p['child_dates']==DATES.tolist() and p['weights']==WEIGHTS and v['columns']==COLS
            and set(v['local_sha256'])=={'omit.csv','ledger.csv'},'Ledger inputs')
    for c,k in zip(v['cases'],CASES,strict=True):
        require((c['s'],c['label'])==k,'Policy order')
        for name,n in [('parent',160),('branch',2560),('long',7008)]:
            g = c[name]
            require(g['n']==n and len(g['same'])==len(g['opposite'])==3,'Component counts')
            for panel in g['panels']:
                a = np.array(panel['full'])
                require(np.isfinite(a).all() and abs(a[0])<=1+EPS,'Component scores')
                near(a[0],sum(a[1:5]))
                near(a[0],a[1]+a[6]+a[7])
                near(a[0],a[1]+a[7]+a[8]+a[9])
                if name=='parent':
                    near(a[2]+a[3],a[9])
                if name=='branch':
                    h = panel['continuation']
                    near(sum(h[1:]),h[0])
                if name=='long':
                    require(np.all(np.asarray(panel['high'])>=panel['low']),'Ordered deletions')
        for a,b in zip(c['branch']['panels'],c['parent']['panels'],strict=True):
            # Identical numerators, but conditional and realized growth have different variation.
            branch,parent = np.asarray(a['full']),np.asarray(b['full'])
            near(branch*parent[0],parent*branch[0])
            require(abs(branch[0])<=abs(parent[0])+EPS,'Variance of conditional means')
    return v


class OutputLedger(unittest.TestCase):
    def test_signed_record(self):
        public(read(ol.OUT))

    def test_mutations(self):
        original = read(ol.OUT)
        for key in ('control','dispatch','expectation','calendar','agreement'):
            v = deepcopy(original)
            g = v['cases'][0]
            if key=='control':
                g['long']['panels'][0]['high'][2]=-100.
            if key=='dispatch':
                g['branch']['panels'][1]['full'][2] += .01
            if key=='expectation':
                g['parent']['panels'][1]['full'][9] += .1
            if key=='calendar':
                v['plan']['child_dates'][0] -= 1
            if key=='agreement':
                g['long']['same'][1] = 8000
            with self.subTest(key=key),self.assertRaises((AssertionError,ValueError)):
                public(v)

    def test_survival_and_no_double_count(self):
        # Constant free stocks require a positive replacement flow.
        a = np.array([[2.,2.]])
        made = a*.2
        advance = a*.1
        stock = a*.5
        z = dict(inv=stock,physical=stock+advance,client=advance/2,earmarked=advance/2,
                 q=a,delivered=a-.01*stock)
        d,e,f = ol.flows(z,stock,made)
        near(d,a-made-advance-.01*stock)
        near(e,advance)
        near(f,.01*stock)
        with self.assertRaises(AssertionError):
            ol.flows(dict(z,delivered=a),stock,made)
        with self.assertRaises(ValueError):
            ol.score(np.ones((2,2)),np.ones((2,2,10)))


def covariance(stock,data):
    flat = data.reshape(-1,data.shape[-1])
    cov = np.cov(np.column_stack([stock.ravel(),flat]),rowvar=False,ddof=1)
    return cov[0,1:]/np.sqrt(cov[0,0]*cov[1,1])


def signed(a):
    return np.where(abs(a)<=EPS,0,np.sign(a))


def check_panel(report,stock,values,flags):
    require(values.shape[:2]==flags.shape and report['flags']==np.count_nonzero(flags),'All flags')
    signs = signed(values[...,2:5])*signed(values[...,5:6])
    near(report['same'],(signs>0).sum((0,1)))
    near(report['opposite'],(signs<0).sum((0,1)))
    for r,x in zip(report['panels'],stock,strict=True):
        actual = covariance(x,values)
        near(np.sum(actual[1:5]),actual[0])
        near(r['full'],actual)
        near(r['same'],signed(actual[2:5])*signed(actual[5]))
        require(abs(actual[0])<=1+EPS,'Total correlation')


def check_table(table,case,mode,stock,values,flags):
    n,m = flags.shape
    group = list(islice(table,n*m))
    require(len(group)==n*m and all((int(r['s']),r['label'],r['mode'])==(*case,mode)
                                    for r in group),'Ordered table')
    p,t = np.indices((n,m))
    if mode=='branch':
        times,paths,child = DATES[p//16]-1,p%16,t.astype(str)
    else:
        times,paths,child = t+20,p,np.full(p.shape,'')
    for key,expected in [('t',times),('path',paths),('child',child),('flagged',flags)]:
        require([r[key] for r in group]==expected.astype(str).ravel().tolist(),'Calendar '+key)
    for key,x in zip(('half','free_change','full'),stock,strict=True):
        near([float(r[key]) for r in group],x.ravel())
    near([[float(r[k]) for k in COLS] for r in group],values.reshape(-1,len(COLS)))


def stocks(now,old):
    def series(z,w):
        return z['inv']+w*(z['physical']-z['inv'])
    return [(series(now,w)-series(old,w))/series(old,w) for w in WEIGHTS]


def physical(old,now,nxt):
    # Current and next maturing orders, minus surviving stocks that were made in advance.
    u = now['due']-.99*(old['physical']-old['inv'])
    v = .75*now['c']+.25*old['c']-.99*(now['physical']-now['inv'])
    q = now['q']
    early = .25*(.75*now['c']+.25*old['c'])/.99
    later = .25*(.75*nxt['c']+.25*now['c'])/.99
    dispatch = nxt['q']+.99*now['inv']-nxt['physical']-v
    near(early,now['physical']-now['inv'])
    near(later,nxt['physical']-nxt['inv'])
    near(nxt['delivered']-later-dispatch,np.broadcast_to(v,later.shape))
    if 'ds' in nxt:
        near(dispatch,nxt['ds'])
    cost = now['q']-u-early-now['ds']
    change = (nxt['q']-v-later-dispatch-cost)/q
    expected = now['planned']+now['expected_miss']
    mobilized = now['inv']+now['expected_stock']-.99*now['inv']
    vec = [nxt['q']/q-1.,(v-u)/q,(dispatch-now['ds'])/q,(later-early)/q,
           change,((nxt['q']-v)-(q-u))/q,((expected-v)-(q-u))/q,(nxt['q']-expected)/q,
           (mobilized-cost)/q,((expected-v-mobilized)-(now['ds']+early))/q]
    return np.stack(np.broadcast_arrays(*vec),axis=-1)



def grid(root,source,table,case,record,ref,signature):
    z,_ = history.archive(root,ref)
    here = f's{case[0]}_{case[1]}'
    origin = root/'ratio_paths'/here/'first'
    source = source/here
    archive = read(origin/'audit.json')
    require(read(source/'audit.json')==signature['audit'],'Original branches')
    blocks = []
    for day in DATES.tolist():
        branch,prev,_,_ = branches.inspect(origin,source,day,archive)
        for k in KEYS:
            near(prev[k][:,0],z[k][day-1])
        blocks.append(branch)
    child = {k:np.concatenate([r[k] for r in blocks]) for k in KEYS+['peak','floor','settlement']}
    def group(data,t):
        return {k:data[k][t].reshape(160,1) for k in KEYS+['due','ds','passed']}
    old,now = [group(z,DATES-j) for j in (2,1)]
    a = physical(old,now,child)
    s = stocks(now,old)
    bad = ((child['peak']>1.e-8)|(child['settlement']>1.e-12)|(child['floor']<=0)|~now['passed'])
    repeated = [np.repeat(x,16,axis=1) for x in s]
    check_table(table,case,'branch',repeated,a,bad)
    check_panel(record['branch'],repeated,a,bad)
    check_panel(record['parent'],s,a.mean(1,keepdims=True),bad.any(1,keepdims=True))
    near(a[...,5].mean(1),a[:,0,6])
    near(a[...,4].mean(1),a[:,0,8])
    # Same grid as 272. Free-stock expected movement is stored, grandchild dispatch is not.
    q = child['q']
    g = (child['planned']+child['expected_miss'])/q-1.
    u = .75*(.75*now['c']+.25*old['c'])
    v = .75*(.75*child['c']+.25*now['c'])
    due = (v-u)/q
    free = (child['expected_stock']-.99*(child['inv']-now['inv']))/q
    cont = np.stack([g,due,free,g-due-free],axis=-1)
    for x,b in zip(stocks(child,now),record['branch']['panels'],strict=True):
        near(covariance(x,cont),b['continuation'])


def long_path(root,table,omits,case,record,ref):
    z,issues = history.archive(root,ref)
    require(record['history_flags']==len(issues),'Full failure census')
    idx = np.arange(20,239)
    old,now,nxt = [{k:z[k][idx+j].T for k in KEYS+['due','ds','passed']} for j in (-1,0,1)]
    a = physical(old,now,nxt)
    s = stocks(now,old)
    bad = ~(old['passed']&now['passed']&nxt['passed'])
    check_table(table,case,'long',s,a,bad)
    check_panel(record,s,a,bad)
    for b,x,w in zip(record['panels'],s,WEIGHTS,strict=True):
        cuts = [covariance(np.delete(x,k,0),np.delete(a,k,0)) for k in range(32)]
        for i,result in enumerate(cuts):
            near(result,omits.pop((*case,w,i)))
        near(np.min(cuts,0),b['low'])
        near(np.max(cuts,0),b['high'])


def local(root,source,out):
    v = public(read(ol.OUT))
    require(read(out/'audit.json')==v,'Signed summary')
    panel = read(ol.dn.rj.OUT)['cases']
    groups = read(ol.dn.br.OUT)['groups']
    omits = rows(out/'omit.csv',v['local_sha256']['omit.csv'])
    cuts = {(int(r['s']),r['label'],float(r['weight']),int(r['omit'])):[float(r[k]) for k in COLS]
            for r in omits}
    require(len(cuts)==len(omits)==576 and digest(out/'ledger.csv')==v['local_sha256']['ledger.csv'],
            'Signed comparisons')
    with (out/'ledger.csv').open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        for i,(case,rec) in enumerate(zip(CASES,v['cases'],strict=True)):
            grid(root,source,reader,case,rec,panel[i],groups[i])
            long_path(root,reader,cuts,case,rec['long'],panel[i+6])
            print('Verified',*case,flush=True)
        require(next(reader,None) is None and not cuts,'No extra cases')
    print('Verified 960 parents, 15,360 child rows, 42,048 long pairs and 576 path deletions.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
