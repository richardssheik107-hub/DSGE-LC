"""Audit joint wealth/stock training and archived one-step replays, without solving.

--local ROOT AUGMENTED WEALTH reads the signed R6 long histories, both
candidate designs and the raw condition archives.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import wealth_stock as ws
from scripts.lc_evidence.record import digest, read, require
from tests import test_lc_augmented_stock as control
from tests.test_lc_inventory_reset import near, original

PANELS = dict(transfer=[26,74,122,170,218],extra=[97,209])


def public(v):
    ws.validate(v)
    p = v['plan']
    require(p['scale']==[240,96] and p['dates']==PANELS['extra'] and p['arms']==control.ARMS
            and p['labels']==control.LABELS and p['limits']==dict(cash=1.e-12,residual=1.e-8,
            classification=1.e-10,slack='strictly positive'),'Registered wealth experiment')
    require(len(set(c['file'] for c in v['cases']))==3,'Distinct fits')
    for label,c in zip(control.LABELS,v['cases'],strict=True):
        m = c['metrics']
        require(c['label']==label and c['file']!=c['prior'] and len(bytes.fromhex(c['file']))==32
                and 0<m['rank']<=m['width']==442 and np.isfinite(list(m.values())).all()
                and m['largest']>=m['smallest']>1.e-5*m['largest'],'Frozen projection')
        for key,dates in PANELS.items():
            r = c[key]
            n,peak = map(np.asarray,(r['failed'],r['peak']))
            require(r['count']==32*len(dates) and n.shape==peak.shape==(5,) and n.dtype.kind in 'iu'
                    and np.isfinite(peak).all() and peak.min()>=0 and np.all(n[peak>1.e-8]>0)
                    and np.isfinite([r['cash'],r['floor']]).all() and r['cash']>=0
                    and len(bytes.fromhex(r['file']))==32,'Complete counts and extrema')
            if r['floor']>0 and r['cash']<=1.e-12:
                require(np.array_equal(n>0,peak>1.e-8),'Residual flags')
            else:
                require(n.sum()>0,'Cash or slack failure')
    return v


def expand(rows,anchor):
    out = rows.copy()
    for j in (11,12,13):
        out[:,j] = anchor[j]+(rows[:,j]-anchor[j])*np.sqrt(2.5)
    return out


def design(root,prior,out,case,old):
    label = case['label']
    origin = root/'ratio'/('s4_'+label)
    require(digest(origin/'training.npz')==old['sample'] and digest(origin/'rule.npz')==old['old']
            and digest(prior/'candidate.npz')==case['prior']==old['candidate'] and
            digest(out/'rule.npz')==case['file'],'Training archive hashes')
    def load(path):
        with np.load(path,allow_pickle=False) as f:
            return dict(f)
    z = load(origin/'training.npz')
    first = load(prior/'candidate.npz')
    new = load(out/'rule.npz')
    np.testing.assert_array_equal(new['proj'],load(origin/'rule.npz')['proj'])
    np.testing.assert_array_equal(new['proj'],first['proj'])
    for k,s in dict(proj=(23,16),beta=(442,24),added=(256,27),errors=(256,26),
                    now=(256,23),after=(256,8,23)).items():
        require(new[k].shape==s and np.isfinite(new[k]).all(),'Shape '+k)
    require(not np.array_equal(first['beta'],new['beta']),'Updated coefficients')
    x = z['states'].reshape(96,64,27)
    funded = expand(x[95],x[0,0])
    expected = control.openings(funded)[1:].reshape(256,27)
    np.testing.assert_array_equal(new['added'],expected)
    np.testing.assert_array_equal(first['added'],control.openings(x[51])[1:].reshape(256,27))
    # Estimate the affine coordinate maps from original observations only.
    y = np.tile(z['now'][-64:],(4,1))
    for slot,index in [(10,11),(14,18)]:
        a,b = z['states'][:,index],z['now'][:,slot]
        slope = np.ptp(b)/np.ptp(a)
        near(b,b[0]+slope*(a-a[0]),1.e-10)
        y[:,slot] = b[0]+slope*(expected[:,index]-a[0])
    # Coordinates 11 and 12 include settlement. Compare the matched funding
    # changes only. The exact pre-settlement changes are checked above.
    fixed = np.setdiff1d(np.arange(23),[11,12])
    near(y[:,fixed],new['now'][:,fixed],1.e-10)
    delta = new['now'][128:,11:13]-new['now'][:128,11:13]
    funding = (expected[128:,12:14]-expected[:128,12:14])/.016
    near(delta,funding,1.e-6)
    np.testing.assert_array_equal(new['after'][:,:,:3],np.tile(z['after'][-64:,:,:3],(4,1,1)))
    def pool(k):
        return np.vstack([z[k][512:],first[k],new[k]])
    err = pool('errors')[:,np.r_[0:11,13:26]]
    require(err.shape==(6144,24),'5632 + 256 + 256')
    m = case['metrics']
    near([abs(err).max(),np.sqrt(np.mean(err**2))],[m['before'],m['rms_in']],1.e-17)
    step = control.features(pool('now')@new['proj'])@new['beta']
    near(abs(step).max(),m['estimated_step'],1.e-15)
    extra = set(map(tuple,new['added']))
    require(len(extra)==256 and extra.isdisjoint(map(tuple,np.vstack([z['states'],first['added']]))),
            'Distinct additions')
    return extra


def check(dest,name,report,states):
    path = dest/(name+'.npz')
    require(digest(path)==report['file'],'Replay hash')
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f['state'],states)
        raw,cash,floor,peak = (f[k] for k in ('raw','settlement','floor','peak'))
        cols = f['columns'].tolist()
    require(raw.shape==(5,report['count'],560) and np.isfinite(raw).all()
            and cash.shape==floor.shape==peak.shape==raw.shape[:2] and np.isfinite([cash,floor]).all()
            and sha256('\n'.join(cols).encode()).hexdigest()==original.RAW_SHA,'All raw equations')
    np.testing.assert_array_equal(cash,raw[...,cols.index('settlement')])
    np.testing.assert_array_equal(peak,abs(raw).max(-1))
    np.testing.assert_array_equal(peak.max(1),report['peak'])
    require(floor.min()==report['floor'] and cash.max()==report['cash'],'Global limits')
    failed,counts = control.recount(raw,cash,floor)
    np.testing.assert_array_equal(failed.sum(1),report['failed'])
    print(name,report['failed'],{k:counts[:,i].tolist() for i,k in enumerate(cols) if counts[:,i].any()})


def local(root,prior,out):
    v = public(read(ws.OUT))
    require(v==read(out/'audit.json') and read(prior/'audit.json')==read(ws.aug.OUT),'Signed reports')
    refs = control.transfer.public(read(ws.aug.st.OUT))
    for case,old in zip(v['cases'],read(ws.aug.OUT)['cases'],strict=True):
        label = case['label']
        dest = out/label
        require(read(dest/'audit.json')==case and
                read(dest/'fit.json')=={k:t for k,t in case.items() if k not in PANELS},'Frozen fit')
        additions = design(root,prior/label,dest,case,old)
        history,_ = original.archive(root,refs[label])
        print(label)
        for name,dates in PANELS.items():
            states = control.openings(history['state'][dates].swapaxes(0,1))
            require(additions.isdisjoint(map(tuple,states.reshape(-1,27))),'No validation rows in additions')
            if name=='transfer':
                path = prior/label/'transfer.npz'
                require(digest(path)==old[name]['file'],'Shared panel')
                with np.load(path,allow_pickle=False) as bank:
                    np.testing.assert_array_equal(states,bank['state'])
            check(dest,name,case[name],states)
    print('3 fits, 768 added rows, 3360 replays with 560 conditions each')


class WealthStock(unittest.TestCase):
    def test_public(self):
        public(read(ws.OUT))

    def test_synthetic(self):
        rng = np.random.default_rng(285)
        x = rng.normal(size=(64,27))
        a = rng.normal(size=27)
        before = x.copy()
        np.testing.assert_array_equal(ws.spread(x,a),expand(x,a))
        np.testing.assert_array_equal(x,before)

    def test_mutations(self):
        for k in ('extra','prior','count','peak'):
            v = deepcopy(read(ws.OUT))
            c = v['cases'][0]
            if k=='extra':
                v['plan']['dates'][0] -= 1
            if k=='prior':
                c['file'] = c['prior']
            if k=='count':
                c['transfer']['count'] -= 1
            if k=='peak':
                c['extra']['peak'][2] = -1.
            with self.subTest(k=k),self.assertRaises(ValueError):
                public(v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
