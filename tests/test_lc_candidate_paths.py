"""Check the candidate's archived synthetic paths without evaluating a policy.

--local WEALTH OUT inspects all stored residuals and children. Parent controls
not archived here cannot be reconstructed from the candidate's paths alone.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import candidate_paths as cp
from scripts.lc_evidence.record import digest, read, require
from tests.test_lc_inventory_reset import P, Q, near
from tests.test_lc_joint_comparison import RAW_SHA
from tests.test_lc_wealth_stock import public as wealth_public


# Original s=4 ratio training anchors (before the t=0 innovations).
POSITIONS = {'separate':[-.5318667751146057,.5389935524325311],
             'plus':[-.3685943240312042,.3829529947872479],
             'minus':[-.6330878153368363,.6355608364748021]}
EPS = np.array(list(product((-1.,1.),repeat=4)))*[.0025,.01,.01,.01]


def draws():
    prev = np.random.default_rng(202612250002).integers(16,size=(32,239))
    fresh = np.random.default_rng(202612250287).integers(16,size=(2,240))
    return np.vstack([np.r_[5,prev[21]],fresh])


def public(v):
    cp.validate(v)
    prior = wealth_public(read(cp.ws.OUT))
    p = v['plan']
    require([p[k] for k in ('seed','months','original','fresh','s')]==[202612250287,240,21,2,4]
            and p['labels']==list(POSITIONS) and p['tolerance']==prior['plan']['limits'],
            'One targeted and two new histories per frozen policy')
    require(len({c['file'] for c in v['cases']})==3,'Distinct archives')
    for label,c,r in zip(POSITIONS,v['cases'],prior['cases'],strict=True):
        require(c['label']==label and len(bytes.fromhex(c['file']))==32 and
                c['policy']==r['file']!=r['prior'],'Frozen wealth-augmented rule')
        for count,t,peak,cash,floor in zip(*(c[k] for k in ('failed','first','peak','cash','floor')),
                                           strict=True):
            require(np.isfinite([peak,cash,floor]).all() and 0<=cash<=peak and type(count) is int
                    and ((count==0 and t is None) or
                         (count>0 and type(t) is int and 0<=t<=240-count)),'Path counts and first failure')
    return v


def transitions(d,label):
    tape = draws()
    np.testing.assert_array_equal(d['tape'],tape)
    x,y = d['state'],d['children']
    require(x.shape==(3,240,27) and y.shape==(3,240,16,27),'Full child grid')
    start = [Q,.08502341357078223,.6473406965141713,*([.020640047715405608]*3),
             .02002084628394344,-.05,-.1,-.05,*POSITIONS[label],P,Q,.008836190324682858,
             .08502341357078223,*([.28508822530051714]*3),0.,0.,0.,0.]
    near(x[:,0,4:],np.tile(start,(3,1)),1.e-13)
    near(x[:,0,:4],EPS[tape[:,0]],1.e-14)
    # Check the endogenous address, not just its innovations or a subset of controls.
    actual = y[np.arange(3)[:,None],np.arange(239),tape[:,1:]]
    np.testing.assert_array_equal(actual,x[:,1:])
    # This includes all unselected branches and every last month's children.
    np.testing.assert_array_equal(y[...,4:],np.broadcast_to(y[:,:,:1,4:],(3,240,16,23)))
    impulse = EPS[tape][...,0]
    known = .8*x[...,0]+2*impulse+x[...,24]
    predicted = np.concatenate([known[...,None],x[...,1:4]*[.75,.70,.8]],axis=-1)
    near(y[...,:4],predicted[:,:,None,:]+EPS,1.e-13)
    b = y[:,:,0]
    near(b[...,23],known,1.e-13)
    near(b[...,24],impulse,1.e-13)
    due = .75*d['c']+.25*x[...,5]
    target = np.stack([d['q'],d['c'],.97*(x[...,6]+x[...,10]),x[...,8],x[...,7],.97*x[...,9],
                       d['forward'],d['planned'],d['inv'],due],axis=-1)
    near(b[...,[4,5,6,7,9,10,16,17,18,19]],target,1.e-13)
    near(d['physical'],d['inv']+.25*due/.99,1.e-13)


def score(raw,cash,floor):
    peak = abs(raw).max(-1)
    failed = (peak>1.e-8)|(cash>1.e-12)|(floor<=0.)
    first = [int(t[0]) if t.size else None for t in map(np.flatnonzero,failed)]
    return dict(failed=failed.sum(1).tolist(),first=first,peak=peak.max(1).tolist(),
                cash=cash.max(1).tolist(),floor=floor.min(1).tolist())


def conditions(d,c):
    cols,raw = d['columns'].tolist(),d['raw']
    require(raw.shape==(3,240,560) and len(set(cols))==560 and
            sha256('\n'.join(cols).encode()).hexdigest()==RAW_SHA,'560 original conditions')
    def field(key):
        return raw[...,cols.index(key)]
    np.testing.assert_array_equal(abs(raw).max(-1),d['peak'])
    np.testing.assert_array_equal(field('settlement'),d['settlement'])
    near(field('plan_foc'),-field('mean_decomposition'),1.e-13)
    require(d['settlement'].min()>=0,'Absolute cash discrepancy')
    report = score(raw,d['settlement'],d['floor'])
    require(report=={k:c[k] for k in report},'No missing periods, limits or failed rows')
    counts = (abs(raw)>1.e-8).sum(1)
    print(c['label'],report['failed'],report['first'],
          {k:counts[:,j].tolist() for j,k in enumerate(cols) if counts[:,j].any()})


def local(bank,out):
    v = public(read(cp.OUT))
    prior = read(cp.ws.OUT)
    require(v==read(out/'audit.json') and prior==read(bank/'audit.json'),'Published reports')
    for c,r in zip(v['cases'],prior['cases'],strict=True):
        label = c['label']
        src,dest = bank/label,out/label
        require(read(src/'audit.json')==r and read(dest/'audit.json')==c and
                read(src/'fit.json')=={k:t for k,t in r.items() if k not in ('transfer','extra')}
                and digest(src/'rule.npz')==c['policy'] and digest(dest/'paths.npz')==c['file'],
                'Unchanged candidate and path fingerprints')
        with np.load(dest/'paths.npz',allow_pickle=False) as f:
            d = dict(f)
        for k in ('q','spot','forward','inv','planned','physical','c','floor','peak','settlement'):
            require(d[k].shape==(3,240),'Monthly decisions or limits')
        require(all(np.isfinite(t).all() for k,t in d.items() if k!='columns'),'Every stored value')
        transitions(d,label)
        conditions(d,c)
    print('3 frozen candidates, 9 paths, 2160 states, 34560 children and 1209600 raw entries')


class CandidatePaths(unittest.TestCase):
    def test_public(self):
        public(read(cp.OUT))

    def test_stream(self):
        np.testing.assert_array_equal(cp.tape(),draws())
        self.assertEqual(len(set(map(tuple,draws()))),3)

    def test_limits(self):
        raw = np.zeros((3,240,4))
        cash = np.full((3,240),1.e-12)
        floor = np.ones_like(cash)
        raw[0,0,:2] = [1.e-8,-1.e-8]
        raw[1,0,:2] = [1.1e-8,-1.2e-8]
        raw[1,100,1] = -2.e-8
        floor[1,100] = 0.
        cash[2,239] = 2.e-12
        raw[...,3] = cash
        report = score(raw,cash,floor)
        self.assertEqual(report['first'],[None,0,239])
        self.assertEqual(report['failed'],[0,2,1])
        actual = cp.ws.aug.ii.flags(dict(peak=abs(raw).max(-1),floor=floor,settlement=cash))
        np.testing.assert_array_equal(actual.sum(1),report['failed'])

    def test_all_children_and_no_reset(self):
        # Constant synthetic choices. This checks archive addressing, not feasibility.
        tape = draws()
        x,y = np.zeros((3,240,27)),np.zeros((3,240,16,27))
        x[:,0,:4] = EPS[tape[:,0]]
        x[:,0,4:] = [Q,.08502341357078223,.6473406965141713,*([.020640047715405608]*3),
                     .02002084628394344,-.05,-.1,-.05,*POSITIONS['separate'],P,Q,.008836190324682858,
                     .08502341357078223,*([.28508822530051714]*3),0.,0.,0.,0.]
        for t in range(240):
            lead = x[:,t].copy()
            lead[:,24] = lead[:,0]-lead[:,23]
            lead[:,23] = .8*lead[:,0]+2*lead[:,24]+x[:,t,24]
            lead[:,0] = lead[:,23]
            lead[:,1:4] *= [.75,.70,.8]
            lead[:,6] = .97*(lead[:,6]+lead[:,10])
            lead[:,7] = lead[:,8]
            lead[:,9] = x[:,t,7]
            lead[:,10] = .97*x[:,t,9]
            y[:,t] = lead[:,None,:]
            y[:,t,:,:4] += EPS
            if t<239:
                x[:,t+1] = y[np.arange(3),t,tape[:,t+1]]
        d = dict(tape=tape,state=x,children=y,q=x[...,4],c=x[...,5],forward=x[...,16],
                 planned=x[...,17],inv=x[...,18],physical=x[...,18]+.25*x[...,5]/.99)
        transitions(d,'separate')
        y[1,239,15,0] += 1.e-6
        with self.assertRaises(AssertionError):
            transitions(d,'separate')
        y[1,239,15,0] -= 1.e-6
        x[1,111,12] += 1.e-6
        with self.assertRaises(AssertionError):
            transitions(d,'separate')

    def test_mutations(self):
        for k in ('seed','rule','first','archive'):
            v = deepcopy(read(cp.OUT))
            c = v['cases'][0]
            if k=='seed':
                v['plan']['seed'] += 1
            if k=='rule':
                c['policy'] = v['cases'][1]['policy']
            if k=='first':
                c['failed'][0],c['first'][0],c['peak'][0] = 2,239,1.e-6
            if k=='archive':
                c['file'] = v['cases'][1]['file']
            with self.subTest(k=k),self.assertRaises(ValueError):
                public(v)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
