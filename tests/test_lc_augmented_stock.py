"""Read the augmented design and stored replays; do not fit or evaluate a model.

--local ROOT TRANSFER AUGMENTED checks the original and expanded designs, exact
opening states, observations of the new histories and all archived raw equations.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

from scripts.lc_evidence import augmented_stock as aug
from scripts.lc_evidence.record import digest, read, require
from tests import test_lc_stock_transfer as transfer
from tests.test_lc_inventory_reset import P, Q, near


SEED = 202612250283
EPS = np.array(list(product((-1.,1.),repeat=4)))
PANELS = {'transfer':(5,160),'history':(1,144),'fresh':(5,32)}
ARMS = [[0,0,1],[.01,0,-1],[.01,0,1],[.01,1,-1],[.01,1,1]]
LABELS = ['separate','plus','minus']


def public(v):
    aug.validate(v)
    p = v['plan']
    require(p['month']==51 and p['s']==4 and p['seed']==SEED and p['arms']==ARMS and
            p['labels']==LABELS and p['times']==[2,8] and
            p['limits']==dict(cash=1.e-12,residual=1.e-8,classification=1.e-10,slack='strictly positive'),
            'Registered augmentation')
    refs = read(aug.st.ir.rj.OUT)['cases'][6:9]
    require(len({c['candidate'] for c in v['cases']})==3,'Distinct corrections')
    for label,case,ref in zip(LABELS,v['cases'],refs,strict=True):
        require(case['label']==ref['label']==label and case['sample']==ref['training'] and
                case['old']==ref['correction']!=case['candidate'] and
                all(len(bytes.fromhex(case[k]))==32 for k in ('candidate','old','policy','ratio','sample')),
                'Shared original sample, unique fit')
        m = case['metrics']
        require(0<m['rank']<=m['width']==442 and m['largest']>=m['smallest']>1.e-5*m['largest']
                and 0<=m['rms_out']<=m['after'] and 0<=m['rms_in']<=m['before']
                and np.isfinite(list(m.values())).all(),'Projected direction diagnostics')
        for name,(arms,n) in PANELS.items():
            a = case[name]
            count,peak = np.array(a['failed']),np.array(a['peak'])
            require(a['count']==n and count.shape==peak.shape==(arms,) and
                    np.all((0<=count)&(count<=n)) and np.isfinite(peak).all() and peak.min()>=0
                    and np.isfinite([a['cash'],a['floor']]).all() and a['cash']>=0
                    and len(bytes.fromhex(a['file']))==32,'Complete numerical fields')
            ok = peak.max()<=1.e-8 and a['cash']<=1.e-12 and a['floor']>0
            require((count.sum()==0)==ok and np.all(count[peak>1.e-8]>0),'All failure criteria')
            if a['cash']<=1.e-12 and a['floor']>0:
                np.testing.assert_array_equal(count>0,peak>1.e-8)
    return v


def openings(x):
    delta = np.zeros((5,27))
    delta[1:,18] = Q*.01*np.array([-1,1,-1,1])
    delta[3:,13] = P*delta[3:,18]
    delta[3:,12] = -delta[3:,13]
    return x[None]+delta.reshape(5,*([1]*(x.ndim-1)),27)


def trajectory(states,tape):
    n,m = tape.shape
    require(states.shape==(n,m,27) and np.isfinite(states).all(),'Time-major paths')
    e = EPS[tape]*[.0025,.01,.01,.01]
    near(states[0,:,:4],e[0],1.e-14)
    near(states[0,:,4:],np.broadcast_to(states[0,0,4:],(m,23)),1.e-14)
    near(states[0,0,[4,16]],[Q,P],1.e-14)
    near(states[:,:,0]-states[:,:,23],e[:,:,0],1.e-14)
    near(states[1:,:,1:4],states[:-1,:,1:4]*[.75,.70,.80]+e[1:,:,1:4],1.e-14)
    near(states[1:,:,23],.8*states[:-1,:,0]+2*e[:-1,:,0]+states[:-1,:,24],1.e-14)
    near(states[1:,:,24],e[:-1,:,0],1.e-14)
    near(states[1:,:,19],.75*states[1:,:,5]+.25*states[:-1,:,5])
    near(states[1:,:,6],.97*(states[:-1,:,6]+states[:-1,:,10]))
    near(states[1:,:,7],states[:-1,:,8])
    near(states[1:,:,9],states[:-1,:,7])
    near(states[1:,:,10],.97*states[:-1,:,9])


def features(z):
    # Explicit monomial expansion, without the production feature builder or a new Schur solve.
    table = np.ones((len(z),442))
    k = 1
    for degree,n in enumerate((16,12,9,6,4),1):
        for ids in combinations_with_replacement(range(n),degree):
            table[:,k] = np.prod(z[:,ids],axis=1)
            k += 1
    require(k==442,'Full map')
    return table


def design(root,dest,case):
    old = root/'ratio'/('s4_'+case['label'])
    ref = read(old/'metadata.json')
    require(ref['sample']==case['sample']==digest(old/'training.npz') and
            ref['correction']==case['old']==digest(old/'rule.npz') and
            ref['policy']==case['policy'] and ref['ratio']==case['ratio'] and
            digest(dest/'candidate.npz')==case['candidate'],'All design files')
    with np.load(old/'training.npz',allow_pickle=False) as a, \
            np.load(old/'rule.npz',allow_pickle=False) as b, \
            np.load(dest/'candidate.npz',allow_pickle=False) as c:
        z,beta,added = dict(a),b['beta'],dict(c)
        np.testing.assert_array_equal(b['proj'],added['proj'])
    for key,shape in dict(proj=(23,16),beta=(442,24),now=(256,23),after=(256,8,23),
                          errors=(256,26),added=(256,27)).items():
        require(added[key].shape==shape and np.isfinite(added[key]).all(),'Added '+key)
    require(not np.array_equal(beta,added['beta']),'Changed coefficients')
    paths = np.random.default_rng(202612235171).integers(16,size=(32,96))
    tape = np.vstack((paths,15-paths))
    np.testing.assert_array_equal(z['tape'],tape)
    states = z['states'].reshape(96,64,27)
    trajectory(states,tape.T)
    np.testing.assert_array_equal(openings(states[51])[1:].reshape(256,27),added['added'])
    require(np.unique(added['added'],axis=0).shape[0]==256,'Distinct openings')
    # One of the eight compressed successors is the next observed coordinate.
    future = z['after'].reshape(96,64,8,23)
    obs = z['now'].reshape(96,64,23)
    realized = future[np.arange(95)[:,None],np.arange(64),tape[:,1:].T//2]
    near(realized,obs[1:],1.e-12)
    baseline = np.tile(obs[51],(4,1))
    unchanged = np.setdiff1d(np.arange(23),[11,12,14])
    np.testing.assert_array_equal(baseline[:,unchanged],added['now'][:,unchanged])
    np.testing.assert_array_equal(np.tile(future[51,:,:,:3],(4,1,1)),added['after'][:,:,:3])
    # Infer the existing inventory coordinate scale from two old extrema.
    x,y = z['states'][:,18],z['now'][:,14]
    near(added['now'][:,14],baseline[:,14]+np.ptp(y)/np.ptp(x)*
         (added['added'][:,18]-np.tile(states[51,:,18],4)),1.e-11)
    u = np.vstack((z['now'][8*64:],added['now']))
    err = np.vstack((z['errors'][8*64:],added['errors']))[:,np.r_[0:11,13:26]]
    require(u.shape==(5888,23) and err.shape==(5888,24),'5632 + 256')
    projected = u@added['proj']
    near(projected[:-256].T@projected[:-256]/5632,np.eye(16),1.e-8)
    a = features(projected)
    m = case['metrics']
    near(m['before'],np.max(abs(err)),1.e-17)
    near(m['rms_in'],np.sqrt(np.mean(err**2)),1.e-18)
    near(m['estimated_step'],np.max(abs(a@added['beta'])),1.e-15)
    # The normalized Gram spectrum is a diagnostic only; coefficients are never refitted.
    a /= np.sqrt(np.sum(a*a,axis=0))
    lam = np.linalg.eigvalsh(a.T@a)
    retained = np.sqrt(lam[lam>1.e-10*lam[-1]])
    require(len(retained)==m['rank'],'Rank of expanded map')
    near([m['largest'],m['smallest']],[retained[-1],retained[0]],2.e-9)
    return z['states'],added['added']



def recount(raw,cash,floor):
    per_condition = np.abs(raw)>1.e-8
    fail = np.any(per_condition,axis=-1)|(cash>1.e-12)|(floor<=0.)
    return fail,per_condition.sum(1)


def check_panel(dest,name,meta):
    file = dest/(name+'.npz')
    require(digest(file)==meta['file'],'Replay digest')
    with np.load(file,allow_pickle=False) as f:
        data = dict(f)
    raw,cols = data['raw'],data['columns'].tolist()
    require(sha256('\n'.join(cols).encode()).hexdigest()==transfer.original.RAW_SHA and
            raw.shape==(*PANELS[name],560) and np.isfinite(raw).all(),'Every original and child condition')
    peak = np.max(abs(raw),-1)
    floor,cash = data['floor'],data['settlement']
    require(floor.shape==cash.shape==PANELS[name] and np.isfinite([floor,cash]).all()
            and cash.min()>=0 and np.isfinite(data['state']).all(),'Cash and slack')
    np.testing.assert_array_equal(raw[...,cols.index('settlement')],cash)
    np.testing.assert_array_equal(peak,data['peak'])
    near(raw[...,cols.index('plan_foc')],-raw[...,cols.index('mean_decomposition')],1.e-13)
    fail,counts = recount(raw,cash,floor)
    np.testing.assert_array_equal(fail.sum(1),meta['failed'])
    np.testing.assert_array_equal(peak.max(1),meta['peak'])
    require(floor.min()==meta['floor'] and cash.max()==meta['cash'],'Extrema')
    # Count every out-of-tolerance equation, not just the largest residual in a failed row.
    active = {k:counts[:,i].tolist() for i,k in enumerate(cols) if counts[:,i].any()}
    print(name,meta['failed'],active)
    return data


def local(root,source,out):
    cert = public(read(aug.OUT))
    require(read(out/'audit.json')==cert,'Combined report')
    reference = read(aug.st.OUT)
    require(reference==read(source/'audit.json'),'Unchanged transfer certificate')
    fresh = np.random.default_rng(SEED).integers(16,size=(9,16))
    fresh[0] = np.arange(16)
    for case,ref in zip(cert['cases'],reference['cases'],strict=True):
        label = case['label']
        dest = out/label
        print(label)
        require(read(dest/'audit.json')==case and
                read(dest/'fit.json')=={k:v for k,v in case.items() if k not in PANELS},
                'Correction frozen before replay')
        initial,added = design(root,dest,case)
        transferred,history,new = [check_panel(dest,k,case[k]) for k in PANELS]
        old = source/label/'transfer.npz'
        require(ref['label']==label and ref['file']==digest(old),'Original experiment 278')
        with np.load(old,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['state'],transferred['state'])
            np.testing.assert_array_equal(f['columns'],transferred['columns'])
        require(transferred['state'].shape==(5,32,5,27) and history['state'].shape==(1,9,16,27)
                and new['state'].shape==(5,2,16,27),'Five openings and every path')
        h = history['state'][0]
        trajectory(h,fresh)
        np.testing.assert_array_equal(h[0,:,4:],initial[:16,4:])
        np.testing.assert_array_equal(new['state'],openings(h[[2,8]]))
        # Baseline t=2,8 in the fresh arm must reproduce the same unperturbed trajectory.
        for key in ('raw','peak','floor','settlement'):
            a = history[key][0]
            near(a.reshape(9,16,-1)[[2,8]],new[key][0].reshape(2,16,-1),2.e-13)
        test = np.vstack([d['state'].reshape(-1,27) for d in (transferred,history,new)])
        unique = {tuple(row) for row in added}
        require(len(unique)==256 and not any(tuple(row) in unique for row in np.vstack([initial,test])),
                'Augmented rows must not be old samples or validation addresses')
    print('Verified 3 corrections, 768 extra training rows and 3312 evaluations of 560 conditions.')


class AugmentedStock(unittest.TestCase):

    def test_public(self):
        public(read(aug.OUT))

    def test_mutations(self):
        cert = read(aug.OUT)
        for key in ('seed','fit','overlap','mask','training'):
            v = deepcopy(cert)
            c = v['cases'][0]
            if key=='seed':
                v['plan']['seed'] += 1
            if key=='fit':
                c['candidate'] = c['old']
            if key=='overlap':
                c['fresh']['count'] += 1
            if key=='mask':
                c['history']['failed'][0] = 145
            if key=='training':
                c['sample'] = '0'*64
            with self.subTest(key=key),self.assertRaises(ValueError):
                public(v)

    def test_openings(self):
        x = np.random.default_rng(1).normal(size=(2,16,27))
        x[...,18] = .1
        m = SimpleNamespace(c0=SimpleNamespace(q=Q,spot=P))
        np.testing.assert_array_equal(aug.moves(m,x),openings(x))
        self.assertEqual(len(np.unique(openings(x).reshape(-1,27),axis=0)),5*32)

    def test_joint_limits(self):
        raw = np.zeros((5,4,3))
        raw[:,3,:2] = [-1.e-8,1.e-8]
        raw[1,0,:2] = [1.2e-8,-1.3e-8]
        cash = np.full((5,4),1.e-12)
        cash[2,1] += 1.e-13
        floor = np.ones_like(cash)
        floor[3,1] = 0.
        bad,counts = recount(raw,cash,floor)
        actual = aug.ii.flags(dict(peak=abs(raw).max(-1),floor=floor,settlement=cash))
        np.testing.assert_array_equal(actual,bad)
        self.assertEqual((bad.sum(),counts.sum()),(3,2))

    def test_map(self):
        z = np.random.default_rng(128).normal(size=(7,16))
        near(features(z),aug.rp.gp.basis(z),1.e-13)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
