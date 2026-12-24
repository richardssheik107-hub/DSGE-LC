"""Portable fee, anchor and scope checks plus independent path and window replay."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.lc_evidence import carry_level as c
from scripts.lc_evidence.record import digest, read, require


class TestCarryLevel(unittest.TestCase):
    def test_joint_recenter(self):
        m,q=c.recenter('linear_quote')
        y=m.positive_anchor
        x=m.center[None]
        r=m.recover(x,y[None],np.zeros((1,3)))
        ref=read(c.OUT)['cases']['linear_quote']['anchor']
        self.assertAlmostEqual(m.charge_store,m.c0.spot*150/77100)
        self.assertAlmostEqual(m.kI,4.*m.c0.spot/m.c0.q)
        self.assertGreater(q['prior_error'],.018)
        self.assertLess(q['norm'],1.e-10)
        self.assertLess(max(c.fa.detail(m,x,r)['peak']),1.e-9)
        np.testing.assert_allclose(r['next_bonds'][0],m.p.anchor_bonds,rtol=0.,atol=1.e-10)
        np.testing.assert_allclose(m.prob@m.successors(x,r)[0],x[0],atol=1.e-10,rtol=0.)
        for k in ('spot','forward','inv','q','hurry','physical','storage'):
            self.assertAlmostEqual(r[k][0],ref[k],places=9)
        # The common reference is untouched in an independently instantiated economy.
        base=c.fa.fj.model(c.fa.fj.CASES[c.KEY])
        self.assertEqual(base.charge_store,.02)
        self.assertEqual(base.p.storage_linear,.02)

    def test_public_record(self):
        report=c.validate(read(c.OUT))
        for r in report['cases'].values():
            a=r['anchor']
            self.assertAlmostEqual(a['prepaid'],.25*a['orders']/.99)
            self.assertAlmostEqual(a['hurry'],.25*(a['q']-.01*a['inv']-a['prepaid'])-.99*a['inv'])
            self.assertAlmostEqual(a['H_price'],(a['linear']+a['quadratic']*a['inv'])/a['spot'])
            self.assertEqual(r['residual']['failures'],16)
            self.assertEqual(r['support']['outside'],0)
            for t in r['windows'].values():
                for w in t.values():
                    self.assertGreater(w['partial'][0],report['bounds'][1])
                    self.assertEqual(w['inside'],0)
        self.assertGreater(report['cases']['zero_linear']['anchor']['H_price'],150/77100)

    def test_no_false_positive(self):
        v=read(c.OUT)
        for obj,key,value in [('residual','failures',0),('support','points',5744),
                              ('anchor','adjust',1.),('quality','neutral',2)]:
            bad=deepcopy(v)
            bad['cases']['linear_quote'][obj][key]=value
            with self.assertRaises(ValueError):
                c.validate(bad)


def moment(path,t,stock):
    z=path[t:t+16]
    # Build B from separate futures and spot rows instead of stored log basis.
    x=np.column_stack([np.diff(z[:,[0,1,stock]],axis=0),z[1:,8]-z[1:,0]])
    U=np.column_stack([np.ones(len(x)),x[:,:2]])
    R=x[:,2:]-U@np.linalg.lstsq(U,x[:,2:],rcond=None)[0]
    return np.r_[np.corrcoef(x.T)[np.triu_indices(4,1)],np.corrcoef(R.T)[0,1],x.std(0,ddof=1)]


def independent(out):
    audit=c.validate(read(out/'audit.json'))
    baseline=c.validate(read(c.OUT))
    signs=read(c.lm.lr.OUT)
    tape=np.concatenate([signs[g]['tape'] for g in ('paired','fresh','additional')])
    require(tape.shape==(48,120),'48 paths')
    for name,r in audit['cases'].items():
        filename=out/(name+'.npz')
        require(digest(filename)==r['archive'],'Local NPZ checksum')
        with np.load(filename,allow_pickle=False) as archive:
            data=dict(archive)
        a=r['anchor']
        m=c.fa.fj.model(c.fa.fj.CASES[c.KEY])
        c.change(m,a['linear'],a['quadratic'])
        x,y,h=(data[s] for s in ('center','controls','holdings'))
        r0=m.recover(x[None],y[None],h[None])
        ledger=c.fa.detail(m,x[None],r0)
        require(ledger['floor'][0]>0 and ledger['peak'][0]<1.e-9,'Original accounts')
        np.testing.assert_allclose(r0['next_bonds'][0],m.p.anchor_bonds,atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(m.prob@m.successors(x[None],r0)[0],x,atol=1.e-10,rtol=0.)
        require(np.array_equal(data['eps'],m.eps) and np.array_equal(data['scale'],m.scale),'Units')
        # First-order states in original units. Differentiate recovery by a
        # centered step on the actual states, independent of the saved J.
        state=np.zeros((48,120,m.ns))
        for i in range(1,120):
            state[:,i]=(state[:,i-1]/m.scale@data['transition'].T)*m.scale
            state[:,i,:4]+=m.eps[tape[:,i-1]]*m.p.shock_scales
        dev=state.reshape(-1,m.ns)
        policy=dev/m.scale@data['policy'].T

        def log_at(d):
            z=m.recover(x+d*dev,y*np.exp(d*policy),np.tile(h,(len(dev),1)))
            g=np.column_stack([np.log(z[k]) for k in c.NAMES[:9]])
            return np.column_stack([g,g[:,8]-g[:,0],np.log(.5*(z['physical']+z['inv']))])

        # Fourth-order centered stencil avoids cubic truncation on log I.
        step=5.e-3
        diff=8.*(log_at(step)-log_at(-step))-(log_at(2*step)-log_at(-2*step))
        panels=(diff/(12*step)).reshape(48,120,-1)
        np.testing.assert_allclose(panels,data['log_deviations'],atol=1.e-10,rtol=0.)
        for t,starts in [('early',[20,36]),('late',[60,76,92])]:
            for k,j in [('inv',2),('half',10),('physical',5)]:
                obs=np.array([moment(path,i,j) for path in panels for i in starts])
                lo,hi=audit['bounds']
                mask=(obs[:,6]>=lo)&(obs[:,6]<=hi)
                for source in (r,baseline['cases'][name]):
                    rec=source['windows'][t][k]
                    require(rec['n']==len(obs) and rec['inside']==mask.sum(),'Counts')
                    np.testing.assert_allclose(np.median(obs,axis=0),rec['median'],atol=5.e-8,rtol=0.)
                    np.testing.assert_allclose([obs[:,6].min(),obs[:,6].max()],rec['partial'],
                                               atol=5.e-8,rtol=0.)
        print(name,'verified budgets, states, log dynamics and all 720 window definitions')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        independent(Path(sys.argv[2]))
    else:
        unittest.main()
