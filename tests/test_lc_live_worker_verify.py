"""#422. Independently exercise the new worker row and the unchanged credit margins."""
import argparse
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import live_combined as combined, live_worker_verify as chk
from scripts.lc_evidence.record import digest,read,require
from tests.test_lc_live_combined_verify import system


def submit(t):
    """Test-only replacement of just the #415 financial owner's terminal row."""
    original = t.residual
    def residual(x,v,child=None,scaled=True):
        values = original(x,v,child,scaled)
        if child is None:
            z = t.allocation(x,v)
            room = (z['next_bonds'][:,0]+.5)/t.m.c0.output
            values[:,10] = np.where(values[:,10]>room,room,values[:,10])
        return values
    t.residual = residual
    return original


def constrained():
    """The same clearing consumption bundle with initial debt shifted to W."""
    t,x,v = system()
    t.mode = 'free'
    before = t.allocation(x,v)
    cost = before['bond_price'][0]*(before['next_bonds'][0,0]+.5)
    x[0,11] -= cost
    # A lower F reference permits extra consumption by F while the original
    # worker labor and aggregate production conditions still clear.
    t.policy[10,11] = .05*t.m.scale[11]/cost
    submit(t)
    return t,x,v


class Worker(unittest.TestCase):
    def test_exact_worker_ceiling_and_dynamic_screen(self):
        t,x,v = constrained()
        z,_,l,*_ = chk.credit.controls(t,x,v)
        self.assertGreater(x[0,11],-.5)
        self.assertAlmostEqual(z['next_bonds'][0,0],-.5)
        self.assertAlmostEqual(l['strict'],0.)
        self.assertGreater(chk.update_strict(t,x,z,l)['strict'],0.)
        self.assertLess(max(chk.leaf(t,x,v,z).values()),1.e-12)
        self.assertGreater(chk.old.leaf(t,x,v,z)['leaf_fixed'],.049)
        with patch.object(chk.credit,'parent',return_value=({},l)):
            _,inside = chk.parent(t,x,z,None,None,False)
            self.assertEqual(inside['strict'],l['strict'])
        t.policy[10,11] *= -1.
        errors = chk.leaf(t,x,v,z)
        self.assertGreater(errors['worker_leaf_error'],.049)
        self.assertGreater(errors['worker_absorption'],0.)
        self.assertLess(errors['worker_row'],1.e-12)

    def test_interior_and_bidirectional_faults(self):
        t,x,v = system(2)
        submit(t)
        z = t.allocation(x,v)
        self.assertLess(max(chk.leaf(t,x,v,z).values()),1.e-12)
        v[:,10] = [-.02,.03]
        z = t.allocation(x,v)
        a = chk.leaf(t,x,v,z)
        self.assertGreater(a['worker_leaf_error'],.029)
        self.assertLess(a['worker_row'],1.e-12)
        # Catch an implementation that retained the old F equality.
        t,x,v = constrained()
        z = t.allocation(x,v)
        t.residual = combined.credit.residual.__get__(t,type(t))
        self.assertGreater(chk.leaf(t,x,v,z)['worker_row'],.049)

    def test_never_relaxes_another_condition(self):
        margins = dict(debt_W=np.array([-.4,0.]),debt_I=np.array([.1,.2]),
                       urgency=np.array([-.5,-.2]),inv=np.zeros(2),debt_D=np.zeros(2),
                       net_fee=np.array([.6,.4]),collateral=np.ones(2),other=np.ones(2))
        self.assertEqual(chk.strict(margins,margins['debt_W'],-.4),.1)
        for name in ('debt_I','net_fee','collateral','other'):
            m = dict(margins,**{name:np.array([.2,-.001])})
            self.assertEqual(chk.strict(m,m['debt_W'],-.4),-.001)
        with self.assertRaises(ValueError):
            chk.strict(margins,np.zeros(2),-.4)
        with self.assertRaises(ValueError):
            chk.strict(margins,margins['debt_W'],-.7)

    def test_all_terminal_collateral_signs(self):
        t,x,v = constrained()
        a,u = np.repeat(x,8,axis=0),np.repeat(v,8,axis=0)
        z,_,l,*_ = chk.credit.controls(t,x,v)
        y = np.repeat(a,2,axis=0)
        y[::2,3] -= 2.*t.m.p.shock_scales[3]
        lower = dict(l)
        # One extra terminal audit sees all signs. A dynamic step must not
        # invoke the replacement or remove the W strict condition.
        with patch.object(chk.credit,'parent',return_value=({},lower)) as prior, \
                patch.object(chk.credit.stock.old,'transition',return_value=y), \
                patch.object(chk,'leaf',wraps=chk.leaf) as terminal:
            e,later = chk.parent(t,x,z,a,u,True)
            self.assertFalse(prior.call_args.args[-1])
            self.assertEqual(terminal.call_args.args[1].shape,(16,27))
            self.assertGreater(later['strict'],0.)
            self.assertLess(e['worker_leaf_error'],1.e-12)
            self.assertEqual(lower['strict'],l['strict'])

    def test_downstream_ceiling_unchanged(self):
        t,x,v = system()
        submit(t)
        cap = chk.credit.capacity(t.m,x,t.allocation(x,v))
        x[:,13] += .9*t.m.positive_anchor[9]-cap
        v[:,9] = np.log(.9)
        z = t.allocation(x,v)
        self.assertAlmostEqual(chk.credit.slack(t.m,z)[0],0.)
        e = chk.leaf(t,x,v,z)
        for k in ('leaf_cap','leaf_row','leaf_complement','worker_leaf_error','worker_row'):
            self.assertLess(e[k],1.e-12,k)


def local(study):
    t,v,_,_ = combined.build(study,0,'A')
    x = t.state(v)
    compare = chk.old.tree(t,x,v)
    submit(t)
    good = chk.tree(t,x,v)
    require(set(good)==set(compare)|{'worker_leaf_binding','worker_leaf_error'} and
            not good['failed'] and not good['bad'] and good['worker_leaf_binding']==0 and
            good['branches']==1168 and good['maximum']<1.e-8,'Unchanged interior solution')
    folder = study/'实据校核_20261225/逐期过滤A/c0/0541441544/subtree'
    info = read(folder/'audit.json')
    path = folder/'solution.npz'
    require(digest(path)==info['artifact'] and not info['accepted']
            and info['index']==0 and info['check']['bad']['strict']<0.,'Rejected history')
    with np.load(path,allow_pickle=False) as f:
        x,v = [[f[f'{k}{j}'] for j in range(4)] for k in ('x','v')]
    t.s = x[0][0]
    bad = chk.tree(t,x,v)
    require(abs(bad['worker_leaf_error']+info['check']['bad']['strict'])<1.e-11 and
            'worker_leaf_error' in bad['failed'] and 'worker_row' not in bad['failed'] and
            not bad['bad'] and bad['branches']==1168,'Debt violation must remain visible')
    print('Anchor',good['maximum'],'worker gap on old rejected solution',bad['worker_leaf_error'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path)
    args,rest = cli.parse_known_args()
    if args.local:
        local(args.local)
    else:
        unittest.main(argv=[__file__,*rest])
