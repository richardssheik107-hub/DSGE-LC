"""Frozen A. Reconstruct wealth shifts, all four bond FOCs, three futures FOCs and inventory."""
import gzip
import json
import sys
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.lc_evidence import high_wealth as hw, high_read as hr
from scripts.lc_evidence.record import check_hashes, digest, read, require


def near(a,b,tol=2.e-12):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol,equal_nan=False)


def paths(t):
    return [int(''.join(s) or '0',16) for s in product('0f',repeat=t)]


def passed(g):
    return g['peak']<=1.e-8 and g['slack']>0 and g['cash']<=1.e-12


class HighRead(unittest.TestCase):
    def test_wealth_invariance(self):
        # Same acquired wealth at the eventual quote by changing strike, hedge and cash together.
        rng = np.random.default_rng(611)
        m = SimpleNamespace(c0=SimpleNamespace(spot=1.2))
        x = rng.normal(0.,.2,(32,27))
        ref,v,H = rng.normal(0.,.2,27),rng.normal(0.,.1,26),rng.normal(0.,.01,(26,27))
        controls = hr.wp.feedback(m,x,ref,v,H)
        p = m.c0.spot*(1.+controls[:,4])
        repl = x.copy()
        repl[:,12:14] += hw.relative_cash(x,ref,p)
        repl[:,14:17] = ref[14:17]
        near(controls,v+(repl-ref)@H.T)
        near(controls,hr.wp.feedback(m,repl,ref,v,H))
        # The identity generally stops holding if the final spot changes.
        new_p = p+.03
        delta = hw.relative_cash(x,ref,new_p)-hw.relative_cash(x,ref,p)
        near(delta,.03*(x[:,14:16]-ref[14:16]))
        self.assertGreater(np.max(abs(delta)),1.e-6)

    def test_gates_and_indices(self):
        self.assertEqual(hr.PLAN['solve']['limits'],[1.e-8,1.e-12])
        for h in (3,4):
            self.assertEqual(sorted(hr.indices(h)),paths(h))
            self.assertEqual(len(set(hr.indices(h))),2**h)
        row = dict(n=1,critical=0,failed=[],peak=1.e-8,slack=.01,cash=1.e-12)
        hr.check_group(row,1)
        for field,value in [('peak',1.1e-8),('slack',0.),('cash',1.1e-12)]:
            with self.assertRaises(ValueError):
                hr.check_group({**row,field:value},1)

    def test_wealth_report(self):
        d = hw.validate(read(hw.OUT))
        for item in d['jobs'].values():
            for tag,groups in item['cases'].items():
                for g in groups.values():
                    self.assertGreater(g['minimum_consumption'],0.)
                    self.assertGreater(g['minimum_den'],.99)
                    self.assertLess(max(g['settlements'],g['budgets'],g['resources']),1.e-12)
                    if tag.endswith('wage'):
                        self.assertEqual((g['failures'],g['quote_change'],g['wealth_gap']),(0,0.,0.))
                    else:
                        self.assertGreater(g['failures'],0)
                        self.assertGreater(g['wealth_gap'],1.e-12)

    def test_finite_and_continuation_distinct(self):
        data = hr.validate(read(hr.OUT))
        other = hw.validate(read(hw.OUT))
        self.assertEqual(list(data['jobs']),['reference_0','reference_14','alternative_0','alternative_14'])
        for key,job in data['jobs'].items():
            for sig in ('solve','policy'):
                self.assertEqual(job[sig],other['jobs'][key][sig])
            self.assertEqual(len(job['results']),20)
            for tag,case in job['results'].items():
                h = int(tag.split('_')[2][1:])
                self.assertEqual([x['n'] for x in case['dated'].values()],[16**t for t in range(h)])
                edge = case['terminal_probe']
                self.assertEqual(sorted(edge['paths']),paths(h))
                self.assertEqual(case['finite'],all(passed(x) for x in case['dated'].values()))
                self.assertEqual(case['continuation'],passed(edge))
                for group in case['dated'].values():
                    self.assertTrue(np.isfinite([group[k] for k in hr.FIELDS]).all())
                    self.assertGreater(group['inv'],0.)
                    self.assertGreaterEqual(group['physical'],group['inv'])
                    self.assertLessEqual(group['inv_foc'],group['peak'])
                # Regression check: accepting the tree never erases the failed off-tree test.
                self.assertFalse(case['continuation'])


def euler(m,x,z,f):
    n = len(x)
    p = m.p
    c = f['consumption'].reshape(n,16,4)
    sdf = p.beta*(z['consumption'][:,None,:]/c)**np.array(p.gamma)
    bonds = z['bond_price'][:,None]-sdf.mean(1)
    excess = f['spot'].reshape(n,16)-z['forward'][:,None]
    pay = (sdf[:,:,1:]*excess[:,:,None]).mean(1)
    pay[:,2] = np.where(z['h'][:,2]==0.,abs(pay[:,2]),pay[:,2])
    factor = m.factor*m.c0.spot/m.c0.q
    cost = (z['spot']-m.share*m.u*z['hurry']+p.storage_linear+p.storage_quadratic*z['inv']
            +factor*(z['inv']-x[:,18]))
    benefit = (p.inventory_survival*(f['spot']+(1.-m.share)*m.u*f['hurry'])).reshape(n,16)
    benefit += factor*(f['inv'].reshape(n,16)-z['inv'][:,None])
    inv = cost-(sdf[:,:,1]*benefit).mean(1)
    out = {f'E35.bond_euler_WID[{i}]':bonds[:,i] for i in range(3)}
    out['E35.bond_euler_F'] = bonds[:,3]
    out['stock_interior'] = inv
    for i,k in enumerate(('I','D','F_subgradient')):
        out['E22.futures_'+k] = pay[:,i]
    return out


def closure(m,x,centre,mode):
    """Scalar iterations on the unprojected quote, followed by independent resource allocation."""
    ref,v,H = centre
    raw = np.tile(v,(len(x),1))
    for _ in range(8):
        p = m.c0.spot*(1.+raw[:,4])
        old = x[:,14:16]*(p-x[:,16])[:,None]
        fixed = ref[14:16]*(p-ref[16])[:,None]
        copy = x.copy()
        copy[:,12:14] += old-fixed
        copy[:,14:17] = ref[14:17]
        raw = v+(copy-ref)@H.T
    near(raw,hr.wp.feedback(m,x,ref,v,H))
    control = hr.st.budget_graph(m,x,raw,mode)
    if mode=='wage':
        near(control[:,4],raw[:,4])
    else:
        near(control[:,3],raw[:,3])
    z = hr.wp.operating(m,x,control)
    p = m.p
    s = p.inventory_survival
    available = (z['output']-z['cq']-z['cj']-z['ac']-z['storage']-z['adjustment']-z['extra']
                 -p.storage_linear*m.e*((1.-m.late)*z['c']+m.late*x[:,5])/s)
    worker = (z['w']/p.labor_weight/z['nw']**p.labor_elasticity_power)**(1./p.gamma[0])
    weights = (1.+raw[:,8:11])*m.positive_anchor[8:11]
    expected = weights*((available-worker)/weights.sum(1))[:,None]
    near(z['consumption'],np.column_stack([worker,expected]))
    near((1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon),1.)
    return z


def sample(m,data,i,T,h,mode,sign):
    tag = hr.hs.tag(i,T,h,mode)
    controls = data[tag]
    start = hr.st.ot.parent.exp.setup(m,'base',sign)[0][None]
    start[0,18] += hr.hs.PLAN['amounts'][i]*m.c0.q
    graph = [data[f'i{i}_t{T}_'+k] for k in ('state','control','slope')]
    near(start,graph[0][:1],0.)
    x = start
    rows = np.zeros(1,dtype=int)
    for t in range(h):
        z = hr.wp.operating(m,x,controls[(8**t-1)//7+rows])
        for a in hw.budgets(m,x,z):
            near(a,0.,1.e-8)
        next_x = m.successors(x,z)
        expected = np.column_stack([z['next_bonds'][:,:3],z['h'][:,:2],z['forward']])
        near(next_x[:,:,11:17],np.repeat(expected[:,None],16,axis=1))
        near(next_x[:,:,18],np.repeat(z['inv'][:,None],16,axis=1))
        if t==0:
            root = z
        if t==h-1:
            f = closure(m,next_x.reshape(-1,m.ns),tuple(v[h] for v in graph),mode)
            inside = euler(m,x,z,f)
            require(np.max(abs(np.array(list(inside.values()))))<=1.e-8,'Last dated Euler failure')
        x = next_x[:,[0,15]].reshape(-1,m.ns)
        rows = (rows[:,None]*8+np.array([0,7])).ravel()
    z = closure(m,x,tuple(v[h] for v in graph),mode)
    y = m.successors(x,z)
    f = closure(m,y.reshape(-1,m.ns),tuple(v[h+1] for v in graph),mode)
    outside = euler(m,x,z,f)
    f1 = {k:v.reshape(len(x),16,*v.shape[1:]) for k,v in f.items()}
    direct = m.conditions(x,z,f1,False).reshape(len(x),26)
    near(direct[:,19],outside['stock_interior'])
    outside['raw_reduced'] = abs(direct).max(1)
    return root,x,outside


def first_probes(folder):
    # A small direct sample of the raw archive. The digest covers all remaining records.
    probes = {}
    with gzip.open(folder/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
        for _ in range(1+16+256+8):
            row = json.loads(next(stream))
            require(row['tag']=='i0_t24_h3_price','Archive order')
            if row['t']==3:
                probes[row['index']] = row
    require(sorted(probes)==paths(3),'First probe population')
    return probes


def local(root,src,out,wealth):
    audit = hr.validate(read(hr.OUT))
    info = hw.validate(read(hw.OUT))
    require(info==read(wealth/'audit.json') and
            digest(wealth/'boundary.csv')==info['local_sha256']['boundary.csv'],'Wealth archive')
    count,probe_count = 0,0
    diagnostics = {'wage':[], 'price':[]}
    for role,key in hr.hs.PLAN['roles'].items():
        m,_ = hr.st.c.load(root,key)
        for sign in hr.hs.PLAN['signs']:
            job = f'{role}_{sign}'
            path = src/job
            item = audit['jobs'][job]
            check_hashes(read(path/'solve.json'),hr.hs.FILES)
            require(item==read(out/job/'audit.json') and
                    digest(out/job/'nodes.jsonl.gz')==item['nodes'] and
                    digest(path/'solve.json')==item['solve']==info['jobs'][job]['solve'] and
                    digest(path/'centred.npz')==item['policy']==info['jobs'][job]['policy'],'Saved A')
            first = first_probes(out/job)
            with np.load(path/'centred.npz',allow_pickle=False) as bank:
                for i in range(len(hr.hs.PLAN['amounts'])):
                    for T,h,mode in hr.hs.PLAN['designs']:
                        tag = hr.hs.tag(i,T,h,mode)
                        root_z,state,raw = sample(m,bank,i,T,h,mode,sign)
                        case = item['results'][tag]
                        r = case['dated']['0']
                        for k in ('inv','spot','q','forward','hurry','rush_gap'):
                            near(r[k],root_z[k][0])
                        near([r['position_I'],r['position_D']],root_z['h'][0,:2])
                        edge = case['terminal_probe']
                        peak = np.max(abs(np.array(list(raw.values()))),axis=0)
                        require(peak.max()<=edge['peak']+1.e-11,'Dynamic envelope')
                        diagnostics[mode].append(raw)
                        failed = [edge['paths'][i] for i in edge['failed']]
                        for j,k in enumerate(paths(h)):
                            if peak[j]>1.e-8:
                                require(k in failed,'Off-tree failure masked')
                            if tag=='i0_t24_h3_price':
                                row = first[k]
                                if 'x' in row:
                                    near(state[j],row['x'])
                                for label,expected in raw.items():
                                    near(row['result']['raw'][label],expected[j])
                        count += 1
                        probe_count += len(peak)
            print(job,'checked',flush=True)
    print('Frozen cases',count,'probes',probe_count)
    for mode,records in diagnostics.items():
        cols = {k:abs(np.concatenate([r[k] for r in records])) for k in records[0]}
        bond = np.maximum.reduce([v for k,v in cols.items() if k.startswith('E35.')])
        print(mode,'probe count',len(bond),'bond fails',int((bond>1.e-8).sum()),
              'maxima',{k:float(v.max()) for k,v in cols.items()})


if __name__=='__main__':
    if '--local' in sys.argv:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
