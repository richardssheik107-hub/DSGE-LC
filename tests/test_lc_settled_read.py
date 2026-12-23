"""Independent A -> B linkage, projected wealth fixed point and finite-tree/terminal checks."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import settled_read as sr
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests.test_lc_high_read import euler, first_probes, near, passed, paths

hw = sr.sb.hw
DESIGNS = [[24,3,'price'],[24,4,'price'],[48,4,'price']]


class SettledRead(unittest.TestCase):
    def test_synthetic_terminal_map(self):
        # A linear price projection has an analytic fixed point. The pre-projection
        # position/wealth identity alone is insufficient even with a perfect cash ledger.
        m = SimpleNamespace(c0=SimpleNamespace(spot=1.))
        ref,v,H = np.zeros(27),np.zeros(26),np.zeros((26,27))
        ref[14:17] = [.3,-.1,1.]
        H[0,12:14] = [.15,-.10]
        x = np.tile(ref,(3,1))
        x[:,14:16] += [[.005,-.004],[-.01,.003],[0.,0.]]
        x[:,16] += [.01,-.01,0.]
        x[:,12:14] += [[.01,0.],[.02,-.02],[0.,.01]]
        def projection(m,x,u,mode):
            self.assertEqual(mode,'price')
            z = u.copy()
            z[:,4] = .04+.1*u[:,0]
            return z
        centre = ref,v,H
        initial = sr.wp.feedback(m,x,*centre)
        first = projection(m,x,initial,'price')
        with patch.object(sr.st,'budget_graph',projection):
            actual = sr.sb.settled(m,x,centre)
        slope = (x[:,14:16]-ref[14:16])@H[0,12:14]
        zero = (x[:,12:14]-x[:,14:16]*x[:,16,None]+ref[14:16]*ref[16])@H[0,12:14]
        p = (1.04+.1*zero)/(1.-.1*slope)
        near(actual[:,4]+1.,p,2.e-14)
        near(actual[:,0],zero+slope*p,2.e-14)
        self.assertGreater(abs(first[:,4]+1.-p).max(),1.e-6)

    def test_boundary_budgets_and_counts(self):
        for h in (3,4):
            row = {k:1.e-12 for k in sr.KEYS}
            # Re-evaluation of the 2**h probes is counted separately.
            row.update(n=16**h+2**h+16*2**h,min_consumption=.001)
            sr.check_boundary(row,h)
            for k in sr.KEYS:
                for bad in [1.01e-12,-1.e-13,float('nan')]:
                    with self.assertRaises(ValueError):
                        sr.check_boundary({**row,k:bad},h)
            for k,bad in [('n',16**h+16*2**h),('min_consumption',0.)]:
                with self.assertRaises(ValueError):
                    sr.check_boundary({**row,k:bad},h)

    def test_signed_ancestry_and_coverage(self):
        a = sr.hr.validate(read(sr.hr.OUT))
        b = sr.validate(read(sr.OUT))
        self.assertEqual(sr.sb.PLAN['previous'],a['plan']['solve'])
        self.assertEqual(sr.sb.PLAN['designs'],DESIGNS)
        self.assertEqual(list(a['jobs']),list(b['jobs']))
        for key,job in b['jobs'].items():
            self.assertEqual(job['parent'],a['jobs'][key]['policy'])
            self.assertNotEqual(job['policy'],job['parent'])
            self.assertEqual(len(job['results']),15)
            for tag,case in job['results'].items():
                self.assertIn(tag,a['jobs'][key]['results'])
                self.assertTrue(tag.endswith('price'))
                self.assertGreater(case['correction'],0.)
                h = int(tag.split('_')[2][1:])
                self.assertEqual([g['n'] for g in case['dated'].values()],[16**i for i in range(h)])
                self.assertEqual(case['finite'],all(passed(g) for g in case['dated'].values()))
                self.assertEqual(case['continuation'],passed(case['terminal_probe']))
                self.assertEqual(sorted(case['terminal_probe']['paths']),paths(h))
                self.assertLessEqual(max(case['boundary'][k] for k in sr.KEYS),1.e-12)
                for g in case['dated'].values():
                    self.assertTrue(np.isfinite([g[k] for k in sr.hr.FIELDS]).all())
                    self.assertLessEqual(g['current_book'],g['peak']+1.e-15)
                    self.assertGreaterEqual(g['physical'],g['inv'])
                # Settlement correction does not yield off-tree dynamic optimality.
                self.assertFalse(case['continuation'])


def terminal(m,x,center):
    """Bracket the final quote using the primitive CES equation, not four feedback updates."""
    ref,v,H = center
    p = m.p
    # Back out the old strike and old holdings at *any* trial price.
    delta = x-ref
    delta[:,12:14] += ref[14:16]*ref[16]-x[:,14:16]*x[:,16,None]
    delta[:,14:17] = 0.
    level = v+delta@H.T
    slope = (x[:,14:16]-ref[14:16])@H[:,12:14].T
    index = [0,2,3,17]
    omega = 1./(1.+(1./p.omega_bar-1.)*np.exp(-x[:,0]))
    intercept = m.positive_anchor[index]*(1.+level[:,index])
    loading = m.positive_anchor[index]*slope[:,index]
    def excess(spot):
        Q,C,w,I = (intercept+spot[:,None]*loading).T
        I = I-m.qref
        early = m.e*((1.-m.late)*C+m.late*x[:,5])/p.inventory_survival
        ds = Q+p.inventory_survival*x[:,18]-I-early-(1.-m.e)*x[:,19]
        sales = spot*ds/p.alpha_s
        labour = p.labor_share*sales/w
        output = (p.ab*p.fixed_factor**p.phi*ds**p.alpha_s*
                  x[:,19]**p.alpha_c*labour**p.labor_share)
        return (1.-omega)*(w/p.a0)**(1.-p.epsilon)+omega*(sales/output)**(1.-p.epsilon)-1.
    lo,hi = [np.full(len(x),a*m.c0.spot) for a in (.8,1.2)]
    require((excess(lo)>0.).all() and (excess(hi)<0.).all(),'Local CES bracket')
    for _ in range(48):
        mid = .5*(lo+hi)
        positive = excess(mid)>0.
        lo,hi = np.where(positive,mid,lo),np.where(positive,hi,mid)
    P = .5*(lo+hi)
    raw = level+P[:,None]*slope
    raw[:,4] = P/m.c0.spot-1.
    z0 = sr.wp.operating(m,x,raw)
    early = (m.e/p.inventory_survival)*((1.-m.late)*z0['c']+m.late*x[:,5])
    usable = (z0['output']-z0['cq']-z0['cj']-z0['ac']-z0['storage']
              -z0['adjustment']-z0['extra']-p.storage_linear*early)
    worker = (z0['w']/p.labor_weight/z0['nw']**p.labor_elasticity_power)**(1./p.gamma[0])
    alloc = z0['consumption'][:,1:]
    other = alloc*((usable-worker)/alloc.sum(1))[:,None]
    expected = np.column_stack([worker,other])
    diag = []
    corrected = sr.sb.settled(m,x,center,diag)
    check = [k for k in range(26) if k not in (7,8,9,10)]
    near(corrected[:,check],raw[:,check],1.e-12)
    z = sr.wp.operating(m,x,corrected)
    near(z['consumption'],expected,1.e-12)
    near(z['spot'],P,1.e-12)
    require(np.min(expected)>0 and max(diag[0][k] for k in sr.KEYS)<=1.e-12,'Settled map')
    for r in hw.budgets(m,x,z):
        near(r,0.,1.e-12)
    return z


def levels(m,x,controls):
    z = sr.wp.operating(m,x,controls)
    for r in hw.budgets(m,x,z):
        near(r,0.,1.e-8)
    require(np.min(z['consumption'])>0 and np.min(z['inv'])>0,'Consumption and stock')
    y = m.successors(x,z)
    inherited = np.column_stack([z['next_bonds'][:,:3],z['h'][:,:2],z['forward'],z['planned'],z['inv']])
    near(y[:,:,11:19],np.repeat(inherited[:,None,:],16,axis=1),2.e-14)
    return z,y


def signatures(key,src,new,parent):
    a = read(src/key/'solve.json')
    b = read(new/key/'solve.json')
    check_hashes(a,sr.hs.FILES)
    check_hashes(b,sr.sb.FILES)
    require(a['policy']==parent['policy']==b['parent']==digest(src/key/'centred.npz')
            and parent['solve']==b['source']==digest(src/key/'solve.json') and
            b['policy']==digest(new/key/'centred.npz') and b['plan']==sr.sb.PLAN
            and b['role']==a['role'] and b['sign']==a['sign'],'Signed parent and child')
    return b


def trial(m,old,data,sign,i,T,h,case):
    tag = sr.hs.tag(i,T,h,'price')
    center = []
    for part in ['state','control','slope']:
        field = f'i{i}_t{T}_'+part
        require(np.array_equal(old[field],data[field]),'Centre changed')
        center.append(data[field])
    ctrl = data[tag]
    near(np.max(abs(ctrl-old[tag])),case['max_update'],0.)
    require(0.<case['max_update'] and 1<len(case['trace'])<=25 and
            all(np.isfinite([r['raw'],r['scaled']]).all() for r in case['trace']),'New controls')
    x = sr.st.ot.parent.exp.setup(m,'base',sign)[0][None]
    x[0,18] += sr.hs.PLAN['amounts'][i]*m.c0.q
    near(x,center[0][:1],0.)
    rows = np.zeros(1,dtype=int)
    inner = []
    for t in range(h):
        z,y = levels(m,x,ctrl[(8**t-1)//7+rows])
        if t==0:
            root = z
        nxt = y.reshape(-1,m.ns)
        if t<h-1:
            ix = (rows[:,None]*8+np.arange(16)//2).ravel()
            f = sr.wp.operating(m,nxt,ctrl[(8**(t+1)-1)//7+ix])
        else:
            f = terminal(m,nxt,tuple(v[h] for v in center))
        inside = euler(m,x,z,f)
        inner.append(float(np.max(abs(np.array(list(inside.values()))))))
        require(inner[-1]<=1.e-8,'Dated Euler')
        x = y[:,[0,15]].reshape(-1,m.ns)
        rows = (rows[:,None]*8+np.array([0,7])).ravel()
    z = terminal(m,x,tuple(v[h] for v in center))
    y = m.successors(x,z)
    f = terminal(m,y.reshape(-1,m.ns),tuple(v[h+1] for v in center))
    raw = euler(m,x,z,f)
    future = {k:v.reshape(len(x),16,*v.shape[1:]) for k,v in f.items()}
    cond = m.conditions(x,z,future,False).reshape(len(x),26)
    near(cond[:,19],raw['stock_interior'])
    raw['raw_reduced'] = abs(cond).max(1)
    return root,inner,x,raw


def local(root,src,new,out):
    parent = sr.hr.validate(read(sr.hr.OUT))
    audit = sr.validate(read(sr.OUT))
    records,changes = [],[]
    for role,key in sr.hs.PLAN['roles'].items():
        m,_ = sr.st.c.load(root,key)
        for sign in [0,14]:
            job = f'{role}_{sign}'
            solved = signatures(job,src,new,parent['jobs'][job])
            saved = audit['jobs'][job]
            require(saved==read(out/job/'audit.json') and saved['nodes']==digest(out/job/'nodes.jsonl.gz')
                    and saved['policy']==solved['policy'] and saved['parent']==solved['parent']
                    and saved['solve']==digest(new/job/'solve.json'),'Saved replay')
            first = first_probes(out/job)
            with np.load(src/job/'centred.npz',allow_pickle=False) as old, np.load(
                    new/job/'centred.npz',allow_pickle=False) as data:
                for i in range(len(sr.hs.PLAN['amounts'])):
                    for T,h,mode in DESIGNS:
                        label = sr.hs.tag(i,T,h,mode)
                        case = saved['results'][label]
                        trace = solved['cases'][label]
                        require(case['correction']==trace['max_update'] and
                                case['iterations']==len(trace['trace']),'Correction trace')
                        z,inner,x,raw = trial(m,old,data,sign,i,T,h,trace)
                        delta = abs(data[label][0]-old[label][0])
                        changes.append([delta[0]*m.c0.q,delta[4]*m.c0.spot,
                                        delta[17]*m.positive_anchor[17],delta[24:].max()])
                        for k in ('inv','q','spot','forward','c','rush_gap'):
                            near(z[k][0],case['dated']['0'][k])
                        for t,peak in enumerate(inner):
                            require(peak<=case['dated'][str(t)]['peak']+2.e-12,'Dated envelope')
                        edge = case['terminal_probe']
                        direct = np.max(abs(np.array(list(raw.values()))),axis=0)
                        require(direct.max()<=edge['peak']+2.e-12,'Probe envelope')
                        failed = {edge['paths'][j] for j in edge['failed']}
                        for j,k in enumerate(paths(h)):
                            if direct[j]>1.e-8:
                                require(k in failed,'Hidden probe failure')
                            if label=='i0_t24_h3_price':
                                row = first[k]
                                if 'x' in row:
                                    near(row['x'],x[j])
                                for field,a in raw.items():
                                    near(row['result']['raw'][field],a[j])
                        records.append(raw)
            print(job,'verified',flush=True)
    cols = {k:abs(np.concatenate([r[k] for r in records])) for k in records[0]}
    bond = np.maximum.reduce([v for k,v in cols.items() if k.startswith('E35.')])
    print('cases',len(records),'probes',len(bond),'bond failures',int((bond>1.e-8).sum()),
          'maxima',{k:float(v.max()) for k,v in cols.items()})
    print('Maximum absolute differences from A at date 0, Q / P / saleable I / either I,D position',
          np.max(changes,axis=0).tolist())


if __name__=='__main__':
    if '--local' in sys.argv:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
