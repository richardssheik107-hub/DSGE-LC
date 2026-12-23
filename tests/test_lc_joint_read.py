"""Independent polynomial, cash root and receipt checks on frozen joint calendars."""
from itertools import combinations_with_replacement
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import joint_read as jr
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests.test_lc_high_read import euler, near, passed, paths

cr = jr.cr
KEEP = [i for i in range(27) if i not in (3,14,15,16)]
PAIRS = list(combinations_with_replacement(range(23),2))
SHOCK = (.15,.99)
CONTROL = (0.,None)
EXTRA = ('reference_0','alternative_14')
STOCK = {0:0.,2:.36,3:.50,4:.60}


def dense(Q):
    """Symmetric matrix convention: cross coefficients are split over both triangles."""
    M = np.zeros((26,23,23))
    for k,(i,j) in enumerate(PAIRS):
        M[:,i,j] = M[:,j,i] = Q[:,k]/(1 if i==j else 2)
    return M


def feedback(m,x,bank):
    """Re-evaluate relative wealth at trial prices, without a quadratic formula."""
    ref,v,H,C = bank
    M = dense(C)
    def trial(p):
        dx = x-ref
        dx[:,12:14] += ((x[:,14:16]-ref[14:16])*p[:,None]
                        +ref[14:16]*ref[16]-x[:,16,None]*x[:,14:16])
        d = dx[:,KEEP]/m.widths[KEEP]
        return v+d@H.T+np.einsum('ni,kij,nj->nk',d,M,d,optimize=True)
    p = np.full(len(x),m.c0.spot*(1.+v[4]))
    for _ in range(20):
        u = trial(p)
        fresh = m.c0.spot*(1.+u[:,4])
        if np.max(abs(fresh-p))<2.e-15:
            break
        p = fresh
    near(fresh,p,2.e-14)
    near(u,trial(fresh))
    return u


class JointRead(unittest.TestCase):
    def test_implicit_hessian(self):
        # Analytic implicit polynomial, including off-diagonal mixed terms,
        # with a nonidentity control Jacobian and nonuniform state widths.
        rng = np.random.default_rng(918)
        m = SimpleNamespace(ns=27,nu=26,widths=np.linspace(.2,1.5,27),
                            successors=lambda x,z:x)
        H = rng.normal(0.,.1,(26,23))
        C = rng.normal(0.,.01,(26,276))
        M = dense(C)
        A = np.eye(26)+rng.normal(0.,.02,(26,26))
        def eq(m,x,u,child,scaled):
            d = x[:,KEEP]/m.widths[KEEP]
            return (u-d@H.T-np.einsum('ni,kij,nj->nk',d,M,d,optimize=True))@A.T
        with patch.object(cr.wp,'operating',lambda m,x,u:u), \
             patch.object(cr,'dec',lambda m,x,other:x),patch.object(cr.st.c,'equations',eq):
            for step in (1.e-4,5.e-5):
                bank,_ = cr.fit(m,np.zeros(27),np.zeros(26),None,step)
                near(bank[2],H)
                near(bank[3],C,3.e-11)

    def test_price(self):
        rng = np.random.default_rng(75)
        m = SimpleNamespace(c0=SimpleNamespace(spot=1.2),widths=np.linspace(.8,1.5,27))
        ref = rng.normal(0.,.1,27)
        ref[16] = 1.2
        x = ref+rng.normal(0.,.06,(9,27))
        bank = ref,np.zeros(26),rng.normal(0.,.04,(26,23)),rng.normal(0.,.08,(26,276))
        def wage(m,x,u,mode):
            self.assertEqual(mode,'wage')
            return u
        with patch.object(cr.st,'budget_graph',wage):
            near(cr.dec(m,x,bank),feedback(m,x,bank))
            # A singular price loop must not return an arbitrary solution.
            H = np.zeros((26,23))
            H[4,KEEP.index(12)] = 2.*m.widths[12]/m.c0.spot
            x[0,14] = ref[14]+1.
            with self.assertRaises(ValueError):
                cr.dec(m,x[:1],(ref,bank[1],H,np.zeros_like(bank[3])))

    def test_calendar(self):
        self.assertEqual(cr.PLAN['axes'],KEEP)
        self.assertEqual(list(zip(cr.I,cr.J)),PAIRS)
        self.assertEqual((cr.PLAN['step'],cr.PLAN['stop']),(1.e-4,24))
        for name in ('reference_0','reference_14','alternative_0','alternative_14'):
            tags = {k:(i,kind,h,f) for k,i,kind,h,f in jr.jc.jobs(name)}
            expected = {f'i{i}_{s}':(i,s,3,1.) for i in STOCK for s in ('baseline','joint3')}
            if name in EXTRA:
                expected.update(i3_half_step=(3,'baseline',3,.5),i3_normal_four=(3,'baseline',4,1.),
                                i3_joint_four=(3,'joint3',4,1.))
            self.assertEqual(tags,expected)
            for i,kind,h,_ in tags.values():
                self.assertEqual(jr.hs.PLAN['amounts'][i],STOCK[i])
                self.assertEqual(jr.jc.case(kind,h),[SHOCK if kind=='joint3' and t<3
                                                      else CONTROL for t in range(h)])

    def test_public(self):
        audit = jr.validate(read(jr.OUT))
        prev = jr.br.validate(read(jr.br.OUT))
        for name,j in audit['jobs'].items():
            self.assertEqual(j['parent'],prev['jobs'][name]['policy'])
            for label,i,scenario,h,factor in jr.jc.jobs(name):
                s = j['results'][label]
                edge = s['terminal_probe']
                self.assertEqual(sorted(edge['paths']),paths(h))
                self.assertEqual(s['continuation'],passed(edge))
                self.assertEqual(s['finite'],all(passed(a) for a in s['dated'].values()))
                self.assertEqual(s['boundary']['n'],16**h+17*2**h)
                # Regression for this frozen archive. Continuing Euler errors
                # remain failures even where the finite tree itself passes.
                self.assertTrue(s['finite'])
                self.assertFalse(s['continuation'])
                for t in range(h):
                    a = s['dated'][str(t)]
                    self.assertEqual(a['n'],16**t)
                    near(a['expected'],a['forecast'])
                    if scenario=='joint3' and t<3:
                        self.assertLessEqual(a['buy_sc'],.99+1.e-13)
                        if i==0 or i in (3,4):
                            self.assertEqual(a['rationed'],16**t if i==0 else 0)
                        if a['rationed']==16**t:
                            near(a['buy_sc'],.99)
                    else:
                        self.assertEqual((a['rationed'],a['mu']),(0,0.))
            if name in EXTRA:
                main,half = [j['results'][k] for k in ('i3_baseline','i3_half_step')]
                self.assertNotEqual(main['dated']['0']['spot'],half['dated']['0']['spot'])
                self.assertGreater(half['terminal_probe']['peak'],main['terminal_probe']['peak'])
                for t in '012':
                    a,b = [j['results'][k]['dated'][t] for k in ('i3_baseline','i3_half_step')]
                    self.assertTrue(np.isfinite([b[k]-a[k] for k in jr.hr.FIELDS]).all())


def polynomial(m,x,bank):
    raw = feedback(m,x,bank)
    u = cr.dec(m,x,bank)
    same = [j for j in range(26) if j not in (3,7,8,9,10)]
    near(u[:,same],raw[:,same])
    z = jr.wp.operating(m,x,u)
    near(z['spot'],m.c0.spot*(1.+raw[:,4]))
    p = m.p
    near((1.-z['omega'])*z['p0']**(1.-p.epsilon)+z['omega']*z['pb']**(1.-p.epsilon),1.)
    for a in cr.hw.budgets(m,x,z):
        near(a,0.,1.e-12)
    near(z['raw_buy'],1.+z['raw_rho']/m.kR)
    return z


def directions(m,bank,t,h):
    """Check the implicit derivative identities at the saved centre. No Newton iteration."""
    ref,v,H,Q = (a[t-3] for a in bank)
    def residual(x,u):
        z = jr.wp.operating(m,x,u)
        y = m.successors(x,z).reshape(-1,27)
        child = cr.rule(m,bank,t+1)[1](y,True)
        return cr.st.c.equations(m,x,z,child,True)
    D = np.eye(23)[[KEEP.index(k) for k in (12,18,25)]]
    D = np.vstack((D,D[0]+D[1],D[1]+D[2]))
    shift = np.zeros((len(D),27))
    shift[:,KEEP] = D*m.widths[KEEP]
    first = D@H.T
    second = np.einsum('ni,kij,nj->nk',D,dense(Q),D,optimize=True)
    # First-order change vanishes along the tangent plane.
    near(residual(ref+1.e-20j*shift,v+1.e-20j*first).imag/1.e-20,0.,1.e-9)
    # Check the scaled directional identity in residual units before division by step².
    initial = residual(ref[None],v[None])
    near(initial,0.,1.e-11)
    ap = residual(ref+h*shift,v+h*first)
    am = residual(ref-h*shift,v-h*first)
    change = residual(np.tile(ref,(len(D),1)).astype(complex),v+1.e-20j*second).imag/1.e-20
    near(.5*(ap+am)-initial+h*h*change,0.,2.e-12)


def verify(m,sign,i,shock,h,ctrl,bank,summary):
    # Rebuild all interior histories including the collateral copies. At the
    # boundary evaluate all fixed probes in their original (little-endian) order.
    x = m.base[None].copy()
    x[0,:4] += m.eps[sign]*m.p.shock_scales
    x[0,18] += STOCK[i]*m.c0.q
    rows = np.zeros(1,dtype=int)
    for t in range(h):
        loss,cap = SHOCK if shock=='joint3' and t<3 else CONTROL
        b = ctrl[(8**t-1)//7+rows]
        z = jr.ot.operating(m,x,b,loss,cap)
        a = summary['dated'][str(t)]
        near(z['availability'][:,1],m.usable*(1.-loss))
        near(z['window'],0.)
        for k in ('q','spot','forward','inv','hurry','toll','q_sc','q_mica'):
            near(a[k],np.mean(z[k]))
        for r in cr.hw.budgets(m,x,z):
            near(r,0.,1.e-8)
        owned = np.column_stack([z['q_'+k]-z['toll_'+k] for k in ('sc','mica')])
        use = owned/m.feed0
        free = 1.+z['raw_rho']/m.kR
        buy = free.copy()
        if cap is not None:
            buy[:,0] = np.minimum(buy[:,0],cap)
        mu = m.kR*(free-buy)
        near(mu[:,1],0.)
        near(mu[:,0].mean(),a['mu'])
        require(np.sum(mu[:,0]>1.e-12)==a['rationed'],'Receipt shadow')
        near(z['raw_buy'],buy)
        near(z['raw_use'],use)
        end = x[:,25:]+buy-use
        near(z['raw_end'],end)
        near(z['raw_cost'],.5*(m.kR*(buy-1.)**2+m.kB*end**2)@m.feed0)
        y = m.successors(x,z)
        near(y[:,:,25:],np.repeat(end[:,None],16,axis=1))
        x = y.reshape(-1,27)
        rows = (8*rows[:,None]+np.arange(16)//2).ravel()
    group = summary['terminal_probe']
    q = x[group['paths']]
    now = polynomial(m,q,[a[h-3] for a in bank])
    nxt = m.successors(q,now).reshape(-1,27)
    future = polynomial(m,nxt,[a[h-2] for a in bank])
    raw = euler(m,q,now,future)
    for k,prefix in [('stock_interior','stock_interior'),('E35','E35'),('E22','E22')]:
        peak = max(abs(a).max() for name,a in raw.items() if name.startswith(prefix))
        near(peak,group['components'][k])


def local(base):
    root = base/'高库存持续降载_20261223'
    info = jr.validate(read(jr.OUT))
    for key,job in info['jobs'].items():
        src,out = root/'高库存求解C'/key,root/'高库存复核C'/key
        old = root/'高库存求解B'/key
        solved = read(src/'solve.json')
        check_hashes(solved,jr.jc.FILES)
        require(job==read(out/'audit.json') and job['nodes']==digest(out/'nodes.jsonl.gz') and
                job['solve']==digest(src/'solve.json') and job['policy']==solved['policy']
                ==digest(src/'joint.npz') and solved['source']==digest(old/'solve.json')
                and job['parent']==solved['parent']==digest(old/'centred.npz'),'Signatures')
        m,_ = jr.ot.c.load(base/'夜间推进_20261223',jr.hs.PLAN['roles'][job['role']])
        with np.load(src/'joint.npz',allow_pickle=False) as saved, np.load(
                old/'centred.npz',allow_pickle=False) as parent:
            checked = set()
            for tag,i,scenario,h,factor in jr.jc.jobs(key):
                prefix = f'curve{i}_'+('main' if factor==1 else 'half')
                cols = [prefix+'_'+k for k in ('state','value','slope','square')]
                require(solved['cases'][tag]['curve']==cols,'Dated bank')
                bank = [saved[k] for k in cols]
                if prefix not in checked:
                    near(bank[0],parent[f'i{i}_t24_state'][3:],0.)
                    near(bank[3][-1],0.,0.)
                    for t in (3,4,23):
                        directions(m,bank,t,1.e-4*factor)
                    checked.add(prefix)
                verify(m,job['sign'],i,scenario,h,saved[tag],bank,job['results'][tag])
            if key in EXTRA:
                delta = abs(saved['i3_baseline']-saved['i3_half_step']).max()
                require(delta>0.,'Duplicated sensitivity')
                print(key,'half-step max normalized control change',delta)
        print(key,'checked',len(job['results']),flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
