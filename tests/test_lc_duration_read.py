"""Portable dated-constraint checks and independent accounting on the saved full trees."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import duration_read as dr
from scripts.lc_evidence.record import check_hashes, digest, read, require


N = dict(t0=1, t1=16, t2=256, t3=4096, probes=8, t4=128)
PROBE = [i*256+j*16+k for i,j,k in product((0,15), repeat=3)]
CASES = dict(baseline=[0,0.,None,0.], loss1=[1,.15,None,0.], loss2=[2,.15,None,0.],
             loss3=[3,.15,None,0.], cap3=[3,0.,.99,0.], joint3=[3,.15,.99,0.],
             tight3=[3,.20,.95,0.], stock02=[0,0.,None,.02], stock04=[0,0.,None,.04])


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-13,equal_nan=False)


def original(row):
    return row['peak'] <= 1.e-8 and row['floor'] > 0. and row['settlement'] <= 1.e-12


class DurationRead(unittest.TestCase):
    def test_receipts(self):
        # Interior, binding, contact with zero shadow, above cap, wrong interior,
        # and a negative multiplier at the claimed upper bound.
        e = dr.receipt_errors(np.array([.90,.95,.95,.97,.88,.95]),
                              np.array([-.2,.1,-.1,.2,-.12,-.25]),2.,.95)
        near(np.max(np.abs(list(e.values())),axis=0)[:3],0.)
        self.assertLess(e['arrival_excess_sc'][3],0.)
        self.assertGreater(e['arrival_product_sc'][4],0.)
        self.assertLess(e['arrival_foc_sc'][5],0.)
        self.assertTrue(np.all(e['arrival_choice_sc'][3:]!=0.))

    def test_gates(self):
        def row(peak=1.e-8,floor=.1,cash=1.e-12):
            return dict(peak=peak,floor=floor,settlement=cash,binding='test')
        rr = [row(),row(peak=1.1e-8),row(floor=0.),row(cash=1.1e-12)]
        r = dr.summary(rr)
        self.assertEqual([i for i,v in enumerate(rr) if not original(v)],r['failed'])
        self.assertEqual(r['failed'],[1,2,3])
        self.assertEqual(r['critical'],1)

    def test_dates(self):
        self.assertEqual(dr.ds.PLAN['cases'],CASES)
        self.assertEqual(dr.ds.PLAN['limits'],[1.e-8,1.e-12])
        self.assertEqual(dr.PLAN['counts'],N)
        self.assertEqual(dr.ds.PLAN['probe'],PROBE)
        for tag,(span,loss,cap,_) in CASES.items():
            dates = [(loss,cap) if t<span else (0.,None) for t in range(3)]
            self.assertEqual(dr.ds.calendar(tag),dates)

    def test_public(self):
        info = dr.validate(read(dr.OUT))
        self.assertEqual(list(info['jobs']),[r+'_'+s for r in ('reference','alternative')
                                              for s in ('0','14')])
        for key,j in info['jobs'].items():
            self.assertEqual(list(j['archive']),[k+'.json' for k in CASES])
            self.assertEqual(list(j['cases']),list(CASES))
            for tag,y in j['cases'].items():
                self.assertEqual({k:g['n'] for k,g in y['groups'].items()},N)
                self.assertEqual(y['passed'],all(g['peak']<=1.e-8 and g['slack']>0.
                                 and g['cash']<=1.e-12 for g in y['groups'].values()))
                span,_,cap,_ = CASES[tag]
                for t,a in enumerate(y['levels']):
                    self.assertTrue(np.isfinite(list(a.values())).all())
                    if t>=span or cap is None:
                        self.assertEqual((a['rationed'],a['mu']),(0,0.))
                    else:
                        self.assertLessEqual(a['buy_sc'],cap+1.e-13)
                        if a['rationed']==16**t:
                            near(a['buy_sc'],cap)
                        self.assertGreaterEqual(a['mu'],0.)


def groups(data,summary):
    """Recompute every maximum and failure list directly from the 4,505 ledgers."""
    ok = True
    for key,n in N.items():
        rows = data[key]
        require(len(rows)==n,'Lost rows')
        for row in rows:
            r = row['raw']
            require(max(map(abs,r.values()))==row['peak']==abs(r[row['binding']]),'Peak')
            require(row['settlement']>=0.,'Cash sign')
        top = max(range(n),key=lambda i:rows[i]['peak'])
        failed = [i for i,r in enumerate(rows) if not original(r)]
        want = dict(n=n,critical=top,binding=rows[top]['binding'],failed=failed,
                    peak=rows[top]['peak'],slack=min(a['floor'] for a in rows),
                    cash=max(a['settlement'] for a in rows))
        require(want==summary['groups'][key],'Node gates')
        ok &= not failed
    require(ok==summary['passed'],'Case gates')


def ledger(m,x,b,loss,cap,metric,y,reports):
    """Reference assembly with no quota. Reprice purchases and infer both bond changes."""
    y0 = (1.+b[:,:24])*m.positive_anchor
    h = b[:,24:]+m.base[m.hslice]
    pre = dr.ot.c.recover(m,x,y0,np.column_stack([h,-h.sum(1)]),[0.,loss,0.],0.)
    z = dr.ot.operating(m,x,b,loss,cap)
    near(z['availability'],np.tile(m.usable*np.array([1.,1.-loss,1.]),(len(x),1)))
    near(z['window'],0.)
    toll = z['toll'][:,None]*m.mix
    near(toll,np.column_stack([z['toll_'+k] for k in ('sc','mica','salt')]))
    gross = np.column_stack([z['q_'+k] for k in ('sc','mica','salt')])
    near(z['q'],gross.sum(1))
    unit = (m.shares-m.mix*m.tau*m.c0.commitment*(1-m.e+m.e/m.p.inventory_survival)
            /m.c0.q)[:2]*m.c0.q
    use = (gross[:,:2]-toll[:,:2])/unit
    pressure = z['raw_rho']
    free = 1.+pressure/m.kR
    buy = free.copy()
    mu = np.zeros(len(x))
    if cap is not None:
        buy[:,0] = np.minimum(free[:,0],cap)
        mu = m.kR*np.maximum(free[:,0]-cap,0.)
        near(mu*(cap-buy[:,0]),0.)
    near(pressure-m.kR*(buy-1.),np.column_stack([mu,np.zeros_like(mu)]))
    end = x[:,25:]+buy-use
    for k,v in [('use',use),('buy',buy),('start',x[:,25:]),('end',end)]:
        near(z['raw_'+k],v)
        for i,line in enumerate(('sc','mica')):
            near(metric[k+'_'+line],v[:,i].mean())
    near(metric['mu'],mu.mean())
    require(metric['rationed']==int((mu>1.e-12).sum()),'Shadow count')
    near(z['raw_cost'],.5*(m.kR*(buy-1.)**2+m.kB*end**2)@unit)
    difference = z['raw_cost']-pre['raw_cost']
    for k in ('line_expense','dispatch_cost','cq'):
        near(z[k]-pre[k],difference)
    near(z['bond_price'][:,None]*(z['next_bonds']-pre['next_bonds']),
         difference[:,None]*np.array([0.,-1.,0.,1.]))
    near(z['bond_price']*(z['raw_bond_sum']-pre['raw_bond_sum']),-difference)
    near(z['next_bonds'].sum(1),0.)
    near(y,m.successors(x,z).reshape(-1,m.ns))
    near(y[:,25:],np.repeat(end,16,axis=0))
    near(y[:,11:14],np.repeat(z['next_bonds'][:,:3],16,axis=0))
    for k in ('spot','forward','q','inv','toll','q_sc','q_mica','q_salt','hurry','physical'):
        near(metric[k],z[k].mean())
    for row in reports:
        active = cap is not None
        require(all((k in row['raw'])==active for k in ('arrival_product_sc','arrival_excess_sc',
                    'arrival_dual_sc','arrival_choice_sc')),'Wrong quota dates')
    return z


def one(m,f,sign,tag,v,tree,summary):
    raw = tree['raw']
    groups(raw,summary)
    span,loss,cap,stock = CASES[tag]
    nodes = [np.asarray(x) for x in tree['nodes']]
    require([a.shape for a in nodes]==[(n,27) for n in (1,16,256,4096,128)],'Full states')
    start = m.base.copy()
    start[:4] += m.eps[sign]*m.p.shock_scales
    start[18] += stock*m.c0.q
    near(start,nodes[0][0])
    controls = []
    for t in range(3):
        ids = [sum((j//2)*8**i for i,j in enumerate(reversed(path)))
               for path in product(range(16),repeat=t)]
        b = v[np.asarray(ids)+(0,1,9)[t]]
        e = ledger(m,nodes[t],b,loss if t<span else 0.,cap if t<span else None,
                   summary['levels'][t],nodes[t+1],raw['t'+str(t)])
        controls.append(e)
    for t in (0,1):
        now,later = controls[t:t+2]
        w = m.p.beta*(later['consumption'][:,1]/np.repeat(now['consumption'][:,1],16))**(-m.p.gamma[1])
        euler = now['raw_rho'] + m.kB*now['raw_end'] - (w[:,None]*later['raw_rho']).reshape(-1,16,2).mean(1)
        near(euler,[[r['raw']['reserve_euler_'+k] for k in ('sc','mica')] for r in raw['t'+str(t)]])
    # Check that no duration restriction is propagated past t2. Direct G6 call
    # at the eight fixed histories, with their 128 saved date-four successors.
    end = nodes[3][PROBE]
    tail = f(end)
    near(nodes[4],m.successors(end,tail).reshape(-1,m.ns))
    near(tail['raw_buy'],1.+tail['raw_rho']/m.kR)
    near(tail['forward'],[r['forecast']-r['premium'] for r in raw['probes']])
    for k in ('t3','probes','t4'):
        require(all('arrival_choice_sc' not in r['raw'] for r in raw[k]),'Quota in tail')


def local(base):
    d = base/'高库存持续降载_20261223'
    info = dr.validate(read(dr.OUT))
    for key,job in info['jobs'].items():
        src,out = d/'持续求解A'/key,d/'持续复核A'/key
        plan = read(src/'solve.json')
        check_hashes(plan,dr.ds.FILES)
        require(job==read(out/'audit.json') and job['solve']==digest(src/'solve.json') and
                plan['policy']==job['policy']==digest(src/'duration.npz'),'Provenance')
        m,f = dr.ot.c.load(base/'夜间推进_20261223',dr.ds.PLAN['roles'][job['role']])
        with np.load(src/'duration.npz',allow_pickle=False) as saved:
            require(saved.files==list(CASES),'Saved calendar')
            for tag,summary in job['cases'].items():
                path = out/(tag+'.json')
                require(digest(path)==job['archive'][path.name],'Archive hash')
                one(m,f,job['sign'],tag,saved[tag],read(path),summary)
                print(key,tag,summary['passed'],flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
