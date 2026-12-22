"""Calendar, scheduled news and paired responses. No private files or estimates."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import policy_calendar as pc


WINDOWS = {'short':(53,64),'extended':(53,68)}
LINKS = dict(pq=(0,1),ps=(0,2),now=(0,3),future=(3,4),
             qs=(1,2),lag=(6,1),relative=(0,5),relative_q=(1,5))


def reference(a,scope):
    """Separate scalar month lookups, per-path Pearson and pooled covariance."""
    def row(x,t):
        p = x[t,0]
        rel = (x[t,11]-x[t,10])-(x[t-1,11]-x[t-1,10])
        return [p-x[t-1,0],x[t,1]-x[t-1,1],x[t,2]-x[t-1,2],
                x[t,4]-p,x[t+1,0]-p,rel,x[t-1,0]-x[t-2,0]]
    v = np.array([[row(x,t) for t in range(*scope)] for x in a])
    def stats(cov):
        y = {k:cov[i,j]/np.sqrt(cov[i,i]*cov[j,j]) for k,(i,j) in LINKS.items()}
        y['gap'] = y['now']-y['future']
        return y
    c = np.array([np.cov(x.T) for x in v])
    pooled = c.mean(0)
    per = [stats(r) for r in c]
    flags = np.array([r['pq']>0 and r['ps']<0 and r['now']>0 and r['future']<r['now']
                      for r in per])
    return stats(pooled),np.sqrt(pooled.diagonal()[:6]),per,flags


def manual_impulses(g,eps):
    """Ordinary causal convolution along each history, sign and observation."""
    n,T,_ = eps.shape
    result = np.empty((n,T,13))
    for i,k in np.ndindex(n,13):
        result[i,:,k] = sum(np.convolve(eps[i,:,j],g[:,k,j])[:T] for j in range(4))
    return result


def policy_panel(m,f,tape):
    n,T = tape.shape
    states = np.tile(m.base,(n,1))
    states[:,:4] += m.eps[tape[:,0]]*m.p.shock_scales
    records = []
    levels = np.empty((n,T,13))
    for t in range(T):
        today = f(states)
        for i in range(n):
            r = dict(path=i,t=t,state=json.dumps(states[i].tolist()))
            r.update({k:today[k][i] for k in pc.KEYS})
            records.append(r)
            levels[i,t] = [r[k] for k in pc.KEYS]
        if t+1<T:
            states = m.successors(states,today)[np.arange(n),tape[:,t+1]]
    return records,np.log(levels)


class CalendarChecks(unittest.TestCase):
    def test_months_and_pooling(self):
        panel = pc.target.tm.PANEL
        self.assertEqual((len(panel),panel[0],panel[-1]),(69,'2020-01','2025-09'))
        self.assertEqual(pc.PLAN['dates'],{k:list(v) for k,v in WINDOWS.items()})
        rng = np.random.default_rng(20261223)
        a = rng.normal(size=(5,69,13))
        a += np.arange(69)[None,:,None]*rng.normal(size=(5,1,13))
        for name,(lo,hi) in WINDOWS.items():
            joint = 'core' if name=='short' else 'extended'
            self.assertEqual([panel[lo],panel[hi-1]],pc.target.PLAN['joint'][joint])
            self.assertEqual(panel[lo-2],'2024-04')
            self.assertEqual(panel[hi],'2025-05' if name=='short' else '2025-09')
            scope = (lo,hi)
            actual,each = pc.table(a,scope)
            cor,sd,per,flags = reference(a,scope)
            for k,x in cor.items():
                self.assertAlmostEqual(actual['cor'][k],x,places=12)
                np.testing.assert_allclose(each[k],[r[k] for r in per],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(actual['sd'],sd,rtol=0,atol=1.e-12)
            self.assertEqual(actual['count'],flags.sum())
            self.assertEqual(actual['n'],len(a))
            # Only the lag consumes t0-2 and only the lead consumes t1+1.
            other = a.copy()
            other[:,:lo-2] = -500.
            other[:,hi+1:] = 500.
            other[:,[lo-2,hi],1:] = 40.
            self.assertEqual(pc.table(other,scope)[0],actual)
            for date,key in [(lo-2,'lag'),(hi,'future')]:
                changed = a.copy()
                changed[:,date,0] += 100.
                alt = pc.table(changed,scope)[0]['cor']
                self.assertGreater(abs(alt[key]-cor[key]),1.e-6)
                for name2 in LINKS:
                    if name2!=key:
                        self.assertAlmostEqual(alt[name2],cor[name2],places=12)
        for invalid in [(1,68),(53,69),(53,53)]:
            with self.assertRaises(ValueError):
                pc.table(a,invalid)

    def test_queue_and_news_distortion(self):
        # Explicit amounts from each dated shock, including the last unspent installment.
        cases = [('p','214_buffer',[1.]),('q','214_buffer_front_1',[.75,.25]),
                 ('r','same_all_back_all_energy',np.array([1.,3.])/np.sqrt(10)),
                 ('r','same_all_equal_all_sum',[.5,.5])]
        for profile,amounts in [('early',[3,2,1]),('late',[1,2,3]),('peak',[1,2,1]),('flat',[1,1,1])]:
            cases.append(('t','same_all_'+profile+'_4',np.array(amounts)/sum(amounts)))
        tape = np.random.default_rng(2752).integers(16,size=(3,69))
        for group,key,w in cases:
            with self.subTest(group=group,key=key):
                m = pc.instance(group,key)
                signs = m.eps[tape]
                news = signs[:,:,0]*.01
                x = np.tile(m.center,(*tape.shape,1))
                previous = np.zeros(len(tape))
                for t in range(69):
                    old = m.p.shock_persistence[0]*previous
                    for h in range(1,min(t+1,len(w))):
                        old += w[h]*news[:,t-h]
                    previous = old+w[0]*news[:,t]
                    x[:,t,0] = previous
                    if len(w)>1:
                        x[:,t,21] = old
                    if len(w)>2 and t:
                        x[:,t,22] = w[2]*news[:,t-1]
                self.assertLess(pc.known(x,m,signs),1.e-14)
                for j in [0,21,22][:len(w)]:
                    for t in [0,1,2,68]:
                        bad = x.copy()
                        bad[1,t,j] += .0001
                        with self.assertRaises(ValueError,msg=(key,t,j)):
                            pc.known(bad,m,signs)
                with self.assertRaises(ValueError):
                    pc.known(x,m,np.roll(signs,1,axis=1))

    def test_same_path_second_order_against_tangent(self):
        # A small, newly constructed quadratic fixture exercises the actual rule.
        # This is independent of the publication's private order-six archive.
        key = '214_buffer_late_1'
        engine = pc.ta.qp.engine(key)
        jets = engine.Jets()
        jets.extend()
        m = jets.policy
        self.assertEqual(len(m.real),2)
        engine.prepare(m)
        f = pc.sc.qa.qp.frozen_class(engine)(m,False)
        tape = np.random.default_rng(202612205301).integers(16,size=(4,69))
        matched = dict(pc.ta.driver().tapes())['matched']
        np.testing.assert_array_equal(tape,matched[:4])
        extra = np.random.default_rng(202612231251).integers(16,size=(8,69))
        np.testing.assert_array_equal(dict(pc.ta.driver().tapes())['second'],extra)
        rows,true = policy_panel(m,f,tape)
        g,quality = pc.ms.response(pc.instance('t',key))
        self.assertLess(quality['linear'],1.e-8)
        ref = manual_impulses(g,m.eps[tape])
        np.testing.assert_allclose(pc.convolve(g,m.eps[tape]),ref,rtol=0,atol=1.e-13)
        result,details = pc.history(m,tape,rows[::-1],g)
        self.assertEqual(len(details),len(tape)*2)
        self.assertLess(result['state'],1.e-13)
        for name,scope in WINDOWS.items():
            v = result['periods'][name]
            a,_,linear,first = reference(ref,scope)
            b,_,solved,second = reference(true,scope)
            self.assertEqual(v['flips'],np.count_nonzero(first!=second))
            self.assertEqual(v['linear']['count'],first.sum())
            self.assertEqual(v['nonlinear']['count'],second.sum())
            by_path = [r for r in details if r['window']==name]
            self.assertEqual([r['path'] for r in by_path],list(range(len(tape))))
            self.assertGreater(max(abs(a[k]-b[k]) for k in a),1.e-7)
            for k in a:
                self.assertAlmostEqual(v['linear']['cor'][k],a[k],places=11)
                self.assertAlmostEqual(v['nonlinear']['cor'][k],b[k],places=11)
                self.assertAlmostEqual(v['delta'][k],b[k]-a[k],places=11)
                for i,row in enumerate(by_path):
                    self.assertAlmostEqual(row['tangent_'+k],linear[i][k],places=11)
                    self.assertAlmostEqual(row['solved_'+k],solved[i][k],places=11)
        for damaged in [rows[:-1],rows[:-1]+[rows[0]],
                        rows[:-1]+[dict(rows[-1],q_mica=1.+rows[-1]['q_mica'])],
                        rows[:-1]+[dict(rows[-1],physical=0.)]]:
            with self.assertRaises(ValueError):
                pc.history(m,tape,damaged,g)
        with self.assertRaises(ValueError):
            pc.history(m,tape[::-1],rows,g)

    def test_equal_counts_with_disjoint_passing_paths(self):
        # A deterministic accounting fixture. Demand signs alternate, input signs
        # agree only on path 0. Reversing the Q loading exchanges both memberships.
        m = pc.instance('q','same_all_front_1')
        tape = np.empty((2,69),dtype=int)
        g = np.zeros((69,13,4))
        g[0,[0,2,4,11],0] = [.01,-.01,.02,.01]
        g[0,1,1] = .01
        data = []
        for i in range(2):
            last = lag = 0.
            for t in range(69):
                d = 1 if t%2 else -1
                material = d if i==0 else -d
                tape[i,t] = np.flatnonzero((m.eps==[d,material,1,1]).all(1)).item()
                x = m.center.copy()
                x[21] = m.p.shock_persistence[0]*last+.0025*lag
                x[0] = x[21]+.0075*d
                last,lag = x[0],d
                p,q = np.exp([d*.01,-material*.01])
                unit = q/(2+p)
                row = dict.fromkeys(pc.KEYS,1.)
                row.update(path=i,t=t,state=json.dumps(x.tolist()),spot=p,q=q,physical=1/p,
                           forward=p*p,q_sc=unit,q_salt=unit,q_mica=p*unit)
                data.append(row)
        v,records = pc.history(m,tape,data,g)
        for part in v['periods'].values():
            self.assertEqual(part['nonlinear']['count'],1)
            self.assertEqual(part['linear']['count'],1)
            self.assertEqual(part['flips'],2)
        for row in records:
            sign = 1 if row['path']==0 else -1
            self.assertAlmostEqual(row['tangent_pq'],sign)
            self.assertAlmostEqual(row['solved_pq'],-sign)
        for k in ['pq','ps','now','gap']:
            zero = dict(pq=.2,ps=-.1,now=.4,gap=.3)
            zero[k] = 0.
            self.assertFalse(pc.four(zero))
