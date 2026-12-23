"""Verify line bounds by LP and bisection; replay sample material accounts from frozen decisions."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import line_availability as la
from scripts.lc_evidence.record import mapped, months, read, require, rows


class TestLines(unittest.TestCase):
    def test_release(self):
        v = la.validate(read(la.OUT))
        for r in v['cases'].values():
            self.assertGreater(r['profiles']['utilization']['direction']['extended']['peak'][0],0.)
            self.assertGreater(r['relative']['decrease_minimum'][1],0.)
            self.assertTrue(all(i>0 for i in r['outside']['utilization']))
            self.assertTrue(all(c['sc']['gap'][0]>0 and c['mica']['unused'][0]>0
                                for c in r['ledger'].values()))

    def test_bounds(self):
        rng = np.random.default_rng(12774)
        x = rng.normal(size=(28,3))
        x[1] = x[1,0]
        x[2,2] = x[2,1]
        l = rng.normal(size=x.shape)
        h = l+rng.uniform(size=x.shape)
        result = la.gap((l,h),x[None])
        for j,(z,a,b) in enumerate(zip(x,l,h,strict=True)):
            # Minimize twice the largest interval deviation after a free shift.
            M = np.vstack([np.column_stack([z,np.ones(3),-np.ones(3)]),
                           np.column_stack([-z,-np.ones(3),-np.ones(3)])])
            for label,scale in [('fixed',(1.,1.)),('direction',(0.,None))]:
                fit = linprog([0.,0.,2.],A_ub=M,b_ub=np.r_[b,-a],
                              bounds=[scale,(None,None),(0.,None)])
                self.assertTrue(fit.success)
                self.assertAlmostEqual(fit.fun,result[label][0,j],places=10)

    def test_identity(self):
        x = np.array([[.5,.4,.3],[.3,.4,.5]])
        v = la.gap((x,x),np.array([x,-x]))
        np.testing.assert_allclose(v['direction'],[[0.,0.],[.2,.2]])
        np.testing.assert_allclose(v['fixed'],[[0.,0.],[.4,.4]])
        with self.assertRaises(ValueError):
            la.growth(x,1.)

    def test_feed(self):
        q = np.ones((4,3))*100.
        y = np.ones((1,4,2))
        initial,low,high = la.feed(q,[y,None,None,None,y,None,y],'month')
        np.testing.assert_allclose(low[0,:,0],np.arange(1,4)*(95/105-1))
        np.testing.assert_allclose(high[0,:,0],np.arange(1,4)*(105/95-1))
        self.assertEqual(initial[0,0,1],1.)


def bisect(y,lo,hi):
    """Given a spread, find the interval of scales admitting a common shift."""
    left = np.zeros(y.shape[:2])
    right = np.full_like(left,np.inf)
    feasible = np.ones_like(left,dtype=bool)
    for i in range(3):
        for j in range(i):
            for a,b in [(i,j),(j,i)]:
                diff = y[:,:,a]-y[:,:,b]
                d = lo[:,a]-hi[:,:,b]
                left = np.maximum(left,np.divide(d,diff,out=np.zeros_like(left),where=diff>0))
                right = np.minimum(right,np.divide(d,diff,out=np.full_like(right,np.inf),where=diff<0))
                feasible &= (diff!=0)|(d<=0)
    return feasible & (left<=right)


def verify_growth(x,lo,hi,result):
    left = np.zeros(x.shape[:2])
    right = np.maximum(0.,np.max(lo-x,2)-np.min(hi-x,2))
    np.testing.assert_allclose(right,result['fixed'],rtol=0.,atol=1.e-11)
    for _ in range(45):
        mid = (left+right)*.5
        ok = bisect(x,lo,hi+mid[:,:,None])
        left,right = np.where(ok,left,mid),np.where(ok,mid,right)
    np.testing.assert_allclose(right,result['direction'],rtol=0.,atol=1.e-10)


def check_tape(base,key):
    tag = la.wr
    home = base/'夜间推进_20261223'
    case = read(tag.OUT)['cases'][key]
    q = np.full((256,17,3),np.nan)
    c = np.full((256,17,1),np.nan)
    signs = np.full((256,69),-1,dtype=int)
    for item in rows(home/'双窗实物B'/key/'rows.csv',case['rows']):
        i,t = int(item['path']),int(item['t'])
        signs[i,t] = int(item['sign'])
        if t>=52:
            q[i,t-52] = [float(item['q_'+k]) for k in ('sc','mica','salt')]
            c[i,t-52] = float(item['capacity'])
    require(np.min(q)>0 and np.min(c)>0 and signs.min()>=0,'Complete archive')
    return q,c,signs


def selected(base,key,signs):
    root = base/'夜间推进_20261223'
    tr = la.mc.tr
    with tr.settings() if key in tr.KEYS else nullcontext():
        m,rule,_ = tr.pr.load_rule(key,root/'原料投影政策',root/'原料随机')
    count = len(signs)
    state = np.tile(m.base,(count,1))
    state[:,:4] = state[:,:4]+m.eps[signs[:,0]]*np.asarray(m.p.shock_scales)
    result = []
    for t in range(69):
        z = rule(state)
        if t>=65:
            q = np.column_stack([z['q_sc'],z['q_mica']])
            a = np.column_stack([z['a_sc'],z['a_mica'],z['a_salt']])*m.shares
            start = (1.+state[:,-2:])*m.feed0
            end = (1.+z['raw_end'])*m.feed0
            result.append((q,a,start,end))
        if t<68:
            state = m.successors(state,z)[np.arange(count),signs[:,t+1]]
    return [np.stack(seq,axis=1) for seq in zip(*result,strict=True)]



def physical_bounds(q,u,summary):
    """Extra local-only checks for physical bounds in the text, without exporting survey levels."""
    sep = (q[-3:,0]-5.)/(q[-4,0]+5.)
    delta = np.log((u[-3:,0]-.5)/(u[-4:-1,0]+.5))-np.log((u[-3:,1]+.5)/(u[-4:-1,1]-.5))
    b = []
    activated = []
    for role,key in la.PLAN['roles'].items():
        m = la.mc.fa.fj.model(la.mc.fa.fj.CASES[key])
        case = summary['cases'][role]
        r = m.c0.q/m.A
        env = case['envelopes']
        upper = env['throughput'][0][2]-env['throughput'][1][0]
        b.append(upper)
        activated.append(env['active'][0][2]+env['capacity'][0][2])
        print(role,'fixed hours, maximum June load',m.usable/sep,
              'anchor initial load',r,'additional activated share',sep*r/m.usable-1.)
    print('minimum increase in relative activated fraction',np.expm1(delta-max(b)))
    print('maximum increase in activated volume',np.expm1(np.arange(1,4)*max(activated)))
    print('monthly changes in utilization, rounding-robust inner range',
          np.log((u[1:]+.5)/(u[:-1]-.5)).min(0),np.log((u[1:]-.5)/(u[:-1]+.5)).max(0))

def local(base,folder):
    summary = read(la.OUT)
    private = {k:rows(folder/k,v) for k,v in summary['local_sha256'].items()}
    raw = mapped(la.sr.cost.panel(base),'month')
    def data(tag):
        return np.array([[float(raw[m][name+'_'+tag]) for name in ('sc','mica','salt')]
                          for m in months('2024-05','2025-09')])
    observed = data('t')
    physical_bounds(observed,data('pct'),summary)
    tape = None
    for role,key in la.PLAN['roles'].items():
        q,c,signs = check_tape(base,key)
        if tape is not None:
            np.testing.assert_array_equal(tape,signs)
        tape = signs
        records = [r for r in private['residuals.csv'] if r['role']==role]
        require([(int(x['path']),x['date']) for x in records]==
                [(i,m) for i in range(256) for m in months('2024-06','2025-09')],'All changes')
        case = summary['cases'][role]
        for field,x,ref,e in [('output',q,observed,5.),('utilization',q/c,data('pct'),.5)]:
            changes = np.log(x[:,1:]/x[:,:-1])
            lo = np.log(ref[1:]-e)-np.log(ref[:-1]+e)
            hi = np.log(ref[1:]+e)-np.log(ref[:-1]-e)
            result = {k:np.array([float(x[field+'_'+k]) for x in records]).reshape(256,16)
                      for k in ('fixed','direction')}
            verify_growth(changes,lo,hi,result)
            for k,t in result.items():
                for label,n in la.PLAN['periods'].items():
                    entry = case['profiles'][field][k][label]
                    peak = np.max(t[:,:n],1)
                    count = np.sum(t[:,:n]>1.e-10,1)
                    np.testing.assert_allclose(entry['peak'],np.percentile(peak,[0,50,100]))
                    np.testing.assert_array_equal(entry['count'],np.percentile(count,[0,50,100]))
        idx = [0,64,128,192]
        output,active,start,end = selected(base,key,signs[idx])
        require((active[:,:,:2]*case['replay']['ceiling']>output).all(),'Equipment ceiling')
        np.testing.assert_allclose(output,q[idx,-4:,:2],atol=1.e-12,rtol=0.)
        records = [r for r in private['materials.csv'] if r['role']==role]
        inflows = []
        for clock,scale in [('month',np.ones(3)),('daily',np.array([31.,31.,30.])/30)]:
            block = [r for r in records if r['clock']==clock]
            require([(int(r['path']),r['route'],r['date']) for r in block]==
                    [(i,k,m) for i in range(256) for k in ('sc','mica')
                     for m in months('2025-07','2025-09')],'All material records')
            def grid(name):
                return np.array([float(r[name]) for r in block]).reshape(256,2,3).transpose(0,2,1)
            mat = grid('initial')
            np.testing.assert_allclose(mat[idx],start[:,[1],:]/output[:,[0],:]+np.zeros_like(mat[idx]),
                                       atol=1.e-11,rtol=0.)
            supply = output[:,1:]+end[:,1:]-start[:,1:]
            for margin,name in [(-5.,'low'),(5.,'high')]:
                target = (observed[-3:,:2]+margin)/(observed[-4,:2]-margin)
                reconstructed = np.cumsum(target-scale[:,None]*supply/output[:,[0]],axis=1)
                np.testing.assert_allclose(grid(name)[idx],reconstructed,atol=1.e-11,rtol=0.)
                # Independently invert all 256 balances. The amount in physical units
                # must be the same for either rounding direction and either clock.
                balances = grid(name)
                inferred = (target-np.diff(balances,axis=1,prepend=0.))/scale[:,None]
                implied_stocks = mat+np.cumsum(inferred-q[:,-3:,:2]/q[:,[-4],:2],axis=1)
                require((inferred>0.).all() and (implied_stocks>0.).all(),'Nonnegative feed path')
                inflows.append(inferred)
                np.testing.assert_allclose(implied_stocks[idx],end[:,1:]/output[:,[0]],
                                           atol=1.e-11,rtol=0.)
            balance = grid('low')[:,:,0]-mat[:,:,0]
            require(np.max(balance[:,:2])<0.<np.min(balance[:,2]),'July and August versus September')
            print(role,clock,'minimum and maximum unmet SC',balance.min(0),balance.max(0))
            for j,route in enumerate(('sc','mica')):
                entry = case['ledger'][clock][route]
                for name,y in [('initial',mat[:,0]),('gap',grid('low')[:,-1]),
                               ('upper',grid('high')[:,-1]),('residual',(grid('low')-mat)[:,-1]),
                               ('need',np.maximum((grid('low')-mat).max(1),0.)),
                               ('unused',np.maximum(-grid('high')[:,-1],0.))]:
                    np.testing.assert_allclose(entry[name],np.percentile(y[:,j],[0,50,100]),
                                               atol=1.e-11,rtol=0.)
        for y in inflows[1:]:
            np.testing.assert_allclose(inflows[0],y,atol=1.e-11,rtol=0.)
    print('Both cases, all 8192 route-month comparisons and eight independent physical replays agree')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        unittest.main()
