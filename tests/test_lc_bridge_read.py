"""Portable checks and a separate level replay of the dated transition archives."""
import gzip
from io import StringIO
from itertools import combinations_with_replacement as combinations
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import bridge_read as br
from scripts.lc_evidence.record import check_hashes, digest, read, require
from tests.test_lc_high_read import euler, near


DESIGNS = {'A':(10,2304,[18,14,12,7,4],8192),'B':(25,3008,[20,17,13,8,5],12288)}
KEEP = [k for k in range(27) if k not in (3,14,15,16)]
BOND = [f'E35.bond_euler_WID[{j}]' for j in range(3)]+['E35.bond_euler_F']
FUTURES = ['E22.futures_'+k for k in ('I','D','F_subgradient')]


def draws():
    rng = np.random.default_rng(202612232023)
    return rng.integers(16,size=(16,40)),np.sort(rng.choice(16**4,512,replace=False))


def accepted(r):
    return max(map(abs,r['raw'].values()))<=1.e-8 and r['floor']>0. and r['settlement']<=1.e-12


class BridgeRead(unittest.TestCase):
    def test_archives(self):
        both = read(br.OUT)
        self.assertEqual(set(both),set(DESIGNS))
        for k,(start,n,dims,end) in DESIGNS.items():
            a = br.validate(both[k])
            self.assertEqual(a['plan'],dict(paths=16,months=40,seed=202612232023,
                             extra=512,tree=3,limit=1.e-8,settlement=1.e-12,join=20))
            self.assertEqual(a['training'],dict(key='reference_0',i=3,scenario='baseline',
                seed=202612230202,tail=20,terms=960,n=n,dims=dims,start=start,endterms=end))
            self.assertEqual(a['approx']['n'],end)
            self.assertLess(max(a['solver']['raw']),1.e-11)
            self.assertLess(max(a['solver']['scaled']),3.e-9)
            w = a['paths']
            self.assertEqual(w['tape'],draws()[0].tolist())
            self.assertEqual([q['bad'] for q in a['tree'].values()],[0]*4)
            self.assertEqual((w['extra']['n'],w['extra']['bad']),(512,0))
            # Regression for these frozen archives. Count the join separately.
            self.assertEqual((w['full'],w['exit']),(0,3 if k=='A' else 6))
            self.assertEqual(min(w['first']),6)
            self.assertLess(max(w['first']),19)
            self.assertEqual([sum(w['dated'][str(t)]['bad'] for t in range(lo,hi))
                              for lo,hi in ((3,19),(19,20),(20,40))],
                              [79,10,51] if k=='A' else [80,9,51])
            for j in range(3,40):
                rec = w['dated'][str(j)]
                self.assertEqual(rec['bad']==0,rec['peak']<=1.e-8)
                self.assertGreater(rec['slack'],0.)
                self.assertLessEqual(rec['cash'],1.e-12)

    def test_failure_indices(self):
        # If a non-contiguous t4 sample fails, the stored x must correspond
        # to its original base-16 history, not its ordinal in the sample.
        mock = dict(br.PLAN,paths=2,months=4,extra=3)
        def probe(m,rules,t,x):
            row = dict(peak=2.e-8,floor=.02,settlement=1.e-15,
                       raw={'E35.F':2.e-8,'E22.I':0.,'innovation':0.,'stock_interior':0.})
            return [row]*len(x),np.repeat(x[:,None],16,axis=1)
        out = StringIO()
        with patch.object(br,'PLAN',mock),patch.object(br,'probe',probe):
            info = br.validate_paths(None,None,None,np.arange(4096)[:,None],
                                     np.arange(1024)[:,None],out)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(info['first'],[3,3])
        self.assertEqual(len(rows),5)
        self.assertGreater(max(row['index'] for row in rows[:3]),2)
        for row in rows[:3]:
            self.assertEqual(row['x'],[row['index']])
        for row,tape in zip(rows[3:],info['tape'],strict=True):
            self.assertEqual(row['x'],[256*tape[0]+16*tape[1]+tape[2]])


def recount(stream,tag,t,indices,original):
    """Check every row, including rows after the first failure. Retain compact FOC data."""
    seen = []
    hi = dict(peak=0.,bonds=0.,stock=0.,futures=0.,cash=0.)
    floor,worst = np.inf,(-1.,'')
    for index in indices:
        line = json.loads(next(stream))
        require((line['tag'],line['t'],line['index'])==(tag,t,index),'History order')
        r = line['result']
        v = r['raw']
        require(np.isfinite([*v.values(),r['floor'],r['settlement']]).all(),'Finite')
        require(r['settlement']==v['settlement'] and abs(v['innovation'])<1.e-12,
                'Cash and innovation')
        candidate = max((abs(y),k) for k,y in v.items())
        require(candidate[0]==r['peak']==abs(v[r['binding']]),'Peak')
        worst = max(worst,candidate)
        floor = min(floor,r['floor'])
        for k,y in dict(peak=candidate[0],cash=r['settlement'],stock=abs(v['stock_interior']),
                        bonds=max(abs(v[j]) for j in BOND),
                        futures=max(abs(v[j]) for j in FUTURES)).items():
            hi[k] = max(hi[k],y)
        bad = not accepted(r)
        require(bad==('x' in line),'Failure retained')
        if t>=19:
            require(len(r['branch_ledger'])==len(r['branch_floor'])==16,'Full support')
            if bad:
                require(r['x']==line['x'],'Failure state')
        seen.append(dict(bad=bad,x=line.get('x',r.get('x')),forecast=r['forecast'],
                    basis=r['basis'],values={k:v[k] for k in BOND+FUTURES+['stock_interior']}))
    result = dict(n=len(seen),bad=sum(a['bad'] for a in seen),worst=worst[1],slack=floor,**hi)
    require(result==original,'Row totals '+str((tag,t)))
    return seen


def archive(out,v):
    tape,ids = draws()
    p = v['paths']
    with gzip.open(out/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
        tree = [recount(stream,'tree',t,range(16**t),v['tree'][str(t)]) for t in range(4)]
        extra = recount(stream,'four',4,ids,p['extra'])
        days = {t:recount(stream,'paths',t,range(16),p['dated'][str(t)]) for t in range(3,40)}
        require(not stream.readline(),'Archive trailing rows')
    first = [next((t for t in days if days[t][j]['bad']),None) for j in range(16)]
    exit_count = sum(not any(days[t][j]['bad'] for t in range(19,40)) for j in range(16))
    require(first==p['first'] and first.count(None)==p['full'] and exit_count==p['exit'],
            'Failure dates, first and all later visits')
    return tree,extra,days,tape,ids


def features(dims):
    return [np.array(list(combinations(range(d),order))) for order,d in enumerate(dims,1)]


def rule(m,f,bank,src,fit,plan,t):
    """Direct powers with the original state coordinates, independent of split cubic tables."""
    file = src/f'rule{t}.npz'
    require(digest(file)==fit[str(t)]['rule'],'Dated policy')
    with np.load(file,allow_pickle=False) as a:
        P,B,ids = a['P'],a['coef'],a['ids']
    require(len(ids)==(960 if t>=plan['start'] else 0),'Policy type')
    powers = features(plan['dims'])
    require(P.shape==(24,plan['dims'][0]) and B.shape==(1+sum(map(len,powers)),26),'Dimensions')
    xbar,v,H,C = (u[t-3] for u in bank)
    if len(ids):
        require(np.all(np.diff(ids)>0),'Distinct terms')
        terms = f.adjusted.__globals__['jets'].js.indices(6)[ids]
        coef = m.prepared[:,ids].T
        xbar = m.base
    else:
        pairs = features([23,23])[1]

    def evaluate(x):
        price = np.full(len(x),m.c0.spot*(1.+v[4]))
        for _ in range(4):
            delta = x-xbar
            delta[:,12:14] += (x[:,14:16]*(price-x[:,16])[:,None]
                              -xbar[14:16]*(price-xbar[16])[:,None])
            z = delta[:,KEEP]/m.widths[KEEP]
            if len(ids):
                ke = x[:,6]+x[:,9:11]@m.p.ramp_weights
                z[:,5] = m.k0*(1.-m.k0/ke)/m.widths[6]
                u = np.prod(np.column_stack((z,np.ones(len(z))))[:,terms],axis=2)@coef
            else:
                u = v+z@H.T+np.prod(z[:,pairs],axis=2)@C.T
            y = np.column_stack((z,np.ones(len(z))))@P
            u += np.column_stack([np.ones(len(z)),*[np.prod(y[:,i],axis=2) for i in powers]])@B
            old,price = price,m.c0.spot*(1.+u[:,4])
        require(np.max(abs((x[:,14:16]-xbar[14:16])*(price-old)[:,None]))<=1.e-12,
                'Price and inherited settlement')
        return u
    return evaluate


def verify(m,x,z,child,rows):
    """Independent discount factors, inventory adjustment, futures payoffs and mean price."""
    for k,v in euler(m,x,z,child).items():
        near(v,[a['values'][k] for a in rows],2.e-11)
    near(z['forward']-z['spot'],[a['basis'] for a in rows],2.e-11)
    near(child['spot'].reshape(len(x),16).mean(1),[a['forecast'] for a in rows],2.e-11)
    for state,row in zip(x,rows,strict=True):
        if row['x'] is not None:
            near(state,row['x'],2.e-10)


def replay(m,f,bank,src,out,v):
    tree,extra,days,tape,ids = archive(out,v)
    fit,plan = read(src/'fit.json'),v['training']
    rules = {t:rule(m,f,bank,src,fit,plan,t) for t in range(3,20)}
    with np.load(out/'opening.npz',allow_pickle=False) as a:
        layers = a['layers']
    require(layers.shape==(73,26),'Opening layers')

    def evaluate(t,x):
        if t>=20:
            return f(x)
        u = np.vstack([rules[t](x[j:j+128]) for j in range(0,len(x),128)])
        return br.wp.operating(m,x,u)

    x = m.base[None].copy()
    x[0,:4] += m.eps[0]*m.p.shock_scales
    x[0,18] += .50*m.c0.q
    rank = np.array([0])
    for t in range(3):
        z = br.wp.operating(m,x,layers[(8**t-1)//7+rank])
        y = m.successors(x,z).reshape(-1,27)
        rank = (rank[:,None]*8+np.arange(16)//2).ravel()
        g = (br.wp.operating(m,y,layers[(8**(t+1)-1)//7+rank]) if t<2 else evaluate(3,y))
        verify(m,x,z,g,tree[t])
        x = y
    x3 = x
    # Recreate all t3 decisions. Recheck dynamic conditions for the first
    # and final 16 histories and every sampled child at t4.
    z = evaluate(3,x3)
    x4 = m.successors(x3,z).reshape(-1,27)
    pick = np.r_[0:16,4080:4096]
    verify(m,x3[pick],{k:a[pick] for k,a in z.items()},
           evaluate(4,x4.reshape(-1,16,27)[pick].reshape(-1,27)),[tree[3][j] for j in pick])
    q = evaluate(4,x4[ids])
    verify(m,x4[ids],q,evaluate(5,m.successors(x4[ids],q).reshape(-1,27)),extra)

    x = x3[(tape[:,0]*16+tape[:,1])*16+tape[:,2]]
    for t in range(3,40):
        z = evaluate(t,x)
        y = m.successors(x,z)
        for state,row in zip(x,days[t],strict=True):
            if row['x'] is not None:
                near(state,row['x'],2.e-10)
        # Full 16-way unmerged comparisons. After t18 re-evaluate ticket
        # zero each month and verify all 16 actual states even after failure.
        count = 16 if t<19 else 1
        child = evaluate(t+1,y[:count].reshape(-1,27))
        verify(m,x[:count],{k:a[:count] for k,a in z.items()},child,days[t][:count])
        x = y[np.arange(16),tape[:,t]]


def local(folder):
    public = read(br.OUT)
    base = folder.parent
    parent = read(br.rr.OUT)['jobs']['reference_0']
    official = base/'夜间推进_20261223'
    m,f = br.cn.c.load(official,br.rr.hs.PLAN['roles']['reference'])
    d = base/'高库存持续降载_20261223'/'高库存求解D'/'reference_0'
    require(digest(d/'joint.npz')==parent['policy'] and digest(d/'solve.json')==parent['solve'],
            'D coefficients')
    require(digest(d.parent.parent/'高库存求解B'/'reference_0'/'centred.npz')==parent['parent'],
            'Reference graph')
    with np.load(d/'joint.npz',allow_pickle=False) as a:
        bank = [a['curve3_main_'+k] for k in ('state','value','slope','square')]
    for k in DESIGNS:
        src,out = folder/('过渡'+k),folder/('过渡复核2'+k)
        v = br.validate(public[k])
        require(v==read(out/'audit.json'),'Public/private summaries')
        for sig,file in [('design',src/'plan.json'),('fit',src/'fit.json'),
                         ('nodes',out/'nodes.jsonl.gz'),('opening',out/'opening.npz')]:
            require(digest(file)==v[sig],sig)
        design = read(src/'plan.json')
        check_hashes(design,br.cn.FILES)
        fit = read(src/'fit.json')
        require(design['plan']==v['training'] and fit['boundary']==v['approx'] and
                max(fit[str(t)]['trace'][-1] for t in range(3,20))==v['training_peak'],'Fit')
        replay(m,f,bank,src,out,v)
        print(k,'5473 rows checked, all path states and failure dates replayed',flush=True)


if __name__=='__main__':
    if '--local' in sys.argv:
        local(Path(sys.argv[2]))
    else:
        unittest.main()
