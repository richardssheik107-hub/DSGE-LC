"""An independent calendar LP and a day-by-day inventory check, without the event solver."""
import argparse
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import custody_clock as cc
from scripts.lc_evidence.record import digest, read, require, rows


def removal(nodes, endings, d, outflows):
    """Book all of an interval's removals on its first admissible day.

    A flow between stock nodes a and b belongs to (a, b]. The whole interval
    can clear on a+1 in the absence of daily throughput limits. This is the
    most favourable gross bound, even crediting losses. For d=0 no flow counts.
    """
    earliest = [a+timedelta(days=1) for a in nodes[:-1]]
    votes = np.array([[0 < (dt-end).days <= d for dt in earliest] for end in endings[:-1]])
    require(not (votes.sum(0)>1).any(), 'Overlapping clearance windows')
    return votes@outflows


def accounts(base, sample, shift):
    """Rebuild the dated flows, both surveys, order ledger and ore caps from source rows."""
    panel, stocks, output = cc.pb.load(base)
    lo, hi = cc.sb.WINDOWS[sample]
    obs = [r for r in panel if lo <= r['month'] <= hi]
    def following(stamp):
        m = date.fromisoformat(stamp+'-01')
        return (m+timedelta(days=32)).replace(day=1)-timedelta(days=1)
    ends = [following(r['month']) for r in obs]
    begin = date.fromisoformat(lo+'-01')-timedelta(days=1)
    visits = {k+timedelta(days=shift):v for k,v in stocks.items()}
    visits = {k:v for k,v in visits.items() if begin < k <= ends[-1]}
    days = sorted(output)
    weeks = [(l,r) for l,r in zip(days,days[1:]) if l>=begin and r<=ends[-1] and (r-l).days==7]
    nodes = sorted({begin,*ends,*visits,*(d for w in weeks for d in w)})
    nr,n = len(nodes),len(ends)
    k = 2*nr-1
    unit = np.eye(k+4*n+3)
    flow, stocks = unit[:nr-1],unit[nr-1:k]
    inv,early,batch = unit[k:k+3*n].reshape(3,n,-1)
    order,aux,t = unit[k+3*n:-2],unit[-2],unit[-1]
    y = np.stack([stocks[nodes.index(day)] for day in ends])
    removed = stocks[:-1]+flow-stocks[1:]
    A = [-removed]
    b = [np.zeros(nr-1)]
    def le(mat,lim=0.):
        mat = np.atleast_2d(mat)
        A.append(mat)
        b.append(np.broadcast_to(lim,len(mat)))
    scale = np.mean([float(r['book_volume']) for r in obs])
    def interval(l,r):
        return np.array([l<day<=r for day in nodes[1:]])@flow
    def printed(row,amount):
        le(row,(amount+.5)/scale)
        le(-row,(.5-amount)/scale)
    for day,level in visits.items():
        printed(stocks[nodes.index(day)],level)
    for l,r in weeks:
        printed(interval(l,r),output[r])
    q = np.stack([interval(l,r) for l,r in zip([begin]+ends[:-1],ends,strict=True)])
    for j,r in enumerate(obs):
        value = float(r['book_volume'])
        printed(q[j],value)
        qty,half,stock = [float(r[s]) for s in ('volume','half','text')]
        le(inv[j], (stock+.5)/(qty-half)*(value+.5)/scale)
        le(-y[j],-(stock-.5)/(qty+half)*(value-.5)/scale)
    a,e,h,lag,toll = cc.sw.A,cc.sw.E,cc.sw.H,cc.sw.L,cc.sw.T
    eq = np.vstack([y-inv-early-batch, a*early-e*(lag*order[:-1]+(1.-lag)*order[1:]),aux])
    due = a*early[:-1]/e
    fresh = (1.-e)*due
    made = early+np.vstack([(1.-e)*(1.-lag)*order[0],fresh])
    transferred = q[1:]+a*(inv+early)[:-1]-(inv+early)[1:]
    le(due-transferred)
    le(toll*fresh-(1.-h)*(transferred-a*early[:-1]))
    le(made-q)
    le(batch[1:]-transferred)
    ore,_ = cc.sb.sc.blocks(base/'第一阶段_产业依据与方程检验/研究复核')
    for j,w in enumerate(cc.sb.PLAN['weights']):
        cap = [(ore[r['month']][2-j]+.5)/scale for r in obs]
        le(w*toll*made,cap)
    return dict(nodes=nodes,ends=ends,q=q,inv=inv,early=early,b=batch,t=t,out=removed,
                matrix=np.vstack(A),rhs=np.hstack(b),equal=eq)


def model_rows(z,role,prior):
    if role=='unrestricted':
        return z['matrix'],z['rhs']
    if role=='relaxed':
        i,e = cc.PLAN['relaxation']
        bounds = (0.,i,0.,e)
    else:
        bounds = prior['bands'][cc.PLAN['roles'][role]]
    i,j,e,f = bounds
    rows_ = np.vstack([i*z['q']-z['inv'], z['inv']-j*z['q'], e*z['q']-z['early'],
                       z['early']-f*z['q']])
    return np.vstack([z['matrix'],rows_]),np.r_[z['rhs'],np.zeros(len(rows_))]


def minimum(obj,A,b,E):
    v = linprog(obj,A_ub=A,b_ub=b,A_eq=E,b_eq=np.zeros(len(E)),method='highs-ipm',
                options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9,
                         'ipm_optimality_tolerance':1.e-11})
    require(v.success,'Independent calendar optimization')
    return float(v.fun)


def local(base, folder):
    report = cc.validate(read(folder/'audit.json'))
    if cc.OUT.exists():
        require(report==read(cc.OUT),'Published result and local copy')
    prior = read(cc.sw.OUT)
    for k,h in report['hashes'].items():
        require(digest(folder/k)==h,k)
    lines = rows(folder/'scores.csv')
    scores = {(r['job'],int(r['day'])):r for r in lines}
    checked, forced, losses = 0,0,[0.]
    with np.load(folder/'balances.npz',allow_pickle=False) as archive:
        labels = []
        for w,group in report['windows'].items():
            for offset,models in group.items():
                z = accounts(base,w,int(offset))
                for role,r in models.items():
                    tag = f'{w}_{offset}_{role}'
                    labels.append(tag)
                    vecs = archive[tag]
                    require(vecs.shape==(len(cc.PLAN['days']),len(z['t'])) and
                            np.isfinite(vecs).all(), 'All daily witnesses')
                    A,b = model_rows(z,role,prior)
                    eq = z['equal']
                    losses.extend([-vecs.min(),(vecs@A.T-b).max(),abs(vecs@eq.T).max()])
                    for d,x in enumerate(vecs):
                        row = scores[tag,d]
                        amount = z['b']@x
                        # Day-wise upper bound is a sum of actual nonnegative outflows.
                        credit = removal(z['nodes'],z['ends'],d,z['out'])
                        gap = z['b'][:-1]-credit
                        value = max(0.,max(gap@x))
                        optimum = minimum(z['t'],np.vstack([A,gap-z['t']]),
                                          np.r_[b,np.zeros(len(gap))],eq)
                        losses.extend([abs(optimum-r['days'][d]),abs(x[-1]-value),
                                       abs(amount.max()-float(row['peak'])),
                                       abs(x[-1]-float(row['gap'])),abs(value-optimum)])
                        if str(d) in r['forced']:
                            months = [end.strftime('%Y-%m') for end,g in zip(z['ends'][:-1],gap,strict=True)
                                      if minimum(g,A,b,eq)>cc.PLAN['eps']]
                            require(months==r['forced'][str(d)], 'Individually forced dates')
                            forced += len(gap)
                        checked += 1
        require(labels==archive.files and len(lines)==len(scores)==checked, 'One row per day')
    print('Vectors, independent individual LPs, largest discrepancy',checked,forced,max(losses))
    require(max(losses)<1.e-8,'Independent removal test')


class Pickup(unittest.TestCase):
    def test_cutoff_inside_interval_and_exactly_on_endpoint(self):
        dates = [date.fromisoformat(x) for x in
                 ['2023-12-31','2024-01-31','2024-02-03','2024-02-10','2024-02-29',
                  '2024-03-01','2024-03-31']]
        n = len(dates)
        stock = np.array([5.,6.,3.,6.,4.,4.,4.])
        prod = np.array([50.,1.,10.,3.,2.,0.])
        # Outflows for the first three February intervals are 4, 7 and 5.
        out = stock[:-1]+prod-stock[1:]
        ends = [dates[1],dates[4],dates[-1]]
        x = np.r_[prod,stock,20.,9.,50.]
        eye = np.eye(len(x))
        acc = dict(custody=eye[-3:],reported=eye[n-1+np.array([1,4,6])])
        z = dict(months=['2024-01','2024-02','2024-03'])
        for day,maximum in [(0,0.),(1,4.),(3,4.),(4,11.),(10,11.),(11,16.),(28,16.)]:
            expected = [maximum,2. if day else 0.]
            np.testing.assert_allclose(removal(dates,ends,day,out),expected)
            short = cc.clearing(z,dates,acc,day)
            np.testing.assert_allclose(short@x,x[-3:-1]-expected)
        # No credit for January production, no double counting a cutoff day, and no
        # restriction on the last, right-censored month.
        self.assertEqual(short.shape,(2,len(x)))

    def test_published_frontiers(self):
        rec = cc.validate(read(cc.OUT))
        self.assertEqual(cc.PLAN['days'],list(range(29)))
        self.assertEqual(set(rec['hashes']),{'balances.npz','scores.csv'})
        for group in rec['windows'].values():
            for rows_ in group.values():
                for v in rows_.values():
                    scores = v['days']
                    self.assertEqual(v['first'],next(i for i,d in enumerate(scores) if d<=cc.PLAN['eps']))
                    if v['first']:
                        self.assertGreater(scores[v['first']-1],cc.PLAN['eps'])
                self.assertLessEqual(rows_['unrestricted']['first'],rows_['relaxed']['first'])
                for k in ('reference','alternative'):
                    self.assertGreaterEqual(rows_[k]['first'],rows_['relaxed']['first'])
        for field,new in [('first',29), ('dual',1.e-3), ('forced',{'7':['2099-01']})]:
            bad = deepcopy(rec)
            bad['windows']['all']['0']['reference'][field] = new
            with self.assertRaises(ValueError):
                cc.validate(bad)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--local',type=Path,nargs=2,required=True)
    local(*cli.parse_args().local)
