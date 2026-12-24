"""Independent checks of the continuum-of-reported-stocks market test.

python -B -m tests.test_lc_market_shares --local BASE NIGHT OUT
All signed histories, 644 empirical vectors and all excluded leaves are checked.
The corner/center evaluations supplement the interval proof, not a grid search.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import market_overlap as mo, market_shares as ms
from scripts.lc_evidence.record import read, require, rows
from tests import test_lc_joint_comparison as histories


LABELS = ['pq','pi','partial_ib_pq','lag_qi']
CORNERS = np.array(list(product((0.,1.),repeat=2)))
POINTS = np.vstack([CORNERS,[.5,.5]])
STARTS = {'first':[20,42,64,86], 'long':[20,42,64,86,108,130,152,174,196]}
RULES = list(product((4,1),('separate','plus','minus')))


def close(x,y,tol=2.e-10):
    np.testing.assert_allclose(x,y,rtol=0.,atol=tol,equal_nan=False)


def empirical(base,night):
    """Deleting one level drops touching differences. Lag pairs never cross a hole."""
    readings,_ = mo.rm.instruments(base,night/'后期核验A',night/'报价时点E',night/'调查扩展A/月度')
    require(list(readings)==[f'{d}_{l}' for d in range(1,15) for l in ('close','settlement')],
            '14 trading days x 2 quotes')
    vectors = []
    for r in readings.values():
        require(r.shape==(21,4),'Actual time support')
        for skip in [None,*range(22)]:
            keep = [i for i in range(21) if skip not in (i,i+1)]
            lag = [i for i in keep if i+1 in keep]
            p,q,i,b = r[keep].T
            # Residualize via the Schur complement of the sample covariance.
            cov = np.cov([p,q,i,b])
            residual = cov[2:,2:]-cov[2:,:2]@np.linalg.solve(cov[:2,:2],cov[:2,2:])
            u = residual[0,1]/np.sqrt(residual[0,0]*residual[1,1])
            vectors.append([np.corrcoef(p,q)[0,1],np.corrcoef(p,i)[0,1],u,
                            np.corrcoef(r[lag,2],r[np.add(lag,1),1])[0,1]])
    g = np.array(vectors)
    require(g.shape==(644,4) and np.isfinite(g).all(),'Complete empirical hull')
    envelope = read(mo.rm.OUT)['market']['relaxed']
    close(g.min(0),envelope['low'][:4])
    close(g.max(0),envelope['high'][:4])
    return g


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def cosine_band(center,radius,target):
    """Tangents to a Euclidean ball, using algebra instead of inverse trig."""
    length = np.linalg.norm(center,axis=1)
    out = np.tile([-1.,1.],(len(center),1))
    take = length>radius
    if take.any():
        c = np.clip(unit(center[take])@unit(target),-1.,1.)
        s = radius[take]/length[take]
        h = np.sqrt(1.-s*s)
        dx = np.sqrt(1.-c*c)*s
        out[take,0] = np.where(c<=-h,-1.,c*h-dx)
        out[take,1] = np.where(c>=h,1.,c*h+dx)
    return out


class Window:
    """Residualize by projection onto the SVD nullspace, independently of the QR code."""
    def __init__(self,p,q,b,components):
        require(components.shape==(22,3) and components.min()>0.,'Positive affine stocks')
        self.components = components
        self.pq = np.corrcoef(p,q)[0,1]
        null = np.linalg.svd(np.stack([np.ones(21),p,q]),full_matrices=True)[2][3:]
        partial = null.T@null
        def center(k):
            return np.eye(k)-np.ones((k,k))/k
        # The last column of the lag projection is zero: today's last stock has no later output.
        self.pairs = [(center(21),p-p.mean()),(partial,partial@b),
                      (np.c_[center(20),np.zeros(20)],q[1:]-q[1:].mean())]

    def changes(self,ab):
        levels = self.components[:,0]+ab@self.components[:,1:].T
        return np.diff(np.log(levels),axis=-1)

    def exact(self,ab):
        dx = self.changes(ab)
        scores = [unit(dx@projection.T)@unit(target) for projection,target in self.pairs]
        return np.stack([np.full(dx.shape[:-1],self.pq),*scores],axis=-1)

    def enclose(self,corners,pad=1.e-11):
        x = self.changes(corners)
        lo,hi = x.min(1)-pad,x.max(1)+pad
        bands = [np.tile([self.pq-pad,self.pq+pad],(len(corners),1))]
        for j,(op,y) in enumerate(self.pairs):
            half = (hi-lo)/2
            radius = np.linalg.norm(half[:,:20 if j==2 else 21],axis=1)
            middle = ((hi+lo)/2)@op.T
            band = cosine_band(middle,radius+pad,y)
            band[np.linalg.norm(middle,axis=1)>radius+pad] += [-pad,pad]
            bands.append(band)
        return np.stack(bands,axis=1)


def partition(cells):
    """One prefix in Morton order per dyadic square, integer area at depth eight."""
    addresses = []
    for depth,i,j in cells:
        require(0<=depth<=8 and 0<=i<2**depth and 0<=j<2**depth,'Invalid square address')
        code = sum((((i>>k)&1)+2*((j>>k)&1))<<(2*k) for k in range(depth))
        size = 4**(8-depth)
        addresses.append((code*size,(code+1)*size))
    addresses.sort()
    require(all(a[1]<=b[0] for a,b in zip(addresses,addresses[1:])), 'Duplicate or nested squares')
    return sum(b-a for a,b in addresses)


def from_archive(z,t,k):
    step = np.arange(t,t+22)
    def values(name):
        return z[name][step,k]
    p,q = np.diff(np.log(values('spot'))),np.diff(np.log(values('q')))
    b = np.log(values('forward')[1:])-np.log(values('spot')[1:])
    # Commitments held today versus the preceding vintage, checked against the two custody accounts.
    young = 3.*values('c')/(16*.99)
    mature = z['c'][step-1,k]/(16*.99)
    close(young+mature,values('client')+values('earmarked'),1.e-13)
    close(young+mature+values('inv'),values('physical'),1.e-13)
    return Window(p,q,b,np.stack([values('inv'),young,mature],axis=1))


def key(r):
    return int(r['s']),r['label'],r['design'],int(r['start']),int(r['path'])


def levels_fixture():
    rng = np.random.default_rng(20261225274)
    p,q,b = rng.normal(size=(3,21))
    commitments = rng.uniform(.5,1.5,23)
    a = np.column_stack([rng.uniform(.25,1.25,22),3.*commitments[1:]/15.84,commitments[:-1]/15.84])
    spot = np.exp(np.r_[0.,np.cumsum(p)])
    state = np.zeros((22,27))
    state[:,5] = commitments[:-1]
    z = dict(inv=a[:,0],physical=a.sum(1),state=state,c=commitments[1:],spot=spot,
             q=np.exp(np.r_[0.,np.cumsum(q)]),forward=spot*np.exp(np.r_[0.,b]))
    return Window(p,q,b,a),ms.Window(z)


def public():
    require(ms.OUT.is_file(),'Published market-share certificate required')
    v = ms.validate(read(ms.OUT))
    plan = v['plan']
    require((plan['max_depth'],plan['pad'],plan['tolerance'])==(8,1.e-11,1.e-8)
            and set(v['local_sha256'])=={'windows.csv','leaves.csv'}
            and all(len(bytes.fromhex(h))==32 for h in v['local_sha256'].values()),
            'Protocol and two local checksums')
    require(mo.mc.PLAN['early'][:4]==LABELS and mo.mc.PLAN['starts']==STARTS,'Window definitions')
    ordering = [(s,l,d) for d in STARTS for s,l in RULES]
    for a,(s,l,d) in zip(v['reports'],ordering,strict=True):
        n = 16 if d=='first' else 32
        squares = a['n']-a['inside']
        require((a['s'],a['label'],a['design'])==(s,l,d) and a['n']==n*len(STARTS[d])
                and min(a['inside'],a['excluded'],a['unresolved'],a['flags'])>=0
                and squares<=a['leaves']<=4**8*squares and (a['leaves']-squares)%3==0
                and a['max_unknown']*4**8==int(a['max_unknown']*4**8),'Coverage and tree sizes')
        require(len({(r['start'],r['path']) for r in a['proofs']})==a['inside'],'Unique witnesses')
        for r in a['proofs']:
            p = r['proof']
            w = p['weights']
            require(r['start'] in STARTS[d] and 0<=r['path']<n and len(r['shares'])==2
                    and len(r['values'])==4 and max(map(abs,r['values']))<=1.+1.e-12
                    and len({j for j,_ in w})==len(w) and all(0<=j<644 and h>0 for j,h in w)
                    and 0<=p['distance']<=p['nearest']+1.e-8 and 0<=p['clocks']<=28,
                    'Witness fields and mixture indices')
            close(sum(h for _,h in w),1.,1.e-8)
    require(sum(r['n'] for r in v['reports'])==2112,'All six policies and both tapes')
    return v


def witness(window,item,g):
    x = window.exact(np.array(item['shares']))
    close(item['values'],x)
    proof = item['proof']
    w = np.zeros(644)
    for j,v in proof['weights']:
        w[j] = v
    err = np.max(abs(x-w@g))
    require(w.min()>=0 and abs(w.sum()-1.)<=1.e-8 and err<=1.e-8,'Primal hull membership')
    close(proof['distance'],err,1.e-11)
    close(proof['nearest'],np.min(np.max(abs(g-x),axis=1)))
    d = np.array(proof['contrast'])
    require(abs(d).sum()<=1.+1.e-8,'Dual normalization')
    close(proof['gap'],x@d-np.max(g@d))
    grid = g.reshape(28,23,4)
    close(proof['clocks'],((grid.min(1)<=x)&(x<=grid.max(1))).all(1).sum(),0.)


def verify_cells(window,leaves,g):
    """All rectangles, all four coordinates, every 644-vector support maximum."""
    cells = [(int(r['depth']),int(r['i']),int(r['j'])) for r in leaves]
    require(partition(cells)==4**8,'Incomplete cover')
    def columns(tag):
        return np.array([[float(r[tag+str(j)]) for j in range(4)] for r in leaves])
    v = columns('v')
    limits = np.stack([columns('lo'),columns('hi')],axis=2)
    require((limits[:,:,0]<=limits[:,:,1]).all(),'Inverted bounds')
    close(abs(v).sum(1),1.,1.e-12)
    depth,i,j = np.array(cells).T
    ab = (np.stack([i,j],axis=1)[:,None,:]+POINTS)/(2.**depth[:,None,None])
    independent = window.enclose(ab[:,:4])
    close(limits,independent,1.e-9)
    # Explicitly test all four corners plus the center of EVERY leaf, never just the first cell.
    x = window.exact(ab)
    require((x>=limits[:,None,:,0]-1.e-12).all() and (x<=limits[:,None,:,1]+1.e-12).all(),
            'Corner or center missed by a stored interval')
    floor = np.minimum(v*limits[:,:,0],v*limits[:,:,1]).sum(1)
    support = np.max(g@v.T,axis=0)
    gap = floor-support
    close(gap,[float(r['gap']) for r in leaves],1.e-11)
    excluded = np.array([r['excluded']=='True' for r in leaves])
    require(all(r['excluded'] in ('True','False') for r in leaves) and
            np.array_equal(excluded,gap>1.e-8) and (depth[~excluded]==8).all(),
            'Every excluded leaf must separate against all observations')
    direct = np.min(independent*v[:,:,None],axis=2).sum(1)-support
    require((direct[excluded]>1.e-8).all(), 'Independent separation')
    return (np.count_nonzero(~excluded)/4**8, gap[excluded].min() if excluded.any() else 0.)


def local(base,night,out):
    v = public()
    require(v==read(out/'audit.json'),'Signed local summary')
    g = empirical(base,night)
    market = rows(night/'六组市场A/windows.csv',read(mo.mc.OUT)['local_sha256']['windows.csv'])
    scores = {(key(r),float(r['weight'])):r for r in market}
    table = rows(out/'windows.csv',v['local_sha256']['windows.csv'])
    records = {key(r):r for r in table}
    leaves = defaultdict(list)
    for row in rows(out/'leaves.csv',v['local_sha256']['leaves.csv']):
        leaves[key(row)].append(row)
    require(len(records)==len(table)==2112 and len(scores)==len(market)==6336,'Unique keys')
    panel = read(mo.mc.rj.OUT)['cases']
    total,inside = 0,0
    for report,case in zip(v['reports'],panel,strict=True):
        s,l,d = (report[k] for k in ['s','label','design'])
        require(histories.key(case)==('ratio',s,l,d),'Policy and tape')
        # Independent test helper checks 12-month files, raw residual flags, signs, states and orders.
        histories.metadata(None,None,night/'交互A',case)
        z,_ = histories.archive(night/'交互A',case)
        proofs = {(r['start'],r['path']):r for r in report['proofs']}
        status,unknown,margins = [],[],[]
        flagged,count = 0,0
        for t,k in product(STARTS[d],range(case['paths'])):
            index = s,l,d,t,k
            record = records.pop(index)
            win = from_archive(z,t,k)
            bad = not z['passed'][t:t+22,k].all()
            flagged += int(bad)
            require(record['flag']==str(bad),'Window failure retention')
            for weight in (0.,.5,1.):
                r = scores.pop((index,weight))
                close(win.exact(np.array([weight,weight])),[float(r[name]) for name in LABELS])
                require(float(r['flag'])==float(bad),'Same market failure flags')
            boxes = leaves.pop(index,[])
            count += len(boxes)
            require(len(boxes)==int(record['cells']),'Leaf counts')
            if (t,k) in proofs:
                require(not boxes,'Primal early exit must not double-count leaves')
                witness(win,proofs.pop((t,k)),g)
                state,area,gap = 'inside',0.,0.
                inside += 1
            else:
                area,gap = verify_cells(win,boxes,g)
                state = 'unresolved' if area else 'excluded'
                if not area:
                    margins.append(gap)
            close(float(record['min_gap']),gap,1.e-11)
            close(float(record['unknown']),area,0.)
            require(record['result']==state,'Wrong outcome')
            status.append(state)
            unknown.append(area)
        require(not proofs and count==report['leaves'] and flagged==report['flags']
                and max(unknown)==report['max_unknown'] and all(status.count(k)==report[k]
                for k in ('inside','excluded','unresolved')),'Group totals')
        if margins:
            close(min(margins),report['smallest'],1.e-11)
        total += count
    require(not (leaves or records or scores),'Extra leaves, windows or fixed weights')
    print('644 empirical vectors, 6336 prior scores, 2112 windows,',inside,'witnesses,',
          total,'leaves,',5*total,'direct corner/center checks, all supports recomputed')


class MarketShares(unittest.TestCase):
    def test_public(self):
        public()

    def test_partition(self):
        complete = [(1,0,0),(1,0,1),(1,1,0),*((2,i,j) for i,j in product([2,3],repeat=2))]
        self.assertEqual(partition(complete),4**8)
        self.assertLess(partition(complete[1:]),4**8)
        self.assertRaises(ValueError,partition,[(1,0,0)]*4)
        self.assertRaises(ValueError,partition,[(1,0,0),(2,1,1)])
        self.assertRaises(ValueError,partition,[(2,4,1)])

    def test_ball_and_angles(self):
        a = np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,2.],[0.,-2.]])
        r = np.array([0.,.5,.5,1.,2.])
        v = np.array([1.,0.])
        bands = cosine_band(a,r,v)
        c = np.sqrt(.75)
        close(bands,[[-1.,1.],[c,1.],[-1.,-c],[-.5,.5],[-1.,1.]])
        close(np.array(ms.cosine_range(a,r,v)).T,bands)

    def test_all_depths(self):
        win,actual = levels_fixture()
        rng = np.random.default_rng(317)
        for d in range(9):
            ij = rng.integers(2**d,size=(7,2))
            corners = (ij[:,None,:]+CORNERS)/(2**d)
            box = actual.bound(ij,d).transpose(0,2,1)
            close(box,win.enclose(corners))
            ab = (ij[:,None,:]+rng.random((7,13,2)))/(2**d)
            x = win.exact(ab)
            self.assertTrue((x>=box[:,None,:,0]).all() and (x<=box[:,None,:,1]).all())
            close(actual.at(ab[0,0]),x[0,0])

    def test_witness_and_exclusion(self):
        win,actual = levels_fixture()
        cube = np.array(list(product((-1.,1.),repeat=4)))
        grid = np.resize(cube,(28,23,4))
        leaves,item = ms.cover(actual,grid,ms.directions(grid))
        self.assertFalse(leaves)
        witness(win,item,grid.reshape(-1,4))
        grid = .01*grid
        grid[:,:,0] += -.5 if win.pq>0 else .5
        leaves,item = ms.cover(actual,grid,ms.directions(grid))
        self.assertIsNone(item)
        rows_ = [{k:str(v) for k,v in r.items()} for r in leaves]
        area,gap = verify_cells(win,rows_,grid.reshape(-1,4))
        self.assertEqual(area,0.)
        self.assertGreater(gap,.45)
        rows_[0]['gap'] = '10'
        self.assertRaises(AssertionError,verify_cells,win,rows_,grid.reshape(-1,4))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
