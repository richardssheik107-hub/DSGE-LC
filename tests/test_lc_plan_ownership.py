"""Independent vintage, sign-pair and covariance enclosure checks for section 267.

python -B -m tests.test_lc_plan_ownership --local ROOT SOURCE OUT
Reads completed histories and branch files only, never re-solves or selects survivors.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import plan_ownership as po
from scripts.lc_evidence.record import digest, read, require


SHOCKS = ['z_omega','z_m','z_pj','z_kappa']
CASES = list(product((4,1), ('separate','plus','minus')))
DATES = [21,30,37,46,61,70,77,86,93,102]
VERTICES = list(product((0.,1.), repeat=2))
SIGNS = np.array(list(product((-1.,1.), repeat=4)))
TOL = 1.e-12


def close(x,y,tol=1.e-13):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.,equal_nan=False)


def compare(actual, expected):
    require(set(actual)==set(expected),'Missing statistic')
    for k,v in expected.items():
        if isinstance(v,dict):
            compare(actual[k],v)
        elif isinstance(v,str):
            require(actual[k]==v, "Policy label")
        else:
            close(actual[k],v)


def public():
    require(po.OUT.is_file() and po.br.OUT.is_file(),'Published branch and ownership reports required')
    v = po.validate(read(po.OUT))
    require(v['variables']==['spot','q','c','inv','planned','next_q','basis'] and v['zero']==TOL and
            [(r['s'],r['label']) for r in v['cases']]==CASES, 'Joint arms and columns')
    for item, group in zip(v['cases'],read(po.br.OUT)['groups'],strict=True):
        d = group['audit']
        require(list(d['dates'])==list(map(str,DATES)) and
                item['failed']==sum(j['bad'] for j in d['dates'].values()) and
                list(item['innovations'])==SHOCKS, 'All dates, errors and shocks')
        close(item['client_fraction'], .5)
        for name in ('pooled','conditional'):
            r = item[name]
            low,high = r['coarse']
            a,b = r['limits']
            require(r['grid']==(16 if low<=TOL and high>=-TOL else 1) and
                    len(r['corners'])==4 and low-TOL<=a<=b<=high+TOL and
                    a-TOL<=min(r['corners'])<=max(r['corners'])<=b+TOL, 'Enclosures')
            if r['grid']==1:
                close(r['limits'],r['coarse'])
        for m in item['innovations'].values():
            counts = [m[k] for k in ['positive','negative','same','opposite','ambiguous']]
            require(min(counts)>=0 and m['same']+m['opposite']<=m['positive']+m['negative']<=1280 and
                    m['n']==160*8 and sum(counts[2:])==m['n'] and m['log_span'][0]<=m['log_span'][1],
                    'Comparable signs')
            lo,avg,hi = [np.asarray(m[k]) for k in ('low','means','high')]
            require(lo.shape==avg.shape==hi.shape==(7,) and np.all(lo<=avg+1.e-14) and
                    np.all(avg<=hi+1.e-14) and m['log_span'][0]<=lo[3]+1.e-14 and
                    hi[3]<=m['log_span'][1]+1.e-14, 'Variable coverage')
    return v


def vintage(i,c,previous_c):
    return i, .1875*c/.99, .0625*previous_c/.99


def amount(z,u,v):
    return z[0]+u*z[1]+v*z[2]


def bounds(current,previous,centered):
    # Sweep the shared edges of a grid, retaining a single cell for all states
    # before minimizing or maximizing across cells. No gridding the output sign.
    def run(k):
        def strip(u):
            v = np.linspace(0.,1.,k+1)[:,None,None]
            return centered*(np.log(amount(current,u,v))-np.log(amount(previous,u,v)))
        a = strip(0.)
        limits = []
        for j in range(1,k+1):
            b = strip(j/k)
            four = np.stack([a[:-1],a[1:],b[:-1],b[1:]])
            limits.append((four.min(0).mean((1,2)).min(),four.max(0).mean((1,2)).max()))
            a = b
        return [min(x for x,y in limits),max(y for x,y in limits)]
    coarse = run(1)
    k = 16 if coarse[0]<=TOL and coarse[1]>=-TOL else 1
    interval = run(k) if k==16 else coarse
    def covariance(u,v):
        growth = np.log(amount(current,u,v)/amount(previous,u,v))
        return float(np.mean(growth*centered))
    corners = [covariance(a,b) for a,b in VERTICES]
    for u,v in [(.5,.5),(.19,.83),(.96,.03),(.2,.0),(1.,.37)]:
        require(interval[0]-TOL<=covariance(u,v)<=interval[1]+TOL,'Interior point outside bounds')
    return dict(coarse=coarse,grid=k,limits=interval,corners=corners)


def contrasts(signs, j):
    # Build each pair by holding the other three coordinates fixed, even if
    # the 16 archived signs are not in lexicographic order.
    keep = [i for i in range(4) if i!=j]
    matches = []
    for triple in product((-1.,1.), repeat=3):
        ids = np.flatnonzero((signs[:,keep]==triple).all(1))
        require(len(ids)==2 and set(signs[ids,j])=={-1.,1.}, 'Invalid sign pair')
        matches.append(ids[np.argsort(signs[ids,j])])
    minus,plus = np.array(matches).T
    np.testing.assert_array_equal(np.sort(np.r_[minus,plus]),np.arange(16))
    close(signs[plus]-signs[minus],np.tile(2*np.eye(4)[j],(8,1)),0.)
    return minus,plus


def pair(now, current, signs, j):
    lo,hi = contrasts(signs,j)
    def move(x):
        return np.log(x[:,hi]/x[:,lo])
    a = np.stack([move(now[k]) for k in ('spot','q','c','inv','planned')]+
                 [move(now['planned']+now['expected_miss']),move(now['forward'])-move(now['spot'])])
    changes = np.stack([move(amount(current,u,v)) for u,v in VERTICES])
    gain = (changes>TOL).all(0)
    loss = (changes< -TOL).all(0)
    plan = a[4]
    product_sign = (gain.astype(int)-loss.astype(int))*np.where(abs(plan)<=TOL,0,np.sign(plan))
    require((changes[0]==a[3]).all(),'Uncovered free stock')
    return dict(n=plan.size,positive=gain.sum(),negative=loss.sum(),same=(product_sign==1).sum(),
                opposite=(product_sign==-1).sum(),ambiguous=(product_sign==0).sum(),
                log_span=[changes.min(),changes.max()],means=a.mean((1,2)),low=a.min((1,2)),high=a.max((1,2)))


def independent(now, old, two_back, signs):
    current = vintage(now['inv'],now['c'],old['c'])
    previous = vintage(old['inv'],old['c'],two_back)
    for inputs,values in ((current,now),(previous,old)):
        total = amount(inputs,1.,1.)
        close(total,values['physical'])
        close(values['earmarked']+values['client'],inputs[1]+inputs[2])
        close(2*values['client'],inputs[1]+inputs[2])
        require(min(x.min() for x in inputs)>0.,'Positive vintages')
    dy = np.log(now['planned'])-np.log(old['planned'])
    return dict(client_fraction=.5,pooled=bounds(current,previous,dy-dy.mean()),
                conditional=bounds(current,previous,dy-dy.mean(1,keepdims=True)),
                innovations={shock:pair(now,current,signs,j) for j,shock in enumerate(SHOCKS)})


def read_case(root, source, s, label):
    directory = source/f's{s}_{label}'
    folder = root/'ratio_paths'/f's{s}_{label}'/'first'
    report = read(directory/'audit.json')
    archive = read(folder/'audit.json')
    require(report['history']['archive']==digest(folder/'audit.json') and
            (archive['meta']['s'],archive['meta']['label'],archive['meta']['design'])==(s,label,'first')
            and len(archive['blocks'])==10, 'Archive identity')
    history = {k:[] for k in 'inv c physical client earmarked planned sign'.split()}
    for j,block in enumerate(archive['blocks']):
        file = folder/f't{j*12}.npz'
        require(block['time']==j*12 and block['sha']==digest(file),'Path block')
        with np.load(file,allow_pickle=False) as f:
            for k in history:
                history[k].append(f[k])
    history = {k:np.concatenate(x) for k,x in history.items()}
    signs = np.array(report['order'])
    require(signs.shape==(16,4) and set(map(tuple,signs))==set(map(tuple,SIGNS)), 'Sign population')
    old = {k:v[np.array(DATES)-1].reshape(-1,1) for k,v in history.items() if k!='sign'}
    two_back = history['c'][np.array(DATES)-2].reshape(-1,1)
    current = {k:[] for k in 'spot forward q inv physical c planned expected_miss client earmarked'.split()}
    failures = 0
    for t in DATES:
        file = directory/f't{t}.npz'
        saved = report['dates'][str(t)]
        require(digest(file)==saved['file'],'Branch identity')
        with np.load(file,allow_pickle=False) as f:
            close(f['parent'][:,5],history['c'][t-2])
            close(f['state'][:,:,5],np.repeat(history['c'][t-1,:,None],16,axis=1))
            close(f['realized'],history['sign'][t],0.)
            shock = (f['state'][:,:,:4]-f['state'][:,:,:4].mean(1,keepdims=True))
            close(shock,np.broadcast_to(signs*np.asarray(report['shock_scales']),shock.shape))
            peak = abs(f['raw']).max(2)
            close(peak,f['peak'],0.)
            bad = (peak>1.e-8)|(f['floor']<=0.)|(f['settlement']>1.e-12)
            require(bad.shape==(16,16) and bad.sum()==saved['bad'],'Inherited numerical flags')
            failures += int(bad.sum())
            for k in current:
                x = f[k]
                require(x.shape==(16,16) and np.isfinite(x).all(),'All branches retained')
                if k in history:
                    close(x[np.arange(16),f['realized']], history[k][t],2.e-12)
                current[k].append(x)
    now = {k:np.vstack(v) for k,v in current.items()}
    require(now['inv'].shape==(160,16) and old['inv'].shape==two_back.shape==(160,1),'Full grid')
    return report,now,old,two_back,signs,failures


class PlanOwnership(unittest.TestCase):
    def test_public(self):
        public()

    def test_reordered_pairs(self):
        rng = np.random.default_rng(202612250267)
        order = SIGNS[rng.permutation(16)]
        now = {k:rng.uniform(.2,2.,(6,16)) for k in
               ['spot','forward','inv','planned','q','c','expected_miss']}
        now['planned'][0] = 1.  # an exactly flat plan must stay ambiguous
        now['inv'][1] = 1.+.01*order[:,0]
        now['c'][1] = 1.-.8*order[:,0]  # free and all-in stock disagree
        current = vintage(now['inv'],now['c'],np.ones((6,1)))
        a = np.stack(np.broadcast_arrays(*current),axis=2)
        for j in range(4):
            expected = pair(now,current,order,j)
            compare(po.paired(a,now,order,j),expected)
            self.assertGreaterEqual(expected['ambiguous'],16 if j==0 else 8)
        broken = order.copy()
        broken[0] = broken[1]
        self.assertRaises(ValueError, contrasts, broken, 0)

    def test_share_enclosures(self):
        # Different vintage weights can reverse the sign. Keep the *same*
        # two weights in numerator and denominator, over every observation.
        rng = np.random.default_rng(202612250268)
        now = rng.uniform(.1,1.5,(5,16,3))
        old = rng.uniform(.1,1.5,(5,1,3))
        dy = rng.normal(size=(5,16))
        for center in (dy.mean(),dy.mean(1,keepdims=True)):
            y = dy-center
            a,b = [tuple(np.moveaxis(v,-1,0)) for v in (now,old)]
            expected = bounds(a,b,y)
            self.assertEqual(expected['grid'],16)
            compare(po.envelope(now,old,y),expected)
        # Proportional batches make all shares yield the same strictly positive sign.
        now = np.exp(dy[:,:,None])*old
        result = po.envelope(now,old,dy-dy.mean())
        self.assertEqual(result['grid'],1)
        close(result['limits'],[dy.var()]*2)


def local(root,source,out):
    v = public()
    require(read(out/'audit.json')==v,'Output report mismatch')
    failures = 0
    for r,base in zip(v['cases'],read(po.br.OUT)['groups'],strict=True):
        s,l = r['s'],r['label']
        archive,z,old,two_back,eps,n = read_case(root,source,s,l)
        require(archive==base['audit'] and n==base['failures']==r['failed'], 'Same unfiltered census')
        expected = independent(z,old,two_back,eps)
        compare(r,dict(s=s,label=l,failed=n,**expected))
        failures += n
    print('6 designs, 12 enclosures, 30720 paired contrasts and',failures,'retained failures')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
