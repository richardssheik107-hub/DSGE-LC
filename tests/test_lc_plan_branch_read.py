"""Independent checks of branch blocks and the population covariance split.

python -B -m tests.test_lc_plan_branch_read --local ROOT SOURCE OUT
No policy loads or new equilibrium solves. Future controls are not archived.
"""
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import plan_branch_read as br
from scripts.lc_evidence.record import digest, read, require, rows


CASES = list(product((4,1), ('separate','plus','minus')))
DATES = [21,30,37,46,61,70,77,86,93,102]
EPS = np.array(list(product((-1.,1.),repeat=4)))
RHO = np.array([.8,.75,.7,.8])
SCALES = np.array([.0025,.01,.01,.01])
WEIGHTS = [.5,0.,1.]
FACTS = ['stock_plan','stock_expected_output','price_output','stock_basis_partial','price_plan','stock_orders']
KEYS = ('spot forward inv physical planned q c j earmarked client delivered expected_miss '
        'expected_stock discount_term premium forecast floor settlement peak').split()
RAW_SHA = 'eae12de5b09ff4797364c07d843d06af066016b37eb8f5f8e3c39cbe03523208'


def close(a, b, tol=2.e-12):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.,equal_nan=False)


def public():
    require(br.OUT.is_file(), 'Published branch certificate required')
    v = br.validate(read(br.OUT))
    p = v['plan']
    require([(g['s'],g['label']) for g in v['groups']]==CASES and p['weights']==WEIGHTS and
            p['relations']==FACTS and p['terms']==['inherited','demand','unit_cost','investment',
                                                    'collateral','interactions'], 'Design')
    require(br.pb.dates()==DATES and p['parent']['limits']==[1.e-8,1.e-12] and
            p['parent']['shocks']==['z_omega','z_m','z_pj','z_kappa'], 'Dates and kernel')
    anchor = read(br.pb.jc.certificate('ratio'))['cases'][0]
    require(v['groups'][0]['audit']['history']=={k:x for k,x in anchor.items() if k!='market'},
            'Repeated R6 case')
    failed = 0
    for g in v['groups']:
        d = g['audit']
        h = d['history']
        require(d['plan']==p['parent'] and list(d['dates'])==list(map(str,DATES)) and
                (h['rule'],h['s'],h['label'],h['design'],h['paths'],h['points']) ==
                ('ratio',g['s'],g['label'],'first',16,1920), 'History and design')
        close(d['order'],EPS,0.)
        close(d['shock_scales'],SCALES,1.e-15)
        close(d['persistence'],RHO,1.e-15)
        for r in d['dates'].values():
            ok = r['peak']<=1.e-8 and r['floor']>0. and r['cash']<=1.e-12
            require(len(r['file'])==64 and 0<=r['bad']<=256 and ok==(r['bad']==0), 'Branch flags')
            failed += r['bad']
        for report in g['reports']:
            for name,result in report.items():
                parts = np.array(result['parts'])
                close(result['current'],sum(parts[1:]))
                close(result['total'],parts[0]+result['current'])
                require(np.isfinite(parts).all() and abs(parts[5])<=result['tail']+1.e-13 and
                        abs(parts[:5]).sum()+result['tail']<=1.+1.e-11, 'Orthogonal budget')
                if name in ('price_output','price_plan'):
                    require(result==g['reports'][0][name], 'Inventory-independent pair')
    require(set(v['local_sha256']) == ({'issues.csv'} if failed else set()), 'Failed rows')
    return v


def split(x, y, eps):
    """Between/within sums of squares, binary-group contrasts, residual interactions."""
    def residuals(a):
        centered = a-a.mean()
        scale = np.sqrt(np.mean(centered**2))
        require(scale>1.e-14, 'Nonconstant variable')
        w = centered/scale
        mean = w.mean(1)
        # Regression on the four individual signs, via half-differences of group means.
        slopes = np.column_stack([(w[:,e>0].mean(1)-w[:,e<0].mean(1))/2. for e in eps.T])
        return w,mean,slopes,w-mean[:,None]-slopes@eps.T
    a,ma,ca,ra = residuals(x)
    b,mb,cb,rb = residuals(y)
    within = ((a-ma[:,None])*(b-mb[:,None])).mean(1)
    parts = np.r_[ma@mb/len(ma), (ca*cb).mean(0), np.mean(ra*rb)]
    # Compute each high-order term directly by parity groups, without signs() or QR.
    high = []
    for mask in range(1,16):
        if mask.bit_count() < 2:
            continue
        e = np.ones(len(eps))
        for j in range(4):
            if mask & (1<<j):
                e *= eps[:,j]
        high.append(float(np.mean((ra@e)*(rb@e))/256.))
    total = float(np.corrcoef(x.ravel(),y.ravel())[0,1])
    close(parts[-1],sum(high))
    close(total,parts.sum())
    close(within.mean(),parts[1:].sum())
    return dict(total=total,parts=parts,current=within.mean(),positive=int((within>0.).sum()),
                tail=sum(abs(v) for v in high))


def independent(z, old, w, eps):
    def change(k):
        return np.log(z[k])-np.log(old[k])
    stock = np.log(z['inv']+w*(z['earmarked']+z['client']))
    stock -= np.log(old['inv']+w*(old['earmarked']+old['client']))
    p,q = change('spot'),change('q')
    b = np.log(z['forward'])-np.log(z['spot'])
    plan = change('planned')
    # Old conditional output can also be recovered from the current sixteen equal-weight outcomes.
    expected = np.log(z['planned']+z['expected_miss'])-np.log(z['q'].mean(1,keepdims=True))
    controls = np.column_stack([np.ones(p.size),p.ravel(),q.ravel()])
    require(np.linalg.matrix_rank(controls)==3,'Pooled controls')
    pair = np.column_stack([stock.ravel(),b.ravel()])
    error = pair-controls@(np.linalg.pinv(controls)@pair)
    inv, basis = error.T.reshape(2,*p.shape)
    factors = [(stock,plan),(stock,expected),(p,q),(inv,basis),(p,plan),(stock,change('c'))]
    return {k:split(x,y,eps) for k,(x,y) in zip(FACTS,factors,strict=True)}


def compare(expected, published):
    require(list(expected)==list(published)==FACTS,'All six relations')
    for name, score in expected.items():
        require(set(score)==set(published[name]),'Report fields')
        for field,value in score.items():
            close(value,published[name][field],2.e-10)


def tape():
    rng = np.random.default_rng(202612250001)
    return np.column_stack([np.arange(16),rng.integers(16,size=(16,119))])


def transition(x, y, t, signals):
    """Primitive demand is four times the new installment, paid 1/4, 1/2, 1/4."""
    require(x.shape==(16,27) and y.shape==(16,16,27), 'Parent and current dimensions')
    prev = 4.*(x[:,0]-x[:,23])
    close(prev, .01*EPS[signals[:,t-1],0], 1.e-14)
    two_back = .01*EPS[signals[:,t-2],0]
    close(x[:,24], .25*two_back, 1.e-14)
    base = x[:,:4]*RHO
    base[:,0] += .5*prev+.25*two_back
    shocks = EPS*SCALES
    close(y[:,:,:4], base[:,None,:]+shocks[None,:,:],1.e-14)
    close(y[:,:,4:], np.repeat(y[:,:1,4:],16,axis=1), 1.e-13)
    close(y[:,0,23], base[:,0], 1.e-14)
    close(y[:,0,24], .25*prev, 1.e-14)
    close(4*(y[:,:,0]-y[:,:,23]), np.tile(.01*EPS[:,0],(16,1)),1.e-14)


def snapshot(folder, archive, t):
    # Compare each side of the decision date against signed 12-month blocks.
    needed = set([t-1,t])
    pieces = {}
    for j in {k//12 for k in needed}:
        path = folder/f't{j*12}.npz'
        index = archive['blocks'][j]
        require(index['time']==12*j and index['sha']==digest(path), 'History block')
        with np.load(path,allow_pickle=False) as b:
            for k in needed:
                if k//12==j:
                    pieces[k] = {name:b[name][k%12].copy() for name in
                                 [*KEYS,'state','sign','bond_price','raw','surprise_std']}
                    pieces[k]['columns'] = b['labels']
    return pieces[t-1],pieces[t]


def raw_checks(b, labels, old, link):
    names = b['columns'].tolist()
    require(len(names)==len(set(names))==560 and names==labels.tolist() and
            sha256('\n'.join(names).encode()).hexdigest()==RAW_SHA, 'Every equation')
    idx = {k:i for i,k in enumerate(names)}
    for j in range(16):
        for prefix,dim in [('E10_E12_E29_E30.transition_branch_',20),('E39.successor_debt_floor_',3)]:
            require(all(f'{prefix}{j}[{k}]' in idx for k in range(dim)), 'Missing future branch')
    raw = b['raw']
    require(raw.shape==(16,16,560) and np.isfinite(raw).all(), 'Every parent and current shock')
    close(b['settlement'],raw[:,:,idx['settlement']],0.)
    close(raw[:,:,idx['plan_foc']],-raw[:,:,idx['mean_decomposition']],1.e-13)
    # The archived previous conditional means are checked against *all* current decisions.
    close(b['q'].mean(1)-old['planned'],old['expected_miss'],1.e-13)
    close(b['q'].std(1),old['surprise_std'],1.e-13)
    close(b['inv'].mean(1)-old['inv'],old['expected_stock'],1.e-13)
    close(b['spot'].mean(1),old['forecast'],1.e-13)
    close(b['spot'].mean(1)-old['forward'],old['premium'],1.e-13)
    factor = old['bond_price']-old['raw'][:,idx['E35.bond_euler_WID[1]']]
    err = (b['q'].mean(1)-old['planned']+link*(b['inv'].mean(1)-old['inv'])+old['discount_term'])
    close(factor*err,-old['raw'][:,idx['plan_foc']],1.e-13)
    close(b['forecast']-b['forward'],b['premium'],1.e-13)
    close(b['physical']-b['inv'],b['earmarked']+b['client'],1.e-13)
    close(b['delivered'],b['q']+.99*old['inv'][:,None]-b['inv'],1.e-13)
    peak = np.max(abs(raw),axis=2)
    close(peak,b['peak'],0.)
    bad = (peak>1.e-8)|(b['floor']<=0)|(b['settlement']>1.e-12)
    return bad, np.asarray(names)[np.argmax(abs(raw),axis=2)]


def inspect(folder, source, t, archive):
    path = source/f't{t}.npz'
    with np.load(path,allow_pickle=False) as f:
        b = {k:f[k] for k in f.files}
    old, now = snapshot(folder, archive, t)
    signatures = tape()
    close(old['state'], b['parent'],0.)
    np.testing.assert_array_equal(signatures[:,t-1],old['sign'])
    np.testing.assert_array_equal(signatures[:,t],now['sign'])
    np.testing.assert_array_equal(signatures[:,t],b['realized'])
    transition(b['parent'],b['state'],t,signatures)
    selected = np.arange(16),signatures[:,t]
    for k in ['state','raw',*KEYS]:
        close(b[k][selected],now[k])
    require(all(b[k].shape==(16,16) and np.isfinite(b[k]).all() for k in KEYS), 'All controls')
    for j,k in [(4,'q'),(5,'c'),(16,'forward'),(17,'planned'),(18,'inv')]:
        close(b['state'][:,0,j],old[k],1.e-13)
    meta = archive['meta']
    bad, eq = raw_checks(b,now['columns'],old,meta['interaction']/meta['k'])
    audit = dict(file=digest(path),bad=int(bad.sum()),peak=float(b['peak'].max()),
                 floor=float(b['floor'].min()),cash=float(b['settlement'].max()))
    issues = [(meta['s'],meta['label'],t,i,j,b['peak'][i,j],eq[i,j],b['floor'][i,j])
              for i,j in np.argwhere(bad)]
    return {k:b[k] for k in KEYS},{k:old[k][:,None] for k in KEYS},audit,issues


def join(items):
    return {k:np.vstack([x[k] for x in items]) for k in KEYS}


class BranchRead(unittest.TestCase):
    def test_public(self):
        public()

    def test_interactions_cancel(self):
        # Opposite higher-order terms give a zero net contribution and a positive absolute tail.
        e = EPS[np.random.default_rng(2501).permutation(16)]
        a,b,c,d = e.T
        f = np.array([[-1.],[1.]])
        x, y = f+a+b+a*b+c*d, f-a+2*b+a*b-c*d
        expected = split(x,y,e)
        close(expected['parts'], np.array([1,-1,2,0,0,0])/np.sqrt(40.))
        close(expected['tail'],2./np.sqrt(40.))
        actual = br.covariance(x,y,br.signs(e))
        for k,value in expected.items():
            close(actual[k],value)
        self.assertRaises(AssertionError,br.signs,np.ones_like(e))

    def test_demand_installments(self):
        draws = tape()
        t = 21
        x = np.zeros((16,27))
        x[:,23] = np.linspace(-.05,.05,16)
        x[:,0] = x[:,23]+.0025*EPS[draws[:,t-1],0]
        x[:,24] = .0025*EPS[draws[:,t-2],0]
        y = np.zeros((16,16,27))
        y[:,:,:4] = EPS*SCALES
        y[:,:,23] = (.8*x[:,0]+.005*EPS[draws[:,t-1],0]+x[:,24])[:,None]
        y[:,:,24] = x[:,0,None]-x[:,23,None]
        y[:,:,0] += y[:,:,23]
        transition(x,y,t,draws)
        y[3,14,0] -= .0025
        self.assertRaises(AssertionError,transition,x,y,t,draws)


def local(root, source, out):
    v = public()
    require(read(out/'audit.json')==v, 'Summary identity')
    issues = []
    for group in v['groups']:
        s, label = group['s'], group['label']
        folder = root/'ratio_paths'/f's{s}_{label}'/'first'
        archive = read(folder/'audit.json')
        here = source/f's{s}_{label}'
        recorded = read(here/'audit.json')
        h,meta = recorded['history'],archive['meta']
        require(recorded==group['audit'] and h['archive']==digest(folder/'audit.json') and
                all(h[k]==meta[k] for k in ['s','label','design','policy','correction','k']) and
                h['link']==meta['interaction'] and h['training']==meta['training_rows'], 'Frozen rule')
        current, prior = [], []
        for t in DATES:
            z,old,checks,failed = inspect(folder,here,t,archive)
            require(checks==recorded['dates'][str(t)], 'Signed date totals')
            current.append(z)
            prior.append(old)
            issues.extend(failed)
        z, old = join(current), join(prior)
        require(z['q'].shape==(160,16) and old['q'].shape==(160,1), 'Unfiltered grid')
        for w, published in zip(WEIGHTS,group['reports'],strict=True):
            compare(independent(z,old,w,EPS),published)
    file = out/'issues.csv'
    require(file.is_file()==bool(issues), 'Failure ledger')
    report = rows(file,v['local_sha256']['issues.csv']) if issues else []
    actual = [(int(r['s']),r['label'],int(r['t']),int(r['path']),int(r['branch']),
               float(r['peak']),r['equation'],float(r['floor'])) for r in report]
    require(actual==issues,'All failures listed')
    print('60 dates, 15360 current decisions, 16 successor residual blocks each,',
          '108 covariance splits and',len(issues),'retained failures')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
