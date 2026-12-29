"""#926. Independent two-date observation and D level identity behind #925."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_recipe_absorption as prior, dispatch_v2_reference as ref
from .record import ROOT, read, digest, fingerprints, require

book, marks, use = prior.book, prior.markets, prior.use
HERE = Path(__file__).resolve().parents[2]
REG = HERE/'references/lc_evidence_dispatch_recipe_identity_20261230.json'
PUBLIC = HERE/'docs/validation'/REG.name
UPSTREAM = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*ref.FILES,ref.PUBLIC,use.prior.PUBLIC]))
OWN = [REG,Path(__file__).resolve(),HERE/'tests/test_lc_dispatch_recipe_identity.py']
FILES = UPSTREAM+OWN
NAMES = ('f','L','P','pi','z','w','Y0')
EPS = 1.e-10
COUNT = (22,20,216,1728,13824)


def signature():
    s = read(REG)
    require(s['id']==926 and s['after']==925 and s['tol']==EPS and tuple(s['counts'])==COUNT
            and tuple(s['coordinates'])==NAMES and s['coefficients']==[prior.A,prior.B,-prior.C]
            and s['source']==[607,789,816,873,901] and s['strict']==[14,1,9], 'D identity registration')
    prior.verify(read(prior.PUBLIC))
    return marks.canonical({**fingerprints(UPSTREAM),**{p.relative_to(HERE).as_posix():digest(p,True) for p in OWN}})


def identity(x,p):
    """Return Z, its level error, and the difference error. z is already in log odds."""
    require(x.ndim==3 and x.shape[1:]==(2,7) and len(x)>0 and np.isfinite(x).all()
            and (x[:,:,[0,1,2,3,5,6]]>0).all(),'Positive levels on paired nodes')
    f,L,P,pi,z,w,y = np.moveaxis(x,2,0)
    marks.same(pi,P+p['k']*np.maximum(0.,f-p['star']),'Marginal flexible price')
    Z = z+np.log(y)+1.2*np.log(w)
    # Sales = pi*f/.15, N=.60*sales/w. Eliminate N, product price and sales.
    const = (1.-p['epsilon'])*np.log(p['ab']*p['H']**p['phi']*(p['n']/p['s'])**p['n'])
    const += p['epsilon']*np.log(p['a0']/p['s'])-np.log(p['omega']/(1.-p['omega']))
    rhs = 1.2*np.log(pi)+1.125*np.log(f)-.05*np.log(L)
    return Z,Z-const-rhs,(np.diff(Z,axis=1)-np.diff(rhs,axis=1)).ravel()


def parameters(m):
    p = m.p
    require((p.alpha_s,p.alpha_c,p.labor_share,p.epsilon)==(.15,.10,.60,1.5) and
            m.flex_k==m.u>0. and m.c0.flexible>0. and m.pickup_r==.09375,'Original CD recipe')
    return dict(s=p.alpha_s,n=p.labor_share,epsilon=p.epsilon,ab=p.ab,H=p.fixed_factor,
                phi=p.phi,a0=p.a0,omega=p.omega_bar,k=m.flex_k,star=m.c0.flexible)


def nodes(t,x,v,j):
    rows = []
    for i in (j,j+1):
        a = t.allocation(x[i],v[i])
        marks.same(t.move(x[i-1],t.allocation(x[i-1],v[i-1])).reshape(-1,27),x[i],'Same path')
        row = np.column_stack([a['ds'],a['picked'],a['spot'],a['flex_price'],x[i][:,0],a['w'],a['y0']])
        require(row.shape==(8**i,7) and (np.ptp(row[:,1].reshape(-1,8),axis=1)==0.).all(),
                'Eight successors and common inherited pickups')
        rows.append(row)
    return np.stack((rows[0].repeat(8,axis=0),rows[1]),axis=1)


def restore(lab,ed):
    receipts = ref.book(lab,ed)
    require(ref.canonical([receipts[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Signed #816')
    study = lab.parent.parent
    roster = ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',ed,0,1)
    param,parts = None,[]
    for expected,item in zip(ref.PAIRS,roster,strict=True):
        d,k,j,t,(x,v),seal,_,_ = item
        require((d,k)==expected and ref.canonical(seal)==receipts[expected]['inputs']['seal'],
                'Complete #607 roots in signed order')
        if d in book.DAYS:
            with ref.control.model.installed(t,'both'):
                p = parameters(t.m)
                require((param is None or param==p) and j==(2 if d=='2026-03' else 1),'D clock')
                param = p
                parts.append(nodes(t,x,v,j))
    require(len(parts)==160,'Every eligible root')
    return np.concatenate(parts),param


def previous(lab):
    old = lab/'结构续验_20261230'/'独立需求'/'使用边界'
    a,b = [read(old/(e+'.json')) for e in 'AB']
    seals = [[digest(book.directory(lab,e)/'manifest.json')] for e in 'AB']
    require(a==b and marks.canonical([a,*seals])==read(prior.PUBLIC)['private'],
            'Read only the original #925 first receipt')
    return a['details']


def edition(lab,ed,files,first):
    core,use_rows,strict,_ = use.clocks(files,ed)
    path = lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    require(digest(path)==read(marks.spot.PUBLIC)['private'],'Signed #873 D10 rows')
    spot = read(path)
    x,p = restore(lab,ed)
    Z,level,error = identity(x,p)
    delta = np.diff(Z,axis=1).ravel()
    starts,observations,offsets = [],[],[0]
    for day,u in book.load(lab,ed):
        after = marks.roll.clock.strip.src.src.shift(day,1)
        pair = [day,after]
        require(after in ref.DAYS and day in ref.DAYS,'No gap crossing')
        volume = [int(use_rows[m]['value']) for m in pair]
        good = [m in strict for m in pair]
        price = [float(core[m]['spot'])/float(core[m]['cpi']) for m in pair]
        change = np.log(price[1]/price[0])
        old = first[day]
        require(volume==old['vol'] and all(good)==old['dated'],'#925 use and release')
        marks.same([old['price'],*(spot[after]['actual'][k][0] for k in marks.MARKS)],
                   [change]*3,'Both real D10 spot measures')
        end = offsets[-1]+u['P2'].size
        sl = slice(offsets[-1],end)
        for i in (0,1):
            target = np.column_stack([u[k+str(i+1)].ravel() for k in ('flex','picked','P','flex_price')])
            marks.same(x[sl,i,:4],target if i else target.repeat(8,axis=0),'Original #789 address')
        marks.same(delta[sl],prior.pair(u)[-1],'Independent left side versus #925')
        starts.append(pair)
        observations.append([volume,price,good])
        offsets.append(end)
    require(tuple(a for a,b in starts)==book.DAYS and offsets[-1]==len(x)==COUNT[-1],'Natural windows')
    keep = np.array([r[2] for r in observations])
    counts = [len(set(strict)&set(ref.DAYS)),*[int(s.all(1).sum()) for s in (keep[:7],keep[7:])]]
    table = np.asarray(observations)
    result = dict(x=x,Z=Z,month=np.asarray(starts),offset=np.asarray(offsets),strict=keep,
                  use_t=table[:,0],real_spot=table[:,1])
    peaks = dict(level=float(abs(level).max()),difference=float(abs(error).max()),
                 rms=float(np.sqrt(np.mean(error**2))))
    return result,dict(peaks=peaks,strict=counts,parameters=p)


def directory(lab):
    root = lab/'结构续验_20261230'/'独立需求'/'原件'/'926'/'data'
    require(lab.is_absolute() and root.resolve()==root and not root.is_relative_to(ROOT),'Private replay')
    return root


def panel_hash(data):
    return ref.canonical(data)


def build(lab):
    source = signature()
    for module in (use.prior,use,marks.spot,ref):
        module.verify(read(module.PUBLIC))
    _,files = use.sealed(lab,use.plan())
    first = previous(lab)
    root = directory(lab)
    root.mkdir(parents=True,exist_ok=True)
    checks = []
    for ed in 'AB':
        panel,meta = edition(lab,ed,files,first)
        path = root/(ed+'.npz')
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**panel)
        with np.load(path,allow_pickle=False) as raw:
            require(set(raw)==set(panel) and all(np.array_equal(raw[k],v) for k,v in panel.items()),
                    'Preserve every existing address')
        checks.append(dict(meta=meta,panel=panel_hash(panel)))
    require(checks[0]==checks[1] and source==signature(),'Same data and equations in A/B')
    row = checks[0]
    return dict(id=926,source=source,editions=2,counts=list(COUNT),private=row['panel'],**row['meta'])


def verify(z):
    require(z['id']==926 and z['source']==signature() and z['editions']==2 and tuple(z['counts'])==COUNT
            and z['strict']==[14,1,9] and len(bytes.fromhex(z['private']))==32,'Signed panel and dates')
    p = z['parameters']
    require((p['s'],p['n'],p['epsilon'])==(.15,.6,1.5) and 0.<p['omega']<1.
            and all(0.<v<np.inf for v in p.values()),'Positive original parameters')
    r = z['peaks']
    require(0.<=r['level']<=EPS and 0.<=r['rms']<=r['difference']<=EPS,'Level and difference errors')


def load(lab,ed='A'):
    """Use slice(offset[i],offset[i+1]) on x and Z for each of the 20 month pairs."""
    require(ed in ('A','B'),'Two archive editions')
    receipt = read(PUBLIC)
    verify(receipt)
    with np.load(directory(lab)/(ed+'.npz'),allow_pickle=False) as raw:
        panel = dict(raw.items())
    require(panel_hash(panel)==receipt['private'],'Unchanged full private panel')
    return panel


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda v:Path(v).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = build(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'First authorized release')
        marks.seal(PUBLIC,z)
    require(z==read(PUBLIC),'Same private reconstruction')
    print(z['counts'],z['strict'],z['peaks'])


if __name__=='__main__':
    main()

