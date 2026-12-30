"""#986. Envelope for the February buyer, wage and worker under unchanged D weights."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import dispatch_support_weight as wt
from .record import ROOT, VERIFY, require, read, fingerprints, write_json, digest

REG = ROOT/'references/lc_evidence_dispatch_support_activity_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*wt.FILES, wt.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_activity.py']))
EPS, E, SEAL = wt.EPS, wt.E, wt.SEAL
feb, prev, ref = wt.feb, wt.prev, wt.ref
NAMES = ('w', 'nonli', 'final', 'labor', 'worker')


def signature():
    a = read(REG)
    require(a['id']==986 and a['denominators']==prev.ELIGIBLE and
            a['threshold']==EPS and a['identity']==E, 'Frozen exercise')
    wt.verify(read(wt.PUBLIC))
    return SEAL(fingerprints(FILES))


def original(lab, ed):
    book = ref.book(lab, ed)
    require(ref.canonical([book[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'], 'Signed D')
    base, root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    result = {d:[] for d in feb.TREE}
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    for d,k,j,t,(x,v),seal,_,key in feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in result:
            continue
        require(len(result[d])==k and j==feb.TREE.index(d)+1 and key['sign']==2*k+1 and
                ref.canonical(seal)==book[d,k]['inputs']['seal'], 'Original date and parent')
        with ref.control.model.installed(t,'both'):
            m = t.m
            p = m.p
            require(feb.demand.buyer.parameters(m)==par and
                    (p.al,p.labor_weight,p.labor_elasticity_power,p.gamma[0],p.m_bar)==(5.,1.,1.,1.,.2),
                    'Original labor, production and input prices')
            r0 = m.c0.q/m.A
            require(m.b>1. and np.max(abs(np.asarray(m.slopes)-p.alpha_q*r0**m.b*m.b/r0))<E,
                    'Common slope, nonnegative aggregate cell bill')
            u = t.allocation(x[1],v[1])
            cols = ('ds','picked','spot','flex_price','w','y0','pb','omega','yb','nd',
                    'q','output','nw')
            vals = np.column_stack([*(u[c] for c in cols), u['consumption'][:,0], p.m_bar*np.exp(x[1][:,1])])
            require(vals.shape==(8,15) and np.all(vals>0.) and (vals[:,7]<1.).all(),
                    'All February siblings')
            result[d].append(np.repeat(vals,64,axis=0))
    return {k:np.vstack(v) for k,v in result.items()}


def wage(a,b):
    """Solve in relative log wages. Independently bisect the polynomial in W^(-1/10)."""
    require(a>0. and b>0. and np.isfinite([a,b]).all(), 'Interior CES')
    logw = brentq(lambda u: a*np.exp(-.5*u)+b*np.exp(-.3*u)-1., -100.,100.,xtol=1.e-14)
    lo,hi = 0.,min(a**(-.2),b**(-1./3.))+1.
    for _ in range(90):
        mid = .5*(lo+hi)
        if a*mid**5+b*mid**3>1.:
            hi = mid
        else:
            lo = mid
    W = np.exp(logw)
    error = abs(logw+10.*np.log(.5*(lo+hi)))
    require(error<E and W>0., 'Independent wage inversion')
    return float(W),float(error)


def activity(z, f, x, spot, q, par):
    """Reconstruct an outer corner in original units. Not a jointly feasible trade."""
    require(min(f,x,spot,q)>0., 'Strictly positive corner')
    f0,x0,_,pi0,w0,y0,pb0,omega,yb0,n0 = z[:10]
    pi = wt.effective(spot,f,par)
    v,t,l = pi/pi0,f/f0,x/x0
    r = v*t
    d = v**.2*t**.125*l**(-.05)
    W,eps = wage((1.-omega)/np.sqrt(w0/par['a0']),omega/(np.sqrt(pb0)*d))
    w = w0*W
    y = y0*r*d*W**(-1.2)
    # Rebuild from levels and the downstream production function.
    sales = pi*f/.15
    n = .60*sales/w
    yb = par['ab']*par['H']**par['phi']*n**.6*f**.15*x**.1
    pb = sales/yb
    out = y*w/par['a0']+sales
    labor = n+y/par['a0']+q/5.
    cw = w/labor
    err = max(eps, wt.equations([f,x,spot,pi,w,y,pb,omega,yb,n],None,par),
              abs(out/z[11]-r*d*W**.3), abs(pb/pb0-d**2*W**.6),
              abs(n/n0-r/W), abs(1.2*np.log(W)+np.log(y/y0)-np.log(r*d)),
              abs(cw*labor-w))
    require(err<E, 'Level and relative buyer and labor equations')
    return np.array([w,y,out,labor,cw]),float(err)


def basis(z):
    return z[..., [4,5,11,12,13]]


def compare(z, siblings, fhi, xlo, phi, qlo, qhi, par):
    require(0.<qlo<=qhi and siblings.shape==(8,15), 'One full parent')
    start,e = activity(z,z[0],z[1],z[2],z[10],par)
    e = max(e, float(np.max(abs(start-basis(z)))), wt.equations(z[:10],None,par))
    point,err = activity(z,fhi,xlo,phi,qhi,par)
    # Positive signed gaps place the entire bound outside all siblings, below
    # the minimum for output and labor, above the maximum for wage and worker use.
    lower = np.array([True,False,False,False,True])
    side = np.where(lower, 1., -1.)
    box = np.where(lower, basis(siblings).max(0), basis(siblings).min(0))
    rel = np.log(point/start)
    gap = side*np.log(point/box)
    gross = point[2]-point[4]
    with_input = gross-z[14]*qlo
    require(e<E and np.isfinite(rel).all() and np.isfinite(gap).all(), 'Original D and finite bounds')
    return rel,gap, np.array([gross,with_input]), max(e,err)

def aggregate(values):
    a,b,margins,e = map(np.asarray,zip(*values,strict=True))
    require(np.max(e)<E and np.all(margins[:,0]>=margins[:,1]), 'Ordered resource envelopes')
    side = np.array([1.,-1.,-1.,-1.,1.])
    return dict(n=len(e), error=float(np.max(e)), metrics={
        key:dict(limit=float(side[j]*np.min(a[:,j]*side[j])),
                 outside=int(np.sum(b[:,j]>EPS)), gap=float(np.min(b[:,j])),
                 original=int(np.sum(side[j]*a[:,j]>EPS))) for j,key in enumerate(NAMES)},
        resources={k:dict(failed=int(np.sum(margins[:,j]<-EPS)),
                          best=float(np.max(margins[:,j])),worst=float(np.min(margins[:,j])))
                   for j,k in enumerate(('gross','material'))})


def compute(lab,publish):
    code = signature()
    root = prev.home(lab)
    saved = [digest(root/'prices.npz')]+[digest(root/(t+'_'+k+'.npz')) for t,k in prev.GROUPS]
    require(SEAL(saved)==read(prev.PUBLIC)['private'], 'Prior extrema and prices')
    with np.load(root/'prices.npz',allow_pickle=False) as file:
        price = dict(file.items())
    data,ids = prev.proof_inputs(lab)
    weight = read(root.parent/'weight985.json')
    require(SEAL(weight)==read(wt.PUBLIC)['private'], 'Complete weight test')
    original_a = original(lab,'A')
    require(feb.route.hash_inputs(original_a)==feb.route.hash_inputs(original(lab,'B')), 'Both archives')
    par = read(feb.demand.buyer.PUBLIC)['parameters']
    results,private = {},{}
    for t,k in prev.GROUPS:
        key = t+'_'+k
        z = original_a[t]
        q = price[t][:,0]
        out = price[t][:,1]*np.exp(price['spot'][0]+feb.demand.B)
        feb.book.eq(data[t][:,0,4]*q,z[:,0])
        feb.book.eq(data[t][:,0,3]*q,z[:,1])
        feb.book.eq(data[t][:,0,0]*q,z[:,10])
        feb.book.eq(price[t][:,2],z[:,2])
        idx = ids[key]
        require(idx.tolist()==weight[key]['address'] and
                np.array_equal(z,np.repeat(z[::64],64,axis=0)), 'Common retained histories')
        with np.load(root/(key+'.npz'),allow_pickle=False) as u:
            require(np.array_equal(idx,u['address']), 'Original correspondence')
            limits = u['levels']
        rows = []
        for j,i in enumerate(idx):
            first = (i//512)*512
            sib = z[first:first+512:64]
            fhi = limits[j,5,1]*q[i]+EPS
            xlo = limits[j,6,0]*q[i]-EPS
            qlo,qhi = data[k][0,:,0]*q[i]+np.array([-EPS,EPS])
            rows.append(compare(z[i],sib,fhi,xlo,out[i]+EPS,qlo,qhi,par))
        results[key] = aggregate(rows)
        private[key] = dict(address=idx.tolist(),rows=[[*[a.tolist() for a in row[:3]],row[3]] for row in rows])
    detail = root.parent/'activity986.json'
    if publish and not detail.exists():
        write_json(detail,private)
    require(read(detail)==private and signature()==code, 'All bounds in address order')
    public = dict(id=986,code=code,results=results,private=SEAL(private))
    return dict(public,sha=SEAL(public))


def verify(r):
    require(r['id']==986 and r['code']==signature() and len(r['private'])==64 and
            SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'], 'Activity summary')
    require(len(r['results'])==len(prev.GROUPS), 'All strata')
    for (t,k),n in zip(prev.GROUPS,prev.ELIGIBLE,strict=True):
        u = r['results'][t+'_'+k]
        require(u['n']==n and 0<=u['error']<E and set(u['metrics'])==set(NAMES),
                'Complete buyer and wage checks')
        for m in u['metrics'].values():
            require(0<=m['outside']<=m['original']<=n and np.isfinite([m['limit'],m['gap']]).all()
                    and (m['outside']==n)==(m['gap']>EPS), 'One parent at a time')
        g,h = (u['resources'][key] for key in ('gross','material'))
        require(0<=g['failed']<=h['failed']<=n and g['best']>=h['best'] and
                g['worst']>=h['worst'] and min(g['best']-g['worst'],h['best']-h['worst'])>=0.,
                'Worker consumption and materials')
    return [u['n'] for u in r['results'].values()]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full private evidence')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Stored review')
