"""#968. Local portfolio margins on authenticated #868 state/control derivatives."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_industry_curve_tangent as g, dispatch_industry_issue as i
from .record import ROOT, VERIFY, read, digest, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_neighborhood_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*g.FILES,g.PUBLIC,*i.FILES,i.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_neighborhood.py']))
seal = i.basis.canonical
TOL,EPS = 1.e-8,1.e-10
Q = len(g.NAMES)*2
STEPS = np.tile(np.asarray(g.STEPS),len(g.NAMES))
CHOICE = np.array([-1.,1.])


def peak(*arrays):
    return max(float(abs(a).max()) for a in arrays)


def signature():
    r = read(REG)
    require(r['id']==968 and tuple(r['steps'])==g.STEPS and tuple(r['differentials'])==g.NAMES
            and Q==18 and r['limits']==dict(equations=TOL,matching=EPS),'Original neighborhood')
    return seal(fingerprints(FILES))


def load(lab,ed):
    tables = []
    for path,fld,keep in [(i.ref.private(lab)/'calendar'/f'{ed}.npz',i.book.PUBLIC,['book']),
                          (i.basis.folder(lab)/f'third{ed}.npz',i.PUBLIC,['d3','J'])]:
        require(read(fld)['private']==digest(path),'Archived H and J')
        with np.load(path,allow_pickle=False) as r:
            for key in keep:
                a = r[key]
                require(a.shape[:2]==(176,2),'All reference histories')
                tables.append(a)
    return tables


def measure(p,f,c,gamma):
    """Actual discounted valuations, with any number of leading scenario rows."""
    n = c.shape[0]
    w = c.reshape(n,73,8,3)**(-gamma[:,None,None,:])
    w = w/w.sum(2,keepdims=True)
    def val(w,z):
        return (w*z.reshape(n,-1,8,1)).sum(2)
    own = val(w,p[:,1:])
    H = val(w,f[:,1:])
    J = val(w[:,:9],H[:,1:,2])
    return (own-f[:,:73,None],H-H[:,:,2:],J-J[:,:,2:]),H[:,:,2],J[:,:,2]


def analytic(p,f,c,gamma,dp,df,dc,dgamma):
    """Differentiate normalized expectations; inputs are log changes except gamma."""
    w = c.reshape(73,8,3)**(-gamma)
    w /= w.sum(1,keepdims=True)
    logmass = (-dc*gamma-np.log(c)*dgamma[:,None,:]).reshape(len(dp),73,8,3)
    dw = w*(logmass-(logmass*w).sum(2,keepdims=True))
    def value(z,dz):
        m = len(z)//8
        return ((w[:m]*dz.reshape(len(dp),m,8,1))+
                dw[:,:m]*z.reshape(m,8,1)).sum(2)
    dh = value(f[1:],f[1:]*df[:,1:])
    h = (w*f[1:].reshape(73,8,1)).sum(1)[:,2]
    dj = value(h[1:],dh[:,1:,2])
    dn = value(p[1:],p[1:]*dp[:,1:])-f[None,:73,None]*df[:,:73,None]
    return dn,dh-dh[:,:,2:],dj-dj[:,:,2:]


def advantage(near,extra):
    """Separate all signed alternative vertices from the retained near holding."""
    n = extra.shape[-2]
    current = near[...,:n,:2]*CHOICE
    return np.stack((current-extra[...,:2],current+extra[...,:2]),axis=-1)


def box(value,d):
    """Exact first-order lower margin over each joint log-parameter cube."""
    require(d.shape==(Q,)+value.shape and np.isfinite(value).all() and np.isfinite(d).all(),
            'A full pair of gradients')
    grad = d.reshape(Q//2,2,*value.shape)
    norm = abs(grad).sum(axis=0)
    floor = value[None]-norm*np.array(g.STEPS).reshape((2,)+(1,)*value.ndim)
    possible = norm>0.
    radius = np.divide(value,norm,where=possible,out=np.full_like(norm,np.inf))
    return floor,radius


def readouts(t,x,v,directions,ed):
    z = t.allocation(np.vstack(x[:4]),np.vstack(v[:4]))
    p,f = z['spot'],z['forward']
    c = z['consumption'][1:,1:]
    gamma = np.array(t.m.p.gamma[1:])
    dp,df,dc = directions[:,:,4],directions[:,:,5],directions[:,1:,8:11]
    dgamma = np.zeros((Q,3))
    dgamma[np.repeat(np.array(g.NAMES)=='gamma_F',2),2] = gamma[2]
    # The two physical owners exhaust the near limit. Finance clears the book.
    held = np.array([-t.volume,t.volume,0.])
    require(peak(z['h'][:73]-held,directions[:,:73,24:26])<=EPS,'Unchanged binding near positions')
    base,H,J = measure(p[None],f[None],c[None],gamma[None])
    base = tuple(a[0] for a in base)
    gradient = analytic(p,f,c,gamma,dp,df,dc,dgamma)
    def at(h):
        A = p*np.exp(h[:,None]*dp)
        B = f*np.exp(h[:,None]*df)
        C = c*np.exp(h[:,None,None]*dc)
        G = gamma*np.exp(h[:,None]*dgamma/gamma)
        return measure(A,B,C,G)[0]
    imaginary = tuple(a.imag/1.e-24 for a in at(np.full(Q,1.e-24j)))
    gap = max(peak(a-b) for a,b in zip(gradient,imaginary,strict=True))
    require(gap<EPS,'Independent complex-step revaluation')
    if ed=='B':
        gamma_c = t.m.p.gamma[3]
        require(gamma_c==gamma[2],'Financial pricing index')
        # Use the exact static allocator on imaginary control directions and all saved nodes.
        zc = t.allocation(np.tile(np.vstack(x[:4]),(Q,1)).astype(complex),np.vstack(v[:4])[None,:,:].repeat(
            Q,axis=0).reshape(-1,32)+1.e-24j*directions.reshape(-1,32))
        direct = [zc[k].reshape(Q,-1).imag/1.e-24 for k in ('spot','forward')]
        alt = zc['consumption'].reshape(Q,585,4)[:,1:,1:].imag/1.e-24
        require(peak(direct[0]-p*dp,direct[1]-f*df,alt-c*dc)<EPS,
                'Held-state log-coordinate derivatives')
    plus,minus = at(STEPS),at(-STEPS)
    return base,H[0],J[0],gradient,plus,minus,gap


def match(origin,h,j,third,book,J,q):
    def block(name):
        return book[q,:,:,i.book.rows.BOOK.index(name)]
    def columns(name):
        return np.stack([block(name+'_'+owner) for owner in i.book.rows.OWNERS],axis=-1)
    return peak(columns('d1')-origin[0],columns('d2')-origin[1],third[q]-origin[2],
                block('H')-h,J[q]-j)


def margins(near,payoff,dn,de,plus,minus):
    a = advantage(near,payoff)
    b = advantage(dn,de)
    floor,radius = box(a,b)
    changes = np.stack([advantage(*q) for q in (plus,minus)])
    signs = np.array([1.,-1.]).reshape(2,1,1,1,1)
    lines = a+signs*STEPS[None,:,None,None,None]*b
    require(np.isfinite([changes,lines]).all(),'Finite real displacements')
    require(np.all(floor[None,np.tile(np.arange(2),9)]<=lines+EPS),'Box covers both axial directions')
    return dict(base=a,gradient=b,floor=floor,radius=radius,actual=changes,lines=lines)

def folder(lab):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private readback')
    return lab/'结构续验_20261230'/'估值资格'/'邻域'


def run(lab,ed,pilot):
    source = signature()
    root = folder(lab)
    root.mkdir(parents=True,exist_ok=True)
    d = read(g.PUBLIC)
    g.verify(d)
    i.verify(read(i.PUBLIC))
    i.book.verify(read(i.book.PUBLIC))
    book,third,J = load(lab,ed)
    tally = []
    source0 = i.ref.book(lab,ed)
    require(seal([source0[k] for k in i.ref.PAIRS])==read(i.ref.PUBLIC)['reference'],'D roster')
    study = lab.parent.parent
    stream = i.ref.signed.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',ed,0,1)
    for q,(day,k,j,t,(x,v),stamp,_,key) in enumerate(stream):
        require((day,k)==i.ref.PAIRS[q] and source0[day,k]['inputs']['seal']==seal(stamp),
                'Same dated opening')
        path = g.folder(lab)/f'lane{k}'
        index = path/'A.json'
        require(d['private'][k]==digest(index) and read(index)==read(path/'B.json'),'#868 paired lane')
        r = read(index)['roster'][q//8]
        path = path/day
        require(digest(path/'A.json')==digest(path/'B.json')==r,'Tangent checks')
        p = read(path/'A.json')
        file = path/'direction.npz'
        require(p['code']==d['code'] and p['day']==day and p['lane']==k and
                p['result']['sha']==digest(file),'Original directions')
        with np.load(file,allow_pickle=False) as data:
            dv = np.concatenate([data['v'+str(k)] for k in range(4)],axis=1)
        require(dv.shape==(18,585,32),'Full signed valuation horizon')
        state = t.s
        try:
            t.s = x[0][0].copy()
            with g.s.model.installed(t,'both'):
                base,h,y,grad,plus,minus,err = readouts(t,x,v,dv,ed)
        finally:
            t.s = state
        referr = match(base,h,y,third,book,J,q)
        require(referr<=EPS,'Same #819 and #828 owners, both signs')
        indicators = {}
        for a,key in enumerate(('H','J'),1):
            u = margins(base[0],base[a],grad[0],grad[a],
                        (plus[0],plus[a]),(minus[0],minus[a]))
            for name,values in u.items():
                indicators[key+name] = values
        indicators.update(near=np.stack([a[:,:73,2] for a in (plus[0],minus[0])]),
                          fprime=grad[0][:,:,2],fp=np.array([err,referr]),
                          faces=np.array([[bool(v) for v in a['faces']] for a in p['result']['audit']]),
                          residuals=np.array([a['extrapolated'] for a in p['result']['audit']]))
        tally.append(indicators)
        if k==7 or not q:
            print(ed,q,day,err,referr,flush=True)
        if pilot:
            stream.close()
            break
    require(len(tally)==(1 if pilot else 176) and signature()==source,'All registered dates')
    dest = root/(('first' if pilot else 'full')+ed+'.npz')
    out = {k:np.stack([r[k] for r in tally]) for k in tally[0]}
    if not dest.exists():
        with dest.open('xb') as fp:
            np.savez(fp,**out)
    with np.load(dest,allow_pickle=False) as z:
        require(set(z.files)==set(out) and all(np.array_equal(z[k],out[k]) for k in out),'Durable margins')
    i.basis.seal(dest.with_suffix('.json'),dict(code=source,sha=digest(dest),n=len(tally)))

def report(z):
    mask = z['faces']
    residual = z['residuals']
    out = dict(linear=peak(z['fprime']),cross=peak(z['fp']),finance=peak(z['near']),
               switched=int(mask.sum()),trials=int(mask.size),uncertified=int((residual>TOL).sum()))
    for key,n in (('H',73),('J',9)):
        a,b,floor,radius,acts,lines = [z[key+s] for s in
                ('base','gradient','floor','radius','actual','lines')]
        require(a.shape==(176,n,2,2) and b.shape==(176,18,n,2,2) and
                floor.shape==(176,2,n,2,2) and acts.shape==(176,2,18,n,2,2),'All vertices')
        row = dict(base=a.min(axis=(0,1,3)).tolist(),joint=floor.min(axis=(0,2,4)).tolist(),
                   axial=lines.min(axis=(0,1,3,5)).reshape(9,2,2).tolist(),
                   exact=acts.min(axis=(0,1,3,5)).reshape(9,2,2).tolist(),
                   error=peak(lines-acts),radius=radius.min(axis=(0,2,4)).tolist(),
                   derivative_gap=peak(b[:,0::2]-b[:,1::2]),
                   nonpositive=(floor<=0).any(axis=-1).sum(axis=(0,2)).tolist())
        out[key] = row
    return out


def review(lab):
    receipts = []
    top = folder(lab)
    for ed in 'AB':
        p = top/f'full{ed}.npz'
        sub = read(p.with_suffix('.json'))
        require(sub==dict(code=signature(),sha=digest(p),n=176),'Paired signature')
        with np.load(p,allow_pickle=False) as a:
            receipts.append(report(a))
    require(receipts[0]==receipts[1] and digest(top/'fullA.npz')==digest(top/'fullB.npz'),
            'Every signed margin unchanged')
    body = dict(id=968,code=signature(),private=digest(top/'fullA.npz'),results=receipts[0])
    return dict(body,sha=seal(body))


def verify(r):
    require(r['id']==968 and r['code']==signature() and
            r['sha']==seal({k:v for k,v in r.items() if k!='sha'}),'Public receipt')
    a = r['results']
    require(a['trials']==6336 and 0<=a['switched']<=a['trials'] and
            0<=a['uncertified']<=a['trials'] and a['cross']<=EPS,'Signed displacements')
    for k in ('H','J'):
        row = a[k]
        x,y = np.array(row['axial']),np.array(row['exact'])
        f = np.array(row['joint'])
        require(x.shape==y.shape==(9,2,2) and f.shape==(2,2) and np.all(f<=x+EPS)
                and peak(x-y)<=row['error']+EPS and min(row['base'])>0 and
                np.all(np.array(row['radius'])>0) and np.all(f<=np.asarray(row['base'])+EPS),
                'Common box includes both signs and all single-axis endpoints')
    return [v['joint'] for v in (a['H'],a['J'])]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--edition',choices=['A','B'])
    cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.edition:
        require(opt.lab and not opt.publish,'Authenticated private archive')
        run(opt.lab,opt.edition,opt.pilot)
    else:
        require(opt.lab or not opt.publish,'Full replay needed')
        result = review(opt.lab) if opt.lab else read(PUBLIC)
        print(verify(result))
        if opt.publish and not PUBLIC.exists():
            write_json(PUBLIC,result)
        if opt.lab:
            require(read(PUBLIC)==result,'No changed results')
