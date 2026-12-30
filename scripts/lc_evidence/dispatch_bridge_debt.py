"""#955. Post hoc E16 and E35 bounds at a fixed inherited investment and bond book."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from . import dispatch_recipe_feedback as fb
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_bridge_debt_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_bridge_debt.py',
         ROOT/'docs/955_lc_dispatch_bridge_debt.md', fb.PUBLIC, Path(fb.__file__),
         Path(fb.prev.__file__), Path(fb.old.__file__), Path(fb.old.patch.renew.__file__)]
old, prev, peak = fb.old, fb.prev, fb.peak
EPS = Q(10001,10**12)
RADIUS = dict(local=0., single=.00039015, mixed=.00245189, linear=.00245234)
ORDER = [(ed,sign) for ed in 'AB' for sign in (9,8)]


def registration():
    cfg = read(REG)
    fb.verify(read(fb.PUBLIC))
    require(cfg['id']==955 and cfg['previous']==[722,782,906,915,916,921] and
            cfg['receipt921']==digest(fb.PUBLIC,True) and cfg['rows']==[4,7,9] and cfg['state']==8 and
            cfg['address']==dict(arm='both',rule='i1_near',pair=4,editions=['A','B'],
                                 signs=[9,8],child=3,innovation_count=16) and
            (cfg['raw_and_scaled'],cfg['protection'],cfg['transition'])==(1.e-8,1.e-12,1.e-11)
            and cfg['log_radius']==RADIUS and set(cfg['cases'])==set(RADIUS),
            'Original history, protected cutoffs and retrospective radii')


def frac(x):
    return Q(float(x))


def envelope(A,W,B,I,G,L,s):
    """A already includes upward errors. I,G exclude current consumption. Use 16 original masses."""
    require(len(I)==len(G)==len(L)==16 and min(A,W,B,*I,*G,*L)>0
            and B>Q(32,10**12) and 0<=s<Q(1,2),'Positive budget, shadow, weights and radius')
    for seq in (I,G,L):
        require(seq[::2]==seq[1::2],'Collateral copies must agree at the reference')
    b = B+Q(32,10**12)
    h = 1-2*s
    g = sum(a if j//2==3 else a*h for j,a in enumerate(G))
    lo,hi = Q(0),max(Q(2),W/b)
    for _ in range(46):
        q = (lo+hi)/2
        if g*max(Q(0),W-EPS-b*q)**2-EPS>q:
            lo = q
        else:
            hi = q
    require(lo>EPS,'Positive financial lower bound')
    terms = []
    for j,(i,l) in enumerate(zip(I,L,strict=True)):
        fixed = j//2==3
        gap = (lo-EPS)*l*(1 if fixed else 1-s)-A
        factor = 1 if fixed else (h if gap>=0 else 1/h)
        terms.append(i*factor*gap)
    # Normalize the signed numerator by the reference sum, never the unknown new sum.
    slack = sum(terms)/sum(I)
    cap = A*sum(I)/sum(i*l for i,l in zip(I,L,strict=True))+EPS
    return lo,cap,slack


def certificate(t,ctx,v,w,radius):
    x,z,y,_,*rest = ctx
    a = t.allocation(y,np.repeat(w,2,axis=0))
    m,p = t.m,t.m.p
    require(tuple(p.gamma)==(1,2,2,2) and np.array_equal(m.prob,np.full(16,1/16))
            and np.all(y[:,8]==z['j'][0]) and z['j'][0]>1.e-8
            and np.all(y[:,11:14]==z['next_bonds'][0,:3]) and sum(map(frac,x[0,14:16]))==0
            and min(m.change,p.chi_j)>=0 and np.all(a['consumption']>0),
            'Interior project, inherited bond faces, positive consumptions and zero prior financier holding')
    W,B = -sum(map(frac,x[0,11:14])),-sum(map(frac,y[7,11:14]))
    j = frac(y[7,8])
    slope = frac(p.chi_j)+frac(m.change)
    cost = (frac(p.pj_bar)*frac(np.exp(x[0,2]))+frac(p.congestion)*sum(map(frac,x[0,7:9]))
            +frac(p.chi_j)*j+frac(m.change)*(j-frac(x[0,8])))
    upper = cost+EPS+slope*Q(1,10**11)+Q(1,10**12)
    I,G = [[frac(p.beta)/16/frac(c)**2 for c in a['consumption'][:,i]] for i in (1,3)]
    L = list(map(frac,a['shadow'][:,2]))
    q = frac(z['bond_price'][0])
    C,D = map(frac,z['consumption'][0,[1,3]])
    direct = [cost-C*C*sum(i*l for i,l in zip(I,L,strict=True)),q-C*C*sum(I),q-D*D*sum(G)]
    raw = t.residual(x,v,w,False)[0,[4,7,9]]
    scaled = t.residual(x,v,w,True)[0,[4,7,9]]
    err = max(peak(np.array(direct,float)-raw),peak(raw/[p.pj_bar,p.beta,p.beta]-scaled),
              float(abs(W-D-q*B)))
    require(err<1.e-12,'E16, producer and financier E35, both scales and financial budget')
    lo,cap,base = envelope(upper,W,B,I,G,L,Q(0))
    protected,_,slack = envelope(upper,W,B,I,G,L,Q(str(radius)))
    require((lo>cap)==(base>0) and protected<=lo and slack<=base,
            'Nested bounds and positive reference shadow')
    return dict(lower=float(lo),upper=float(cap),gap=float(lo-cap),buffer=float(slack),audit=err)


def functional(J,d,r):
    """Exact dual row of a stored floating Jacobian, without constructing a new policy."""
    n = len(r)
    require(J.shape==(n,n) and d.shape==r.shape==(n,) and n>0,'One square parent Jacobian')
    M = [list(map(frac,row))+[frac(b)] for row,b in zip(J.T,d,strict=True)]
    for i in range(n):
        k = next((k for k in range(i,n) if M[k][i]),None)
        require(k is not None,'Singular parent matrix')
        M[k],M[i] = M[i],M[k]
        M[i] = [a/M[i][i] for a in M[i]]
        for j in range(i+1,n):
            if M[j][i]:
                M[j] = [b-M[j][i]*a for b,a in zip(M[j],M[i],strict=True)]
    w = [Q(0)]*n
    for i in reversed(range(n)):
        w[i] = M[i][-1]-sum(w[j]*M[i][j] for j in range(i+1,n))
    require(all(sum(x*frac(v) for x,v in zip(w,c,strict=True))==frac(b)
                for c,b in zip(J.T,d,strict=True)),'Dual identity on exact floating inputs')
    parts = [-a*frac(b) for a,b in zip(w,r,strict=True)]
    return parts,EPS*sum(map(abs,w))


def direction(t,x,v,w,H):
    y = old.advance(t,x,v)
    def eq(b,scaled):
        next_w = w+np.einsum('ijk,ik->ij',H,old.advance(t,x,b)-y)
        return t.residual(*old.uniform(x,b,next_w),scaled)[0]
    seeds = v+1j*old.EPS*np.eye(32)
    T = np.stack([old.advance(t,x,b[None]).imag/old.EPS for b in seeds],-1)
    require(peak(T-T[3])<1.e-13,'Same endogenous transfer at all addresses')
    out = {}
    for name,scaled in [('raw',False),('scaled',True)]:
        J = np.stack([eq(b[None],scaled).imag/old.EPS for b in seeds],-1)
        r = eq(v,scaled)
        parts,room = functional(J,T[3,8],r)
        # Check a fixed common perturbation away from holding-boundary coordinates.
        a = np.linspace(-.001,.001,32)[None]
        a[:,t.m.npositive:] = 0.
        h = .0001
        diff = (eq(v+h*a,scaled)-eq(v-h*a,scaled))/(2*h)
        fd = peak(diff-J@a[0])
        require(fd<1.e-7,'Independent local directional check')
        out[name] = dict(center=float(sum(parts)),allowance=float(room),
                         bound=float(sum(parts)-room),investment=float(parts[4]),
                         producer=float(parts[7]),salt=float(parts[23]),difference=fd)
    require(abs(out['raw']['center']-out['scaled']['center'])<1.e-12,'Same linear target')
    return out


def replay(lab):
    source = fb.registration()
    prior,anchors = prev.registration()
    book,head,children,review = prev.private(lab,prior,anchors)
    file = fb.destination(lab)/'evidence.json'
    require(digest(file)==read(fb.PUBLIC)['private'],'Original #921 signed response archive')
    stored = read(file)
    results = []
    for ed in 'AB':
        t,x,v0,y0,w0,_,_,_,_,seal = old.archive(lab,ed)
        path = book/(ed+'.npz')
        require(seal==head['old']['source']==source['anchors'] and
                digest(path)==read(path.with_suffix('.json'))['controls'],'Same signed controls')
        with np.load(path,allow_pickle=False) as f:
            v,w = f['v'],f['w']
        with fb.parallel.model.installed(t,'both'),fb.tp.terminal(t),np.errstate(all='raise',under='ignore'):
            if ed=='A':
                H = fb.derivatives(lab,source,y0,w0)
                require(stored['roots']==old.src._array_sha(H),'Authenticated derivatives only')
            y = old.advance(t,x,v)
            for sign in (9,8):
                idx = len(results)
                prev.parent(t,x,v,w,children,sign,ed,review[idx],prior)
                row = fb.paired(t,x,v0,y0,w0,H,v,w,children[0],ed,sign,prior)
                require(row==stored['results'][idx],'Original full feedback vectors')
                ctx = old.patch.renew._context(t,x,y,v,sign)
                acts = dict(local=w,**fb.candidates(H,w0,y-y0,w,children[0]))
                tests = {k:certificate(t,ctx,v,a,RADIUS[k]) for k,a in acts.items()}
                moves = direction(t,ctx[0],v,acts['mixed'],H)
                results.append((ed,sign,tests,moves))
    require([(e,s) for e,s,*_ in results]==ORDER,'Both archives and collateral signs')
    def ranges(rows):
        return {k:[min(a[k] for a in rows),max(a[k] for a in rows)] for k in rows[0]}
    return dict(cases={k:ranges([z[k] for _,_,z,_ in results]) for k in RADIUS},
                mixed={k:ranges([z[k] for _,_,_,z in results]) for k in ('raw','scaled')})


def build(lab):
    registration()
    body = dict(id=955,sha256_lf=fingerprints(FILES),replays=4,solutions=0,
                decision='conditional_only',**replay(lab.resolve()))
    return dict(body,hash=fb.canonical(body))


def check_ranges(z,names):
    require(set(z)==set(names) and all(isinstance(v,list) and len(v)==2 and
            all(type(a) in (float,int) and np.isfinite(a) for a in v) and v[0]<=v[1]
            and v[1]-v[0]<1.e-8 for v in z.values()),'Finite matching pair of archive limits')


def check(body):
    require(body['decision']=='conditional_only' and body['replays']==4 and body['solutions']==0
            and set(body['cases'])==set(RADIUS) and set(body['mixed'])=={'raw','scaled'},
            'Conditional comparison, no extra branches or nonlinear solve')
    for k,z in body['cases'].items():
        check_ranges(z,['lower','upper','gap','buffer','audit'])
        require(min(z['lower'][0],z['upper'][0])>0 and 0<=z['audit'][0]<=z['audit'][1]<1.e-12 and
                all(abs(a-b-c)<1.e-12 for a,b,c in zip(z['lower'],z['upper'],z['gap'],strict=True)),
                'Budget, E16 and E35 bounds agree')
        if k=='local':
            require(z['gap'][1]<0 and z['buffer'][1]<0,'Retain original local positive control')
        else:
            require(z['gap'][0]>0 and z['buffer'][0]>0,'Strict conflict after the registered allowance')
    for z in body['mixed'].values():
        check_ranges(z,['center','allowance','bound','investment','producer','salt','difference'])
        require(z['difference'][0]>=0 and z['difference'][1]<1.e-7 and z['allowance'][0]>0
                and min(z['bound'][0],z['investment'][0],z['producer'][0])>0 and z['salt'][1]<0
                and all(abs(a-b-c)<1.e-12 for a,b,c in zip(z['center'],z['allowance'],z['bound'],strict=True)),
                'Investment direction and protected bound')
    require(abs(body['mixed']['raw']['center'][0]-body['mixed']['scaled']['center'][0])<1.e-12,
            'Both directional scales agree')
    return body['decision']


def verify(body):
    registration()
    require(set(body)=={'id','sha256_lf','replays','solutions','decision','cases','mixed','hash'}
            and body['id']==955 and body['sha256_lf']==fingerprints(FILES)
            and fb.canonical({k:v for k,v in body.items() if k!='hash'})==body['hash'],
            'Input and receipt identity')
    return check(body)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Cannot issue without both private archives')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Full private replay and public aggregate agree')
