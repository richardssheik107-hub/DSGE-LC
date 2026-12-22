"""First-order equilibrium with preannounced ore losses and plant availability, separately."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_access as fa, queued_availability as qa
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

on,am,pr,geom = fa.on,qa.am,fa.pr,qa.geom
SC = [s for s in am.study.SCENARIOS if s[0] in fa.ROUTES]
TYPES = ['ore/'+f'{r}/{l}/{t}' for r,l,t in SC]
SHOCKS = [*am.SHOCKS,*TYPES]
CASES = {k+'_'+f+'_'+r: [k,f,r=='buffer'] for k in pr.pq.KEYS for f in qa.path.FAMILIES
         for r in ['direct','buffer']}
SPEC = VERIFY/'lc_evidence_feed_scope_20261223.json'
OUT = VERIFY/'lc_evidence_feed_response_20261223.json'
FILES = list(dict.fromkeys([*fa.FILES,*qa.FILES,qa.OUT,SPEC,Path(__file__).resolve()]))
PLAN = dict(scope=read(SPEC),cases=CASES,calendar=qa.PERIODS,series=fa.LABELS,shocks=SHOCKS,
            target=qa.SOURCES,scale=.01,terms=am.TERMS)
ORDER = ['native','equipment','ore','both']
GROUPS = dict(native=list(range(3)),equipment=list(range(51)),ore=[0,1,2,*range(51,83)],
              both=list(range(83)))
POINTS = ['spot','q','physical','forward','inv','planned','c','q_sc','q_mica','q_salt',
          'arrivals_sc','arrivals_mica','reserve_sc','reserve_mica',
          'pressure_sc','pressure_mica','use_sc','use_mica','toll','active']
KEEP = [fa.LABELS.index(t) for t in POINTS]
STEPS = [0,1,2,3,4,6,9,12,24,36,68]
PLAN.update(steps=STEPS,points=POINTS,groups=GROUPS)


def forcing():
    shocks = np.zeros((69,84,5))
    shocks[:,4:52,:3] = qa.path.paths()[:,4:]
    for j,(k,lead,duration) in enumerate(SC):
        shocks[lead:lead+duration,j+52,3+fa.ROUTES.index(k)] = PLAN['scale']
    return shocks


class Both:
    """Apply the existing equipment bill after clearing allocation and feed procurement."""
    def __init__(self,m,loss):
        self.m,self.loss = m,loss

    def __getattr__(self,key):
        return getattr(self.m,key)

    def recover(self,x,y,h):
        return self.m.recover(x,y,h,self.loss)


def decode(a,v,d):
    m = a.m
    x = a.center+m.scale*v[:,:m.ns]
    y = m.positive_anchor*np.exp(v[:,m.ns:])
    b = Both(m,d[:,3:])
    return x,on.disruption(b,x,y,np.broadcast_to(a.hedge,(len(x),3)),d[:,:3])


def derivatives(a):
    m,j = a.m,dict(a.J)
    step = qa.path.STEP
    z = 1j*step*np.eye(5)
    v = np.zeros((5,a.width),dtype=complex)
    x0,c = decode(a,v,z*0.)
    x,h = decode(a,v,z)
    def rhs(y,u):
        f = {k:r[:,None] for k,r in u.items()}
        return m.conditions(x0,y,f,True,np.ones(1)).reshape(5,m.nu).imag.T[a.keep]/step
    u,e = rhs(h,c),rhs(c,h)
    dt = a.transition(x,h).imag.T/step
    obs = fa.observables(h).imag.T/step
    for fresh,t in [(u,'fd'),(e,'fdp'),(dt,'td'),(obs,'obs')]:
        close(qa.path.gap(fresh[:,3:]-j[t][:,-2:]),0.,1.e-11)
    j.update(fd=u,fdp=e,td=dt,obs=np.column_stack([j['obs'][:,:a.width],obs]))
    return j


def solve(a,j,d):
    m = a.m
    b = np.zeros((*d.shape[:2],m.npositive))
    rhs = -np.linalg.solve(a.L,np.column_stack([j['fd']+a.H@j['td'],j['fdp'],j['fyp']]))
    for t in reversed(range(68)):
        b[t] = np.column_stack([d[t],d[t+1],b[t+1]])@rhs.T
    x = np.zeros((*d.shape[:2],m.ns))
    x[0,:4,:4] = np.diag(np.asarray(m.p.shock_scales)/m.scale[:4])
    for t in range(68):
        x[t+1] = x[t]@a.T.T+b[t]@j['ty'].T+d[t]@j['td'].T
    v = np.concatenate([x,x@a.G.T+b],axis=2)
    y = np.concatenate([v,d],axis=2)@j['obs'].T
    return v,y


def checks(a,j,d,v,y):
    m = a.m
    b = np.zeros_like(v)
    b[0,:4,:m.ns] = v[0,:4,:m.ns]
    b[1:,:,:m.ns] = d[:-1]@j['td'].T
    b[:-1,:,m.ns:] = -d[:-1]@j['fd'].T-d[1:]@j['fdp'].T
    stack = a.factor(68).solve(b.transpose(0,2,1).reshape(-1,84))
    gap = qa.path.gap
    err = dict(stacked=gap(stack.reshape(69,a.width,84).transpose(0,2,1)-v),
               futures=gap(y[:-1,:,fa.LABELS.index('forward')]-y[1:,:,0]),
               neutral=gap(y[:,3]))
    feed,signal = a.solve(d[:,52:,3:])
    err['feed_only'] = max(gap(v[:,52:]-feed),gap(y[:,52:]-signal))
    step = qa.path.STEP
    err.update(raw=0.,transition=0.,labels=0.,conservation=0.,margins=0.)
    # Date-by-date derivatives. Rebuild all native successor branches at each date.
    for t in range(68):
        x,z = decode(a,1j*step*v[t],1j*step*d[t])
        _,f = decode(a,1j*step*v[t+1],1j*step*d[t+1])
        eq = m.conditions(x,z,{k:p[:,None] for k,p in f.items()},False,np.ones(1))
        err['raw'] = max(err['raw'],gap(eq.imag/step))
        err['transition'] = max(err['transition'],gap(a.transition(x,z).imag/step-v[t+1,:,:m.ns]))
        err['labels'] = max(err['labels'],gap(fa.observables(z).imag/step-y[t]))
        for check in [z['raw_start']+z['raw_buy']-z['raw_use']-z['raw_end'],
                      z['q']-sum(z['q_'+k] for k in on.ROUTES),
                      z['physical']-z['inv']-z['client']-z['earmarked']]:
            err['conservation'] = max(err['conservation'],gap(check.imag/step))
        # Independently recover self-operated marginal charges from each physical route.
        own = np.column_stack([z['q_'+k]-z['toll_'+k] for k in on.ROUTES])
        active = np.column_stack([z['a_'+k] for k in on.ROUTES])
        unit = (own/(active*m.other)-m.r0)*m.slopes+(z['m']-m.p.m_bar)[:,None]*m.expo
        unit[:,:2] += z['raw_rho']
        err['margins'] = max(err['margins'],gap(np.diff(unit.imag,axis=1)/step))
    require(max(err.values())<1.e-8,'Raw directional or recursion check')
    return err


def groups(g):
    require(g.shape==(83,15) and np.isfinite(g).all() and g[:,:7].min()>0.,'Production moments')
    h = g/g[:,0,None]
    return {k:h[v] for k,v in GROUPS.items() if k!='native'}


def constraints(h,market):
    # Bound the largest discrepancy across normalized variance and covariance rows.
    for s,t in market.items():
        for name,cols in [('total',[qa.Q,qa.PQ]),('routes',[qa.Q,qa.R,qa.PQ]),
                          ('with_stock',[qa.Q,qa.R,qa.PQ,qa.PS]),
                          ('with_basis',[qa.Q,qa.R,qa.PQ,qa.PB]),
                          ('joint',[qa.Q,qa.R,qa.PQ,qa.PS,qa.PB,qa.PR,qa.QR,qa.QS])]:
            if s=='monthly' and name not in ('with_stock','joint'):
                continue
            yield s+'_'+name,qa.matrix(h,np.asarray(t),cols)


def compare(g,target):
    cert = {name:{k:geom.maximin(z) for k,z in constraints(h,target)}
            for name,h in groups(g).items()}
    return dict(moments=g.tolist(),certificates=cert,native=am.profile(g[:3].sum(0)).tolist())


def evidence(out):
    private_directory(out)
    q = qa.validate(read(qa.OUT))
    obj = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    saved = []
    d = forcing()
    for name,(key,family,carry) in CASES.items():
        a = fa.Access(key,family,carry)
        j = derivatives(a)
        v,y = solve(a,j,d)
        record = obj['cases'][name] = dict(quality=a.quality,portfolio=a.hedge.tolist(),
             errors=checks(a,j,d,v,y),response={},windows={})
        for col in (0,1,*range(52,84)):
            label = SHOCKS[col if col<4 else col-1]
            for i in range(len(y)):
                saved.append(dict(policy=name,innovation=label,h=i,
                                  **dict(zip(POINTS,y[i,col,KEEP].tolist(),strict=True))))
            if col<4 or SC[col-52][1] in [0,1] and SC[col-52][2] in [1,3]:
                record['response'][label] = y[STEPS,col][:,KEEP].tolist()
        g = np.delete(y[:,:,0:13],3,axis=1).transpose(0,2,1)
        for window,dates in PLAN['calendar'].items():
            target = {s:q['sessions'][window][s][-1] for s in qa.SOURCES}
            record['windows'][window] = compare(am.moments(g,dates),target)
        print(name,record['quality']['linear'],max(record['errors'].values()),flush=True)
    return finish(out,validate(obj),{'impulses.csv':saved})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==list(CASES) and len(SHOCKS)==83 and
            fa.LABELS[:13]==am.OUTPUT and len(set(SHOCKS))==83,'Scope and order')
    ref = read(qa.OUT)
    for name,r in v['cases'].items():
        q = r['quality']
        require(q['linear']<1.e-8 and q['hedge']<1.e-7 and q['steady']<1.e-10 and q['slack']>0.
                and q['neutral']==3 and q['radius']<1.00002 and max(r['errors'].values())<1.e-8,
                'Local equilibrium')
        close(sum(r['portfolio']),0.,1.e-12)
        require(list(r['windows'])==list(PLAN['calendar']) and len(r['response'])==10,'Subsets')
        for k,a in r['response'].items():
            x = dict(zip(POINTS,np.array(a).T,strict=True))
            require(np.array(a).shape==(len(STEPS),len(POINTS)) and np.isfinite(a).all(),'Paths')
            for j in fa.ROUTES:
                if not CASES[name][2]:
                    close(qa.path.gap(x['reserve_'+j]),0.,1.e-12)
                    close(qa.path.gap(x['arrivals_'+j]-x['use_'+j]),0.,1.e-12)
        for k,a in r['windows'].items():
            market = {s:ref['sessions'][k][s][-1] for s in qa.SOURCES}
            g = np.array(a['moments'])
            for t,h in groups(g).items():
                cert = a['certificates'][t]
                for field,matrix in constraints(h,market):
                    geom.check_maximin(matrix,cert[field])
            close(qa.path.gap(am.profile(g[:3].sum(0))-a['native']),0.,1.e-12)
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(not args.publish,'Publication requires a fresh directory')
        validate(read(OUT))
    else:
        report = evidence(args.out)
        if args.publish:
            write_json(OUT,report)
