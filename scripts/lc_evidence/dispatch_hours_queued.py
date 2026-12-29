"""#911. Distinguish inherited levels, queued demand and a material-cost intercept."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_hours_strip as h
from .record import ROOT, VERIFY, require, digest, fingerprints, read

REG = ROOT/'references/lc_evidence_dispatch_hours_queued_20261230.json'
PUBLIC = VERIFY/REG.name
s = h.s
canonical = h.old.basis.canonical
FILES = [h.REG,h.old.PUBLIC,h.history.PUBLIC,h.old.OLD,REG,
         Path(h.__file__).resolve(),Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_hours_queued.py']
EPS = 1.e-24
TOL = 1.e-8
KEYS = ('past_demand','past_cost','known_demand','known_cost')
ACT = ('sc','mica','salt')


def peak(*arr):
    require(all(np.isfinite(a).all() for a in arr),'Finite directional check')
    return float(max(np.max(np.abs(a)) for a in arr))


def folder(lab):
    d = (lab/'结构续验_20261230'/'预告独立').resolve()
    require(lab.is_absolute() and not d.is_relative_to(ROOT),'Private directory only')
    return d


def registration():
    plan = read(REG)
    require(plan['id']==911 and plan['pilot']==dict(day='2024-08',lane=0,target_layer=1,
            columns=list(KEYS),state_width=27,control_width=32,levels=5,active_rows=[21,22,23],
            tolerance=TOL) and tuple(h.COLUMNS)==KEYS and len(s.DAYS)==22 and s.DAYS[0]=='2024-08',
            'Predeclared directions, calendar, activation and tolerance')
    return canonical(fingerprints(FILES))


def inputs(radius):
    """Independent representation, using the D queue for known demand only."""
    d,c = radius
    require(d>0 and c>0 and np.isfinite([d,c]).all(),'Positive one-lag scales')
    x = np.zeros((4,27))
    x[0,[0,23]] = d
    x[1,1] = c
    x[2,24] = d
    jumps = np.zeros_like(x)
    jumps[3,1] = c
    return x,jumps


def news(radius):
    """First-transition displacements when the initial history is fixed."""
    seeds,jumps = inputs(radius)
    jumps[2] = seeds[0]
    return jumps


def feedback(t,x,v):
    # No #908 columns enter this backward pass. Discard all Newton corrections.
    rules = [None]*5
    for j in range(4,0,-1):
        policy = np.empty((len(x[j]),32,27))
        width = 48 if j==4 else 6
        for start in range(0,len(x[j]),width):
            end = min(start+width,len(x[j]))
            child = None
            if j<4:
                child = (v[j+1][8*start:8*end].reshape(-1,8,32),
                         np.zeros((end-start,8,32)),
                         rules[j+1][8*start:8*end].reshape(-1,8,32,27))
            _,policy[start:end] = t.block(x[j][start:end],v[j][start:end],child)
        require(np.isfinite(policy).all(),'Finite descendant feedback')
        rules[j] = policy
    return rules


def rebuild(t,x,v,radius):
    rules = feedback(t,x,v)
    seeds,jumps = inputs(radius)
    # Differentiate only the 32 root controls and four physical seeds here.
    X = x[0]+1j*EPS*np.vstack((np.zeros((32,27)),seeds))
    U = v[0]+1j*EPS*np.vstack((np.eye(32),np.zeros((4,32))))
    z = t.allocation(X,U)
    Y = t.move(X,z)
    Y[32:] += 1j*EPS*jumps[:,None,:]
    V = v[1]+1j*np.einsum('nbc,buc->nbu',Y.imag,rules[1])
    future = t.allocation(Y.reshape(-1,27),V.reshape(-1,32))
    R = t.equations(X,z,future,True).imag/EPS
    dv0 = np.linalg.solve(R[:32].T,-R[32:].T).T
    result = []
    for i in range(4):
        dx,dv = [seeds[i:i+1]],[dv0[i:i+1]]
        for j in range(4):
            X = x[j]+1j*EPS*dx[j]
            U = v[j]+1j*EPS*dv[j]
            dy = t.move(X,t.allocation(X,U)).reshape(-1,27).imag/EPS
            if j==0:
                dy += jumps[i]
            dx.append(dy)
            dv.append(np.einsum('nab,nb->na',rules[j+1],dy))
        result.append((dx,dv))
    return result


def activations(t,X,U,layer,jump,step):
    """Expand both collateral siblings at each of two dates and price the three lines."""
    m = t.m
    a = t.allocation(X[layer],U[layer])
    child = m.successors(X[layer],a).reshape(-1,27)
    if not layer:
        child += step*jump
    b = t.allocation(child,np.repeat(U[layer+1],2,axis=0))
    factor = m.p.beta*(a['consumption'][:,1,None]/
                        b['consumption'][:,1].reshape(-1,16))**m.p.gamma[1]
    return np.column_stack([a['entry_'+k]-np.sum(m.prob*factor*b['change_'+k].reshape(-1,16),1)
                            for k in ACT])


def equations(t,x,v,dx,dv,intercept):
    X,U = [[a+1j*EPS*b for a,b in zip(base,d,strict=True)]
           for base,d in ((x,dx),(v,dv))]
    z = [t.allocation(y,w) for y,w in zip(X,U,strict=True)]
    raw,scaled,links,activation = [],[],[],[]
    for j in range(5):
        if j<4:
            rr,ss = [t.equations(X[j],z[j],z[j+1],b) for b in (False,True)]
            diff = X[j+1]-t.move(X[j],z[j]).reshape(-1,27)
            links.append(diff.imag/EPS)
            if j<2:
                check = activations(t,X,U,j,intercept,1j*EPS)
                activation.append(peak(check.real,check.imag/EPS,(rr[:,21:24]-check).imag/EPS,
                                       (ss[:,21:24]-check/t.m.marginal_scale).imag/EPS))
        else:
            rr,ss = [t.residual(X[j],U[j],scaled=b) for b in (False,True)]
        raw.append(peak(rr.imag/EPS))
        scaled.append(peak(ss.imag/EPS))
    pre = peak(links[0])
    links[0] -= intercept
    return dict(raw=max(raw),scaled=max(scaled),transition=peak(*links),before=pre,
                activation=max(activation))


def price(v,dv,gamma):
    """Differentiate the parent strip directly in log controls including weight changes."""
    def prior(p,dp,u,du):
        a = np.exp(-gamma*u[:,10].reshape(-1,8))
        da = -gamma*du[:,10].reshape(-1,8)*a
        total = a.sum(1)
        value = (a*p.reshape(-1,8)).sum(1)/total
        move = (a*dp.reshape(-1,8)+da*(p.reshape(-1,8)-value[:,None])).sum(1)/total
        return value,move

    near = [np.exp(b[:,5]) for b in v[:3]]
    direction = [a*b[:,5] for a,b in zip(near,dv[:3],strict=True)]
    p1,d1 = prior(near[2],direction[2],v[2],dv[2])
    h0,dh = prior(near[1],direction[1],v[1],dv[1])
    j0,dj = prior(p1,d1,v[1],dv[1])
    return np.array([dv[0][0,5],dh[0]/h0[0],dj[0]/j0[0]])-dv[0][0,4]


def timing(t,x,v,stored,radius,curves):
    """Check first-transition timing in the actual model, even at fixed controls."""
    p = t.m.p
    rho = np.asarray(p.shock_persistence[:2])
    require(np.all((rho>0)&(rho<1)), 'Inherited state scales')
    seeds,extra = inputs(radius)
    jumps = news(radius)
    z = t.allocation(x[0],v[0])
    X = x[0].copy()
    X[:,24] += radius[0]
    changed = t.allocation(X,v[0])
    direct = peak(*[z[k]-changed[k] for k in z])
    diff = t.m.successors(X,changed)-t.m.successors(x[0],z)
    err = max(direct,peak(diff-jumps[2]))
    delays = []
    equal_next = []
    for i in range(2):
        # Removing one past unit as the future unit is added changes the opening.
        a,b = stored[i]
        u,w = stored[i+2]
        dx = [q-r for q,r in zip(u,a,strict=True)]
        dv = [q-r for q,r in zip(w,b,strict=True)]
        path = equations(t,x,v,dx,dv,jumps[i+2])
        history = peak(dx[0])
        err = max(err,peak(dx[0]+seeds[i]), abs(history-radius[i]),abs(path['before']-radius[i]),
                  peak(price(v,dv,p.gamma[3])-curves[i+2]+curves[i]),
                  *(n for key,n in path.items() if key!='before'))
        delays.append(dict(history=history,**path))
        # Equal next exogenous levels, using different histories, need not give equal quotes.
        masked = [0,1,2,3,23,24]
        gap = a[1][:,masked]/rho[i]-u[1][:,masked]
        err = max(err,peak(gap))
        equal_next.append(curves[i]/rho[i])
    # Injecting material news through the demand queue leaves cost untouched.
    wrong = peak(diff[:,:,1]-extra[3,1])
    err = max(err,abs(wrong-radius[1]))
    require(err<=TOL,'Queue identity, date-specific physical units and unchanged innovations')
    return dict(delay_details=delays,equal_next=np.array(equal_next).tolist(),timing_error=err,
                wrong_queue=wrong)


def check_tree(t,x,v,stored,radius,jac):
    require((t.m.now,t.m.later,t.m.end)==(1,0,0) and
            np.array_equal(t.prob,np.full(8,1/8)) and np.array_equal(t.m.prob,np.full(16,1/16)),
            'All-now D and original sibling probabilities')
    rho = t.m.p.shock_persistence
    require(np.array_equal(np.array(t.m.primitive[:2])*rho[:2],radius) and
            max(peak(y[:,24]) for y in x)==0.,'One-lag radius and empty actual demand queue')
    cols = rebuild(t,x,v,radius)
    offsets = news(radius)
    errors = []
    curves = []
    for i,((dx,dv),(a,b)) in enumerate(zip(cols,stored,strict=True)):
        # An initial queue entry replaces the original first-transition demand intercept.
        seed = dx[0].copy()
        if i==2:
            seed[:,24]=0.
        state = peak(seed-a[0],*[p-q for p,q in zip(dx[1:],a[1:],strict=True)])
        control = peak(*[p-q for p,q in zip(dv,b,strict=True)])
        calc = equations(t,x,v,a,b,offsets[i])
        repriced = price(v,dv,t.m.p.gamma[3])
        quote = peak(jac[i,:,10:13]-repriced)
        curves.append(repriced)
        errors.append(dict(state=state,control=control,strip=quote,**calc))
    queue = equations(t,x,v,*cols[2],np.zeros(27))
    curves = np.stack(curves)
    targets = np.array([0.,0.,*radius])
    err = max(peak(targets-[r['before'] for r in errors]),
              max(v for r in errors+[queue] for k,v in r.items() if k!='before'),queue['before'])
    require(err<=TOL,'Independent full tangent, activation, raw equations and strip')
    return dict(directions=errors,queue=queue,peak=err,curves=curves.tolist(),
                delay=(curves[2:]-curves[:2]).tolist(),
                **timing(t,x,v,stored,radius,curves))

def panel(row,prior):
    J = np.asarray(row['jac'])
    n = 64 if row['day']=='2026-03' else 8
    scale = np.array(row['opening']['radius'])
    require(J.shape==(4,n,16) and scale.shape==(2,) and min(scale)>0 and
            np.isfinite(J).all(),'Original addresses and positive physical scale')
    old = np.array([item['total'] for item in prior['items'][16:]])
    require(old.shape==(2,5) and prior['passed'] and all(entry['h']==1.e-6 for entry in prior['items'][16:]),
            'Unit-state central readout at #735')
    mean = J[:2,:,:5].mean(1)
    physical = peak(mean/scale[:,None]-old)
    normalized = peak(mean-scale[:,None]*old)
    require(max(physical,normalized)<=1.e-8,'History columns in both units')
    return dict(addresses=n,physical=physical,normalized=normalized)


def pilot(lab,edition='A'):
    base,dest = (lab.parent.parent/p for p in ('交付与存量_20261226','交付与货权_20261227'))
    day,k,j,t,(x,v),seal,_,key = next(s.inputs.stream(base,dest,edition,0,8))
    require((day,k,j)==('2024-08',0,1),'Original first case only')
    strip = h.folder(lab)
    path = strip/'lane0'/day
    orig = path/'A.json'
    row = read(orig)
    require(read(strip/'pilot.json')==dict(code=h.signature(),first=digest(orig))
            and row['code']==h.signature() and row['tree']==seal['tree'] and
            row['opening']['joint']==key['delta'] and row['sha']==digest(path/'direction.npz'),
            'Original tree, opening, tangent and pilot')
    with np.load(path/'direction.npz',allow_pickle=False) as f:
        require(len(f.files)==10,'Five levels in original order')
        grids = [[f[p+str(j)] for j in range(5)] for p in 'xv']
    saved = [tuple([a[i] for a in grid] for grid in grids) for i in range(4)]
    with s.model.installed(t,'both'), h.gl.parallel._single_thread(), np.errstate(all='raise',under='ignore'):
        t.s = x[0][0].copy()
        require(t.measure(x,v)['limit']<=TOL,'Original D solution')
        test = check_tree(t,x,v,saved,row['opening']['radius'],np.asarray(row['jac']))
    return dict(old=digest(orig),test=test)

def pilot_summary(item):
    r = item['test']
    curves = np.array(r['curves'])
    delayed = np.array(r['delay'])
    history = np.array(r['equal_next'])
    require(curves.shape==(4,3) and delayed.shape==history.shape==(2,3)
            and peak(delayed-curves[2:]+curves[:2])<TOL,'Positive news versus equal-sized transfer')
    lines = r['directions']
    return dict(peak=max(r['peak'],r['timing_error']),
                state=max(o['state'] for o in lines),control=max(o['control'] for o in lines),
                curve=max(o['strip'] for o in lines),activation=max(o['activation'] for o in lines),
                queue=max(r['queue'].values()),
                omitted_min=min(o['before'] for o in lines[2:]),
                delay_min=min(d['history'] for d in r['delay_details']),
                wrong_queue=r['wrong_queue'],opposite=int((history*curves[2:]<0).sum()),
                current_negative=int((history<0).sum()),added_positive=int((curves[2:]>0).sum()),
                transfer_difference=peak(delayed-curves[2:]))


def roster(lab):
    """Compare per-opening means, never averaging March's 64 addresses across pairs."""
    old = h.old
    old.verify(read(old.PUBLIC))
    archived = read(old.OLD)
    old.release.verify(archived)
    require(not archived['failed'],'All #735 responses available')
    historical = old.release.signed(lab)
    h.history.verify(read(h.history.PUBLIC))
    a,b = [h.history.proposals(lab.parent.parent,ed) for ed in 'AB']
    require(a==b,'Same #778 physical radii')
    prior = read(old.PUBLIC)
    strip = h.folder(lab)
    code = h.signature()
    detail = []
    signed = []
    for lane in range(8):
        path = old.folder(lab)/f'lane{lane}'
        receipt = read(path/'A.json')
        require(digest(path/'A.json')==prior['private'][lane] and receipt==read(path/'B.json') and
                len(receipt['roster'])==22 and receipt['code']==prior['code'],'Signed #868 catalogue')
        for i,day in enumerate(s.DAYS):
            current = strip/f'lane{lane}'/day
            row = read(current/'A.json')
            opening = lab/'local735'/f'lane{lane}'/(day+'.json')
            earlier = read(path/day/'A.json')
            require(row==read(current/'B.json') and row['code']==code and
                    (row['day'],row['k'])==(day,lane) and row['opening']==a[day] and
                    row['prev']==digest(path/day/'A.json')==receipt['roster'][i] and
                    earlier['prior']==digest(opening) and row['tree']==read(opening)['opening']['tree']
                    and peak(np.array(row['obs'])[:,:10]-earlier['base'])<=1.e-12 and
                    all(m['linear']<=TOL for m in row['diagnostics']),
                    'Same direction, scale, D tree and dated observables')
            signed.append(digest(current/'A.json'))
            detail.append(dict(day=day,lane=lane,**panel(row,historical[day,lane])))
    evidence = h.review(lab)  # hash every npz; never call its nonlinear or tangent solver
    h.verify(evidence)
    require(canonical(signed)==evidence['private'] and
            (not h.PUBLIC.exists() or read(h.PUBLIC)==evidence),'Complete #908 receipts')
    return detail,evidence


def partial(lab):
    a,b = [pilot(lab,e) for e in 'AB']
    require(a==b,'Both original D inputs recover the same first-pair directions')
    path = folder(lab)/'pilot.json'
    h.old.basis.seal(path,a)
    return pilot_summary(a),digest(path)


def replay(lab):
    source = registration()
    summary,sha = partial(lab)
    detail,prior = roster(lab)
    path = folder(lab)/'means.json'
    h.old.basis.seal(path,detail)
    require(registration()==source,'Unchanged program and upstream checks')
    aggregate = dict(pairs=len(detail),addresses=sum(r['addresses'] for r in detail),
                     normalized=max(r['normalized'] for r in detail),
                     physical=max(r['physical'] for r in detail),pilot=summary)
    return dict(id=911,source=source,strip=prior,private=[sha,digest(path)],
                aggregate=aggregate,sha=canonical(aggregate),nonlinear_solves=0)


def verify(row):
    require(set(row)=={'id','source','strip','private','aggregate','sha','nonlinear_solves'} and
            row['id']==911 and row['source']==registration() and row['nonlinear_solves']==0 and
            len(row['private'])==2 and all(len(bytes.fromhex(x))==32 for x in row['private']),
            'Public source and private fingerprints')
    h.verify(row['strip'])
    require(set(row['strip'])=={'source','pairs','directions','private','linear','analytic',
                               'reading','active','failed'} and
            (not h.PUBLIC.exists() or read(h.PUBLIC)==row['strip']),'Same #908 receipt')
    a = row['aggregate']
    require(set(a)=={'pairs','addresses','physical','normalized','pilot'} and
            a['pairs']==176 and a['addresses']==1856 and row['sha']==canonical(a) and
            all(0<=a[k]<=TOL for k in ('physical','normalized')),'Full #735 history roster')
    r = a['pilot']
    limits = {'peak','state','control','curve','activation','queue'}
    counts = {'opposite','current_negative','added_positive'}
    contrasts = {'delay_min','omitted_min','wrong_queue','transfer_difference'}
    require(set(r)==limits|counts|contrasts and all(0<=r[k]<=TOL for k in limits) and
            all(type(r[k]) is int and r[k]==6 for k in counts) and
            all(TOL<r[k]<np.inf for k in contrasts),'Single-pilot timing and signed contrast')
    return dict(id=911,pairs=a['pairs'],pilot=r['peak'],mean_error=a['physical'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    require(args.lab is not None or not (args.pilot or args.publish),'Full private review required')
    if args.pilot:
        require(not args.publish,'Pilot never certifies the full archived grid')
        registration()
        print(partial(args.lab))
    else:
        body = replay(args.lab) if args.lab is not None else read(PUBLIC)
        print(verify(body))
        if args.publish:
            h.old.basis.seal(PUBLIC,body)
        if args.lab is not None:
            require(read(PUBLIC)==body,'Matching public #911 receipt')

