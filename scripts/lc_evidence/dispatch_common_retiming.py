"""#1004. A common February level, a two-month reallocation and original buyer uses."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from scipy.optimize import linprog
from . import dispatch_common_gate as g, dispatch_support_balance as prices
from .record import ROOT, VERIFY, require, read, digest, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_common_retiming_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*g.FILES,g.PUBLIC,*prices.FILES,prices.PUBLIC,REG,Path(__file__).resolve()]))
MODES = ('center','same','wide','external_relative_only')
a,B,E = .99,.01,1.e-10

def signature():
    r = read(REG)
    require((r['id'],r['paired'],r['bound'],r['prior'],r['survival'],r['band'],r['identity'],
             tuple(r['trees']),tuple(r['order']))==(1004,1002,1003,[983,984],a,B,E,g.paths.TREE,MODES),
            'Common bases and retained monthly log bands')
    return prices.SEAL(fingerprints(FILES))

def logbox(x,r,mode):
    require(mode in MODES and x.shape==r.shape==(3,) and np.isfinite(x+r).all() and
            (x>r).all() and (r>=0.).all(),'Ordered positive display intervals')
    # Eliminate the displayed levels. Three intervals for Feb/Jan, Mar/Feb and Mar/Jan.
    lo,hi=x-r,x+r
    if mode=='center': lo=hi=x
    l,u=np.tril_indices(3,-1)
    jj=[0,2,1]
    band=B*(l-u)
    bounds=np.array([lo[l]/hi[u]*np.exp(-band),hi[l]/lo[u]*np.exp(band)])[:,jj]
    if mode=='wide':
        bounds[:,2]=bounds[:,0]*bounds[:,1]
    return bounds

def vertices(p):
    (a,b,c),(d,e,f)=p
    x0=max(a,c/e)
    x1=min(d,f/b)
    y0=max(c,b*x0)
    y1=min(f,e*x1)
    require(0<x0<=x1 and 0<y0<=y1 and y0<=e*x0+1e-10 and y1>=b*x1-1e-10,
            'Feasible projection')
    return np.array([[x0,y0],[x1,y1]])

def numerical(p,q,R,Y,Z):
    # Independent full material LP. x=(Q2,Q3,S2,S3,e).
    O=np.eye(5)
    u,v,s,t,r=O
    rows=[];rhs=[]
    def le(k,h):
        rows.append(k);rhs.append(h)
    def interval(k,lo,hi):
        le(-k,-lo);le(k,hi)
    for box,f,l,d in [(p,u,v,1.),(q,s,t,R)]:
        interval(f,box[0,0]*d,box[1,0]*d)
        le(box[0,1]*f-l,0.)
        le(l-box[1,1]*f,0.)
        interval(l,box[0,2]*d,box[1,2]*d)
    # G2 and G3 must both be positive. Opening .99 R occurs once.
    le(s-u,a*R);le(t-v-a*s,0.)
    for h,y in [(u+v,Y),(u+v-(1.-a)*s-t,Z-a*R)]:
        le(h-r,y);le(-h-r,-y)
    res=linprog(r,A_ub=rows,b_ub=rhs,bounds=(0.,None),method='highs',
                options={'primal_feasibility_tolerance':1e-10,
                         'dual_feasibility_tolerance':1e-10})
    require(res.success and np.max(np.dot(rows,res.x)-rhs)<1.e-9,'LP failure')
    return res.fun

def joint_use(g2,claim,n):
    # Inputs are in units of January output. Permit full substitution and no carry out.
    f,x,inventory = claim.T
    s,c,b = n
    require((s,c)==(.15,.10) and b>0. and (g2>0.).all() and (f>0.).all() and
            (x>0.).all() and (inventory>=-E).all(),'Original use and January stocks')
    w = s/(s+c)
    equiv = (f/w)**w*(x/(1.-w))**(1.-w)
    available = g2+a*inventory
    gap = equiv-available
    factor = (available/equiv)**(s+c)
    g.close(factor-(w*available/f)**s*((1.-w)*available/x)**c)
    return dict(n=len(gap),feasible=int((gap<=E).sum()),missing=g.extrema(gap),
                labor=g.extrema(np.maximum(0.,factor**(-1./b)-1.)),output=g.extrema(factor))


def postponement(path,p,q,Y,Z,yes,claim,tech):
    """At fixed Y and Z maximize February Q and minimize February stock jointly."""
    R = path[:,0,2]
    A = Y-Z+a*R
    Qlo = np.maximum.reduce([Y*0+p[0,0],Y-p[1,2],Y/(1+p[1,1])])
    Qhi = np.minimum.reduce([Y*0+p[1,0],Y-p[0,2],Y/(1+p[0,1])])
    Slo = np.maximum.reduce([R*q[0,0],(A-R*q[1,2])/(1.-a),A/(1.-a+q[1,1])])
    Shi = np.minimum.reduce([R*q[1,0],(A-R*q[0,2])/(1.-a),A/(1.-a+q[0,1])])
    require(np.array_equal(yes,(Qlo<=Qhi+E)&(Slo<=Shi+E)), 'Exact joint projection')
    if not yes.any():
        return None
    q2 = Qhi[yes]
    s2 = Slo[yes]
    q3 = Y[yes]-q2
    s3 = A[yes]-(1.-a)*s2
    g2 = q2+a*R[yes]-s2
    g3 = q3+a*s2-s3
    require(min(g2.min(),g3.min())>0.,'Positive receipts')
    g.close(g2+g3-Z[yes])
    for box,levels in [(p,[q2,q3/q2,q3]),(q,[s2/R[yes],s3/s2,s3/R[yes]])]:
        require((np.array(levels)>=box[0,:,None]-E).all() and
                (np.array(levels)<=box[1,:,None]+E).all(),'Shared middle period')
    dq = path[yes,0,0]-q2
    ds = path[yes,0,1]-s2
    dg = path[yes,0,3:5].sum(1)-g2
    g.close(dq-ds-dg)
    require((g2>path[yes,0,3]).all(),'Original contract covered at the upper gate')
    return dict(produce=g.extrema(dq),release=g.extrema(ds),delay=g.extrema(dg),
                buyer=joint_use(g2,claim[yes],tech))


def project(path,p,q,price,observed,claim,tech):
    require(price.shape==(len(path),2) and observed.shape==(2,), 'Two price returns')
    require(path.shape==(len(price),2,5) and np.isfinite(path).all() and
            (path>0.).all() and np.isfinite(price).all(),'Full ordered paths')
    g.close(path[:,:,0]+a*path[:,:,2]-path[:,:,1]-path[:,:,3:5].sum(axis=2),path[:,0,1]-path[:,1,2])
    U,V=vertices(p)
    L,H=vertices(q)
    R=path[:,0,2]
    Y=path[:,:,0].sum(1)
    Z=path[:,:,3:5].sum((1,2))
    eps=1.e-11
    g.close(Y-Z-(1.-a)*path[:,0,1]-path[:,1,1]+a*R)
    require(np.min(U[0]+a*R-H[0]*R)>0. and np.min(U[1]+a*L[0]*R-H[1]*R)>0.,'Positive gate outer rectangle')
    y0,y1=U.sum(),V.sum()
    w0,w1=[((1.-a)*j+k-a)*R for j,k in [L,H]]
    def dist(a,b,c):
        return np.maximum(0.,np.maximum(b-a,a-c))
    dy=dist(Y,y0,y1)
    dz=dist(Z,y0-w1,y1-w0)
    dw=dist(Y-Z,w0,w1)
    slack=np.maximum.reduce([dy,dz,.5*dw])
    y=np.maximum.reduce([np.full_like(Y,y0),Y-slack,Z-slack+w0])
    w=np.clip(y-Z,w0,w1)
    z=y-w
    qstar=U+(V-U)*((y-y0)/(y1-y0))[:,None]
    sstar=R[:,None]*(L+(H-L)*((w-w0)/(w1-w0))[:,None])
    gg=qstar+a*np.column_stack((R,sstar[:,0]))-sstar
    g.close(qstar.sum(1)-y,gg.sum(1)-z,np.maximum(abs(y-Y),abs(z-Z))-slack)
    require(min(gg.min(),qstar.min(),sstar.min())>0.,'Positive histories')
    for values,prior,box in [(qstar,np.ones(len(R)),p),(sstar,R,q)]:
        ratios=np.column_stack((values[:,0]/prior,values[:,1]/values[:,0],values[:,1]/prior))
        require(np.min(ratios-box[0])>-eps and np.min(box[1]-ratios)>-eps,'Same projection witnesses')
    costs=np.array([numerical(p,q,r,y,z) for r,y,z in zip(R,Y,Z,strict=True)])
    err=float(np.max(np.abs(costs-slack)))
    require(err<1.e-9,'Minimax projection vs direct LP')
    # When only the middle observation can move, endpoint distance is all that matters.
    endQ=dist(path[:,1,0],p[0,2],p[1,2])
    endS=dist(path[:,1,1]/R,q[0,2],q[1,2])
    preserveq=(dy<=eps);preservez=(dz<=eps)
    yes=(slack<=eps)
    lower=int((Y<y0-eps).sum());upper=int((Y>y1+eps).sum())
    up = price[:,1]>0.
    require(up.any() and (~up).any(),'Nonempty original sign groups')
    delay = postponement(path,p,q,Y,Z,yes,claim,tech)
    repricing = None
    if yes.any():
        error = price[yes]-observed
        shift = np.maximum(abs(error)-B,0.)
        repricing = dict(feb=float(shift[:,0].min()),march=float(shift[:,1].min()),
                         both=int((shift.max(1)<=E).sum()),joint=float(shift.max(1).min()),
                         jan_march=float(np.maximum(abs(error.sum(1))-2*B,0.).min()))
    return dict(n=len(R),postpone=delay,price_need=repricing,
            up=dict(n=int(up.sum()),both=int((yes&up).sum()),marginal=int((preserveq&preservez&up).sum()),
                    gap=float((w0-Y+Z)[up].min()),minimax=float(slack[up].min())),
            endpoint=[int((endQ<=eps).sum()),int((endS<=eps).sum()),
                                int(((endQ<=eps)&(endS<=eps)).sum())],
            hold_y=int(preserveq.sum()),hold_z=int(preservez.sum()),both_marginal=int((preserveq&preservez).sum()),
            both=int(yes.sum()),too_little=lower,too_much=upper,excess_net_low=int((Y-Z<w0-eps).sum()),
            minima=[float(x.min()) for x in (dy,dz,dw,slack)],error=err,
            feb_Q=[float((path[:,0,0]-V[0]).min()),float((path[:,0,0]-U[0]).max())],
            march_Q=[float((U[1]-path[:,1,0]).min()),float((V[1]-path[:,1,0]).max())])

def use_bound(high,x,used,stock,n,free):
    """Inventory use measured per January output, with unchanged labor and technology."""
    s,c,b = n
    require((s,c)==(.15,.10) and b>0. and (high>x).all() and (used>0.).all() and
            (stock>=-E).all(),'Technology and February pickup')
    w = s/(s+c)
    available = np.column_stack((high-x,x))
    amount = high+a*stock.sum(1)
    mixed = amount[:,None]*np.array([w,1.-w])
    if free:
        g.close(used[:,0]-w*used.sum(1))
        separate = mixed
        need = used.sum(1)-amount
    else:
        separate = available+a*stock
        need = np.maximum(used-separate,0.).sum(1)
    equiv = (used[:,0]/w)**w*(used[:,1]/(1.-w))**(1.-w)
    factor = (amount/equiv)**(s+c)
    def production(z):
        return (z[:,0]/used[:,0])**s*(z[:,1]/used[:,1])**c
    fixed = production(separate)
    g.close(factor-production(mixed))
    require((factor>=fixed-E).all(),'Optimal free split upper envelope')
    return dict(original=int((need<=E).sum()),gap=g.extrema(need),
                combined=int((amount>=used.sum(1)-E).sum()),combined_gap=g.extrema(used.sum(1)-amount),
                extra_if_pooled=g.extrema(np.maximum(0.,used.sum(1)-amount)/a),
                dedicated_product=int((fixed>=1.-E).sum()),pool_product=int((factor>=1.-E).sum()),
                output=g.extrema(factor),labor=g.extrema(np.maximum(0.,factor**(-1./b)-1.)))


def demand(old,new,lab,display,ed):
    t,x,v,_,info = g.RUN.frozen.inputs(lab,g.RUN.D,ed)
    tree,X,V,_,stamp = g.RUN.inputs(lab,ed)
    require(info==old['input'] and stamp==new['input'] and np.array_equal(X[0],x[0]),
            'No substitution of openings')
    _,joint = g.RUN.step.load(g.RUN.folder(lab),stamp)
    _,ded = g.RUN.step.load(g.RUN.frozen.folder(lab,g.RUN.D),info)
    require(joint[1]==new['policy'] and ded[1]==old['policy'],'Matched first states')
    p = t.m.p
    tech = p.alpha_s,p.alpha_c,p.labor_share
    answer,claim = {},{}
    for arm in g.ARMS:
        doc = old if arm in ('original','dual') else new
        q1 = np.array(doc[arm]['1']['prior'])
        rows = np.array(doc[arm]['1']['material'])/q1[:,None]
        def fields(*names):
            return rows[:,[doc['material'].index(name) for name in names]]
        S1 = (rows[:,1]+rows[:,2]-rows[:,0])/a
        high = display[0,1,0]+S1*(a-display[0,0,1])
        low = display[0,0,0]+S1*(a-display[0,1,1])
        X2 = rows[:,3]
        require(np.min(low-X2)>0.,'No negative mandatory residual')
        if doc is old:
            used = fields('used_f','used_c')
            stock = (fields('held_f','held_c')-fields('net_f','net_c'))/a
        else:
            used = fields('use')*np.array([[.6,.4]])
            stock = (fields('inventory')-fields('inflow'))/a
        if arm in ('dual','common'):
            policy = ded if arm=='dual' else joint
            states,_ = g.RUN.step.read_policy(*policy)
            g.close(states[1][:,27:]/q1[:,None]-stock)
        else:
            g.close(stock)
        g.close(stock-stock[0],S1-S1[0],X2-X2[0])
        answer[arm] = use_bound(high,X2,used,stock,tech,doc is new)
        claim[arm] = np.column_stack((used,stock.sum(1))).repeat(8,axis=0)
    return answer,claim,tech

def read_paths(lab,ed,display):
    panel=g.paths.home(lab)/'inputs.npz'
    require(read(panel.with_suffix('.json'))['archive']==digest(panel),'Source panel')
    root = prices.home(lab)
    path = root/'prices.npz'
    prices.verify(read(prices.PUBLIC))
    require(prices.SEAL([digest(path)]+[digest(root/(t+'_'+k+'.npz')) for t,k in prices.GROUPS])
            ==read(prices.PUBLIC)['private'],'Same January and February prices')
    sets,sign = {},{}
    with np.load(path,allow_pickle=False) as raw:
        observed = raw['spot'][:2]
        require(observed[1]>B,'March price rising')
        for tree in g.paths.TREE:
            z = raw[tree]
            g.close(z[:,:4]-z[::8,:4].repeat(8,axis=0))
            sign[tree] = np.log(z[::8,2:4]/z[::8,1:3])
    with np.load(panel,allow_pickle=False) as v:
        for name in g.paths.TREE:
            b=v[name]
            g.close(b[:,:2]-b[::8,:2].repeat(8,axis=0))
            sets[name]=b[::8,:2,:5]
    old=g.RUN.frozen.folder(lab,g.RUN.D)/'verify.json'
    new=g.RUN.folder(lab)/'verify.json'
    receipt=read(g.matched.PUBLIC)
    require(digest(new)==receipt['private'],'Signed new policy')
    require(g.RUN.canonical([digest(g.RUN.frozen.folder(lab,d)/'verify.json') for d in g.RUN.frozen.DAYS])
                ==read(g.matched.pilot.PUBLIC)['private'],'Old policies')
    old,new = read(old),read(new)
    for name,doc in [('original',old),('dual',old),('pool',new),('common',new)]:
        a,b=[np.array(doc[name][j]['material']) for j in ('1','2')]
        q1=np.array(doc[name]['1']['prior'])
        g.close(q1-q1[0])
        prevS=(a[:,1]+a[:,2]-a[:,0])/0.99
        g.close(prevS-prevS[0])
        prior=a.repeat(8,axis=0)
        rows=np.stack([np.column_stack((prior[:,:2],prevS.repeat(8),prior[:,3:5])),
                       np.column_stack((b[:,:2],prior[:,1],b[:,3:5]))],axis=1)/q1[0]
        sets[name]=rows
        sign[name]=np.column_stack([np.array(doc[name]["1"]["rows"])[:,0].repeat(8),
                                    np.array(doc[name]["2"]["rows"])[:,0]])
    g.close(sets['2026-03'][:64]-sets['original'])
    g.close(sign['2026-03'][:64]-sign['original'])
    use,claim,tech = demand(old,new,lab,display,ed)
    for tree in g.paths.TREE:
        raw = sets[tree]
        claim[tree] = np.column_stack((raw[:,0,4],raw[:,0,3],np.zeros(len(raw))))
    g.close(claim['2026-03'][:64]-claim['original'])
    return sets,sign,observed,use,claim,tech


def compute(lab,ed):
    g.verify(read(g.PUBLIC))
    _,_,display,_,_ = g.levels(lab,ed)
    levels=g.source.printed.levels(lab.parent.parent,ed,g.source.DAYS)
    p=np.array([levels[d] for d in g.paths.TREE]).reshape(2,2,2,2)
    y=np.stack([p[0,:,0],p[0,:,1],p[1,:,1]])
    w=y[:,:,0];r=y[:,:,1]
    archive=g.source.signed(lab/'行业检验_20261229'/f'history{ed}.json',read(g.source.HISTORY)['private'])
    series=read(archive)['series']['early_aug2023']
    dates=['2026-01','2026-02','2026-03']
    alt=np.array([series[d]['refinery_t'] for d in dates])
    common=set.intersection(*[{x['sha256'] for x in series[d]['prints']} for d in dates])
    require(len(common)>0,'One print for all three external levels')
    sets,sign,observed,use,claim,tech = read_paths(lab,ed,display)
    result={}
    for mode in MODES:
        P = logbox(w[:,0],r[:,0],mode)
        S = (logbox(alt,np.full(3,.5),'same') if mode=='external_relative_only' else logbox(w[:,1],r[:,1],mode))
        if mode=='same':
            g.close(np.stack([P[:,:2],S[:,:2]],axis=2).transpose(1,0,2)-display)
        result[mode]={k:project(x,P,S,sign[k],observed,claim[k],tech) for k,x in sets.items()}
    return dict(id=1004,code=signature(),results=result,buyer=use)

def verify(r):
    require((r['id'],r['code'],tuple(r['results']),tuple(r['buyer']))==
            (1004,signature(),MODES,g.ARMS),'Matching analysis and histories')
    for tag,results in r['results'].items():
        require(tuple(results)==(*g.paths.TREE,*g.ARMS),'No address sets dropped')
        for k,z in results.items():
            n = 512 if k in g.paths.TREE else 64
            require(z['n']==n and 0<=z['both']<=z['both_marginal']<=min(z['hold_y'],z['hold_z'])
                    and max(z['hold_y'],z['hold_z'])<=n and 0<=z['error']<1.e-9,
                    'Ordered marginal and joint counts')
            require(0<=z['up']['both']<=min(z['both'],z['up']['marginal']) and
                    z['up']['marginal']<=z['up']['n']<=n and z['minima'][-1]>=0.,
                    'Positive address count bounds')
            require((z['both']==0)==(z['postpone'] is None)==(z['price_need'] is None),
                    'Preserve failures without inventing witnesses')
            if z['both']:
                u = z['postpone']['buyer']
                require(u['n']==z['both'] and 0<=u['feasible']<=u['n'] and u['output'][0]>0.
                        and u['labor'][0]>=0. and (u['feasible']==0)==(u['missing'][0]>E),
                        'Same histories through both gates')
            if tag=='same' and k in g.ARMS:
                require(z['up']['n']==32 and z['up']['gap']>0. and z['up']['both']==0,
                        'Original positive price address test')
    for k,z in r['results']['same'].items():
        require(r['results']['center'][k]['both']<=z['both']<=r['results']['wide'][k]['both'],
                'Nested measurements')
    for z in r['buyer'].values():
        require(0<=z['original']<=z['combined']<=8 and
                0<=z['dedicated_product']<=z['pool_product']<=8 and z['labor'][0]>=0. and
                0.<z['output'][0]<=z['output'][1],'Separate use, product and labor')
    payload = {k:v for k,v in r.items() if k!='seal'}
    require(r['seal']==prices.SEAL(payload),'Unchanged public evidence')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda t:Path(t).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.lab:
        out = compute(args.lab,'A')
        require(out==compute(args.lab,'B'),'Separate sources')
        out['seal'] = prices.SEAL(out)
    else:
        out = read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'Two local archives, no overwrites')
        write_json(PUBLIC,out)
    require(read(PUBLIC)==out,'Immutable report')
    print(out['id'],out['seal'])
