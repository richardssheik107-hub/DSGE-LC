"""Rights to reassign receipts vs performance and settlement, conditional on #998."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_dual_rights as r
from .record import ROOT, VERIFY, read, digest, write_json, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_dual_permission_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [*r.FILES,r.PUBLIC,REG,Path(__file__).resolve()]
D,N,E,T,RUN = r.D,r.N,r.EPS,r.TOL,r.RUN
SLICES = [slice((8**j-1)//7,(8**(j+1)-1)//7) for j in range(5)]


def signature():
    p = read(REG)
    require((p['id'],p['prior'],p['band'],p['identity'],p['tolerance'])==
            (1000,998,.01,E,T),'Original tolerances')
    return RUN.canonical(fingerprints(FILES))


def inherited(b):
    return np.vstack((np.zeros((1,b.shape[1])),b[:D].repeat(8,axis=0)))


def rights(received,use,total,a):
    """Sharp upper bounds on the two dedication shares, via every ancestral suffix."""
    require(received.shape==use.shape==(N,2) and total.shape==(N,) and
            (received>0.).all() and (use>0.).all() and total.min()>=-E and 0.<a<=1.,
            'Positive flows, common survival')
    history = a*inherited(total[:,None])[:,0]
    require(r.absolute(total+use.sum(1)-received.sum(1)-history)<=E,'Common mass balance')
    xmax = np.ones_like(received)
    # Each last k months (ending at node i) give theta_i * receipts <= uses + storage.
    for lev,sl in enumerate(SLICES):
        j = np.arange(sl.start,sl.stop)
        need,got = np.zeros_like(use[sl]),np.zeros_like(use[sl])
        for k in range(lev+1):
            need += (a**k)*use[j]
            got += (a**k)*received[j]
            xmax[sl] = np.minimum(xmax[sl],(need+total[sl,None])/got)
            j = (j-1)//8
    def balance(theta):
        carry = np.zeros_like(use)
        for s in SLICES:
            h = a*inherited(carry)[s] if s.start else 0.
            carry[s] = np.maximum(0.,h+theta*received[s]-use[s])
        return carry
    result = {}
    for key,n in (('all',N),('dynamic',D)):
        bound = xmax[:n].min(0)
        carry = balance(bound)[:n]
        # A single parental split works for all children. Check the free remainder too.
        opening = a*inherited(carry)[:n]
        free = total[:n]-carry.sum(1)
        dedicated = opening+bound*received[:n]-carry
        common_need = use[:n]-dedicated
        residual = a*inherited(free[:,None])[:n,0]+received[:n]@(1.-bound)-common_need.sum(1)-free
        require(min(dedicated.min(),common_need.min(),free.min())>=-E and r.absolute(residual)<=E,
                'Executable non-anticipating corner and no double counting')
        for i in range(2):
            if bound[i]<1.-T:
                stricter = bound.copy()
                stricter[i] += T
                require((balance(stricter)[:n,i]-total[:n]).max()>E,'Binding dedication test')
        result[key] = dict(permission=(1.-bound).tolist(),
                           simple=np.maximum(0.,1.-(use[:n]/received[:n]).min(0)).tolist(),
                           dedicated_max=carry.max(0).tolist(),
                           level=[next(i for i,s in enumerate(SLICES) if h<s.stop)
                                  for h in xmax[:n].argmin(0)])
    return result


def performance(old,eligible,additional):
    """An alternative minimum performance benchmark, no automatic credit for extra production."""
    require(old.shape==eligible.shape==additional.shape==(N,) and
            min(old.min(),eligible.min(),additional.min())>0.,'Positive duties and eligible flows')
    one = np.maximum(old-eligible,0.)/additional
    short = old-eligible
    basis = additional.copy()
    for s in SLICES[1:]:
        j = (np.arange(s.start,s.stop)-1)//8
        short[s] += short[j]
        basis[s] += basis[j]
    cum = np.maximum(short,0.)/basis
    paths = np.column_stack([np.arange(8**j).repeat(8**(4-j))+s.start
                             for j,s in enumerate(SLICES)])
    def record(x):
        z = x.max(1)
        return dict(hits=int((z<=E).sum()),extra=float(z.max()))
    return dict(month=record(one[paths]),early=record(cum[paths]),end=record(cum[D:,None]),
                root=float(max(0.,1.-eligible[0]/old[0])),
                end_if_automatic=int((np.abs(short[D:])<=E).sum()))


def financing(b,x,y):
    # f, T, S, net bond asset, consumption, shadow value
    def gain(a):
        v = b.utility/a[:,4]**2
        return v[1:].reshape(-1,8).sum(1)/v[:D]-b.bond[:D]
    d = (y-x)[:D,3]
    h = x[:D,2]>T
    inc = b.utility*(1./x[:,4]-1./y[:,4])
    orig = b.total0[:D]>T
    def net(s):
        return int((s[:D]-b.a*inherited(s[:,None])[:D,0]>T).sum())
    require(h.any() and min(x[:,3].min(),y[:,3].min())>b.floor+T and
            r.absolute(gain(y))<=T and np.array_equal(x[D:,3],y[D:,3]),'Same leaf bonds, slack floors')
    return dict(held=int(h.sum()),positive_advantage=int((gain(x)[h]>T).sum()),
                range=[float(gain(x)[h].min()),float(gain(x)[h].max())],
                asset_up=int((d[h]>T).sum()),still_borrow=int((y[:D,3][h]<-T).sum()),
                other_down=int((d[~h]<-T).sum()),asset_max_error=r.absolute(gain(y)),
                lower_stock=int((x[:D,2][h]-y[:D,2][h]>T).sum()),
                net_additions=[net(s) for s in (b.total0,x[:,2],y[:,2])],
                outside_original=int((h&~orig).sum()),outside_fixed=int(((y[:D,2]>T)&~h).sum()),
                dynamic=float(inc[:D].sum()),leaves=float(inc[D:].sum()))


def continuation(b):
    """First zero of the contract balance starting at positive first-layer additions."""
    s = b.contract_stock
    ratio = b.mu0[:,1]/b.mu0[:,0]
    v = b.utility/b.c0**2
    old = b.a*inherited(s[:,None])[:,0]
    starts = np.where((s-old)[1:9]>T)[0]+1
    require(len(starts)>0,'Positive first-layer intake')
    marg = b.p.storage_linear+b.p.storage_quadratic*b.total0
    # Verify each continuation value by forward paths with the same address.
    endpoint,share,fee,error,roll = [],[],[],[],[]
    for h in starts:
        rows = np.full(512,h)
        cap,paid,leaf = np.zeros(512),np.zeros(512),np.zeros(512)
        active = np.ones(512,dtype=bool)
        for i in range(4):
            w = (8*b.a)**i*v[rows]/v[h]
            stop = active&(s[rows]<=T)
            cap[stop] = w[stop]*b.mu0[rows[stop],1]
            active[stop] = False
            paid[active] += w[active]*marg[rows[active]]
            if i==3:
                leaf[stop] = cap[stop]
            else:
                rows = 8*rows+1+(np.arange(512)//(8**(2-i)))%8
        require(not active.any(),'Liquidation on every history')
        endpoint.append(float((leaf>0).mean()))
        share.append(float(leaf.sum()/cap.sum()))
        fee.append(float(paid.mean()))
        error.append(abs(float(cap.mean()-paid.mean()-b.mu0[h,1])))
        roll.append(int((s[8*h+1:8*h+9]>T).sum()))
    children = (8*starts[:,None]+np.arange(1,9)).ravel()
    require(max(error)<=E,'Contract marginal Euler at stopping time')
    return dict(starts=len(starts),premium=int((ratio[starts]>1.).sum()),
                later_positive=sum(roll),old_used_possible=int((b.use[children,1]>=old[children]-E).sum()),
                terminal_paths=[min(endpoint),max(endpoint)],terminal_gross=[min(share),max(share)],
                max_error=max(error))

def inspect(b,plans):
    fixed,free = np.hsplit(plans,2)
    f,t,S,asset,consumption,mu = free.T
    require(r.absolute(t+S-b.a*inherited(S[:,None])[:,0]-f-b.contract)<=E and
            r.absolute(fixed[:,1]+fixed[:,2]-b.a*inherited(fixed[:,2:3])[:,0]-
                       fixed[:,0]-b.contract)<=E,'Original contract receipt in both arms')
    # Output can cover a same-customer minimum only under a separate fungibility assumption.
    ratio = 4.*mu*t/b.R
    independent = (.6*t/b.use[:,0])**.375*(.4*t/b.use[:,1])**.25
    require(r.absolute(ratio-independent)<=E,'Optimized output at fixed product prices')
    return dict(permission=rights(np.column_stack((b.contract,f)),t[:,None]*[.4,.6],S,b.a),
                fulfillment=performance(b.use[:,1],.4*t,.6*t),
                output_fraction=[float(ratio[j].min()) for j in (slice(1,9),slice(D),slice(N))],
                finance=financing(b,fixed,free),duration=continuation(b))


def edition(lab,d,e):
    loc = RUN.folder(lab,d)
    doc = read(loc/'verify.json')
    base_core,_,_,_,base = RUN.inputs(lab,d,e)
    info,policy = RUN.step.load(loc,base)
    require(doc['input']==base and info['achieved']==1. and policy[1]==doc['policy'] and
            doc['numerical'] and doc['financial'],'Signed #997 inputs and frozen decisions')
    x,v = RUN.step.read_policy(*policy)
    with RUN.margin.pre.legacy.model.installed(base_core,'both'):
        t = RUN.model.Dual(base_core)
        require((x[0][0]==t.s).all() and max(r.absolute(a-b) for a,b in
                zip(t.state(v),x,strict=True))<=E,'History reconstruction')
        buyer = r.Buyer(t,x,v)
        path = lab/'下游双库存_20261230'/'opportunity_v3'/f'{d}_{e}.npy'
        plans = r.read_array(path,read(r.PUBLIC)['cases'][d]['policy'])
        return RUN.plain(inspect(buyer,plans))


def summarize(lab):
    prior = read(r.PUBLIC)
    r.verify(prior)
    require(r.summarize(lab)==prior,'Both archived buyer controls and original receipts')
    docs = [digest(RUN.folder(lab,d)/'verify.json') for d in RUN.DAYS]
    require(RUN.canonical(docs)==read(r.trial.PUBLIC)['private'],'Same four histories')
    out = {}
    for d in RUN.DAYS:
        a,b = [edition(lab,d,e) for e in 'AB']
        require(a==b,'Independent input archives')
        out[d] = a
        print(d,'both originals checked',flush=True)
    return dict(id=1000,code=signature(),cases=out)


def verify(body):
    require(set(body)=={'id','code','cases'} and body['id']==1000 and body['code']==signature() and tuple(body['cases'])==RUN.DAYS,
            'Same signed inputs and frozen experiment')
    for d,z in body['cases'].items():
        require(set(z)=={'finance','duration','permission','fulfillment','output_fraction'},
                'Only aggregates')
        fr = z['finance']
        require(set(fr)=={'held','positive_advantage','range','asset_up','still_borrow','other_down',
                'asset_max_error','lower_stock','net_additions','outside_original','outside_fixed',
                'dynamic','leaves'} and len(fr['net_additions'])==3 and
                all(type(j) is int and 0<=j<=D for j in fr['net_additions']) and
                0<=fr['other_down']<=D-fr['held'] and len(fr['range'])==2 and
                fr['range'][0]<=fr['range'][1]<np.inf,'Asset bounds')
        source = read(r.PUBLIC)['cases'][d]
        n = source['fixed']['carry']
        require(n==fr['held']==fr['positive_advantage']==fr['asset_up']==fr['still_borrow']
                ==fr['lower_stock'] and 0<=fr['asset_max_error']<=T and
                fr['outside_original']==fr['outside_fixed']==0 and fr['range'][0]>T and
                fr['dynamic']<0.<fr['leaves'] and abs(fr['dynamic']+fr['leaves']-
                source['movable']['lower']+source['fixed']['lower'])<=E,'Finance accounting')
        duration = z['duration']
        require(set(duration)=={'starts','premium','later_positive','old_used_possible',
                  'terminal_paths','terminal_gross','max_error'} and
                0<duration['starts']<=8 and 0<=duration['later_positive']<=duration['starts']*8 and
                len(duration['terminal_paths'])==len(duration['terminal_gross'])==2 and
                0<=duration['terminal_paths'][0]<=duration['terminal_paths'][1]<=1. and
                duration['starts']*8==duration['old_used_possible'] and
                0<=duration['premium']<=duration['starts'] and 0<=duration['max_error']<=E and
                0<=min(duration['terminal_gross'])<=max(duration['terminal_gross'])<=1.,
                'First use and stopping time')
        f = z['fulfillment']
        require(set(f)=={'month','early','end','root','end_if_automatic'} and
                0<=f['root']<=1. and 0<=f['end_if_automatic']<=f['end']['hits'] and
                all(set(f[j])=={'hits','extra'} for j in ('month','early','end')) and
                len(z['output_fraction'])==3 and 0<=f['month']['hits']<=f['early']['hits']<=f['end']['hits']<=4096 and
                0<=f['end']['extra']<=f['early']['extra']<=f['month']['extra']<=1. and
                0<z['output_fraction'][2]<=z['output_fraction'][1]<=z['output_fraction'][0],
                'Nested timing and performance')
        require(set(z['permission'])=={'dynamic','all'} and all(
                set(g)=={'permission','simple','level','dedicated_max'} and
                all(len(j)==2 and all(type(v) in (int,float) and np.isfinite(v) for v in j)
                    for j in g.values()) for g in z['permission'].values()),'Closed rights schema')
        for k in range(2):
            p,q = z['permission']['all'],z['permission']['dynamic']
            require(0<q['permission'][k]<=p['permission'][k]<=1. and
                    abs(p['permission'][k]-p['simple'][k])<=E and
                    0<=p['dedicated_max'][k]<=E and p['level'][k]==4 and q['level'][k]==3,
                    'Separate direction and terminal boundary')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda t:Path(t).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    result = summarize(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'Initial publication after double verification only')
        write_json(PUBLIC,result)
    require(result==read(PUBLIC),'Reproduced aggregate')
    print(result['id'],result['code'])
