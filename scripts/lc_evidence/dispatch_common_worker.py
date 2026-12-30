"""#1005. Necessary labor, use and carry bounds without fixing downstream output."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

from . import dispatch_common_retiming as prior, dispatch_support_usage as surveys
from .record import ROOT, VERIFY, read, require, digest, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_common_worker_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*surveys.FILES,surveys.PUBLIC,REG,
                             Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_common_worker.py']))
g = prior.g
run = g.RUN
a,b,T,E = .99,.60,1.e-8,1.e-10
PARTS = 4096
MODES = ('fixed','allowance')
LABELS = (*g.paths.TREE,*g.ARMS)


def signature():
    x = read(REG)
    require((x['id'],x['month'],tuple(x['roots']),tuple(x['matched']),x['a'],x['band'],
             x['identity'],x['solver'],x['intervals'])==(1005,'2026-02',g.paths.TREE,g.ARMS,
              a,g.B,E,T,PARTS),'Unchanged opening and tolerance')
    return prior.prices.SEAL(fingerprints(FILES))


def root(f):
    return brentq(f,0.,1.,xtol=1.e-14)


def boundary(R,omega,Q,c0):
    """Largest revenue share t that can pay workers at this revenue and output."""
    require(R>0. and 0.<omega<1. and min(Q,c0)>0.,'Interior resources')
    c = c0*(1.-omega)**2
    def distance(t):
        L = Q/5.
        positive = .5*(L+np.sqrt(L*L+4.*(1.-(1.-b)*t)))
        return c*t/R-positive*(1.-t)**2
    t = root(distance)
    v = R*(1.-t)**2/(c*t)
    g.close((1.-(1.-b)*t)*v*v+(Q/5.)*v-1.)
    return t


def technology(t):
    return t*t/(1.-t)**(2.*b)


def physical(d,x,pi,omega,Q,c0,K):
    """A static node, ignoring other accounts. Cross-check via the wage equation."""
    require(min(d,x,pi,K,omega,1.-omega,Q,c0)>0.,'Positive inputs')
    R = pi*d/.15
    c = c0*(1.-omega)**2
    h = K*omega**2*(b/c)**b * R**(b-1.)*d**.15*x**.10
    t = root(lambda z:z*z-h*(1.-z)**(2.*b))
    w = c/(1.-t)**2
    n = b*R/w
    y = K*n**b*d**.15*x**.10
    F = R/t
    p = R/y
    y0 = (F-R)*c0/w
    worker = w/(y0/c0+n+Q/5.)
    def check(s):
        product = K*(b*R/s)**b*d**.15*x**.10
        return (1.-omega)*np.sqrt(c0/s)+omega*np.sqrt(product/R)-1.
    alt = brentq(check,1.e-6,1.e5,xtol=1.e-14)
    g.close(w-alt,t-omega/np.sqrt(p),y-omega*F*p**(-1.5),
            y0-(1.-omega)*F*(w/c0)**(-1.5),n*w-b*R,pi*d-.15*R)
    return dict(t=t,R=R,w=w,y=y,final=F,room=F-worker,mu=.1*R/x)


def screen(d,x,pi,o,Q,c0,K):
    """x is actual use for the evaluated comparator, never a dedicated-store floor."""
    z = physical(d,x,pi,o,Q,c0,K)
    t = boundary(z['R'],o,Q,c0)
    ratio = technology(z['t'])/technology(t)
    xmax = x/ratio**10
    resource = z['R']*(t/o)**2
    # Positive companion contract use at equality. This is a relaxation, not a solution.
    g.close(physical(d,xmax,pi,o,Q,c0,K)['room'])
    return dict(ratio=ratio,limit=xmax,worker=t,room=z['room'],product=resource,
                relative=(.1/.15)*d/xmax,revenue=z['R'])


def euler(bound,omega,Q,c0,minimum,other,parts=PARTS):
    """Cover the full positive-use interval, including the limit x->0."""
    require(parts>0 and minimum>0. and other>=0.,'Valid cover')
    T0 = bound['worker']
    R = bound['revenue']
    grid = np.linspace(0.,T0,parts+1)
    l,h = grid[:-1],grid[1:]
    x = bound['limit']*(h/T0)**20*((1.-T0)/(1.-h))**12
    def slack(u):
        w = c0*((1.-omega)/(1.-u))**2
        cw = u*w*w/(R*(1.-.4*u)+u*w*Q/5.)
        return R-u*(cw+other)
    scale = np.sqrt(x/(.1*R))/h
    # Bound the decreasing exact budget on the left and the tolerance on the right.
    high = scale*np.maximum(slack(l)+h*T,0.)
    point = scale*np.maximum(slack(h)+h*T,0.)
    require(np.min(np.diff(scale))>=0. and np.max(np.diff(slack(grid)))<=E
            and (point<=high+E).all(),'Interval orientation')
    indices = np.flatnonzero(high+E>=minimum)
    return dict(upper=float(high.max()),point=float(point.max()),
                last=float(x[indices[-1]]) if len(indices) else None)


def goods(z):
    return z['buyer_stock'] if 'buyer_stock' in z else np.zeros((len(z['q']),2))


def gather(t,x,v,arm):
    p = t.m.p
    par = g.paths.demand.buyer.parameters(t.m)
    require(par==read(g.paths.demand.buyer.PUBLIC)['parameters'] and
             (p.beta,p.labor_share,p.alpha_s,p.alpha_c,p.al,p.m_bar,p.epsilon,
              p.storage_linear,p.storage_quadratic,p.inventory_survival,
              p.labor_weight,p.labor_elasticity_power,tuple(p.gamma))==
             (a,b,.15,.1,5.,.2,1.5,.02,.05,a,1.,1.,(1.,2.,2.,2.)),'Reference calibration')
    first,z = (t.allocation(x[j],v[j]) for j in (0,1))
    J = np.array(goods(first)).reshape(-1)
    init = J if arm=='dual' else np.array([J.sum(),0.])
    stock = goods(z).reshape(8,-1).sum(1)
    demand = z['buyer_use'] if arm=='dual' else np.column_stack((z['ds'],z['picked']))
    if arm in ('pool','common'):
        demand = z['pool_use'].reshape(-1,1)*np.array([.6,.4])
    info = dict(q=first['q'][0],s=first['plant_stock'][0],P=first['spot'][0],y=first['yb'][0],
                init=init,c0=par['a0'],K=p.ab*p.fixed_factor**p.phi,fee=par['k'],star=par['star'])
    g.close(z['gate_out']+a*init.sum()-stock-demand.sum(1),
            z['held']-.09375*first['c'][0],z['picked']-z['due']+z['held']-a*first['held'][0])
    if arm=='dual':
        future = t.allocation(x[2],v[2])
        g.close(t.raw_gap(first,z)[0,1])
        require(init[1]>T and np.all(first['consumption']>0.) and
                np.allclose(t.m.prob,1./16,atol=1.e-15,rtol=0.),'One native successor')
        bill = first['buyer_value'][0,1]+.02+.05*init.sum()
        c = first['consumption'][0]
        info.update(minimum=c[2]*np.sqrt(a*p.beta/(16.*(bill+T))),
                    cmin=(c[1]+c[3])*np.sqrt(p.beta/(16.*(first['bond_price'][0]+T))),
                    later=np.max((future['buyer_value'][:,1]/future['buyer_value'][:,0]).reshape(8,8),axis=1))
    for j in range(8):
        o = z['omega'][j]
        result = physical(*demand[j],z['flex_price'][j],o,z['q'][j],info['c0'],info['K'])
        g.close(result['y']-z['yb'][j],result['w']-z['w'][j],result['final']-z['output'][j],
                result['room']-z['output'][j]+z['consumption'][j,0])
        require(result['room']>0.,'Original economic address')
        r = dict(info,o=o,X=z['picked'][j],W=z['held'][j],reserve=z['physical'][j]-z['inv'][j],
                 saved=stock[j],m=p.m_bar*np.exp(x[1][j,1]),slot=j)
        yield r

def ordered(lab,ed,display):
    # Signatures and branch order from the same four signed control sets as #1004.
    sets,_,observed,_,claim,_ = prior.read_paths(lab,ed,display)
    t,x,v,key,info = run.frozen.inputs(lab,run.D,ed)
    _,X,V,key2,stamp = run.inputs(lab,ed)
    _,joint = run.step.load(run.folder(lab),stamp)
    _,ded = run.step.load(run.frozen.folder(lab,run.D),info)
    states = {}
    with run.step.pre.base.model.installed(t,'both'), np.errstate(all='raise',under='ignore'):
        common = run.model.Common(t)
        dual = run.frozen.model.Dual(t)
        arms = [(t,(x,v)),(dual,run.step.read_policy(*ded)),
                (common.pool,(X,V)),(common,run.step.read_policy(*joint))]
        for arm,(tr,(u,w)) in zip(g.ARMS,arms,strict=True):
            states[arm] = list(gather(tr,u,w,arm))
    ref = g.paths.book.b.two.ref
    signed = ref.book(lab,ed)
    require(ref.canonical([signed[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'#816')
    base,root_dir = (lab.parent.parent/s for s in ('交付与存量_20261226','交付与货权_20261227'))
    for day in g.paths.TREE:
        states[day] = []
    for d,k,j,tr,(u,w),seal,_,key in g.paths.book.b.old.dated.stream(base,root_dir,ed,0,1):
        if d not in g.paths.TREE:
            continue
        require(key['sign']==2*k+1 and k*8==len(states[d]) and
                ref.canonical(seal)==signed[d,k]['inputs']['seal'],'Each original opening once')
        with ref.control.model.installed(tr,'both'):
            states[d].extend(gather(tr,u,w,d))
    for k,rows in states.items():
        require(len(rows)==len(sets[k])//8,'All ordered parents')
        for j,r in enumerate(rows):
            g.close(r['s']/r['q']-sets[k][8*j,0,2],r['X']/r['q']-sets[k][8*j,0,3],
                    r['init'].sum()/r['q']-claim[k][8*j,2])
    return states,observed[0]


def node(r,arm,Pmax,box,allow):
    # Grant the entire eligible lot even if blocked by planned goods at this S.
    q,s,X,W = r['q'],r['s'],r['X'],r['W']
    omega,c0,K = r['o'],r['c0'],r['K']
    Q = q*box[1,0]
    S = s*box[0,1]
    require(r['m']*q*box[0,0]>T,'Unavoidable raw inputs absorb the resource tolerance')
    delay = W if allow else 0.
    f = Q+a*s-S-X+delay
    pi = Pmax*r['P']+r['fee']*max(f-r['star'],0.)
    require(q*box[0,0]+a*s-s*box[1,1]-X-delay>0. and X>delay,
            'All candidate receipts interior')
    flex = f+a*r['init'][0]
    receipt = X-delay
    if arm in ('pool','common'):
        maximum = Q+a*s-S+a*r['init'].sum()
        d,x = .6*maximum,.4*maximum
    else:
        d,x = flex,receipt
    v = screen(d,x,pi,omega,Q,c0,K)
    result = dict(product=v['product']/r['y'],ratio=v['ratio'],margin=v['room'],
                  relaxed=int(S<r['reserve']+W+delay-E))
    if arm=='dual':
        opening = r['init'].sum()
        supply = receipt+a*r['init'][1]
        floor = supply-v['limit']
        cap = .02+.05*(Q+a*s-S+a*opening)
        ratio = 1.+(v['relative']-1.)*pi/(pi+cap)
        require(floor>0. and v['relative']>1.,'Conditional storage requirement')
        result.update(stock=floor/q,multiple=floor/opening,relative=v['relative'],
                      saved=r['saved']/q,continuation=ratio,old=r['later'][r['slot']])
        for name,cost in [('euler',0.),('resource',r['cmin']+r['m']*q*box[0,0])]:
            y = euler(v,omega,Q,c0,r['minimum'],cost)
            result[name] = dict(relative=y['upper']/r['minimum'],
                                floor=None if y['last'] is None else (supply-y['last'])/q)
    return result


def summarize(rows,dual):
    def low(k):
        return float(min(r[k] for r in rows))
    def high(k):
        return float(max(r[k] for r in rows))
    out = dict(n=len(rows),product_cap=high('product'),ratio=low('ratio'),
               fixed_use_room=high('margin'),relaxed=sum(r['relaxed'] for r in rows))
    if dual:
        out.update(stock_min=low('stock'),multiple_min=low('multiple'),saved_max=high('saved'),
                   relative_min=low('relative'),continuation_min=low('continuation'),old_max=high('old'))
        for key in ('euler','resource'):
            rejected = [r[key]['relative'] for r in rows if r[key]['floor'] is None]
            remaining = [r[key]['floor'] for r in rows if r[key]['floor'] is not None]
            out[key] = dict(rejected=len(rejected),largest_rejected=max(rejected,default=None),
                            minimum=min(remaining,default=None))
    return out


def example(r,Pmax,box):
    """A witness for worker consumption only, with original cash timing and first-lot limit."""
    q,s,W = r['q'],r['s'],r['W']
    Q,S = q*box[1,0],s*box[0,1]
    X = r['X']-W
    f = Q+a*s-S-X
    pi = Pmax*r['P']+r['fee']*max(f-r['star'],0.)
    d,x = f+a*r['init'][0],X-.20*q
    remaining = .20*q+a*r['init'][1]
    v = physical(d,x,pi,r['o'],Q,r['c0'],r['K'])
    g.close(d+x+remaining-f-X-a*r['init'].sum(),v['R']*.10-v['mu']*x)
    require(S>=2.*W+r['reserve'] and v['room']>0.,'Worker-only witness')
    after = v['room']-r['m']*Q-(.02+.025*remaining)*remaining
    return dict(product=v['y']/r['y'],room=v['room'],after=after,stock=remaining/q)


def compute(lab,ed):
    prior.verify(read(prior.PUBLIC))
    _,_,display,_,_ = g.levels(lab,ed)
    states,actual = ordered(lab,ed,display)
    price = np.exp(actual+g.B)
    signed = g.source.signed(lab/'行业检验_20261229'/f'history{ed}.json',read(g.source.HISTORY)['private'])
    source = read(signed)['series']['early_aug2023']
    alt = prior.logbox(np.array([source[m]['refinery_t'] for m in ['2026-01',*g.paths.TREE]]),
                       np.full(3,.5),'same')
    alternative = display[0].copy()
    alternative[:,1] = alt[:,0]
    outcomes = {}
    for source,box in [('steel',display[0]),('relative',alternative)]:
        outcomes[source] = {}
        for mode in MODES:
            outcomes[source][mode] = {arm:summarize([node(r,arm,price,box,mode=='allowance')
                                      for r in states[arm]],arm=='dual') for arm in LABELS}
    buyer = surveys.sources(lab)
    rates = {}
    for k in ('Cwide','Dwide'):
        key,half = surveys.MAPS[k]
        one,two = buyer[key][:2]
        rates[key] = float((two+half)/(one-half))
    static = example(states['dual'][0],price,display[0])
    return dict(id=1005,code=signature(),results=outcomes,static=static,buyer=rates)


def verify(r):
    require(r['id']==1005 and r['code']==signature() and tuple(r['results'])==('steel','relative')
            and r['static']['room']>0.>r['static']['after'] and
            tuple(r['buyer'])==('C','D') and all(0.<rate<1. for rate in r['buyer'].values()),
            'Static counterexample and two ex-post buyer series')
    for group in r['results'].values():
        require(tuple(group)==MODES,'Two timing rules')
        for timing,items in group.items():
            require(tuple(items)==LABELS,'All six address groups')
            for arm,z in items.items():
                require(z['n']==(8 if arm in g.ARMS else 64) and 0<=z['relaxed']<=z['n']
                        and z['ratio']>1. and z['fixed_use_room']<0. and z['product_cap']>0.,
                        'Positive-use screen only, excluding dedicated storage choice')
                require(z['product_cap']<=group['allowance'][arm]['product_cap']+E,
                        'Permissive product upper bound')
                if arm=='dual':
                    require(z['relative_min']>1. and z['stock_min']>z['saved_max']>=0. and
                            z['multiple_min']>1. and z['continuation_min']>z['old_max'],
                            'Dedicated-use continuation')
                    for rule in ('euler','resource'):
                        y = z[rule]
                        require(0<y['rejected']<z['n'] and 0.<y['largest_rejected']<1.
                                and y['minimum']>=z['stock_min']-E,'Split decision')
                    require(z['resource']['minimum']>=z['euler']['minimum']-E,
                            'Worker, then creditor and raw cost')
    require(r['seal']==prior.prices.SEAL({k:v for k,v in r.items() if k!='seal'}),'Signed findings')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.lab:
        out = compute(args.lab,'A')
        require(out==compute(args.lab,'B'),'Two ordered archives')
        out['seal'] = prior.prices.SEAL(out)
    else:
        out = read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First verified aggregate only')
        write_json(PUBLIC,out)
    require(read(PUBLIC)==out,'Unchanged report')
    print(out['id'],out['seal'])
