"""Can the signed #803 mixed-input allocations stay at zero stock when holding is allowed?"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_pool_report as pool
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_dual_pool_20261230.json'
PUBLIC = VERIFY/REG.name
fit = pool.fit
FILES = [*pool.FILES,pool.PUBLIC,REG,Path(__file__).resolve()]
T,E = 1.e-8,1.e-10
D,N = 585,4681


def signature():
    p = read(REG)
    require((p['id'],p['baseline'],p['fee_source'],p['survival'],p['linear'],p['quadratic'],
             p['tolerance'],p['identity'],p['arms'],p['levels'])==
            (1001,803,997,.99,.02,.05,T,E,40,[1,8,64,512]),'Same pool, holding technology and tolerance')
    return fit.canonical(fingerprints(FILES))


def peak(x):
    return float(np.abs(x).max())


def marginal(m,c,beta,a):
    return a*beta*(m[1:]/c[1:]**2).reshape(-1,8).mean(1)*c[:D]**2-m[:D]


def witness(i,total,R,c,beta,a,h,b,excess):
    # Hold the same lot before all eight innovations. No change to receipts or labor.
    kids = slice(i*8+1,i*8+9)
    r = .25
    m = r*R/total
    u = total[i]
    w = beta/8.*(c[i]/c[kids])**2
    A = 2.**(1-r)*m[i]+h+b*u/2.
    B = (1-r)*2.**(2-r)*m[i]/u+b
    L = 4.*B+16.*A*A/c[i]+w@(a*a*((1.-r)*m[kids]/total[kids]+2.*m[kids]**2/c[kids]))
    lot = min(u/2.,c[i]/(2.*A),excess/L)
    today = R[i]*np.expm1(r*np.log1p(-lot/u))-h*lot-b*lot**2/2.
    nxt = R[kids]*np.expm1(r*np.log1p(a*lot/total[kids]))
    change = c[i]*today/(c[i]+today)+w@(nxt*c[kids]/(c[kids]+nxt))
    require(c[i]+today>=.5*c[i] and (nxt>0.).all() and change>0. and
            change>=(.5-1.e-6)*excess*lot,'Strict private consumption improvement')
    return dict(parent_depth=next(j for j in range(4) if i<(8**(j+1)-1)//7),
                fraction=float(lot/u),gain=float(change),bound=float(excess*lot/2.))


def check(t,X,V):
    p = t.m.p
    a,h,b = t.m.loss,p.storage_linear,p.storage_quadratic
    require(t.alpha==1. and (a,h,b,p.alpha_s+p.alpha_c,p.gamma[2])==(.99,.02,.05,.25,2.)
            and list(map(len,X))==[1,8,64,512,4096] and tuple(map(len,X))==tuple(map(len,V)),
            'Full pooling, common fee, original demand and preferences')
    layers = [t.allocation(x,v) for x,v in zip(X,V,strict=True)]
    def column(k):
        return np.concatenate([z[k] for z in layers])
    c = column('consumption')[:,2]
    total = column('ds')+column('picked')
    R = column('pb')*column('yb')
    m = .25*R/total
    price = column('spot')+t.m.flex_k*np.maximum(column('ds')-t.m.c0.flexible,0.)
    require(min(c.min(),m.min(),total.min(),R.min(),column('ds').min(),column('picked').min())>0.,
            'Interior receipts and consumption')
    ident = max(peak(total-column('pool_use')),peak(price-m),peak(m-column('pool_marginal_f')),
                peak(m-column('pool_marginal_l')),peak(column('flex_price')-price))
    state = max(peak(x-y) for x,y in zip(t.state(V),X,strict=True))
    old = []
    for scaled in (False,True):
        residuals = [t.residual(X[j],V[j],None if j==4 else V[j+1],scaled) for j in range(5)]
        old.append(max(peak(z) for z in residuals))
    require(ident<=E and state<=T and max(old)<=T,'Reproduced reference allocation and balances')
    reserve = marginal(m,c,p.beta,a)
    separate = np.concatenate([a*p.beta*((c[(8**j-1)//7:(8**(j+1)-1)//7,None]/
             layers[j+1]['consumption'][:,2].reshape(-1,8))**2*
             layers[j+1]['flex_price'].reshape(-1,8))@t.prob-layers[j]['flex_price']
             for j in range(4)])
    identity = peak(reserve-separate)
    require(identity<=E,'Buyer pricing kernel and common address')
    extra = reserve-h
    raw = np.maximum(extra,0.)
    scaled = raw/t.m.pref
    bad = np.maximum(raw,scaled)>T
    w = np.repeat((p.beta/8.)**np.arange(4),[1,8,64,512])*(c[0]/c[:D])**2
    n = [int(bad[(8**j-1)//7:(8**(j+1)-1)//7].sum()) for j in range(4)]
    improve = None
    if bad.any():
        limit = 73 if bad[:73].any() else D
        i = int(np.argmax(np.where(bad[:limit],extra[:limit],-np.inf)))
        improve = witness(i,total,R,c,p.beta,a,h,b,extra[i])
    return dict(replay=old,state=state,identity=max(identity,ident),
                raw=peak(raw),scaled=peak(scaled),zero_min_linear=float(max(0.,reserve.max())),
                min_slack=float(-extra.max()),failures=n,witness=improve,
                storage_gain_ceiling=float(w@(raw**2/(2.*b))))

def summarize(rows):
    require(len(rows)==40,'Fixed original cohort')
    return dict(trees=len(rows),failed_trees=sum(sum(r['failures'])>0 for r in rows),
                failed_nodes=np.sum([r['failures'] for r in rows],axis=0).tolist(),
                positive_witnesses=sum(r['witness'] is not None for r in rows),
                nonleaf_witnesses=sum(bool(r['witness'] and r['witness']['parent_depth']<3) for r in rows),
                max_gain_ceiling=max(q['storage_gain_ceiling'] for q in rows),
                peak_original=max(max(q['replay']) for q in rows),
                identity=max(q['identity'] for q in rows),state=max(q['state'] for q in rows),
                required=max(q['zero_min_linear'] for q in rows),
                slack=min(q['min_slack'] for q in rows),
                raw=max(q['raw'] for q in rows),scaled=max(q['scaled'] for q in rows))


def compute(lab,edition):
    home,stamp = fit.ready(lab)
    prior = read(pool.PUBLIC)
    pool.verify(prior)
    ledger,body,sample = pool.ledger(home,stamp)
    path = home/f'comparison{edition}.json'
    require(sample==prior['coverage'] and sample['accepted']==40 and
            digest(path)==prior['private'] and read(path)['ledger']==body,'Original #803 receipts')
    source = fit.pre.base.inputs.stream(lab.parent.parent/'交付与存量_20261226',
                lab.parent.parent/'交付与货权_20261227',edition,0,1)
    result = {}
    code = signature()
    for d,k,j,core,(x,_),seal,_,key in source:
        if d not in pool.DAYS:
            continue
        info = ledger[d,k]['input']
        require((d,k) not in result and info['control']==fit.canonical(seal) and
                info['layer']==j==key['layer'],'Preserved pair, month and starting information')
        _,selected = fit.load(fit.path_for(home,d,k),info,True)
        X,V = fit.read_policy(*selected)
        original = core.s
        try:
            core.s = x[0][0].copy()
            with fit.pre.base.model.installed(core,'both'),fit.model.installed(core,1.) as p:
                require(np.array_equal(X[0],x[0]),'Unchanged opening')
                result[d,k] = check(p,X,V)
        finally:
            core.s = original
        if len(result)%8==0:
            print(edition,len(result),'checked',flush=True)
    require(set(result)==set(ledger) and code==signature(),'Complete and unchanged')
    data = fit.plain({f'{d}_{k}':result[d,k] for d in pool.DAYS for k in range(8)})
    out = lab/'下游双库存_20261230'/'mixed1001'
    require(out.resolve()==out and not out.is_relative_to(ROOT),'Private directory')
    out.mkdir(exist_ok=True)
    file = out/f'{edition}.json'
    obj = dict(code=code,data=data,summary=summarize(list(data.values())))
    if not file.exists():
        write_json(file,obj)
    require(read(file)==obj,'No changing receipt')
    print(obj['summary'])


def aggregate(lab):
    a,b = [read(lab/'下游双库存_20261230'/'mixed1001'/f'{e}.json') for e in 'AB']
    require(a==b and a['code']==signature() and
            set(a['data'])=={f'{d}_{k}' for d in pool.DAYS for k in range(8)} and
            a['summary']==summarize(list(a['data'].values())),'Both original editions')
    return dict(id=1001,code=signature(),private=fit.canonical(a),summary=a['summary'])


def verify(r):
    require(set(r)=={'id','code','private','summary'} and r['id']==1001 and
            len(bytes.fromhex(r['private']))==32 and r['code']==signature(),'Closed aggregate')
    x = r['summary']
    require(set(x)=={'trees','failed_trees','failed_nodes','positive_witnesses','nonleaf_witnesses',
            'max_gain_ceiling','peak_original','identity','state','required','slack','raw','scaled'}
            and all(type(v) in (int,float) and np.isfinite(v) for k,v in x.items() if k!='failed_nodes')
            and x['trees']==40 and 0<=x['peak_original']<=T and 0<=x['identity']<=E and 0<=x['state']<=T,
            'Original equations and common material identity')
    counts = x['failed_nodes']
    require(len(counts)==4 and all(type(n) is int and 0<=n<=40*8**j for j,n in enumerate(counts))
            and 0<=x['nonleaf_witnesses']<=x['positive_witnesses']==x['failed_trees']<=min(40,sum(counts))
            and (sum(counts)>0)==(max(x['raw'],x['scaled'])>T)==(x['failed_trees']>0)
            and (sum(counts[:3])>0)==(x['nonleaf_witnesses']>0)
            and abs(x['raw']-max(0.,-x['slack']))<=E and x['scaled']>=0.
            and abs(x['required']-max(0.,.02-x['slack']))<=E and x['max_gain_ceiling']>=0.,
            'Holding inequality and one-sided improvement tests')
    return True


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda t:Path(t).resolve())
    p.add_argument('--edition',choices=['A','B'])
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    if args.edition:
        require(args.lab and not args.publish,'Separate private editions and aggregate')
        compute(args.lab,args.edition)
    else:
        out = aggregate(args.lab) if args.lab else read(PUBLIC)
        verify(out)
        if args.publish:
            require(args.lab and not PUBLIC.exists(),'Initial summary only')
            write_json(PUBLIC,out)
        require(read(PUBLIC)==out,'Frozen comparison')
        print(out['summary'])
