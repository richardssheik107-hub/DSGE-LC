"""#1006. Limits on optional substitution, with and without inherited materials."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from . import dispatch_common_worker as m, dispatch_support_pickup as p
from .record import ROOT, VERIFY, read, require, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_marginal_rights_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*m.FILES,m.PUBLIC,*p.FILES,p.PUBLIC,REG,
        Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_marginal_rights.py']))
SOURCES = ('steel','relative')
PARTS = 65536
seal = m.prior.prices.SEAL


def signature():
    x = read(REG)
    require((x['id'],x['month'],tuple(x['modes']),tuple(x['sources']),x['a'],x['band'],
            x['identity'],x['solver'],x['intervals'])==
            (1006,'2026-02',m.MODES,SOURCES,m.a,m.g.B,m.E,m.T,PARTS),'Recorded experiment')
    return seal(fingerprints(FILES))


def permission(r0,t0,R0,o,Q,c0,parts=PARTS):
    require(parts>=1 and r0>1. and 0.<t0<1. and min(R0,o,Q,c0)>0.,'Isolated surplus')
    # Cover all effective revenues R/R0 from zero to one.
    def points(t):
        L=Q/5.
        v=.5*(L+np.sqrt(L*L+4.*(1.-.4*t)))
        w=c0*(1.-o)**2*t/(v*(1.-t)**2*R0)
        z=(m.technology(t)/m.technology(t0))**10
        return w,z
    edges=np.linspace(0.,t0,parts+1)
    w,z=points(edges)
    require(abs(w[-1]-1.)<1.e-12 and z[-1]==1. and np.all(np.diff(w)>0.) and
            np.all(np.diff(z)>=0.) and w[0]==0. and z[0]==0.,'Rights interval')
    w[-1]=1.
    scale=w**3*z/(r0-w**4*z)
    require(np.all(np.diff(scale)>=0.),'Positive and increasing')
    lo=float(np.max((1.-w)*scale))
    hi=float(np.max((1.-w[:-1])*scale[1:]))
    def loss(p):
        t=m.boundary(R0*p,o,Q,c0)
        r=r0*p**(-4)*(m.technology(t0)/m.technology(t))**10
        return -r0*(1./p-1.)/(r-1.)
    opt=minimize_scalar(loss,method='bounded',bounds=(.00001,.99999999),options={'xatol':1.e-13})
    scalar=-opt.fun/r0
    require(opt.success and lo-1.e-12<=scalar<=hi+1.e-12 and hi-lo<.00005,'Direct optimum check')
    return dict(low=lo,high=hi,direct=float(scalar),p=float(opt.x))



def measure(row,box,pmax,delay,credit_all):
    q,s,X,W,old = [row[k] for k in ['q','s','X','W','init']]
    o,c0,K=row['o'],row['c0'],row['K']
    Q,G=q*box[1,0],q*box[1,0]+m.a*s-s*box[0,1]
    f=G-X+(W if delay else 0.)
    pi=pmax*row['P']+row['fee']*max(f-row['star'],0.)
    U=G+m.a*sum(old)
    pool=m.screen(.6*U,.4*U,pi,o,Q,c0,K)
    require(pool['ratio']>1.,'r<=1 excluded even with all old inventory available')
    d=f+m.a*(old.sum() if credit_all else old[0])
    sep=m.screen(d,U-d,pi,o,Q,c0,K)
    if not credit_all:
        m.g.close(sep['relative']-m.node(row,'dual',pmax,box,delay)['relative'])
    return dict(pool=pool['ratio'],r0=sep['relative'],**permission(sep['relative'],sep['worker'],sep['revenue'],o,Q,c0))


def pull(lab,ed):
    _,_,display,_,_=m.g.levels(lab,ed)
    b,x,v,key,stamp=m.run.frozen.inputs(lab,m.run.D,ed)
    _,dual=m.run.step.load(m.run.frozen.folder(lab,m.run.D),stamp)
    with m.run.step.pre.base.model.installed(b,'both'):
        rows=list(m.gather(m.run.frozen.model.Dual(b),*m.run.step.read_policy(*dual),'dual'))
    spot=read(m.g.source.signed(lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json',read(m.g.source.SPOT)['private']))
    entry=spot['2026-02']['actual']
    require(entry['close'][0]==entry['settle'][0],'Common price')
    Pmax=np.exp(entry['close'][0]+m.g.B)
    signed=m.g.source.signed(lab/'行业检验_20261229'/f'history{ed}.json',read(m.g.source.HISTORY)['private'])
    history=read(signed)['series']['early_aug2023']
    alt=m.prior.logbox(np.array([history[j]['refinery_t'] for j in ['2026-01',*m.g.paths.TREE]]),np.full(3,.5),'same')
    other=display[0].copy();other[:,1]=alt[:,0]
    out={}
    for source,box in [('steel',display[0]),('relative',other)]:
        for mode in m.MODES:
            group={}
            for name in ('original','all'):
                records=[measure(row,box,Pmax,mode=='allowance',name=='all') for row in rows]
                if name=='original':
                    m.g.close(min(x['r0'] for x in records)-
                            read(m.PUBLIC)['results'][source][mode]['dual']['relative_min'])
                group[name]=dict(n=len(records),r0=float(min(x['r0'] for x in records)),
                    pool=float(min(x['pool'] for x in records)),
                    **{key:max(x[key] for x in records) for key in ('low','high','direct')})
            out[source+'_'+mode]=group
    return out


def bounds(lab,ed):
    _,obs=p.a.prev.archive(lab,ed)
    base=lab/'行业检验_20261229'
    archive=p.a.prev.signed(base/f'history{ed}.json',read(p.a.prev.HISTORY)['private'])
    hist=read(archive)['series']['early_aug2023']
    spot=read(p.a.prev.signed(lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json',read(p.a.prev.SPOT)['private']))
    res={}
    for d in p.a.DAYS:
        lo,hi=p.limits(obs[d],'display')
        label=str(np.datetime64(d,'M')-1)
        S1=hist[label]['refinery_t'];S2=hist[d]['refinery_t']
        lower=(S2-.5)/(S1+.5)*np.exp(-.01)
        high=(S2+.5)/(S1-.5)*np.exp(.01)
        quote=spot[d]['actual']['close'][0]
        require(quote==spot[d]['actual']['settle'][0] and abs(np.log(S2/S1)-obs[d][1])<1.e-10,'Same date and units')
        res[d]=dict(Q=hi[0],S=lo[1],A=lower,P=np.exp(quote+.01),linked=obs[d][2],alt_upper=high)
    return res


def extract(lab,ed):
    limits=bounds(lab,ed)
    ref=p.b.two.ref
    src=ref.book(lab,ed)
    require(ref.canonical([src[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'No modified original')
    prior=p.b.load(lab,ed,'D')[0]
    base,folder=(lab.parent.parent/s for s in ('交付与存量_20261226','交付与货权_20261227'))
    out={d:[] for d in p.a.DAYS}
    seen=[]
    par=read(m.g.paths.demand.buyer.PUBLIC)['parameters']
    for day,k,h,t,(u,v),seal,_,key in p.b.old.dated.stream(base,folder,ed,0,1):
        require(ref.canonical(seal)==src[day,k]['inputs']['seal'] and h==p.a.prev.depth(day)
            and key['sign']==2*k+1 and k==len(out[day]),'Layer and date')
        with ref.control.model.installed(t,'both'):
            require(par==m.g.paths.demand.buyer.parameters(t.m),'Technology')
            z0=t.allocation(u[h-1],v[h-1]);z=t.allocation(u[h],v[h])
            fields=[z0[q].repeat(8) for q in ['q','plant_stock','spot']]
            fields.extend(z[q] for q in ['q','plant_stock','spot','picked','ds','held','omega','yb','w','output','flex_price'])
            q0,s0,P0,Q,S,P,X,f,W,o,y,ww,final,pi=fields
            m.g.close(Q+.99*s0-X-f-S,W-.09375*z0['c'].repeat(8),X+W-z['due']-.99*z0['held'].repeat(8))
            cap=p.rows(t,u,v,h)
            m.g.close(cap[:,:5]-np.column_stack((Q,S,s0,X,f))/q0[:,None])
            out[day].append(np.column_stack(fields))
        seen.append((day,k))
    require(tuple(seen)==ref.PAIRS,'Paired openings')
    total=0
    for day in out:
        v=np.vstack(out[day]);out[day]=v
        check=prior['first'+day]
        total+=len(v)
        m.g.close(v[:,3:5]-check[:,10:12],v[:,:2]-check[:,12:14],np.log(v[:,3:6]/v[:,:3])[:,[2,0,1]]-check[:,:3])
    require(total==1856,'Full unmodified sample')
    return out,limits,par


def monthly(x,obs,par):
    q0,s0,p0,Q,S,P,X,f,W,o,y,ww,final,pi=x.T
    K=par['ab']*par['H']**par['phi']
    c0=par['a0']
    def check(q,s,price,dx,pool):
        G=q+.99*s0-s
        F=G-X+dx
        good=(F>0)&(X>dx)&(G>0)
        require(good.all(),'Positive favorable endpoints')
        phys=F
        piy=price+par['k']*np.maximum(phys-par['star'],0.)
        d=.6*G if pool else F
        xx=.4*G if pool else X-dx
        R=d*piy/.15
        fac=K*o**2*(.6/(c0*(1.-o)**2))**.6*R**(-.4)*d**.15*xx**.10
        lo=np.zeros_like(d);hi=np.ones_like(d)
        for _ in range(60):
            t=(lo+hi)/2
            left=c0*(1.-o)**2*t/R
            right=(1.-t)**2*.5*(q/5.+np.sqrt((q/5.)**2+4.*(1.-.4*t)))
            lo,hi=np.where(left<right,t,lo),np.where(left<right,hi,t)
        ratio=fac/m.technology((lo+hi)/2)
        old=(not pool) and np.array_equal(q,Q) and np.array_equal(s,S) and np.array_equal(price,P) and (dx==0.).all()
        if old:
            m.g.close(F-f,piy-pi,fac-m.technology(R/final),R/final-o*np.sqrt(y/R))
            require((ratio<1.).all() and good.all(),'Reference fits own resources')
        # Independently solve the CES share and test worker payment in the original units.
        low=np.zeros_like(d);high=np.ones_like(d)
        for _ in range(60):
            t=(low+high)/2
            low,high=np.where(t*t<fac*(1.-t)**1.2,t,low),np.where(t*t<fac*(1.-t)**1.2,high,t)
        revenue_share=(low+high)*.5
        wage=c0*((1.-o)/(1.-revenue_share))**2
        product=R/revenue_share
        extra=product-wage/((product-.4*R)/wage+q/5.)
        require(np.array_equal((ratio<=1.)&good,(extra>=0.)&good),'Direct wage check')
        if old:m.g.close(wage-ww,product-final)

        return ratio
    # At fixed U, moving material to d raises the optimistic revenue cap.
    # Among all voluntary uses it is bounded by the better same-node endpoint.
    check(Q,S,P,np.zeros_like(W),False)
    series={}
    for code,key in zip(SOURCES,('S','A'),strict=True):
        args=(q0*obs['Q'],s0*obs[key],p0*obs['P'],W)
        best=np.minimum(check(*args,False),check(*args,True))
        series[code]=int((best<=1.).sum())
    return series


def sample(lab,ed):
    v,data,par=extract(lab,ed)
    metrics={day:monthly(part,data[day],par) for day,part in v.items()}
    linked=[day for day in v if data[day]['linked']]
    zero={source:[d for d in v if metrics[d][source]==0] for source in SOURCES}
    # Separate exclusions in the two series, not a third gate on their intersection.
    both=[d for d in v if all(metrics[d][k]==0 for k in SOURCES)]
    return dict(months=len(v),addresses=sum(map(len,v.values())),linked=len(linked),zero=zero,
                common=both,common_linked=[d for d in both if d in linked])


def compute(lab,ed):
    m.verify(read(m.PUBLIC))
    return dict(id=1006,code=signature(),carry=pull(lab,ed),instant=sample(lab,ed))


def verify(out):
    require(out['id']==1006 and out['code']==signature(),'Source fingerprints')
    item=out['instant']
    require((item['months'],item['addresses'],item['linked'])==(22,1856,16),'D panel')
    require(item['zero']==dict(steel=['2024-08','2025-01','2026-02'],
                              relative=['2024-08','2026-02']) and
            item['common']==item['zero']['relative'] and item['common_linked']==['2026-02'],
            'Observed exclusions and publication boundary')
    for source in SOURCES:
        for mode in m.MODES:
            arm=out['carry'][source+'_'+mode]
            for name in ('original','all'):
                r=arm[name]
                require(r['n']==8 and r['r0']>1. and r['pool']>1. and
                    0.<r['low']<=r['direct']+1.e-12 and r['direct']<=r['high']+1.e-12 and
                    0.<r['high']-r['low']<.00005 and r['high']<1.,'Envelope and continuous check')
                require(r['high']<=arm['all']['high'] and r['high']<=
                        out['carry'][source+'_allowance'][name]['high'],'Nested outer bounds')
            m.g.close(arm['original']['r0']-read(m.PUBLIC)['results'][source][mode]['dual']['relative_min'])
    require(out['seal']==seal({k:v for k,v in out.items() if k!='seal'}),'Aggregate signature')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.lab:
        out = compute(args.lab,'A')
        require(out==compute(args.lab,'B'),'Two ordered archives')
        out['seal'] = seal(out)
    else:
        out = read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First verified aggregate only')
        write_json(PUBLIC,out)
    require(read(PUBLIC)==out,'Unchanged report')
    print(out['id'],out['seal'])
