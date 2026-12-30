"""#1007. A purchase valuation window changes levels and growth differently."""
from argparse import ArgumentParser
from math import exp, expm1, fsum, log
from pathlib import Path

import numpy as np

from . import dispatch_marginal_rights as old, dispatch_clock_prices as clock
from .record import ROOT, VERIFY, read, digest, require, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_input_quote_bridge_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,*clock.FILES,clock.PUBLIC,REG,
              Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_input_quote_bridge.py']))
WINDOWS = ('prefix','full','cross')
SOURCES = old.SOURCES
p,w = old.p,old.m
B,E,T = w.g.B,w.E,w.T
TARGET = '2026-02'


def signature():
    v=read(REG)
    require((v['id'],v['a'],v['band'],v['identity'],v['solver'],tuple(v['windows']),
        tuple(v['sources']))==(1007,.99,B,E,T,WINDOWS,SOURCES),'Design')
    return old.seal(fingerprints(FILES))


def before(d):
    return str(np.datetime64(d,'M')-1)


def window(quotes,dates,anchor):
    """No imputation. Failing a required date makes this price level unavailable."""
    require(len(dates)>0 and anchor>0. and dates==sorted(set(dates)),'Dated quotes')
    if not all(x in quotes for x in dates):
        return None
    values=[quotes[x] for x in dates]
    require(min(values)>0.,'Positive reference level')
    return fsum(values)/len(values)/anchor,max(values)/anchor


def bridge(current,prior):
    require(min(current,prior)>0.,'Mean-to-day factors')
    growth=current/prior
    w.g.close(prior*growth-current)
    return (1.,current,1./prior,growth)


def quotations(lab,ed,obs):
    study=lab.parent.parent
    trading,_,tape=clock.day.strip._sources(study,ed)
    field=clock.day.cw.lo.PLAN['spot']
    book=study.parents[1]/'IC-DSGE/data'/field['filename']
    quotes=clock.day.cw.benchmark(book)
    result={}
    expected=missing=extra=0
    for d in sorted(set(obs)|{before(t) for t in obs}):
        month=[x for x in trading if x[:7]==d]
        prefix=month[:10]
        cross=[x for x in trading if before(d)+'-26'<=x<=d+'-25']
        raw={x for x in quotes if x[:7]==d}
        expected+=len(month)
        missing+=len(set(month)-raw)
        extra+=len(raw-set(month))
        top=[tape[d,i] for i in range(1,11)]
        cpi=float(top[0]['cpi'])
        require([r['day'] for r in top]==prefix and cpi>0. and
            all(float(z['spot'])==quotes[z['day']] and float(z['cpi'])==cpi for z in top),
            'Exact ten quotes and one deflator')
        anchor=quotes[month[9]]
        result[d]={key:window(quotes,dates,anchor) for key,dates in
                    zip(WINDOWS,(prefix,month,cross),strict=True)}
        result[d]['real']=anchor/cpi
        if d in obs:
            w.g.close(result[d]['real']/result[before(d)]['real']*exp(B)-obs[d]['P'])
    return result,dict(levels=len(result),calendar=expected,matched=expected-missing,
                       extra=extra,missing=missing)


def extract(lab,ed):
    limits=old.bounds(lab,ed)
    ext={d:[] for d in limits}
    full=p.a.prev.archive(lab,ed)[1]
    ref=p.b.two.ref
    src=ref.book(lab,ed)
    require(ref.canonical([src[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'No modified original')
    prior=p.b.load(lab,ed,'D')[0]
    base,folder=(lab.parent.parent/s for s in ('交付与存量_20261226','交付与货权_20261227'))
    out={d:[] for d in p.a.DAYS}
    seen=[]
    par=read(w.g.paths.demand.buyer.PUBLIC)['parameters']
    for day,k,h,t,(u,v),seal,_,key in p.b.old.dated.stream(base,folder,ed,0,1):
        require(ref.canonical(seal)==src[day,k]['inputs']['seal'] and h==p.a.prev.depth(day)
            and key['sign']==2*k+1 and k==len(out[day]),'Layer and date')
        with ref.control.model.installed(t,'both'):
            require(par==w.g.paths.demand.buyer.parameters(t.m),'Technology')
            z0=t.allocation(u[h-1],v[h-1]);z=t.allocation(u[h],v[h])
            fields=[z0[q].repeat(8) for q in ['q','plant_stock','spot']]
            fields.extend(z[q] for q in ['q','plant_stock','spot','picked','ds','held','omega','yb','w','output','flex_price'])
            q0,s0,P0,Q,S,P,X,f,W,o,y,ww,final,pi=fields
            w.g.close(Q+.99*s0-X-f-S,W-.09375*z0['c'].repeat(8),X+W-z['due']-.99*z0['held'].repeat(8))
            cap=p.rows(t,u,v,h)
            w.g.close(cap[:,:5]-np.column_stack((Q,S,s0,X,f))/q0[:,None])
            out[day].append(np.column_stack(fields))
            qlo=p.limits(full[day],'display')[0][0]
            price=z0['bond_price'].repeat(8)
            previous=z0['consumption'][:,1:].repeat(8,axis=0)
            require(tuple(t.m.p.gamma)==(1.,2.,2.,2.) and t.m.p.m_bar==.2 and t.m.p.beta==.99 and
                    np.allclose(t.m.prob,1./16.,atol=1.e-15,rtol=0.),'Unit costs and original support')
            cost=t.m.p.m_bar*np.exp(u[h][:,1])
            floors=previous*np.sqrt(.99/16./(price[:,None]+1.e-8))
            require(np.all(floors<z['consumption'][:,1:]+1.e-10) and np.all(cost>0),'Reference consumptions')
            ext[day].append(np.column_stack((q0,cost*q0*qlo,floors.sum(1),Q,S,P,price)))
        seen.append((day,k))
    require(tuple(seen)==ref.PAIRS,'Paired openings')
    total=0
    for day in out:
        v=np.vstack(out[day]);out[day]=v
        check=prior['first'+day]
        total+=len(v)
        w.g.close(v[:,3:5]-check[:,10:12],v[:,:2]-check[:,12:14],np.log(v[:,3:6]/v[:,:3])[:,[2,0,1]]-check[:,:3])
    require(total==1856,'Full unmodified sample')
    return out,{day:np.vstack(ext[day]) for day in out},limits,par


def probe(data,bounds,par,ratio):
    q0,s0,p0,Q,S,P,X,f,W,o,y,ww,final,pi=data.T
    G=q0*bounds['Q']+(.99-bounds['bucket'])*s0
    x=X-W
    f=G-x
    d=np.maximum(f,.6*G)
    x=G-d
    pi=p0*bounds['P']*ratio+par['k']*np.maximum(f-par['star'],0.)
    R=d*pi/.15
    K=par['ab']*par['H']**par['phi']
    target=K*o**2*(.6/(par['a0']*(1-o)**2))**.6*R**(-.4)*d**.15*x**.10
    lo,hi=np.zeros_like(R),np.ones_like(R)
    for _ in range(64):
        t=(lo+hi)/2.
        lo,hi=np.where(t*t<target*(1.-t)**1.2,t,lo),np.where(t*t<target*(1.-t)**1.2,hi,t)
    w=par['a0']*((1.-o)/(1.-t))**2
    final=R/t
    gap=final-w/((final-.4*R)/w+q0*bounds['Q']/5.)
    require(np.all(np.isfinite(gap)) and min(f)>0 and min(x)>0,'Positive use and finite resource slack')
    return gap

def envelopes(address,obs,par,cost,ratio):
    room=probe(address,obs,par,ratio)
    raw=room-cost[:,1]
    joint=raw-cost[:,2]
    require(np.all(cost[:,1:3]>T),'Costs and individual floors positive')
    return np.array([room,raw,joint])


def minimum(address,obs,par,cost):
    """Each branch has a different price threshold. Never mix its plan and expenses."""
    def slack(ratio):
        return envelopes(address,obs,par,cost,ratio)[-1]+T
    lo=np.full(len(address),.0001)
    hi=np.full(len(address),20.)
    require((slack(lo)<0.).all() and (slack(hi)>0.).all(),'Root bracket')
    for _ in range(55):
        u=(lo+hi)/2.
        increase=slack(u)<0.
        lo,hi=np.where(increase,u,lo),np.where(increase,hi,u)
    require(np.max(abs(slack(hi)))<1.e-9 and (slack(hi-1.e-7)<0.).all() and
            (slack(hi+1.e-7)>0.).all(),'Threshold check')
    return hi


def evaluate(data,C,obs,par,tape,source):
    panel={}
    for d,A in data.items():
        own=C[d]
        require(np.array_equal(A[:,[0,3,4,5]],own[:,[0,3,4,5]]),'Parent and successor')
        chosen=dict(obs[d],bucket=obs[d]['S' if source=='steel' else 'A'])
        prior=old.monthly(A,obs[d],par)[source]
        a,b=tape[d],tape[before(d)]
        def levels(ratio):
            slack=envelopes(A,chosen,par,own,ratio)
            require(np.min(np.abs(slack))>T,'No ambiguous sign at quoted windows')
            return slack
        baseline=levels(1.)
        require(int((baseline[0]>0.).sum())==prior,'Same #1006 decision')
        row={}
        for key in WINDOWS:
            if a[key] is None:
                continue
            current,high=a[key]
            mean=levels(current)
            upper=levels(high)
            r=dict(mean=int((mean[-1]>0.).sum()),upper=int((upper[-1]>0.).sum()))
            if d==TARGET:
                r.update(counts=(mean>0.).sum(axis=1).tolist(),peak=np.max(mean,axis=1).tolist(),
                    center=int((levels(current*exp(-B))[-1]>0.).sum()))
            if key!='cross' and b[key] is not None:
                ratios=bridge(current,b[key][0])
                cells=np.stack([baseline,mean,levels(ratios[2]),levels(ratios[3])],axis=1)
                r['cells']=(cells>0.).sum(axis=2)
                if d==TARGET:
                    r['same_addresses']=bool(np.array_equal(cells[0,2]>0.,cells[0,3]>0.))
            row[key]=r
        panel[d]=row
    result={}
    for key in WINDOWS:
        valid=[r[key] for r in panel.values() if key in r]
        item=dict(levels=len(valid),excluded=sum(z['mean']==0 for z in valid),
            hull_excluded=sum(z['upper']==0 for z in valid),february=panel[TARGET][key].copy())
        if key!='cross':
            items=[z['cells'] for z in valid if 'cells' in z]
            item['pairs']=len(items)
            item['totals']=np.sum(items,axis=0).tolist()
            item['february']['cells']=item['february']['cells'].tolist()
        result[key]=item
    obs0=dict(obs[TARGET],bucket=obs[TARGET]['S' if source=='steel' else 'A'])
    threshold=minimum(data[TARGET],obs0,par,C[TARGET])
    x=tape[TARGET]['cross'][0]
    require(x>1.,'Positive difference in this episode only')
    result['lower_shift']=float(log(min(threshold)))
    result['lower_exposure']=float((min(threshold)-1.)/(x-1.))
    return result


def compute(lab,edition):
    old.verify(read(old.PUBLIC))
    raw,cost,obs,par=extract(lab,edition)
    tape,count=quotations(lab,edition,obs)
    r={s:evaluate(raw,cost,obs,par,tape,s) for s in SOURCES}
    flags={key:[d for d in raw if not tape[d][key]] for key in WINDOWS}
    gaps=[d for d in raw if tape[d]['full'] is None or tape[before(d)]['full'] is None]
    return dict(id=1007,code=signature(),observations=count,gaps=flags,incomplete_pairs=gaps,
        summary=r)


def verify(out):
    require(out['id']==1007 and out['code']==signature(),'Input fingerprints')
    require(out['observations']==dict(levels=24,calendar=484,matched=472,extra=21,missing=12) and
            out['gaps']==dict(prefix=[],full=['2024-09','2026-06'],cross=['2024-10','2026-06']) and
            out['incomplete_pairs']==['2024-09','2024-10','2026-06'],'Coverage')
    for k in SOURCES:
        s=out['summary'][k]
        n=32 if k=='steel' else 8
        a=s['prefix']['february']
        b=s['full']['february']
        c=s['cross']['february']
        expected=([0,0,0],[8,0,0],[16,12,8]) if k=='steel' else ([0,0,0],)*3
        ceilings=(16,32,32) if k=='steel' else (0,32,32)
        for row,counts,ceiling in zip((a,b,c),expected,ceilings,strict=True):
            require(row['counts']==counts and row['upper']==ceiling and
                    row['mean']==counts[-1] and
                    ('cells' not in row or [v[1] for v in row['cells']]==counts),
                    'Every February cost stage')
        require(a['same_addresses'] and a['cells'][0]==[0,0,n,n] and a['mean']==0 and
                b['cells'][0]==([0,8,0,16] if k=='steel' else [0,0,0,0]) and
                b['mean']==0 and b['peak'][1]<0. and c['center']==0,'Same-unit filters')
        require(s['prefix']['pairs']==22 and s['full']['pairs']==19 and
                c['mean']==(8 if k=='steel' else 0) and s['lower_shift']>0. and
                (0.<s['lower_exposure']<1.)==(k=='steel'),'Conditional break-even')
        for key in WINDOWS:
            t=s[key]
            require(0<=t['hull_excluded']<=t['excluded']<=t['levels'] and
                0<=t['february']['mean']<=t['february']['upper']<=64,'Bounds')
    require(out['seal']==old.seal({k:v for k,v in out.items() if k!='seal'}),'Sealed output')
    return True


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda s:Path(s).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    if args.lab:
        out = compute(args.lab,'A')
        require(out==compute(args.lab,'B'),'Two ordered archives')
        out['seal'] = old.seal(out)
    else:
        out = read(PUBLIC)
    verify(out)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'First verified aggregate only')
        write_json(PUBLIC,out)
    require(read(PUBLIC)==out,'Unchanged report')
    print(out['id'],out['seal'])
