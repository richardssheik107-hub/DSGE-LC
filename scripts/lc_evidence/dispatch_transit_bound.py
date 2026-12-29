"""#756. A necessary shipment-lag test with two physical lanes and no fitted lag."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_source_cross as s
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_transit_bound_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*s.FILES,s.PUBLIC,REG,Path(__file__).resolve()]))
EPS=1.e-9
FOCUS=('2024-08','2025-10','2026-03')
OPEN=('model','survey')
NAMES=('first','second','sum','flex','pooled','split','increase')


def signature():
    require(read(REG)['id']==756 and s.c.rights.A==.99 and s.c.rights.B==.01,
            'Original physical bands and survival')
    return s.c.buyer.canonical(fingerprints(FILES))


def lower(x,box,opening):
    """Minimize over the shared box separately for each bound. Positive
    quantities and nonnegative use make p=upper weakly most favorable.
    Drop seller constraints, so negative inferred flows only loosen bounds.
    """
    _,lo,hi=box
    p=hi[0]
    require(opening in OPEN and np.all(lo>0.) and np.all(hi>=lo),'Positive bounded levels')
    d1,d2=x['flex'].T*p
    k1,k2=x['picked'].T*p
    start=p*x['prev_physical'][:,0] if opening=='model' else np.full_like(d1,lo[2])
    require(min(v.min() for v in (d1,d2,k1,k2,start))>0.,'Positive original levels')
    # At the most favorable stock increments (both +.01Q), the minimum
    # over the joint box uses opposite Q1, R1 endpoints for G1 and G2.
    a=.99*lo[1]+lo[2]-hi[3]-.01*start
    b=.99*lo[4]+.99*lo[3]-hi[5]+.01*lo[2]-.0001*hi[1]-.01*start
    both=.9899*lo[1]+.99*lo[4]+1.01*lo[2]-.01*hi[3]-hi[5]-.02*start
    one=a-k1-d1
    two=b-k2-d2
    total=both-k1-d1-k2-d2
    f=np.minimum(a-k1,b-k2)
    gross=np.minimum(a,b)
    separate=f+np.minimum(k1,k2)
    use=k2+d2
    inc=np.zeros_like(two)
    need=separate>use
    inc[need]=1.-use[need]/separate[need]
    values=np.column_stack((one,two,total,f-d2,gross-use,separate-use,inc))
    require(np.isfinite(values).all() and np.all(values[:,2]>=one+two-EPS)
            and np.all(values[:,5]<=np.min(values[:,3:5],axis=1)+EPS)
            and np.all(values[:,4]<=two+EPS) and np.all((inc>=0.)&(inc<1.)),
            'Pooled, fixed-contract, separate and no-lag consistency')
    return values


def check_vertices(x,box,opening,expected):
    """Independent substitution of the levels at all 64 print vertices.
    Both positive stock deviations minimize every functional used here.
    """
    _,lo,hi=box
    got=np.full_like(expected,np.inf)
    for j in range(64):
        p,q,r,t,y,u=np.where((j>>np.arange(6))&1,hi,lo)
        k=p*x['picked']
        d=p*x['flex']
        start=p*x['prev_physical'][:,0] if opening=='model' else r
        mid=start+t-r+.01*q
        end=mid+u-t+.01*y
        g=np.column_stack((.99*start+q-mid,.99*mid+y-end))
        flow=g-k
        null=flow-d
        split=np.minimum.reduce([flow[:,i]+k[:,l] for i in range(2) for l in range(2)])
        use=k[:,1]+d[:,1]
        inc=(split-use).clip(min=0.)/np.maximum(split,use)
        v=np.column_stack([null,null.sum(1),flow.min(1)-d[:,1],g.min(1)-use,split-use,inc])
        got=np.minimum(got,v)
    np.testing.assert_allclose(got,expected,atol=1.e-12,rtol=0.)


def coincident_histories(v):
    return {cell:all('2'!=pattern[i] for pattern in v['rounded'])
            for i,cell in enumerate(s.CELLS)}


def extract(study,lab,edition):
    previous=read(s.PUBLIC)
    s.verify(previous)
    receipts=read(lab/f'cross754/details{edition}.json')
    require(s.c.buyer.canonical(receipts)==previous['private_sha'],'Paired boxes')
    spec=read(s.b.REG)
    tables={item['cover']:t for t,item in zip(s.b.records(study,spec),spec['reports'],strict=True)}
    selected=previous['rows']|previous['appendix']
    require(tuple(sorted(d for d,v in selected.items() if all(coincident_histories(v).values())))==FOCUS,
            'Every zero-support window, supplements separate')
    details={}
    for day,lev,arms in s.c.ref.src.load(lab/'absorption726'):
        if day not in selected:
            continue
        x=s.c.ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        s.c.rights.accounts(x)
        data=receipts[day]
        sign=data['signs']
        co=None
        if day in s.STARTS:
            d=s.b.transfers(tables[data['version']],day,.5)
            require(sign==d['C'],'Unchanged observation')
            co=d['CO']
        values={}
        for key in OPEN:
            values[key]={}
            for cell in s.CELLS:
                box=np.array(data['boxes'][cell])
                z=lower(x,box,key)
                check_vertices(x,box,key,z)
                values[key][cell]=z.tolist()
        details[day]=dict(observed=sign,wider=co,values=values)
    require(set(details)==set(selected),'No substitutions')
    return details


def summarize(details):
    output={}
    for label,dates in [('main',s.STARTS),('appendix',s.MISSING[:2])]:
        output[label]={}
        for scope in (('observed','wider') if label=='main' else ('observed',)):
            eligible=[d for d in dates if details[d][scope][1]<0]
            def excluded(key,cell):
                return [d for d in eligible if min(r[5] for r in details[d]['values'][key][cell])>EPS]
            output[label][scope]=dict(n=len(eligible),
                denied={key:{cell:excluded(key,cell) for cell in s.CELLS} for key in OPEN})
    focus={}
    for d in FOCUS:
        v=details[d]
        scores={k:{cell:np.min(x,axis=0).tolist() for cell,x in w.items()}
                for k,w in v['values'].items()}
        focus[d]=dict(buyer=v['observed'],wider=v['wider'],minima=scores)
    output['focus']=focus
    return output


def verify(body):
    require(set(body)=={'id','source','private_sha','metrics','main','appendix','focus'}
            and body['id']==756 and body['source']==signature() and tuple(body['metrics'])==NAMES
            and len(body['private_sha'])==64 and set(body['private_sha'])<=set('0123456789abcdef')
            and tuple(sorted(body['focus']))==FOCUS,'Signed receipt')
    for d,v in body['focus'].items():
        require(set(v)=={'buyer','wider','minima'} and set(v['minima'])==set(OPEN)
                and (v['wider'] is None)==(d not in s.STARTS),'Separate scopes')
        for signs in [v['buyer'],v['wider']]:
            if signs is not None:
                require(len(signs)==3 and set(signs)<={-1,0,1},'Three endpoint comparisons')
        for scores in v['minima'].values():
            require(set(scores)==set(s.CELLS),'All four cells')
            for row in scores.values():
                a,b,total,f,g,h,t=row
                require(np.isfinite(row).all() and total>=a+b-EPS and h<=min(f,g)+EPS
                        and g<=b+EPS and 0.<=t<1. and (h<=0. or t>0.),'Ordered lower bounds')
    for key,dates in [('main',s.STARTS),('appendix',s.MISSING[:2])]:
        require(set(body[key])==({'observed','wider'} if key=='main' else {'observed'}),'Scopes')
        for scope,entry in body[key].items():
            require(set(entry)=={'n','denied'} and 0<=entry['n']<=len(dates)
                    and set(entry['denied'])==set(OPEN),'No extra dates')
            for opening,cells in entry['denied'].items():
                require(set(cells)==set(s.CELLS),'Crossed data sources')
                for cell,bad in cells.items():
                    require(bad==sorted(set(bad)) and set(bad)<=set(dates) and len(bad)<=entry['n'],
                            'Survey support')
                    for d in set(FOCUS)&set(dates):
                        v=body['focus'][d]
                        sign=v['buyer' if scope=='observed' else 'wider'][1]
                        require((d in bad)==(sign<0 and v['minima'][opening][cell][5]>EPS),
                                'Only declining second months')
    return s.c.buyer.canonical(body)


def run(study,lab,edition,publish):
    code=signature()
    folder=lab/'transit756'
    require(folder.resolve()==lab.resolve()/'transit756' and not folder.resolve().is_relative_to(ROOT),
            'Private receipt only')
    folder.mkdir(exist_ok=True)
    payload=extract(study,lab,edition)
    body=dict(id=756,source=code,metrics=list(NAMES),private_sha=s.c.buyer.canonical(payload),
              **summarize(payload))
    seal=verify(body)
    for name,item in [('details',payload),('summary',body)]:
        file=folder/f'{name}{edition}.json'
        if not file.exists():
            write_json(file,item)
        require(read(file)==item,'Stable private receipt')
        if edition=='B':
            require(read(folder/f'{name}A.json')==item,'Independent process comparison')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Public reproduction')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(len({bool(a.study),bool(a.lab),bool(a.edition)})==1 and
            (not a.publish or a.edition=='B'),'Private audit or aggregate check')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
