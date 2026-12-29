"""#762. Is a common opening ratio compatible with the two plant-stock observations?"""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning
from . import dispatch_carry_cap as fin, delivery_news_timing as clock
from .record import ROOT, read, require, write_json, fingerprints


REG=ROOT/'references/lc_evidence_dispatch_opening_scale_20261229.json'
PUBLIC=ROOT/'docs/validation'/REG.name
FILES=list(dict.fromkeys([*fin.FILES,fin.PUBLIC,*clock.FILES,REG,Path(__file__).resolve()]))
TOL=fin.TOL
canonical=fin.canonical
DAYS=fin.DAYS
CAL=fin.CAL
pair=fin.pair
KEYS=('below','above','inside','physical')
FLAGS=('before','same_day','after','label_only')


def signature():
    require(read(REG)['id']==762 and fin.market.BAND==.01 and fin.market.EPS==1.e-10,'Bands')
    return canonical(fingerprints(FILES))


def system(box,truth):
    """Normalize every level by one common latent previous output, so p=1.

    Variables: u=printed/latent prior output, two Q, three survey stocks R,
    three model stocks S and a constant. No economic or ownership restriction.
    """
    lo,hi=box
    require(lo.shape==hi.shape==(8,) and np.all(hi>=lo) and np.all(lo>0.)
            and truth.shape==(2,4) and np.isfinite(truth).all(),'Paired survey levels')
    u,q1,q2,r0,r1,r2,s0,s1,s2,c=np.eye(10)
    g=[c/hi[0]-u,u-c/lo[0],-s0,-s1,-s2]
    for h,k in enumerate((q1,r0,r1,q2,r2),1):
        g.extend((lo[h]*u-k,k-hi[h]*u))
    a,b,*_=fin.market._log_band(truth)
    for i,(qprev,q,sold,s,rold,r) in enumerate(((c,q1,s0,s1,r0,r1),(q1,q2,s1,s2,r1,r2))):
        for j,v,w in ((1,qprev,q),(2,sold,s)):
            g.extend((np.exp(a[i,j])*v-w,w-np.exp(b[i,j])*v))
        err=s-sold-r+rold
        g.extend((err-.01*q,-err-.01*q))
    return np.array(g),s0


def project(box,truth):
    rows,target=system(box,truth)
    center=(box[0]+box[1])*.5
    require(abs(center[0]-1.)<=TOL,'Prior unit')
    control=np.r_[1.,center[[1,4,2,3,5,2,3,5]],1.]
    require(np.max(rows@control)<=TOL,'Identity witness with survey opening')
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        lower=fin.extrema(rows,target)
        upper=-fin.extrema(rows,-target)
    require(0.<lower<=center[2]+TOL and center[2]-TOL<=upper and np.isfinite(upper),
            'Strictly positive, bounded opening support')
    return lower,upper


def locate(openings,interval,codes):
    n=len(openings)
    a,b=interval
    require(0.<a<=b and openings.shape==(n,) and codes.shape==(n*64,) and
            np.isfinite(openings).all() and min(openings)>0. and
            np.isin(codes,[0,1,2,3]).all(),'Parent and child address order')
    require(min(np.min(abs(openings-x)) for x in interval)>TOL,'No ambiguous endpoint')
    hits=(codes>0).reshape(n,64)
    below=openings<a
    above=openings>b
    inside=~(below|above)
    require(not hits[~inside].any(),'Outer approximation must contain all physical matches')
    counts=[int(x.sum())*64 for x in (below,above,inside)]+[int(hits.sum())]
    return dict(zip(KEYS,counts)),np.where(below,-1,np.where(above,1,0)).tolist()


def timing(ledger):
    require(tuple(ledger)==CAL,'All clock dates')
    return {d:dict(vs_bulletin=clock.classify(r['safe']['previous_stock'],r['printed']['target_announcement']),
                   vs_tenth=clock.classify(r['safe']['previous_stock'],r['score']),
                   plan_early=clock.classify(r['safe']['target_announcement'],r['score'])=='before',
                   joint=clock.fit_status(r)=='before') for d,r in ledger.items()}


def summarize(rows,days):
    a=np.array([[rows[d][k] for k in KEYS] for d in days])
    n=a[:,:3].sum(1)
    return dict(paths=a.sum(0).tolist(),months=(a>0).sum(0).tolist(),mass=(a/n[:,None]).mean(0).tolist())


def build(rows,flags,seal):
    p=read(fin.PUBLIC)
    domains={'all':DAYS,'rising':p['accumulation']}
    for k in ('plan_early','joint'):
        domains[k]=[d for d in DAYS if flags[d][k]]
    return dict(id=762,source=signature(),private_sha=seal,keys=list(KEYS),rows=rows,clock=flags,
                groups={k:summarize(rows,d) for k,d in domains.items()})


def verify(body):
    previous=read(fin.PUBLIC)
    fin.verify(previous)
    rows,flags,seal=body['rows'],body['clock'],body['private_sha']
    require(tuple(rows)==DAYS and tuple(flags)==CAL and len(seal)==64 and
            set(seal)<=set('0123456789abcdef'),'Complete calendar')
    for d,entry in rows.items():
        a,b,c,f=[entry[k] for k in KEYS]
        require(set(entry)==set(KEYS) and all(type(x) is int and x>=0 for x in (a,b,c,f))
                and a+b+c==previous['rows'][d]['n'] and all(x%64==0 for x in (a,b,c))
                and c>=f==previous['rows'][d]['counts'][0],'Address counts and nested support')
    for r in flags.values():
        require(set(r)=={'vs_bulletin','vs_tenth','plan_early','joint'} and
                all(r[k] in FLAGS for k in ('vs_bulletin','vs_tenth')) and
                all(type(r[k]) is bool for k in ('plan_early','joint')) and (not r['joint'] or r['plan_early']),
                'Date-ordered windows')
    require([sum(r[k] for r in flags.values()) for k in ('plan_early','joint')]==[8,6]
            and body==build(rows,flags,seal),'Source and summary')
    return canonical(body)


def run(study,lab,edition,publish):
    prior=read(fin.PUBLIC)
    fin.verify(prior)
    details=read(lab/'carry761'/f'details{edition}.json')
    require(canonical(details)==prior['private_sha'] and tuple(details)==DAYS,'Previous address codes')
    out=lab/'scale762'
    require(out.resolve()==lab.resolve()/'scale762' and not out.resolve().is_relative_to(ROOT),'Private output')
    out.mkdir(exist_ok=True)
    flags=timing(clock.snapshot(study))
    prices=pair.data.prior.prior.forecast.load(study,edition)
    require(tuple(prices['dates'])==CAL,'Actuals in target order')
    a=pair.one.get_panel(lab,edition)
    levels=[v for _,v,_ in pair.one.stock.src.load(lab/'absorption726')]
    private={}
    rows={}
    for day,panel in pair.data.load(lab,edition):
        i=CAL.index(day)
        bounds=project(pair.observations(a,levels,day),prices['actual'][i:i+2])
        m=panel['first']['prev_stock']
        require(m.shape[1]==8 and np.max(np.ptp(m,axis=1))<1.e-12,'Common opening before current draw')
        counts,labels=locate(m[:,0],bounds,np.array([r['code'] for r in details[day]]))
        rows[day]=counts
        private[day]=dict(interval=bounds,ratios=m[:,0].tolist(),labels=labels)
    # JSON arrays have one canonical representation.
    for r in private.values():
        r['interval']=list(r['interval'])
    body=build(rows,flags,canonical(private))
    seal=verify(body)
    for tag,item in [('details',private),('summary',body)]:
        path=out/f'{tag}{edition}.json'
        if not path.exists():
            write_json(path,item)
        require(read(path)==item,'Immutable private result')
        if edition=='B':
            require(item==read(out/f'{tag}A.json'),'Both signed editions')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Signed aggregate')
    print(seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.study)==bool(a.lab)==bool(a.edition) and (not a.publish or a.edition=='B'),
            'Paired private inputs or a portable check')
    if a.lab:
        run(**vars(a))
    else:
        print('Aggregates checked',verify(read(PUBLIC)))
