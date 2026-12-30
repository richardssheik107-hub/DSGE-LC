"""#944. Retrospective accounting on the two archived physical-recipe endpoints."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_formula_check as a
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_formula_rebase_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*a.FILES,a.b.PUBLIC,a.w.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_formula_rebase.py']))
SIZES = (1,8,64,512,4096)
FIELDS = ('spot','q','plant_stock','picked','ds','gate_out')
PARTS = ('reference','old_mix','quantity','wage','spot','surcharge','old_gap')
TOL = 1.e-8
canonical = a.gate.marks.canonical


def signature():
    reg = read(REG)
    prev = read(a.w.PUBLIC)
    a.verify(prev)
    require(reg['id']==944 and reg['post_hoc'] and tuple(reg['months'])==a.ref.NEW
            and reg['pair']==0 and tuple(reg['levels'])==SIZES and reg['tolerance']==TOL
            and prev['comparison']['complete'] and not prev['expand'],'Both audited first pairs')
    return canonical(fingerprints(FILES))


def peak(*rows):
    err = max(float(np.abs(x).max()) for x in rows)
    require(all(np.isfinite(x).all() for x in rows) and err<=TOL,'Accounting identity')
    return err


def log_mean(x,y):
    """Symmetric positive logarithmic mean, continuous at equal entries."""
    x,y = np.broadcast_arrays(x,y)
    require(np.isfinite([x,y]).all() and min(x.min(),y.min())>0.,'Positive labor terms')
    hi,lo = np.maximum(x,y),np.minimum(x,y)
    return np.divide(hi-lo,np.log1p((hi-lo)/lo),out=lo.astype(float,copy=True),where=hi!=lo)


def terms(z):
    price,pi,w,n,f,l,y,pb = [np.asarray(z[k]) for k in
                             ('spot','flex_price','w','nd','ds','picked','yb','pb')]
    values = np.stack([price,pi,w,n,f,l,y,pb])
    require(values.ndim==2 and values.shape[1]>0 and np.isfinite(values).all()
            and values.min()>0 and (pi>=price).all(),'One positive value per address')
    u,r = f+l,y*pb
    return price,pi,w,n,u,r,price*u/r,(pi-price)/price,w*n/(.8*price*u)


def split(old,new,norm):
    """Account in shares before taking any branch averages."""
    f0,l0,n0,y0,n1,y1 = norm
    require(min(norm)>0 and np.isfinite(norm).all(),'Fixed anchors')
    u0 = f0+l0
    p,pi,w,n,u,r,s,g,l = terms(old)
    P,Pi,W,N,U,R,S,G,L = terms(new)
    require(u.shape==U.shape,'Paired branches')
    k = -s*S
    mul = k*log_mean(L,l)
    parts = dict(reference=mul*np.log(n1/n0),old_mix=mul*np.log((u/u0)**1.25*n0/n),
                 quantity=mul*.25*np.log(U/u),wage=mul*np.log(W/w),spot=-mul*np.log(P/p),
                 surcharge=k*(G-g),old_gap=-k*(.25/s-1.-g))
    aux = (w/p)*n0/(.8*u0)*(u/u0)**.25
    bridge = dict(old=s,old_labor=1./(1.+g+aux),new_labor=1./(1.+g+aux*n1/n0),recipe=S)
    err = peak(r-pi*old['ds']/.15,n-.6*r/w,N/n1-(U/u0)**1.25,new['yb']/y1-U/u0,
               R-Pi*U-W*N/.8,sum(parts.values())-(S-s))
    return parts,bridge,err


def net_flow(old,new,previous,retention):
    """The root inherits the identical opening, later parents have eight children."""
    stock = new['plant_stock']-old['plant_stock']
    net = (new['q']-old['q'])-(new['gate_out']-old['gate_out'])
    carry = np.zeros(1) if previous is None else retention*np.repeat(previous,8)
    require(np.shape(stock)==np.shape(net)==carry.shape and 0<retention<=1,'Matched physical levels')
    err = peak(stock-carry-net)
    return stock,dict(positive=int((net>TOL).sum()),negative=int((net<-TOL).sum()),
                      low=net.min(),high=net.max(),mean=net.mean(),error=err)


def means(d):
    return {k:float(np.mean(x)) for k,x in d.items()}


def scales(m,norm):
    f,l,n,y,N,Y = norm
    s = .15*(f+l)/f
    ratio = s/a.screen.SHARE
    peak(N-.8*(1.-a.screen.SHARE)*m.c0.spot*(f+l)/a.screen.SHARE/m.c0.wage,
         Y*m.c0.price_b-m.c0.spot*(f+l)/a.screen.SHARE)
    return dict(old=s,recipe=a.screen.SHARE,revenue=ratio,labor=N/n,output=Y/y)


def compare(t,x,v,X,V,seal,local):
    require(np.array_equal(x[0],X[0]),'Same opening state')
    old,new = [a.b.Boundary(t,h,a.screen.SHARE) for h in (0.,1.)]
    m = t.m
    require((m.late,m.pickup_r,m.loss)==(.25,.09375,.99),'Original two cohorts')
    observations = []
    for model,states,controls,side in [(old,x,v,'initial'),(new,X,V,'final')]:
        r = seal[side]
        require(r['numerical'] and r['financial'] and len(r['checks'])==2,'Both collateral signs')
        obs = a.f.obs(model,states,controls)
        peak(obs-np.asarray(r['values']))
        observations.append(obs)
    base,fresh = observations
    peak(base-np.asarray(local['base']))
    names = ('log_spot','log_output','log_stock','gross')
    tangent = {k:means({n:np.asarray(z)[:,a.f.OBS.index(n)] for n in names})
               for k,z in local['shift'].items()}
    levels = []
    last = previous = None
    for j,size in enumerate(SIZES):
        z,Z = old.allocation(x[j],v[j]),new.allocation(X[j],V[j])
        require(all(q['q'].shape==(size,) and min(q[k].min() for k in FIELDS)>0
                    for q in (z,Z)),'Full layer')
        err = []
        for q in (z,Z):
            err.append(peak(q['gate_out']-q['ds']-q['picked'],
                            q['p0']*q['y0']+q['pb']*q['yb']-q['output'],
                            q['flex_price']-q['spot']-m.flex_k*np.maximum(q['ds']-m.c0.flexible,0.)))
        parts,bridge,residual = split(z,Z,new.norm)
        previous,net = net_flow(z,Z,previous,m.loss)
        gaps = {k:np.log(Z[k]/z[k]) for k in FIELDS}
        step = {} if j==0 else means({k:gaps[k]-np.repeat(last[k],8) for k in FIELDS})
        levels.append(dict(n=size,log_ratio=means(gaps),step=step,net=net,error=max(*err,residual)))
        if j==1:
            peak(bridge['old']-base[:,16],bridge['recipe']-fresh[:,16],
                 *[gaps[k]-np.repeat(last[k],8)-(fresh[:,i]-base[:,i])
                   for i,k in enumerate(FIELDS[:3])])
            share = dict(parts=means(parts),bridge=means(bridge))
        last = gaps
    return a.p.plain(dict(scale=scales(m,new.norm),share=share,tangent=tangent,levels=levels))


def directions(lab):
    rows = []
    for day in a.ref.NEW:
        for k in range(8):
            path = a.f.folder(lab)/f'{day}_{k}'
            r = read(path.with_name(path.name+'A.json'))
            require(r==read(path.with_name(path.name+'B.json')) and r['day']==day and r['lane']==k
                    and r['sha']==digest(path.with_suffix('.npz')),'Both #936 receipts')
            rows.append(r)
    require(canonical(rows)==read(a.screen.PUBLIC)['private'],'Original directions')
    return {r['day']:r for r in rows if r['lane']==0}


def review(lab):
    code = signature()
    local = directions(lab)
    root = a.w.folder(lab)
    paths = [root/d/'audit.json' for d in a.ref.NEW]
    private = canonical([digest(p) for p in paths])
    require(private==read(a.w.PUBLIC)['private'],'Original #941 audits')
    results = {}
    for ed in 'AB':
        results[ed] = {}
        for day,path in zip(a.ref.NEW,paths,strict=True):
            proof,t,_,(x,v),_ = a.w.inputs(lab,day,ed)
            raw,row = read(path.parent/'solve.json'),read(path)
            require(proof==raw['proof']==row['proof'] and row['sha']==digest(path.parent/'solve.json')
                    and raw['solved'],'One signed warm endpoint')
            X,V = a.p.solver.read_policy(path.parent/'policy.npz',raw['policy'])
            with a.ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                results[ed][day] = compare(t,x,v,X,V,row,local[day])
    require(results['A']==results['B'] and code==signature(),'Stable two-edition replay')
    return dict(id=944,source=code,private=private,post_hoc=True,expand=False,
                receipts={k:canonical(v) for k,v in results.items()},cases=results['A'])


def verify(z):
    prev = read(a.w.PUBLIC)
    require(z['id']==944 and z['source']==signature() and z['post_hoc'] and not z['expand']
            and z['private']==prev['private'] and set(z['cases'])==set(a.ref.NEW)
            and z['receipts']=={e:canonical(z['cases']) for e in 'AB'},'Both replays, same addresses')
    require(z['cases'][a.ref.NEW[0]]['scale']==z['cases'][a.ref.NEW[1]]['scale'],'Common units')
    for day,r in z['cases'].items():
        br,parts = r['share']['bridge'],r['share']['parts']
        require(set(parts)==set(PARTS) and all(0<v<1 for v in br.values())
                and r['scale']['recipe']==a.screen.SHARE,'Valid labor reference')
        study = prev['study'][day]
        peak(sum(parts.values())-br['recipe']+br['old'],br['old']-study['old']['tech']['mean'],
             br['recipe']-study['new']['tech']['mean'],
             r['scale']['revenue']*a.screen.SHARE-r['scale']['old'])
        h = r['tangent']
        peak(*[v-h['units'][k]-h['substitution'][k] for k,v in h['full'].items()])
        last = None
        for size,item in zip(SIZES,r['levels'],strict=True):
            flow = item['net']
            require(item['n']==size and set(item['log_ratio'])==set(FIELDS)
                    and 0<=min(flow['negative'],flow['positive']) and flow['negative']+flow['positive']<=size
                    and flow['low']-TOL<=flow['mean']<=flow['high']+TOL
                    and 0<=item['error']<=TOL and 0<=flow['error']<=TOL,'Layer conservation')
            if flow['low']>TOL:
                require(flow['positive']==size,'All positive')
            if flow['high']<-TOL:
                require(flow['negative']==size,'All negative')
            if last is None:
                require(not item['step'],'No pre-root decision')
                peak(item['log_ratio']['picked'])
            else:
                peak(*[item['step'][k]-item['log_ratio'][k]+last[k] for k in FIELDS])
                if size==8:
                    for mark in a.screen.marks.MARKS:
                        peak(*[item['step'][k]-study['new'][mark]['mean'][i]+study['old'][mark]['mean'][i]
                               for i,k in enumerate(FIELDS[:3])])
            last = item['log_ratio']


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda q:Path(q).resolve())
    parser.add_argument('--publish',action='store_true')
    opt = parser.parse_args()
    result = review(opt.lab) if opt.lab else read(PUBLIC)
    verify(result)
    if opt.publish:
        require(opt.lab and not PUBLIC.exists(),'A fresh public summary only')
        a.p.seal(PUBLIC,result)
    require(result==read(PUBLIC),'Unchanged accounting')
    print('Verified',result['id'])
