"""Replay all inherited-plan roots including the 16-way pricing and inventory checks."""
import argparse
from pathlib import Path

import numpy as np

from . import live_schedule_state as model
from .record import VERIFY,read,check_hashes,require,fingerprints,write_json,digest,finish,private_directory

audit = model.review
P,T = model.P,model.T
FILES = list(dict.fromkeys([*model.FILES,Path(__file__).resolve()]))
OUT = VERIFY/model.DOC.name


def level(t,z):
    return np.array([float(z[k][0]) for k in ('spot','q','physical','forward','c','inv')])


def examine(t,folder,j,index,ratio):
    f = folder/'audit.json'
    r = read(f)
    check_hashes(r,model.FILES)
    require((r['ratio'],r['source'],r['origin'],r['index'],r['row'])==
            (ratio,t.artifact,t.origin,index,j),'Matching announcement and tree')
    rec = dict(archive=digest(f),witness=r.get('artifact'),row=j,passed=r['passed'])
    if not rec['witness']:
        require(not r['passed'] and 'problem' in r,'Failed with no trace')
        return dict(**rec,error=r['problem']),None
    d = P['steps'][index][0]
    t.ratio = float(ratio)
    require(digest(folder/'solution.npz')==r['artifact'],'Frozen controls')
    with np.load(folder/'solution.npz',allow_pickle=False) as a:
        x,v = ([a[f'{k}{l}'] for l in range(d+1)] for k in ['x','v'])
    expected = audit.opening(t)
    expected[17] = t.m.c0.q*ratio
    e,lows = dict(initial=audit.peak(expected-x[0][0])),{}
    check = model.op.diagnose(t,x,v)
    require(all(r[k]==v for k,v in check.items()),'Numerical gate')
    for i,(state,u) in enumerate(zip(x,v,strict=True)):
        n = 8**i
        require((state.shape,u.shape)==((n,t.ns),(n,t.nu)),'Node counts')
        step = 80 if i<d else 768
        for k in range(0,n,step):
            sl = slice(k,k+step)
            s,b = state[sl],u[sl]
            z,err,low,*_ = audit.controls(t,s,b)
            if i==d:
                audit.combine(err,audit.leaf(t,s,b,z))
            else:
                ns = slice(8*k,8*(k+len(s)))
                more,headroom = audit.parent(t,s,z,x[i+1][ns],v[i+1][ns],i+1==d)
                audit.combine(err,more)
                audit.combine(low,headroom,True)
            audit.combine(e,err)
            audit.combine(lows,low,True)
    valid = all(val<=audit.threshold(k) for k,val in e.items()) and min(lows.values())>0.
    require(valid==r['passed'],'Independent decision')
    rec.update(limit=r['errors']['limit'],expanded=r['expanded'],raw=max(e.values()),
               min_margin=min(lows.values()),verified=valid)
    return rec,level(t,t.allocation(x[0],v[0])) if valid else None


def effects(point,reference):
    require((point[:,:5]>0).all() and (reference[:5]>0).all(),'Log scale')
    y = np.log(point[:,:3]/reference[:3])
    return np.column_stack([y,np.log(point[:,3]/point[:,0])])


def scores(market,ratios,mask,actual,zero):
    predictions = effects(actual,zero)
    baseline = np.broadcast_to([0.,0.,0.,np.log(zero[3]/zero[0])],predictions.shape)
    truth = market[mask]
    y,old = predictions[mask],baseline[mask]
    v = np.log(ratios[mask])
    require(np.linalg.norm(v)>0 and np.all((truth**2).sum(0)>0),'Loss divisors')
    q = truth[:,1]
    return dict(n=len(q),direct=float(np.linalg.norm(q-v)/np.linalg.norm(q)),
          gain=model.news.summary(truth,y,old),benchmark=model.news.loss(truth,old).tolist(),
          q_response=float(v@y[:,1]/(v@v)),price_response=float(v@y[:,0]/(v@v)),
          stock_response=float(v@y[:,2]/(v@v)),orders=float(v@np.log(actual[mask,4]/zero[4])/(v@v)),
          stock_level=float(v@(actual[mask,5]-zero[5])/(v@v)/zero[1]),
          sign=[int(np.sum(k*v>0)) for k in y[:,:3].T])


def run(study,version,folder,index):
    signals,market,windows = model.inputs(study,version)
    t,prior = model.build(study,version,index)
    base = level(t,t.allocation(t.center[None],prior[0]))
    c = t.m.c0
    center = np.array([c.spot,c.q,t.anchor*c.q,base[3],c.commitment,c.inventory])
    cases,levels = [],[]
    for j,signal in enumerate(signals):
        row,cost = examine(t,folder/f'c{index}'/f'm{j:02}',j,index,signal)
        cases.append(row)
        levels.append(cost)
    complete = all(r['passed'] for r in cases)
    scored = []
    if complete:
        lev = np.stack(levels)
        for (p,f),actual in market.items():
            for k in P['reports']:
                if k!='early' and (p,f)!=('spot','close'):
                    continue
                primary = scores(actual,signals,windows[k],lev,base)
                raw = effects(lev,center)
                control = effects(np.broadcast_to(base,lev.shape),center)
                m = windows[k]
                scored.append(dict(spot=p,quote=f,sample=k,**primary,
                                    anchored=model.news.summary(actual[m],raw[m],control[m])))
    return dict(sha256_lf=fingerprints(FILES),index=index,configuration=P['steps'][index],
                complete=complete,rows=cases,scores=scored)

def validate(r):
    check_hashes(r,FILES)
    exact = {**read(model.news.OUT)['counts'],'before_month':3}
    require([a['index'] for a in r['runs']]+r['not_checked']==list(range(6)),'Case order')
    for a in r['runs']:
        d = P['steps'][a['index']][0]
        require([b['row'] for b in a['rows']]==list(range(23)) and
                a['complete']==all(b['passed'] for b in a['rows']),'Issue dates')
        for row in a['rows']:
            if row['passed']:
                require(row['verified'] and row['limit']<=T['raw'] and row['expanded']==16*(8**d-1)//7
                        and row['min_margin']>0.,'Qualified equilibrium')
        require(len(a['scores'])==(9 if a['complete'] else 0),'No omissions')
        for s in a['scores']:
            require(s['n']==exact[s['sample']] and 0<=s['gain']['q_hits']<=s['n'],'Clock')
            if s['sample']=='early':
                require(abs(s['direct']-read(model.news.OUT)['plan_only']['loss'])<=1e-11,
                        'Same announcement comparison')
    return r


def join(dest):
    cases = []
    for i in range(len(P['steps'])):
        f = dest/f'c{i}.json'
        if not f.exists():
            continue
        obj = read(f)
        check_hashes(obj,FILES)
        cases.append({k:v for k,v in obj.items() if k!='sha256_lf'})
    return validate(dict(sha256_lf=fingerprints(FILES),runs=cases,not_checked=list(range(len(cases),6))))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',choices=range(6))
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    require(not args.dest.resolve().is_relative_to(model.ROOT),'Local only')
    if args.index:
        for i in args.index:
            data = run(args.study,args.version,args.archive,i)
            write_json(args.dest/f'c{i}.json',data)
            print(i,data['complete'],flush=True)
    else:
        obj = join(args.dest)
        write_json(args.dest/'audit.json',obj)
        if args.public:
            write_json(OUT,obj)
