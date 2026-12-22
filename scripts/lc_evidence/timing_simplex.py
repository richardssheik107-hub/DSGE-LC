"""Continuous three-month demand timing with the same underlying monthly innovation."""
import argparse
from pathlib import Path

import numpy as np

from . import news_span as ns, three_month as th
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,write_json

OUT = VERIFY/'lc_evidence_timing_simplex_20261223.json'
FILES = list(dict.fromkeys([*ns.FILES,ns.OUT,*th.FILES,Path(__file__).resolve()]))
PLAN = dict(intervals={'short':[53,64],'extended':[53,68]},signals=['pq','negative_ps','now','gap'],
            degree=2,norms=['sum','energy'],diagnostics=th.WEIGHTS,depth=14,rel_guard=1.e-9,
            scope='Continuous nonnegative three-stage weight simplex. Fixed timing, costs and '
            'adjustment for each test, same independent primitive shocks. A point witnesses '
            'possibility, not a frequency or a calibrated schedule. Exploratory after grid screen.')


def gram(a,sel):
    """Center after taking adjacent growth. Keep the original path and lag indices."""
    def level(k,h=0):
        i = sel[:,None]+h-np.arange(len(a))
        v = np.where((i>=0)[:,:,None],a[i,k],0.)
        return (v-v.mean(axis=0)).reshape(-1,a.shape[-1])
    p,q,s = [level(k)-level(k,-1) for k in [0,1,2]]
    b = level(4)-level(0)
    f = level(0,1)-level(0)
    h = np.array([u.T@v for u,v in [(p,q),(p,s),(p,b),(f,b),(p,p),(q,q),(s,s),(b,b),(f,f)]])
    return .5*(h+h.transpose(0,2,1))/(len(sel)-1)


def restrict(h,norm):
    # On the unit energy arc w/||w||, clear the common denominator ||w||^2.
    constant = h[:,3,3]+h[:,4,4]
    return h[:,:3,:3]+constant[:,None,None]*(np.ones((3,3)) if norm=='sum' else np.eye(3))


def ratios(v):
    pq,ps,pb,bf,p,q,s,b,f = v
    require(min(p,q,s,b,f)>0.,'Undefined correlation')
    now = pb/np.sqrt(p*b)
    return [float(z) for z in (pq/np.sqrt(p*q),-ps/np.sqrt(p*s),now,now-bf/np.sqrt(f*b))]


def point(G,w):
    w = np.array(w,dtype=float)
    require(1<=len(w)<=3 and min(w)>=0. and np.sum(w)>0.,'Nonnegative timing')
    w = np.pad(w,(0,3-len(w)))
    w /= w.sum()
    return ratios(w@G@w)


def exclusion(T):
    # On a triangle of weight vectors, every quadratic is a convex combination
    # of its six vertex/vertex products. Make the last comparison only when
    # both signs admit it. The guard leaves near-zero cells unresolved.
    lo,hi = T.min(axis=(1,2)),T.max(axis=(1,2))
    floor = np.maximum(abs(lo),abs(hi))*PLAN['rel_guard']
    if hi[0]<-floor[0]:
        return 0
    if lo[1]>floor[1]:
        return 1
    if hi[2]<-floor[2]:
        return 2
    if lo[3]>floor[3] and lo[4]>floor[4]:
        left = max(0.,hi[2])**2*hi[8]
        right = lo[3]**2*lo[4]
        if left<right*(1.-PLAN['rel_guard']):
            return 3
    return None


def search(G):
    stack = [(0,np.eye(3))]
    hit = [0]*4
    unclear = 0
    top = 0
    area = 0.
    while stack:
        depth,b = stack.pop()
        top = max(depth,top)
        k = exclusion(b@G@b.T)
        if k is not None:
            hit[k] += 1
            area += .25**depth
            continue
        mid = b.mean(axis=0)
        s = point(G,mid)
        if min(s)>1.e-7:
            return dict(result='possible',weights=mid.tolist(),terms=s,depth=depth)
        if depth==PLAN['depth']:
            unclear += 1
            continue
        u,v,w = b
        a,c,d = (u+v)/2,(v+w)/2,(w+u)/2
        stack.extend((depth+1,np.array(g)) for g in
                     [[a,c,d],[w,d,c],[v,c,a],[u,a,d]])
    if not unclear:
        close(area,1.,1.e-13)
    return dict(result='unresolved' if unclear else 'excluded',depth=top,
                leaves=hit,pending=unclear,area=area)


def evaluate(G):
    return dict(search=search(G),profiles={k:point(G,w) for k,w in PLAN['diagnostics'].items()})


def validate(v):
    check_hashes(v,FILES)
    src = read(ns.OUT)
    require(v['plan']==PLAN and list(v['cases'])==list(src['results']),'Provenance')
    for name,group in v['cases'].items():
        require(group['source']==src['results'][name]['archive'] and len(group['items'])==9,'Batch')
        for j,item in enumerate(group['items']):
            require(item['j']==11*j and list(item['periods'])==list(PLAN['intervals']),'Calendar')
            for bucket in item['periods'].values():
                h = np.asarray(bucket['moments'])
                require(h.shape==(9,5,5) and np.linalg.eigvalsh(h[4:]).min()>-1.e-12,
                        'Numerical covariance')
                close(abs(h-h.transpose(0,2,1)).max(),0.,1.e-12)
                for k in PLAN['norms']:
                    g = restrict(h,k)
                    chk = bucket[k]
                    r = chk['search']
                    if r['result']=='possible':
                        y = point(g,r['weights'])
                        close(max(abs(np.subtract(y,r['terms']))),0.,1.e-10)
                        require(min(y)>1.e-7,'Strict signs')
                    else:
                        require(search(g)==r,'Recheck every excluded region')
                    for label,w in th.WEIGHTS.items():
                        close(max(abs(np.subtract(chk['profiles'][label],point(g,w)))),0.,1.e-10)
    return v


def run(root,out):
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases={})
    log = []
    for name in ns.PLAN['sources']:
        folder = root/'消息批次A'/name
        data,x = ns.mw.load(folder)
        grp = v['cases'][name] = dict(source=digest(folder/'audit.json'),items=[])
        for j in range(0,99,11):
            a,_ = ns.construct(data,x,j)
            s = dict(j=j,periods={})
            grp['items'].append(s)
            for key,scope in PLAN['intervals'].items():
                sel = np.arange(*scope)
                h = gram(a,sel)
                z = s['periods'][key] = dict(moments=h.tolist())
                for k in PLAN['norms']:
                    g = restrict(h,k)
                    z[k] = evaluate(g)
                    r = z[k]['search']
                    log.append(dict(name=name,index=j,interval=key,norm=k,status=r['result'],depth=r['depth']))
                # Compare each of the original eleven discrete cases to a direct convolution.
                for idx,rule in enumerate(data['experiments'][j:j+11]):
                    spec = rule['spec']
                    raw = gram(x[j+idx],sel)
                    direct = ratios(raw.trace(axis1=1,axis2=2))
                    mixed = point(restrict(h,spec['norm']),ns.mn.ARRIVALS[spec['arrival']])
                    close(max(abs(np.subtract(mixed,direct))),0.,1.e-8)
            print(name,j,flush=True)
    return finish(out,validate(v),{'regions.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.root is None:
        require(not args.publish and args.out is None,'Inputs')
        validate(read(OUT))
    else:
        v = run(args.root,args.out)
        if args.publish:
            write_json(OUT,v)
