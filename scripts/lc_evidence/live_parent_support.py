"""#439. Joint support of two pre-quote signals, not a fit to subsequent outcomes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import live_dated_signals as q
from .record import (ROOT, VERIFY, require, read, rows, digest, check_hashes, fingerprints,
                     private_directory, write_json, finish, months)

DOC = ROOT/'references/lc_evidence_live_parent_support_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*q.FILES,q.OUT,DOC,Path(__file__).resolve()]))
WIDTH = np.asarray(P['widths'])
TOL = P['tolerance']
POOL = 'pooled'
MEASURES = ('hull','nearest','uniform','kernel')
COUNT = ('plan_only_test','basis_only_test','box_out','outside','joint_extra','outside_one','nearest_over_one')


def clock(issues,strip):
    """Allow only a prior quote and two numbers from the same dated plan release."""
    dates = months(*P['calendar'])
    require([r['target'] for r in issues]==dates and [r['month'] for r in strip]==['2024-07',*dates],
            'Exactly one preceding quote per announcement')
    same,records = [],[]
    for i,r in enumerate(issues):
        prev,now = strip[i:i+2]
        stamp = r['forecast'][:10]
        require(prev['day']<stamp<=now['day'] and prev['code1']==now['code0'] and
                prev['code2']==now['code1'] and int(prev['rank'])==int(now['rank'])==10,
                'Chronology or contract mismatch')
        if stamp==now['day']:
            same.append(r['target'])
            continue
        g = np.log(float(r['planned'])/float(r['prior']))
        lag = {}
        for tag in P['quotes']:
            spot,fut = tag.split('_')
            lag[tag] = np.log(float(prev[fut+'1'])/float(prev[spot]))
        records.append(dict(month=r['target'],issue=r['forecast'],prior_day=prev['day'],
                            quote_day=now['day'],g=g,**lag))
    require(same==P['exclude_same_quote'] and len(records)==P['windows']['early'],'Date exclusions')
    return records


def market(study,version):
    live = study/'实据校核_20261225'
    def raw(mod,file,local):
        cert = read(mod.OUT)
        check_hashes(cert,mod.FILES)
        return rows(live/(local+version)/file,cert['local_sha256'][file])
    dates = months(*P['calendar'])
    issues = [r for r in raw(q.market.plan,'issues.csv','排产') if r['target'] in dates]
    strip = [r for r in raw(q.market.curve,'strip.csv','曲线') if r['rank']=='10' and
             r['month'] in ['2024-07',*dates]]
    records = clock(issues,strip)
    # The parent call verifies source dates and versions. No realized targets pass through.
    g,lag,windows,_ = q.inputs(study,version)
    keep = windows['early']
    is_first = np.array([r['month']<=P['initial_end'] for r in records])
    require(np.array_equal(is_first,windows['initial'][keep]) and
            np.array_equal(~is_first,windows['extension'][keep]),'Disjoint #437 panels')
    q.same(g[keep],[r['g'] for r in records])
    for label in P['quotes']:
        q.same(lag[tuple(label.split('_'))][keep],[r[label] for r in records])
    return records,dict(early=np.ones(len(records),dtype=bool),initial=is_first,extension=~is_first)


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def vertices(points):
    """Return a counterclockwise hull, retaining row indices of the original parents."""
    require(points.ndim==2 and points.shape[1]==2 and len(points) and
            np.isfinite(points).all(),'Finite paired points')
    if np.linalg.matrix_rank(points-points[0])<2:
        v = points[:,np.argmax(np.ptp(points,axis=0))]
        return np.array([v.argmin(),v.argmax()])
    return ConvexHull(points).vertices


def certify(points,target,idx,weight):
    """Original-vertex barycentric witness plus the projection variational inequality."""
    require(len(weight)==len(idx)==3 and np.min(weight)>=-TOL and
            abs(weight.sum()-1.)<TOL and min(idx)>=0 and max(idx)<len(points),'Simplex')
    p = weight@points[idx]
    require(float(((points-p)@(target-p)).max())<=TOL,'An improving feasible vertex exists')
    return p


def projection(points,target,hull):
    """Find a containing triangle, otherwise the closest point on an edge."""
    y = points[hull]
    if len(hull)>2:
        a,b,v = y[1:-1]-y[0],y[2:]-y[0],target-y[0]
        det = cross(a,b)
        require(np.min(det)>0.,'Nondegenerate triangle fan')
        w,u = cross(v,b)/det,cross(a,v)/det
        k = np.flatnonzero(np.minimum.reduce([w,u,1.-w-u])>=-1.e-13)
        if len(k):
            j = int(k[0])
            pos = hull[[0,j+1,j+2]]
            mix = np.maximum(np.array([1.-w[j]-u[j],w[j],u[j]]),0.)
            mix /= mix.sum()
            return certify(points,target,pos,mix),pos,mix
    along = np.roll(y,-1,axis=0)-y
    norm = np.sum(along**2,axis=1)
    a = np.divide(((target-y)*along).sum(1),norm,out=np.zeros_like(norm),where=norm>0.).clip(0.,1.)
    edge = y+a[:,None]*along
    k = int(np.argmin(((edge-target)**2).sum(1)))
    pos = hull[[k,(k+1)%len(hull),k]]
    mix = np.array([1.-a[k],a[k],0.])
    return certify(points,target,pos,mix),pos,mix


def geometry(points,targets):
    hull = vertices(points)
    checks = [projection(points,r,hull) for r in targets]
    hit,idx,coeff = (np.array(a) for a in zip(*checks,strict=True))
    distances = np.sum((points[None]-targets[:,None])**2,axis=2)
    best = distances.argmin(1)
    box = np.maximum(points.min(0)-targets,0.)+np.maximum(targets-points.max(0),0.)
    d = np.linalg.norm(hit-targets,axis=1)
    near = np.linalg.norm(points[best]-targets,axis=1)
    require(np.all(np.linalg.norm(box,axis=1)<=d+TOL) and np.all(d<=near+TOL),
            'Independent coordinates, hull, actual parent')
    return dict(hull=hit,idx=idx,coeff=coeff,nearest=points[best],best=best,box=box,
                d=d,near=near,distances=distances)


def reconstruct(geo,parents,signals,targets,j,ref,quote):
    """Fixed #437 bandwidths, recomputed only from the two relevant parent columns."""
    a = geo['distances']
    density = np.exp(-.5*a)
    w = density/density.sum(1,keepdims=True)
    require(w.min()>0.,'Positive weight on every parent')
    estimate = w@parents
    effective = 1./(w*w).sum(1)
    method = 'physical_both' if j else 'both'
    y,n = q.infer(signals,targets[:,0]*WIDTH[0],targets[:,1]*WIDTH[1],method,WIDTH)
    q.same(estimate*WIDTH,y[:,[j,2]])
    q.same(effective,n)
    k = P['quotes'].index(quote)
    official = ref['alternatives'][method][k-1] if k else ref['scores'][method]['early']
    q.same([effective.min(),effective.mean()],[official['ess_min'],official['ess_avg']])
    geo.update(uniform=np.broadcast_to(parents.mean(0),estimate.shape),kernel=estimate,ess=effective)
    for name in ('kernel','uniform'):
        require(np.all(geo['d']<=np.linalg.norm(geo[name]-targets,axis=1)+TOL),'Support bound')


def summarize(geo,targets,mask):
    marg = geo['box'][mask]>TOL
    outside = geo['d'][mask]>TOL
    rect = marg.any(axis=1)
    require(np.all(outside|~rect),'Box implication')
    counts = [marg[:,0],marg[:,1],rect,outside,outside&~rect,
              geo['d'][mask]>1.+TOL,geo['near'][mask]>1.+TOL]
    result = dict(n=int(mask.sum()),**{k:int(w.sum()) for k,w in zip(COUNT,counts,strict=True)})
    for k in MEASURES:
        if k not in geo:
            continue
        error = geo[k][mask]-targets[mask]
        result[k] = dict(distance=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
                         log_rmse=np.sqrt(np.mean((error*WIDTH)**2,axis=0)).tolist())
    if 'ess' in geo:
        result['ess'] = float(geo['ess'][mask].mean())
    return result


def details(case,method,quote,dates,targets,g):
    for i,day in enumerate(dates):
        entry = dict(case=case,method=method,quote=quote,month=day['month'],issue=day['issue'],
                     prior_day=day['prior_day'],quote_day=day['quote_day'],
                     observed_plan=day['g'],observed_lag=day[quote],nearest_parent=g['best'][i],
                     outside=int(g['d'][i]>TOL),box_out=int(max(g['box'][i])>TOL),
                     ess=None if case==POOL else g['ess'][i])
        for j in range(3):
            entry['vertex'+str(j)],entry['weight'+str(j)] = g['idx'][i,j],g['coeff'][i,j]
        for key in MEASURES:
            vals = [None]*3
            if key in g:
                vals = [*(g[key][i]*WIDTH),float(np.linalg.norm(g[key][i]-targets[i]))]
            for col,val in zip(('plan','lag','distance'),vals,strict=True):
                entry[key+'_'+col] = val
        yield entry


def groups():
    return product(P['maps'],P['quotes'],[*P['cases'],POOL])


def run(study,version):
    src = q.inner.validate(read(q.inner.OUT))
    audit = q.validate(read(q.OUT))
    folder = study/'实据校核_20261225'/('内生排产'+version)
    require(src==read(folder/'audit.json') and list(src['layers'])==P['cases'] and
            q.P['sensitivity'][0]==P['widths'] and len(q.QUOTES)==4 and
            P['quotes']==['_'.join(pair) for pair in q.QUOTES],'Registered signal parents and scale')
    dates,masks = market(study,version)
    raw = {}
    for name in P['cases']:
        mode,depth,j = name[:-4].split('_')
        raw[name] = q.inner.load(folder,src,mode,int(depth),int(j))
    results,private = [],[]
    for method,quote,case in groups():
        j = q.inner.FIELDS.index(method)
        y = np.array([[r['g'],r[quote]] for r in dates])/WIDTH
        z = raw[case] if case!=POOL else np.concatenate(list(raw.values()))
        p = z[:,[j,2]]/WIDTH
        g = geometry(p,y)
        if case!=POOL:
            reconstruct(g,p,z,y,j,audit['cases'][case],quote)
        private.extend(details(case,method,quote,dates,y,g))
        results.append(dict(method=method,quote=quote,case=case,parents=len(z),
                            windows={k:summarize(g,y,mask) for k,mask in masks.items()}))
    return dict(sha256_lf=fingerprints(FILES),panels=results),private


def validate(r):
    check_hashes(r,FILES)
    require(set(r)=={'sha256_lf','local_sha256','panels'} and
            set(r['local_sha256'])=={'coordinates.csv'},'Aggregates only')
    upstream = q.inner.validate(read(q.inner.OUT))
    n = {name:values['statistics']['n'] for name,values in upstream['layers'].items()}
    require(list(n)==P['cases'] and P['maps']==q.inner.FIELDS[:2] and
            q.inner.FIELDS[2]=='lag_basis','Input order')
    n[POOL] = sum(n.values())
    keys = list(groups())
    require([(v['method'],v['quote'],v['case']) for v in r['panels']]==keys,'Full grid')
    records = dict(zip(keys,r['panels'],strict=True))
    for (name,quote,tag),item in records.items():
        pooled = tag==POOL
        panels = item['windows']
        expected = set(COUNT)|{'n','hull','nearest'}
        if not pooled:
            expected.update(('kernel','uniform','ess'))
        require(item['parents']==n[tag] and list(panels)==list(P['windows']) and
                set(item)=={'method','quote','case','parents','windows'},'Case and populations')
        for w,a in panels.items():
            k = P['windows'][w]
            require(a['n']==k and set(a)==expected and all(isinstance(a[c],int) and 0<=a[c]<=k for c in COUNT)
                    and max(a['plan_only_test'],a['basis_only_test'])<=a['box_out']
                    <=a['plan_only_test']+a['basis_only_test'] and
                    a['box_out']+a['joint_extra']==a['outside'] and
                    a['outside_one']<=min(a['outside'],a['nearest_over_one']),
                    'Nested containment')
            for key in MEASURES:
                if key not in a:
                    continue
                v = a[key]
                rmse = np.asarray(v['log_rmse'])
                require(set(v)=={'distance','log_rmse'} and rmse.shape==(2,) and
                        np.isfinite(rmse).all() and min(rmse)>=0. and
                        0.<=a['hull']['distance']<=v['distance']+TOL,'Projection optimum')
                q.same(np.linalg.norm(rmse/WIDTH),v['distance'])
                if w=='early':
                    parts = [panels[t] for t in ('initial','extension')]
                    q.same(k*rmse**2,sum(b['n']*np.square(b[key]['log_rmse']) for b in parts))
            if w=='early':
                require(all(a[c]==panels['initial'][c]+panels['extension'][c] for c in COUNT),
                        'All counted outcomes')
            require(a['plan_only_test']==records[name,P['quotes'][0],tag]['windows'][w]['plan_only_test']
                    and a['basis_only_test']==records[P['maps'][0],quote,tag]['windows'][w]['basis_only_test'],
                    'Marginal consistency')
            if not pooled:
                outer = records[name,quote,POOL]['windows'][w]
                require(1.-TOL<=a['ess']<=n[tag]+TOL and
                        all(outer[c]<=a[c] for c in COUNT if c!='joint_extra') and
                        all(outer[j]['distance']<=a[j]['distance']+TOL for j in ('hull','nearest')),
                        'Effective count and relaxed bound')
    return r


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'No private files in Git')
    obj,table = run(args.study,args.version)
    report = finish(private_directory(args.dest),obj,{'coordinates.csv':table})
    validate(report)
    if args.public:
        write_json(OUT,report)
