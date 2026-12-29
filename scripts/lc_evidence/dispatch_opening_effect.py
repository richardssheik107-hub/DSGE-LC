"""#779. Fixed-face, inherited-state sensitivity to delayed announcements."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import (dispatch_intent_clock as clock, dispatch_local_release as local,
               dispatch_opening_rows as source, dispatch_quote_pairs as strip)
from .record import ROOT, read, write_json, digest, fingerprints, require


REG = ROOT/'references/lc_evidence_dispatch_opening_effect_20261229.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_opening_effect_20261229.json'
FILES = list(dict.fromkeys([*local.FILES,local.PUBLIC,*clock.FILES,*source.FILES,source.PUBLIC,
                            *strip.FILES,REG,Path(__file__).resolve()]))
DAYS = source.DAYS
canonical = local.s.canonical
PILOT = ('2024-10','2025-05','2026-03')
BOX = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
EPS = 1.e-10


def signature():
    spec = read(REG)
    require(spec['id']==779 and spec['tol']==1.e-8 and spec['market']==.01 and
            spec['ambiguity']==EPS and DAYS==tuple(local.s.DAYS)==tuple(strip.DATES)
            and PILOT==source.PILOT,'Frozen original score, timing and pilot')
    return canonical(fingerprints(FILES))


def clip(vertices,i,h,direction):
    """Intersect the convex polygon in outcome space with one closed half-space."""
    result = []
    for index,b in enumerate(vertices):
        a = vertices[index-1]
        s,t = direction*(a[i]-h),direction*(b[i]-h)
        if s*t<0:
            result.append(tuple((s*y-t*x)/(s-t) for x,y in zip(a,b,strict=True)))
        if t>=0:
            result.append(b)
    return list(dict.fromkeys(result))


def common(pred,truth):
    """Exact rational clipping of the rounded affine vertices, including zero growth."""
    require(pred.shape in ((2,5),(4,5)) and truth.shape==(4,) and np.isfinite(pred).all()
            and np.isfinite(truth).all(),'A segment or rectangle with four log tests')
    y = tuple(map(Fraction.from_float,truth))
    points = [tuple(map(Fraction.from_float,v[:4])) for v in pred]
    def run(close):
        region = points
        for i,a in enumerate(y):
            if close:
                region = clip(region,i,a-Fraction(1,100),1)
                region = clip(region,i,a+Fraction(1,100),-1)
            if a>=0:
                region = clip(region,i,0,1)
            if a<=0:
                region = clip(region,i,0,-1)
        # A convex combination of all vertices is strict on every open
        # face unless the whole intersection lies on one excluded face.
        return bool(region and all(a==0 or any(a*r[i]>0 for r in region)
                                   for i,a in enumerate(y)))
    return run(False),run(True)


def covariance(x,y):
    return float((x-x.mean())@(y-y.mean())/len(x)*10000.)


def bound(x,y,p):
    """Sharp linear ranges over independent monthly choices of common vertices."""
    require(x.ndim==y.ndim==1 and p.ndim==2 and p.shape[0]==len(x)==len(y)
            and len(x)>1 and np.isfinite(p).all(),'Month-wise price support')
    weights = (x-x.mean())*(1.e4/len(x))
    products = weights[:,None]*(y[:,None]-p)
    out = [float(f(products,axis=1).sum()) for f in (np.min,np.max)]
    index = np.arange(len(x))
    direct = [covariance(x,y-p[index,f(products,axis=1)]) for f in (np.argmin,np.argmax)]
    require(np.allclose(out,direct,atol=EPS,rtol=0.),'Attained covariance endpoints')
    return out


def movement(vertices,mean):
    change = abs(vertices[:,:,:4]-mean[:,None,:4]).max(axis=1)
    flips = (np.sign(vertices[:,:,:4])!=np.sign(mean[:,None,:4])).any(axis=1)
    return change,flips


def arm(v,y,b):
    signs = np.sign(v[:,:4])==np.sign(y)
    return dict(cov=covariance(b,y[:,0]-v[:,0]),direction=signs.sum(0).tolist(),
                joint=int(signs.all(1).sum()),
                close=int((signs & (abs(v[:,:4]-y)<=.01)).all(1).sum()),
                rmse=(np.sqrt(np.square(v[:,:4]-y).mean(0))*100.).tolist())


def assess(data,delta,slope,timing):
    y = data['actual']
    b = data['w'][:,0]
    mean = np.column_stack((data['mean'],data['model_plan']))
    require(tuple(delta)==tuple(data['dates'])==DAYS and slope.shape==(22,5,2)
            and np.isfinite(slope).all(),'Exactly two inherited directions in every month')
    dvd = {name:np.asarray([delta[d][name] for d in DAYS]) for name in
           ('joint','quote','plan','radius','low','high')}
    r = dvd['radius']
    require(np.all(r>0.) and all(q.shape==(22,2) and np.all(np.abs(q)<=r+EPS)
            for q in dvd.values()),'Original one-innovation bounds')
    def move(u):
        return mean[:,None,:]+np.einsum('nfc,nvc->nvf',slope,u-dvd['joint'][:,None,:])
    arms = dict(D=mean,quote=move(dvd['quote'][:,None,:])[:,0],
                plan=move(dvd['plan'][:,None,:])[:,0],initial=move(np.zeros((22,1,2)))[:,0])
    support = dict(segment=move(np.stack([dvd['low'],dvd['high']],axis=1)),
                   box=move(r[:,None,:]*BOX))
    for name,vertices in support.items():
        for selected in (('quote',) if name=='segment' else arms):
            require(np.all(arms[selected]>=vertices.min(1)-EPS) and
                    np.all(arms[selected]<=vertices.max(1)+EPS),'Arm inside inherited range')
    common_hits = {n:np.array([common(z,g) for z,g in zip(p,y,strict=True)])
                   for n,p in support.items()}
    require((common_hits['segment']<=common_hits['box']).all(),'Nested feasible supports')
    groups = {}
    for group,mask in zip(('all','early','joint'),(np.ones(22,dtype=bool),timing['early'],timing['joint'])):
        out = {name:arm(v[mask],y[mask],b[mask]) for name,v in arms.items()}
        for name,p in support.items():
            signs,close = common_hits[name][mask].sum(0)
            out[name] = dict(cov=bound(b[mask],y[mask,0],p[mask,:,0]),
                             joint=int(signs),close=int(close))
        groups[group]=out
    cases = np.array([DAYS.index(d) for d in PILOT])
    size,turn = movement(support['segment'][cases],mean[cases])
    strict,unique = movement(arms['quote'][cases,None,:],mean[cases])
    trigger = dict(any_segment=bool(np.any(size>=.01) or turn.any()),
                   representative=bool(np.any(strict>=.01) or unique.any()),
                   sign_columns=turn.sum(0).tolist(),large_columns=(size>=.01).sum(0).tolist())
    # Store inherited proposals under separate keys from their outcome vectors.
    details = dict(**arms,**support,truth=y,basis=b,derivatives=slope,
                   **{'input_'+name:v for name,v in dvd.items()})
    return groups,trigger,details


def overlap(study,edition,data):
    rows = strip._signed(study/'实据校核_20261225'/('曲线'+edition)/'strip.csv',strip.CURVE)
    by = {(r['month'],int(r['rank'])):r for r in rows}
    require(len(rows)==len(by),'Unique month and date ranks')
    base,wind,_ = strip.load(study/'交付与存量_20261226',edition)
    require(np.allclose(base,data['actual'],atol=1e-11,rtol=0.),'Same frozen physical targets')
    values = []
    for day in DAYS:
        a = strip._previous(day)
        a9,a10,finish = by[a,9],by[a,10],by[day,10]
        require(a9['day']<a10['day']<finish['day'] and a9['code1']==a10['code1']==finish['code0']
                and a10['code2']==finish['code1'],'Same maturity on prior quote days')
        def ratio(row,s,t):
            return np.log(strip._positive(row,s)/strip._positive(row,t))
        values.append([ratio(a10,'close1','spot'),ratio(a10,'close1','wind'),
                       ratio(a9,'close1','spot'),ratio(a10,'close2','close1'),
                       *(float(q[k] or 0)>0. for q,k in ((a10,'vol1'),(a9,'vol1'),(a10,'vol2')))])
    array = np.asarray(values)
    require(np.allclose(array[:,0],data['w'][:,0],atol=1.e-11,rtol=0.),'Tenth day basis')
    x = ('original','alternate','prior_ninth','deferred_minus_near')
    y = ('original','alternate')
    out = {name:{target:covariance(u,v[:,0]-data['mean'][:,0]) for target,v in zip(y,(base,wind))}
           for name,u in zip(x,array[:,:4].T)}
    return dict(cov=out,absent_or_zero_volume=(array[:,4:]==0).sum(0).tolist()),array


def verify(body):
    require(body['id']==779 and signature()==body['source'] and
            len(bytes.fromhex(body['private']))==32,'Portable information sensitivity')
    for (name,count) in (('all',22),('early',8),('joint',6)):
        r = body['groups'][name]
        for item in ('D','plan','quote','initial','segment','box'):
            require(0<=r[item]['close']<=r[item]['joint']<=count,'Joint sign and fit counts')
        lo,hi = r['segment']['cov']
        a,z = r['box']['cov']
        require(a-EPS<=lo<=r['quote']['cov']+EPS and r['quote']['cov']<=hi+EPS<=z+2*EPS
                and all(a-EPS<=r[k]['cov']<=z+EPS for k in ('D','plan','initial')),
                'Centrally projected and simultaneous bounds')
    require(abs(body['overlap']['cov']['original']['original']-body['groups']['all']['D']['cov'])<EPS,
            'Original previous-month price signal')
    p = body['pilot']
    require((sum(p['large_columns']+p['sign_columns'])>0)==p['any_segment'] and
            (not p['representative'] or p['any_segment']),'Pilot trigger')
    return dict(pilot=p,box=body['groups']['all']['box'])


def run(lab,edition,publish):
    study = lab.parent.parent
    path = lab/'effect779'
    require(edition in ('A','B') and (not publish or edition=='B') and
            path.resolve()==path and not path.is_relative_to(ROOT),'Local archive only')
    code = signature()
    source.verify(read(source.PUBLIC))
    local.verify(read(local.PUBLIC))
    rows = local.signed(lab)
    require(len(rows)==176 and all(v['passed'] for v in rows.values()),'All opening sensitivities')
    data = local.forecast.load(study,edition)
    groups,trigger,details = assess(data,source.proposals(study,edition),local.matrix(rows,0,'opening'),
                                    clock.observed(study/'交付与存量_20261226'))
    pair,details['checks'] = overlap(study,edition,data)
    path.mkdir(exist_ok=True)
    file = path/f'panel{edition}.npz'
    if not file.exists():
        with file.open('xb') as f:
            np.savez(f,**details)
    with np.load(file,allow_pickle=False) as f:
        require(set(f.files)==set(details) and all(np.array_equal(v,f[k]) for k,v in details.items()),
                'Same exact private arrays')
    result = dict(id=779,source=code,groups=groups,pilot=trigger,overlap=pair,private=digest(file))
    require(code==signature(),'Stable program')
    print(verify(result))
    receipt = path/f'summary{edition}.json'
    if not receipt.exists():
        write_json(receipt,result)
    require(read(receipt)==result and (edition!='B' or read(path/'summaryA.json')==result),
            'Both original editions must agree')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if publish:
        require(read(PUBLIC)==result,'Published summary')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda path:Path(path).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    options = p.parse_args()
    if options.lab is None:
        require(not options.edition and not options.publish,'Portable verification')
        print(verify(read(PUBLIC)))
    else:
        run(**vars(options))
