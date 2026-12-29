"""#869. Derivatives of realized dispersion with shared calendar innovations."""
from pathlib import Path
import argparse

import numpy as np
from . import dispatch_industry_curve_tangent as t
from .record import ROOT, VERIFY, read, digest, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_screen_curve_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*t.FILES,t.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_screen_curve.py']))
COLS = (*t.OBS[:-2],'common','shape')
C = t.price
MARKS = ('pinned','fixed','total','anchored')
EPS = 1.e-10


def signature():
    require(read(REG)['id']==869 and t.STEPS==(.001,.0005),'Signed diagnostics')
    return t.basis.canonical(fingerprints(FILES))


def transform(matrix):
    a,b = matrix[...,-2],matrix[...,-1]
    return np.concatenate([matrix[...,:-2],np.stack([.5*(a+b),b-a],axis=-1)],axis=-1)


def exposure(values,directions,dates):
    """Return population covariance of X with each direction (dates, native rows, axis, moment).

    Evaluate the two terms E[mean(X dX)] and E[mean(X) mean(dX)].
    For the second include the diagonal and both overlap directions once per date pair.
    """
    n = len(values)
    require(len(directions)==n==len(dates) and n>=2 and all(a<b for a,b in zip(dates,dates[1:])),
            'Matching ordered monthly windows')
    q,m = directions[0].shape[1:]
    require(all(x.shape in ((64,m),(512,m)) and z.shape==(len(x),q,m) and np.isfinite(z).all()
                and np.isfinite(x).all() for x,z in zip(values,directions,strict=True)),
            'One row per unchanged native address')
    mu = np.stack([x.mean(0) for x in values])
    b = np.stack([z.mean(0) for z in directions])
    cross = np.mean((mu-mu.mean(0))[:,None,:]*(b-b.mean(0)),axis=0)
    x = [v-a for v,a in zip(values,mu,strict=True)]
    y = [v-a for v,a in zip(directions,b,strict=True)]
    for i in range(n):
        cross += (n-1)/n**2*(x[i][:,None,:]*y[i]).mean(0)
        first = dates[i]-(2 if len(x[i])==512 else 1)
        for j in range(i):
            if dates[j]<first:
                continue
            groups = 8**(dates[j]-first+1)
            # j is earlier, hence its suffix is shared with the prefix of i.
            r = x[j].reshape(-1,groups,m).mean(0)
            s = x[i].reshape(groups,-1,m).mean(1)
            a = y[j].reshape(-1,groups,q,m).mean(0)
            d = y[i].reshape(groups,-1,q,m).mean(1)
            cross -= (r[:,None,:]*d+s[:,None,:]*a).mean(0)/n**2
    return cross


def geom(rows):
    x = np.asarray(rows)
    norms = np.linalg.norm(x,axis=1)
    require(x.ndim==2 and len(x)==2 and np.min(norms)>EPS,'Non-degenerate curve responses')
    y = x/norms[:,None]
    s = np.linalg.svd(y,compute_uv=False)
    return dict(cos=float(abs(y[0]@y[1])),raw_sv=np.linalg.svd(x,compute_uv=False).tolist(),
                unit_ratio=float(s[1]/s[0]))


def data(lab,edition,stamp):
    p = t.folder(lab)
    result = {}
    risks = np.zeros(18,int)
    worst = np.zeros(18)
    for d in t.s.DAYS:
        levels,full,adj = [],{k:[] for k in MARKS},[]
        for i in range(8):
            path = p/f'lane{i}'
            source = path/(edition+'.json')
            require(digest(source)==stamp['private'][i],'Sealed tangent lane')
            file = path/d/(edition+'.json')
            require(digest(file)==read(source)['roster'][t.s.DAYS.index(d)],'Sealed target row')
            r = read(file)
            require((r['code'],r['day'],r['lane'])==(stamp['code'],d,i),'Matched base')
            z = r['result']
            levels.append(np.array(r['base']))
            for key in MARKS[:-1]:
                full[key].append(np.array(z[key]))
            adj.append(np.array(z['analytical']))
            risks += [sum(bool(a) for a in test['faces']) for test in z['audit']]
            worst = np.maximum(worst,[max(test['extrapolated']) for test in z['audit']])
        x = transform(np.concatenate(levels))
        for key in MARKS[:-1]:
            full[key] = transform(np.concatenate(full[key],axis=1)).swapaxes(0,1)
        full['anchored'] = full['total'].copy()
        full['anchored'][:,:,-2:] = transform(np.concatenate(adj,axis=1)).swapaxes(0,1)
        result[d] = x,full
    require(risks.tolist()==stamp['faces'],'Exact switches')
    return result,risks,worst


def report(raw,label):
    days = C.WINDOWS[label]
    dates = [C._calendar_date(d) for d in days]
    base = [raw[d][0] for d in days]
    pieces = {k:[raw[d][1][k] for d in days] for k in MARKS}
    var = exposure(base,[x[:,None,:] for x in base],dates)[0]
    require(var.min()>0.,'Positive variances')
    prior = read(C.PUBLIC)['model'][label]['real']['one_draw_shared']['variance']
    t.near(var[-2:],np.array([prior['common'],prior['shape']]),'Same #860 dispersion',1.e-12)
    # Independent sum of pairwise differences on the two curve coordinates.
    checks = []
    for j in range(18):
        for col in (-2,-1):
            xy = [np.column_stack((x[:,col],y[:,j,col])) for x,y in zip(base,pieces['anchored'],strict=True)]
            checks.append(C.shared.exact(xy,dates))
    slope = {k:exposure(base,v,dates)/var[None,:] for k,v in pieces.items()}
    peak = t.near(slope['anchored'][:,-2:],np.array(checks).reshape(18,2)/var[-2:],
                  'Second covariance algorithm',1.e-9)
    rms = {}
    means = {}
    for k,v in pieces.items():
        rms[k] = np.sqrt(np.mean([(x*x).mean(0) for x in v],axis=0))
        means[k] = np.sqrt(np.mean([x.mean(0)**2 for x in v],axis=0))
    shifts = []
    for j in range(9):
        samples = [a[:,2*j:2*j+2,-2:]/np.sqrt(len(a)) for a in pieces['anchored']]
        a,b = np.concatenate(samples).transpose(1,0,2)
        shifts.append(float(np.linalg.norm(a-b)/max(np.linalg.norm(b),EPS)))
    matrix = slope['anchored'][1::2,-2:].T
    return dict(n=len(days),sd=np.sqrt(var).tolist(),check=peak,
                slopes={k:x.tolist() for k,x in slope.items()},
                step=shifts,geometry=geom(matrix),geometric_no_extra=geom(matrix[:,:-1]),
                rms={k:x.tolist() for k,x in rms.items()},mean_rms={k:x.tolist() for k,x in means.items()})


def flags(windows,faces):
    out = {}
    for j,key in enumerate(t.NAMES):
        vals = np.vstack([np.array(w['slopes']['anchored'])[2*j:2*j+2,-2:] for w in windows.values()])
        a,b = vals.T
        same = bool(np.min(a)>EPS or np.max(a)<-EPS)
        distinct = bool((abs(a)>abs(b)+EPS).all())
        h = max(w['step'][j] for w in windows.values())
        clean = not any(faces[2*j:2*j+2])
        out[key] = dict(same=same,larger=distinct,stable=bool(h<=.01),unchanged=clean,
                        eligible=bool(same and distinct and h<=.01 and clean))
    return out


def compute(lab,edition):
    code = signature()
    proof = read(t.PUBLIC)
    t.verify(proof)
    x,risk,peak = data(lab,edition,proof)
    windows = {k:report(x,k) for k in C.WINDOWS}
    require(code==signature(),'Inputs unchanged')
    return dict(id=869,code=code,source=digest(t.PUBLIC),columns=list(COLS),faces=risk.tolist(),
                worst=peak.tolist(),windows=windows,flags=flags(windows,risk))


def verify(r):
    require(r['id']==869 and r['code']==signature() and r['source']==digest(t.PUBLIC)
            and r['columns']==list(COLS) and set(r['windows'])==set(C.WINDOWS)
            and r['faces']==read(t.PUBLIC)['faces'] and r['flags']==flags(r['windows'],r['faces']),
            'All windows and criteria')
    for k,w in r['windows'].items():
        require(w['n']==len(C.WINDOWS[k]) and w['check']<=1.e-9 and min(w['sd'])>0.,'Calendar and moments')
        for z in MARKS:
            a = np.array(w['rms'][z])
            b = np.array(w['mean_rms'][z])
            require(a.shape==b.shape==(18,10) and (a+EPS>=b).all() and (b>=0).all()
                    and np.isfinite(w['slopes'][z]).all(),'RMS and target slopes')
        matrix = np.array(w['slopes']['anchored'])[1::2,-2:].T
        for key,rows in [('geometry',matrix),('geometric_no_extra',matrix[:,:-1])]:
            for name,value in geom(rows).items():
                t.near(value,w[key][name],'Same local geometry',1.e-10)
    return [p for p,d in r['flags'].items() if d['eligible']]


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(not a.publish or a.lab,'Two archive reviews')
    if a.lab:
        x,y = (compute(a.lab,e) for e in 'AB')
        require(x==y,'Equal derived public summaries')
    else:
        x = read(PUBLIC)
    print(verify(x))
    if a.publish:
        t.basis.seal(PUBLIC,x)
