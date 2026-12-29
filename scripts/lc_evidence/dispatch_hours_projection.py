"""#914. Joint local support of the observed parent curve and its exits.

The absolute opening is one vector per hypothetical history. Infeasibility is
certified by one inequality or a nonnegative linear combination on the cube.
A successful projection is not an equilibrium or a fitted state.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import dispatch_hours_marks as m, dispatch_hours_strip as d
from . import dispatch_industry_reach as reach
from .record import ROOT, VERIFY, read, digest, fingerprints, require

REG = ROOT/'references/lc_evidence_dispatch_hours_projection_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*m.FILES,m.PUBLIC,*d.FILES,d.PUBLIC,*reach.FILES,reach.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_hours_projection.py']))
FAMILIES = dict(past=[0,1],demand=[0,1,2],cost=[0,1,3],both=[0,1,2,3])
SUBSETS = dict(parent=[0,1,2],legs=[0,1,2,7,8],physical=[0,1,2,4,5],
               original=[0,1,2,3,4,5,6],four=[3,4,5,6],six=[3,4,5,6,7,8],all=list(range(9)))
FIELDS = [10,11,12,0,1,2,3,8,9]
PROFILES = [4,1,2,8,9]
NUM = 1.e-8


def signature():
    require(read(REG)['id']==914 and read(REG)['families']==FAMILIES,'Registered families')
    return m.canonical(fingerprints(FILES))


def linear(c,a,b,bounds):
    r = linprog(c,A_ub=a,b_ub=b,bounds=bounds,method='highs-ds',
                options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    require(r.success and np.isfinite(r.x).all() and (a@r.x-b).max()<=NUM,
            'Certified bounded program')
    return r


def lower(c,a,b,w):
    """Any w >= 0 gives min c.x >= -w.b - ||c+A.T w||_1 on [-1,1]."""
    require(np.all(w>=0.) and np.isfinite(w).all(),'Nonnegative dual multipliers')
    return float(-w@b-np.abs(c+a.T@w).sum())


def margin(a,b):
    """Certify existence by a witness or exclusion by strict separation."""
    require(np.isfinite(a).all() and np.isfinite(b).all() and a.shape[0]==len(b)>0,
            'Signed nonempty inequalities')
    direct = float(np.max(-b-np.abs(a).sum(1)))
    if direct>NUM:
        return False,'row',direct
    if min(b)>=0.:
        return True,'origin',0.
    c = np.zeros(a.shape[1])
    r = linear(np.r_[c,1.],np.column_stack((a,-np.ones(len(b)))),b,
               [(-1.,1.)]*len(c)+[(None,None)])
    u = r.x[:-1]
    require(np.abs(u).max()<=1.+NUM,'Box witness')
    w = np.maximum(-r.ineqlin.marginals,0.)
    require(w.sum()>0.,'Active dual witness')
    lo = lower(c,a,b,w/w.sum())
    hi = float((a@u-b).max())
    require(-NUM<=hi-lo<=NUM,'Separate dual and primal bounds on the minimum violation')
    if lo>NUM:
        return False,'mixed',lo
    require(hi<=NUM,'Indeterminate separation')
    return True,'point',max(0.,hi)


def extent(c,a,b):
    values = []
    for target in (c,-c):
        r = linear(target,a,b,(-1.,1.))
        lo = lower(target,a,b,np.maximum(-r.ineqlin.marginals,0.))
        require(np.abs(r.x).max()<=1.+NUM and -NUM<=r.fun-lo<=NUM,'Projection duality')
        values.append(lo)
    return [values[0],-values[1]]


def ranges(actual,prior):
    lo,hi = m.box(actual[:4])
    return (np.r_[prior-.01,lo,actual[4:]-.01],
            np.r_[prior+.01,hi,actual[4:]+.01])


def rows(origin,g,bands):
    low,high = bands
    return np.vstack((g,-g)),np.r_[high-origin,origin-low]


def normalized(center,radius,f,jac,axes):
    require(max(np.abs(center/radius))<=1.+1.e-12,'Original two-dimensional cube')
    return f-(center/radius)@jac[:2],jac[axes].T


def mean_info(origin,g,prior):
    a,b = rows(origin[10:13],g[10:13],(prior-.01,prior+.01))
    ok,proof,eps = margin(a,b)
    sing = np.linalg.svd(g[10:13],compute_uv=False)
    result = dict(ok=ok,kind=proof,gap=eps,sv=sing.tolist(),n=g.shape[1])
    if ok:
        result['bounds'] = [extent(c,a,b) for c in np.eye(g.shape[1])]
        result['spans'] = [(origin[i]+np.array(extent(g[i],a,b))).tolist() for i in PROFILES]
    return result


def evaluate(center,radius,f,jac,axes,prior,actual):
    start,g = normalized(center,radius,f.mean(0),jac.mean(1),axes)
    mean = mean_info(start,g,prior)
    tests = {k:[] for k in SUBSETS}
    lo,hi = ranges(actual,prior)
    for i,line in enumerate(f):
        start,g = normalized(center,radius,line,jac[:,i],axes)
        a,b = rows(start[FIELDS],g[FIELDS],(lo,hi))
        for k,idx in SUBSETS.items():
            sel = idx+[j+9 for j in idx]
            tests[k].append(margin(a[sel],b[sel]))
    masks = {k:np.asarray([r[0] for r in cases]) for k,cases in tests.items()}
    for a,b in [('parent','legs'),('parent','physical'),('physical','original'),('original','all'),
                ('legs','all'),('six','all'),('four','six'),('four','original')]:
        require(np.all(masks[a]>=masks[b]),'Same address in nested sets')
    return dict(mean=mean,tests=tests)


def archive(lab,edition):
    market,obs,_ = m.archive(lab,edition)
    base,_ = m.original(lab,edition,market)
    prior = read(m.roll.env.k.private(lab)/f'roll_news{edition}.json')
    clocks = d.history.clocks(lab.parent.parent)
    root = d.folder(lab)
    code = d.signature()
    result = {}
    for day in d.s.DAYS:
        cases = [read(root/f'lane{k}'/day/(edition+'.json')) for k in range(8)]
        h = cases[0]['opening']
        require(all(a['day']==day and a['k']==k and a['opening']==h and a['code']==code
                    for k,a in enumerate(cases)),'Common opening across signs')
        f = np.vstack([a['obs'] for a in cases])
        jac = np.concatenate([a['jac'] for a in cases],axis=1)
        _,(a0,s0),reference = base[day]
        m.same(f[:,[0,1,2,3,8,9]],reference,'Six realized columns')
        m.same(f[:,11],a0,'Relative H')
        m.same(f[:,12],a0+s0,'Relative J')
        info = clocks[day]
        available = info['opening_at_root']=='early' and not info['prior_after_root']
        daily = {}
        for mark in m.MARKS:
            actual,(level,slope) = obs[day][mark]
            prev = m.roll.clock.strip.src.src.shift(day,-1)
            carry = prior['10_'+mark]['pairs'][prev]['carry']
            terms = np.array([level-carry,level,level+slope])
            daily[mark] = {
                name:evaluate(np.array(h['joint']),np.array(h['radius']),f,jac,axes,terms,actual)
                for name,axes in FAMILIES.items()}
            for left,right in [('past','demand'),('past','cost'),('cost','both'),('demand','both')]:
                x,y = daily[mark][left],daily[mark][right]
                require(x['mean']['ok']<=y['mean']['ok'] and all(
                    u[0]<=v[0] for key in SUBSETS for u,v in zip(x['tests'][key],y['tests'][key],strict=True)),
                    'Extra columns cannot remove feasible witnesses')
        common = jac[:,:,8:10].mean(2)
        bias = np.divide(h['joint'],h['radius'])@common[:2]
        shift = np.abs(common).sum(0)+np.abs(bias)
        result[day] = dict(available=available,book=daily,max_shift=float(shift.max()),
                           peaks=np.abs(jac).max(1).tolist(),
                           averages=jac.mean(1).tolist())
    return result


def summary(series,days):
    out = {}
    for mark in m.MARKS:
        results = {}
        for group in FAMILIES:
            x = [series[day]['book'][mark][group] for day in days]
            rows_ok = [r['mean'] for r in x if r['mean']['ok']]
            item = dict(curves=len(rows_ok))
            item['support'] = {}
            for k in SUBSETS:
                masks = [[a[0] for a in r['tests'][k]] for r in x]
                item['support'][k] = [sum(map(any,masks)),sum(map(sum,masks))]
            if rows_ok:
                for key in ('bounds','spans'):
                    widths = np.diff(np.asarray([r[key] for r in rows_ok]),axis=-1)[:,:,0]
                    item[key] = np.median(widths,axis=0).tolist()
                    item[key+'_over'] = (widths>(1. if key=='bounds' else .02)).sum(0).tolist()
            results[group] = item
        out[mark] = results
    return out


def aggregate(series,seal):
    clean = [day for day,r in series.items() if r['available']]
    require(clean==['2026-01','2026-02','2026-04','2026-05','2026-06'],'Strict information subset')
    windows = dict(full=d.s.DAYS,previous=[day for day in d.s.DAYS if day!='2026-03'],
                   early=clean,march=['2025-03','2026-03'],pilot=list(m.TARGETS.values()))
    ranks = {}
    for name in FAMILIES:
        a = np.array([z['book']['close'][name]['mean']['sv'] for z in series.values()])
        ranks[name] = dict(minimum=a.min(0).tolist(),median=np.median(a,axis=0).tolist(),
                           maximum=a.max(0).tolist(),above_band=(a>.01).sum(0).tolist())
    rows = [r for z in series.values() for b in z['book'].values() for f in b.values()
            for tests in f['tests'].values() for r in tests]
    empty = [r[2] for r in rows if not r[0]]
    positive = [r[2] for r in rows if r[0]]
    require(len(rows)==1856*2*len(FAMILIES)*len(SUBSETS),'Every address and nested set')
    original = read(reach.PUBLIC)
    reach.verify(original)
    base = original['windows']['all_22']['common']['upper']
    change = max(row['max_shift'] for row in series.values())
    rms = float(np.sqrt(np.mean([row['max_shift']**2 for row in series.values()])))
    return dict(source=signature(),private=seal,checks=len(rows),
                common=dict(base=base,maximum=change,rms=rms,upper=base+rms),
                verified=max(positive),separation=min(empty),
                certificates={key:sum(r[1]==key for r in rows) for key in ('row','mixed','origin','point')},
                max_response=np.max([z['peaks'] for z in series.values()],axis=0).tolist(),ranks=ranks,
                groups={k:summary(series,days) for k,days in windows.items()})


def verify(a):
    h = a['common']
    require(0<=h['rms']<=h['maximum'] and h['base']==read(reach.PUBLIC)['windows']['all_22']['common']['upper']
            and h['upper']==h['base']+h['rms'],'Triangle bound')
    require(a['source']==signature() and len(a['private'])==64 and
            a['checks']==sum(a['certificates'].values())==103936 and
            0<=a['verified']<=NUM<a['separation'] and np.shape(a['max_response'])==(4,16),
            'Complete projected support')
    for window,count in zip(('full','previous','early','march','pilot'),(22,21,5,2,2),strict=True):
        for mark in m.MARKS:
            for name in FAMILIES:
                data = a['groups'][window][mark][name]
                require(0<=data['curves']<=count and set(data['support'])==set(SUBSETS)
                        and all(0<=r<=count and r<=z<=1856 for r,z in data['support'].values()),
                        'Nonempty coverage within window bounds')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.lab:
        d.verify(read(d.PUBLIC))
        root = d.folder(a.lab).parent/'识别外界_七组'
        root.mkdir(parents=True,exist_ok=True)
        if a.edition:
            details = archive(a.lab,a.edition)
            path = root/(a.edition+'.json')
            m.seal(path,dict(source=signature(),parent=read(d.PUBLIC)['private'],details=details))
            print(a.edition,digest(path))
            return
        rows = [read(root/(key+'.json')) for key in 'AB']
        require(rows[0]==rows[1] and rows[0]['source']==signature()
                and rows[0]['parent']==read(d.PUBLIC)['private'],'Same private bounds and signed data')
        z = aggregate(rows[0]['details'],digest(root/'A.json'))
    else:
        z = read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'Only a complete fresh projection')
        m.seal(PUBLIC,z)
    require(read(PUBLIC)==z,'Published support')
    print(z['checks'],z['verified'],z['separation'])


if __name__=='__main__':
    main()
