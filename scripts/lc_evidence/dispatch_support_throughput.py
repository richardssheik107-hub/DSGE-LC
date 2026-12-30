"""#975. Is a common activity shift consistent with both production and plant stocks?"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_support_separation as a
from .record import ROOT, VERIFY, require, fingerprints, read, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_throughput_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*a.FILES,a.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_throughput.py']))
FAMILIES = ('all','flex','wide')
GROUPS = ('full','hard','regular','unexpanded')
KINDS = ('display','alternate')
EPS = a.EPS


def signature():
    p = read(REG)
    require(p['id']==975 and p['band']==a.BAND and p['survival']==a.KEEP,'Common saturation conditions')
    return a.SEAL(fingerprints(FILES))


def halfplanes(L,U,conditions):
    """Each condition is intercept + slope * u >= 0. Intersect with the Q interval."""
    lo,hi = L.copy(),U.copy()
    ok = np.ones(L.shape,bool)
    for b,m in conditions:
        ok &= (m!=0.)|(b>=-EPS)
        root = np.divide(-b,m,out=np.zeros_like(L),where=m!=0.)
        lo = np.where(m>0.,np.maximum(lo,root),lo)
        hi = np.where(m<0.,np.minimum(hi,root),hi)
    return ok&(lo<=hi+EPS)


def by_split(v,lo,hi,case):
    """Independent check in u=Q*/Q on the regimes below and above one."""
    q,s,r,x,f = v.T
    gate = x+f
    l,h = lo[0]/q,hi[0]/q
    floor,ceiling = r*(a.KEEP-hi[1]),r*(a.KEEP-lo[1])
    ok = np.zeros(len(q),dtype=bool)
    zero = np.zeros_like(q)
    for up in (False,True):
        L,U = (np.maximum(l,1.),h) if up else (l,np.minimum(h,1.))
        if case=='wide':
            gl,gh = ((gate,zero),(zero,gate)) if up else ((zero,gate),(gate,zero))
        else:
            gl = gh = (zero,gate) if case=='all' else (x,f)
        ok |= halfplanes(L,U,[(gh[0]-floor,gh[1]-q),(ceiling-gl[0],q-gl[1])])
    return ok


def outside(v,lo,hi,case):
    """Gate minus output lies in the image of a connected domain."""
    q,s,r,x,f = v.T
    gate = x+f
    end = np.array([lo[0],hi[0]])[:,None]
    prop = (gate/q-1.)*end
    if case=='wide':
        available = np.vstack((prop,gate-end))
    elif case=='flex':
        available = x+(f/q-1.)*end
    else:
        require(case=='all','Supported family')
        available = prop
    gap = a.movement(r*(a.KEEP-hi[1])-available.max(0),
                     r*(a.KEEP-lo[1])-available.min(0))
    valid = ((r*(a.KEEP-hi[1])<=available.max(0)+EPS)
             &(r*(a.KEEP-lo[1])>=available.min(0)-EPS))
    require(np.array_equal(valid,by_split(v,lo,hi,case))
            and bool(valid.any())==(gap['side']=='flat'),'Independent split and endpoint geometry')
    return gap


def check(m,lo,hi):
    q,s,r,x,f = m.T
    fr = s/r
    conditions = {k:outside(m,lo,hi,k) for k in FAMILIES}
    require(conditions['wide']['bound']<=min(conditions[k]['bound'] for k in FAMILIES[:2])+EPS,
            'The wider set includes both rules')
    certified = bool((hi[1]<a.KEEP-EPS and (fr>a.KEEP+EPS).all())
                     or (lo[1]>a.KEEP+EPS and (fr<a.KEEP-EPS).all()))
    require(not certified or conditions['all']['side']!='flat','Positive-scale stock sign obstruction')
    dq = a.movement(lo[0]-q,hi[0]-q)
    return dict(supply=dq,crosses=bool(lo[1]<=a.KEEP<=hi[1]),opposite=certified,**conditions)


def aggregate(rows):
    res = dict(n=len(rows),opposite=sum(v['opposite'] for v in rows),
               crosses=sum(v['crosses'] for v in rows))
    for k in FAMILIES:
        sides = {s:sum(row[k]['side']==s for row in rows) for s in ('flat','up','down','disjoint')}
        nonzero = [row[k]['bound'] for row in rows if row[k]['side']!='flat']
        res[k] = dict(sides=sides,median=float(np.median(nonzero)) if nonzero else None)
    return res


def compute_one(lab,ed):
    parent = read(a.PUBLIC)
    a.verify(parent)
    old = read(lab/'结构续验_20261230/库存端点'/f'separation{ed}.json')
    require(a.SEAL(old)==parent['private'],'Sealed failed dates')
    trees,obs = a.prev.archive(lab,ed)
    bank = a.read_paths(lab,ed,trees)
    hard = [t for t in a.DAYS if not any(old['widest'][t]['display'][k]
                                        for k in ('hold_output','hold_gate'))]
    groups = dict(full=a.DAYS,hard=hard,regular=[t for t in a.DAYS if int(t[5:])>3],
                  unexpanded=[t for t in a.DAYS if t not in ('2024-11','2025-02')])
    require([len(t) for t in groups.values()]==[22,4,16,20]
            and sum(sum(map(len,b.values())) for b in bank.values())==85312,'Retain every date and origin')
    details,report = {},{}
    for label in KINDS:
        table = {}
        for date,options in bank.items():
            v = np.vstack(list(options.values()))
            lo,hi,_ = a.limits(obs[date],label)
            row = check(v,lo,hi)
            row['gate'] = old['widest'][date][label]['free']
            if old['widest'][date][label]['passed']:
                require(all(row[k]['side']=='flat' for k in FAMILIES),'Original membership at factor one')
            table[date] = row
        details[label] = table
        report[label] = {key:aggregate([table[t] for t in days]) for key,days in groups.items()}
        report[label]['matched'] = {side:sum(
            table[t]['supply']['side']==table[t]['gate']['side']==side for t in hard)
            for side in ('up','down')}
    report['common'] = {k:{side:sum(all(details[label][t]['wide']['side']==side for label in KINDS)
                                  for t in days) for side in ('up','down')} for k,days in groups.items()}
    report['overlap'] = {str(k):sum(any(t in hard for t in a.DAYS[i:i+k])
                            for i,d in enumerate(a.DAYS) if a.prev.horizon(d)>=k) for k in (2,3)}
    return report,details


def compute(lab,publish):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'External private inputs')
    code = signature()
    first,second = [compute_one(lab,k) for k in 'AB']
    require(first==second and signature()==code,'Two matching physical panels')
    for ed,pair in zip('AB',(first,second),strict=True):
        path = lab/'结构续验_20261230/库存端点'/f'throughput{ed}.json'
        if publish and not path.exists():
            write_json(path,pair[1])
        require(read(path)==pair[1],'Preserved private exclusions')
    r = dict(id=975,code=code,results=first[0],private=a.SEAL(first[1]))
    return dict(r,sha=a.SEAL(r))


def verify(r):
    require(r['id']==975 and r['code']==signature() and len(r['private'])==64 and
            r['sha']==a.SEAL({k:v for k,v in r.items() if k!='sha'}),'Signed throughput audit')
    for key,n in zip(GROUPS,(22,4,16,20),strict=True):
        x = r['results']
        for label in KINDS:
            u = x[label][key]
            require(u['n']==n and 0<=u['opposite']<=n-u['crosses'] and
                    u['opposite']+u['all']['sides']['flat']<=n,
                    'Strictly opposite changes and survival')
            for k in FAMILIES:
                v = u[k]
                require(sum(v['sides'].values())==n and min(v['sides'].values())>=0 and
                        v['sides']['flat']<=u['wide']['sides']['flat'] and
                        (v['median'] is None if v['sides']['flat']==n else v['median']>EPS),
                        'Identical counts and inclusion')
            for sign in ('up','down'):
                require(0<=x['common'][key][sign]<=u['wide']['sides'][sign],'Direction intersection')
    return r['results']['display']['full']['wide']


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda q:Path(q).resolve())
    p.add_argument('--publish',action='store_true')
    opt = p.parse_args()
    require(opt.lab or not opt.publish,'Published outputs need private verification')
    result = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(result))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(read(PUBLIC)==result,'Unchanged receipt')
