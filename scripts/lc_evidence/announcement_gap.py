"""Necessary moments for a published plan to be a shrunken, nested conditional target.

The projection treats the historical covariance matrix as a diagnostic target.
It does not assume that a random finite sample must obey population identities.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

from . import plan_units as unit
from .record import (VERIFY,require,close,read,rows,check_hashes,
                     private_directory,finish,fingerprints,write_json)

FILES = [*unit.FILES,unit.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_announcement_gap_20261220.json'
PLAN = dict(samples=['book','headline','physical'],instruments=['lag_price','none'],
            skip={'all':[],'june':['2023-06'],'both':['2023-05','2023-06']},
            note='Moment target only. Scaled conditional plans, optional partial early updating. '
            'No restriction that a 28-month sample equal its population limit.')


def center(x):
    return x-np.mean(x)


def nearest(p,y,f):
    """Sharp distance for the relaxed moments. Return both a closest point and a dual bound."""
    y,f = center(y),center(f)
    n = len(y)
    norms = np.linalg.norm
    require(len(f)==n and norms(y)>0 and norms(f)>0,'Variation')
    u = np.zeros(n)
    if p is not None:
        require(len(p)==n and norms(center(p))>0,'Instrument')
        u = center(p)/norms(center(p))
    def project(v):
        return (v@u)*u
    def orth(v):
        return v-project(v)
    c = .5*(y+project(y))
    radius = .5*norms(orth(y))
    def at(d):
        r = orth(f-d*c)
        return d*c+r*min(1.,d*radius/max(1e-30,norms(r)))
    def obj(x):
        return float(norms(f-at(x))**2)
    opt = minimize_scalar(obj,method='bounded',bounds=(0.,1.),options={'xatol':1.e-14})
    require(opt.success,'Projection')
    d = min([0.,1.,opt.x],key=obj)
    z = at(d)
    close(float(u@(z-d*y)),0.,1.e-10)
    require(float(z@(d*y-z))>=-1.e-10,'Feasible witness')
    err = norms(f-z)
    normal = (f-z)/err if err>1.e-10 else np.zeros(n)
    # Projection residual can have an ulp of mean. Center to match the measured level box.
    normal = center(normal)
    normal /= max(1.,norms(normal))
    support = max(0.,float(normal@c+radius*norms(orth(normal))))
    cert = float(normal@f-support)
    require(-1.e-10<=err-cert<=1.e-7*max(1.,norms(y)),'Duality gap')
    return float(d),z,normal,cert


def measure(p,y,f,yl,yh,fl,fh):
    require(np.all((yl<=y+1.e-12)&(y<=yh+1.e-12)&(fl<=f+1.e-12)&(f<=fh+1.e-12)),'Print bounds')
    d,z,w,dual = nearest(p,y,f)
    q,a = center(y),center(f)
    norm = np.linalg.norm
    s = norm(q)
    beta = float(q@a/(a@a))
    ratio = None if p is None or abs(center(p)@q)<1.e-13 else float((center(p)@a)/(center(p)@q))
    # For given delta and a unit vector in the orthogonal complement, changing y moves
    # the witness by no more than ||dy||. This remains true after taking the support.
    dy = float(norm(np.maximum(abs(y-yl),abs(y-yh))))
    df = float(-np.minimum(w*(fl-f),w*(fh-f)).sum())
    return dict(n=len(y),beta=beta,retained=ratio,closest=d,
                residual=float(norm(a-z)/s),dual=dual/s,
                print_lower=max(0.,dual-dy-df)/(s+dy),width_y=dy/s,width_f=df/s,
                covariance=float(a@(q-a)/(s*s)),relative=float(norm(a)/s),
                adjustment_pp=100*float(norm(a-z)/len(y)**.5)),(a-z,w)


def source(base,panel):
    r = unit.pi.empirical
    raw = rows(base/'合同与生产_20261220/排产分解/正式核验/monthly.csv',
               read(r.OUT)['local_sha256']['monthly.csv'])[:28]
    require([v['month'] for v in raw]==r.months(*unit.PLAN['window']),'Monthly order')
    for name in ('book','headline'):
        table = []
        for t in raw:
            f = float(t['plan'])
            y = float(t['book']) if name=='book' else f+float(t['miss'])
            lo,hi = (y,y) if name=='book' else (float(t['ylo']),float(t['yhi']))
            table.append((t['month'],float(t['lag_price']),y,f,lo,hi,float(t['low']),float(t['high'])))
        yield name,table
    loc = rows(panel/'matched.csv',read(unit.OUT)['local_sha256']['matched.csv'])
    path = base/'生产决策_20261220/产量预期/实物量级/levels.csv'
    levels = {r['month']:r for r in rows(path,read(unit.lv.OUT)['local_sha256']['levels.csv'])}
    table = []
    for row in loc:
        i = int(row['i'])
        month = row['month']
        previous = raw[i-1]['month'] if i else '2022-11'
        ref,current = levels[previous],levels[month]
        def interval(data,key):
            a,h = float(data[key+'_t']),float(data[key.replace('projected','forecast')+'_half'])
            return np.array([a,a-h,a+h])
        lag = interval(ref,'actual')[[0,2,1]]
        q,ql,qh = np.log(interval(current,'actual')/lag)
        f,fl,fh = np.log(interval(current,'projected')/lag)
        close(q,float(row['actual']))
        close(f,float(row['planned']))
        require(raw[i]['month']==month,'Matched record')
        table.append((month,float(row['p']),q,f,ql,qh,fl,fh))
    require(len(table)==18,'Common base')
    yield 'physical',table


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['data'])==PLAN['samples'],'Coverage')
    for name,sets in v['data'].items():
        n = 18 if name=='physical' else 28
        require(list(sets)==list(PLAN['skip']),'Events')
        for key,z in sets.items():
            for col in PLAN['instruments']:
                t = z[col]
                require(t['n']==n-len(PLAN['skip'][key]) and 0<=t['closest']<=1 and
                        0<=t['print_lower']<=t['residual']+1.e-9 and
                        -1.e-9<=t['residual']-t['dual']<=1.e-6,'Certificate')
            require(z['none']['residual']<=z['lag_price']['residual']+1.e-9,'Nested restriction')
            r = z['leave_one']
            require(len(r['span'])==2 and r['n']==n-len(PLAN['skip'][key]),'Leave-one')
    return v


def run(base,panel,out):
    private_directory(out)
    sig = fingerprints(FILES)
    data,detail = {},[]
    for name,src in source(base,panel):
        tests = {}
        for k,skip in PLAN['skip'].items():
            view = [r for r in src if r[0] not in skip]
            p,*inputs = np.asarray([r[1:] for r in view]).T
            d = {}
            for title in PLAN['instruments']:
                t,(err,w) = measure(p if title=='lag_price' else None,*inputs)
                d[title] = t
                for r,a,b in zip(view,err,w,strict=True):
                    detail.append(dict(sample=name,view=k,instrument=title,date=r[0],delta=a,normal=b))
            vals = []
            for i in range(len(view)):
                mask = np.arange(len(view))!=i
                t,_ = measure(p[mask],*(x[mask] for x in inputs))
                vals.append(t['residual'])
            d['leave_one'] = dict(n=len(view),span=[min(vals),max(vals)])
            tests[k] = d
            print(name,k,*[round(d['lag_price'][j],5) for j in
                    ('beta','retained','closest','residual','print_lower','adjustment_pp')],
                  round(d['none']['residual'],5),flush=True)
        data[name] = tests
    rec = validate(dict(sha256_lf=sig,plan=PLAN,data=data))
    return finish(out,rec,{'witness.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','panel','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.panel,args.out)
    if args.publish:
        write_json(OUT,validate(v))
