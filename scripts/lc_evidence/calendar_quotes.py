"""A fixed within-month pricing rule jointly with a changing quantity vintage."""
import argparse
from pathlib import Path

import numpy as np

from . import calendar_box as box
from .record import (HERE,VERIFY,check_hashes,close,finish,fingerprints,measurement,
                     private_directory,read,require,rows,write_json)

SPEC = HERE/'calendar_quotes_scope.json'
FILES = [*box.FILES,box.OUT,SPEC,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_calendar_quotes_20261220.json'


def envelope(logs,coupling,interval):
    """All fixed quote portfolios. Entries of the quantity vector may vary independently."""
    require(logs.ndim==2 and interval.shape==(coupling.shape[1],2) and
            logs.shape[0]==coupling.shape[0] and logs.shape[1]>0 and
            np.all(np.isfinite(logs)) and np.all(interval[:,0]<=interval[:,1]),'Boxes')
    c = logs.T@coupling
    losses = np.minimum(c*interval[:,0],c*interval[:,1]).sum(axis=1)
    i = int(np.argmin(losses))
    q = np.where(c[i]>=0,interval[:,0],interval[:,1])
    close(float(logs[:,i]@(coupling@q)),float(losses[i]),1e-11)
    floor = np.minimum(coupling*interval[:,0],coupling*interval[:,1]).sum(axis=1)
    correction = float(np.minimum(floor,0)@(np.ptp(logs,axis=1)**2/8))
    return float(losses[i]),correction,i,q


def rank_columns(base,lab):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    ref = read(box.grade.OUT)
    data = rows(lab/'品级匹配/source.csv',ref['local_sha256']['source.csv'])[34:]
    source = measurement(home,'daily_local.csv','计算结果')
    samples = []
    for m in data:
        panel = sorted((r['date'],float(r['P']),float(r['industrial'])) for r in source
                       if r['date'][:7]==m['month'] and r['P'])
        require(len({z[0] for z in panel})==len(panel)==int(m['n']),'Ranks')
        samples.append(np.array([v[1:] for v in panel])/float(m['deflator']))
    return np.log(np.column_stack([x for _,x in box.grade.pc.common(samples)]))


def validate(v):
    check_hashes(v,FILES)
    prev = box.validate(read(box.OUT))
    fixed = read(box.grade.OUT)['summary']['windows']['late']['metrics']
    cases = [(r['mode'],r['volume']) for r in prev['bounds'] if r['price']=='all_dates']
    require([(r['mode'],r['volume']) for r in v['results']]==cases and
            v['columns']==fixed['national']['calendar']['n'],'Timing cases')
    for z in v['results']:
        old = next(r for r in prev['bounds'] if r['mode']==z['mode'] and r['price']=='all_dates'
                   and r['volume']==z['volume'])
        lo = old['low']
        close(z['unrestricted'],lo,1e-11)
        close(z['arithmetic_lower'],max(lo,z['log_min']+z['correction']),1e-11)
        require(lo<=z['arithmetic_lower']+1e-11<=z['log_min']+2e-11 and
                z['log_min']<=old['high']+1e-11 and z['correction']<=0,'Nested bounds')
        if z['mode']=='raw' and z['volume']=='national':
            for k in ('log_min','arithmetic_lower'):
                close(z[k],fixed['national']['calendar'][k][0],1e-10)
    return v


def run(base,lab,out):
    sig = fingerprints(FILES)
    obs,prices,series,quant = box.sources(base,lab)
    logs = rank_columns(base,lab)
    require(np.max(abs(np.column_stack((logs.min(axis=1),logs.max(axis=1)))-prices['all_dates']))<1e-12,
            'All eligible dates')
    ref = box.validate(read(box.OUT))
    d = np.diff(np.eye(35),axis=0)
    tags = [int(s[-2:])-1 for s in box.cal.DATES[35:]]
    result,endpoints = [],[]
    for row in ref['bounds']:
        if row['price']!='all_dates':
            continue
        mode,name = row['mode'],row['volume']
        z = np.eye(12)[tags] if mode=='within' else np.ones((34,1))
        h = np.eye(34)-z@np.linalg.pinv(z)
        norm = np.linalg.norm(h@obs)*np.linalg.norm(h@series['national' if name=='releases' else name])
        q,rate = quant[name]
        a = d.T@h@(np.eye(34) if rate else d)/norm
        low,correction,i,x = envelope(logs,a,q)
        close(low,float((h@np.diff(logs[:,i]))@(h@(x if rate else np.diff(x))))/norm,1e-10)
        result.append(dict(mode=mode,volume=name,unrestricted=row['low'],log_min=low,correction=correction,
                           arithmetic_lower=max(row['low'],low+correction)))
        endpoints.append(dict(mode=mode,volume=name,column=i,upper=(x==q[:,1]).astype(int).tolist()))
    rec = validate(dict(sha256_lf=sig,columns=logs.shape[1],results=result))
    return finish(private_directory(out),rec,{'timing.csv':result,'endpoints.csv':endpoints})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','lab','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Original sources')
        v = run(**args)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Local calculation required')
        v = validate(read(OUT))
    print(v['columns'],len(v['results']))
