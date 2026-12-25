"""Report every sign, time and constraint, then form paired event effects."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_event_audit as audit
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_emp_event_20261225.json'
FILES = list(dict.fromkeys([*audit.FILES,Path(__file__).resolve()]))
PLAN = audit.PLAN
INDEX = ['event','t','t0','t1','pair','t2']


def constrain(cells):
    worst = max(cells,key=lambda x:x['peak'])
    return dict(count=len(cells),failed=sum(not x['passed'] for x in cells),
                worst={k:worst[k] for k in [*INDEX,'binding','peak']},
                peak=worst['peak'],minimum=min(x['floor'] for x in cells),
                cash=max(x['cash'] for x in cells),
                cross=max(abs(x['raw']['reduced_crosscheck']) for x in cells),
                resource=max(abs(x['raw']['E38.final_resources_redundant_audit']) for x in cells))


def load(source,dst,state,name):
    data,residuals,archives = [],[],[]
    for j in range(0,16,2):
        sub = Path(state)/name/str(j)
        obs,raw = audit.verify_cell(source/sub,dst/sub,state,name,j)
        data.extend(obs)
        residuals.extend(raw)
        archives.append(digest(dst/sub/'audit.json'))
    record = read(source/state/name/'0/audit.json')['meta']
    checks = [constrain([r for r in residuals if r['t']==t]) for t in range(3)]
    fields = [k for k in data[0] if k not in INDEX]
    def values(rows):
        return np.array([[float(row[k]) for k in fields] for row in rows])
    now = values([r for r in data if r['t']=='0'])
    table = sorted([r for r in data if r['t']=='1'],
                   key=lambda a:(int(a['t0']),int(a['t1']),int(a['pair'])))
    y = values(table).reshape(16,16,2,2,-1)
    require(np.isfinite(y).all() and np.isfinite(now).all() and now.shape==(16,len(fields)),'Outcomes')
    # All 64 branches together, including dispersion across route signs.
    P = y[...,fields.index('spot')].reshape(16,-1)
    for k,expected in [('forecast',P.mean(1)),('variance',P.var(1)),
                       ('premium',P.mean(1)-now[:,fields.index('forward')])]:
        np.testing.assert_allclose(now[:,fields.index(k)],expected,atol=1.e-13,rtol=0.)
    result = dict(state=state,event=name,policy=record['policy'],correction=record['correction'],
                  archives=archives,checks=checks,means0=now.mean(0).tolist(),
                  means1=y.mean((0,1,2,3)).tolist())
    return result,fields,now,y


def impacts(a,labels,material):
    axis = 2 if material=='sc' else 3
    hi,lo = np.take(a,1,axis=axis),np.take(a,0,axis=axis)
    v = (hi-lo).reshape(512,len(labels))
    levels = a.reshape(-1,len(labels)).mean(0)
    out = []
    for j,k in enumerate(labels):
        mean = float(v[:,j].mean())
        pct = None if k in ('premium','basis','h_I','h_D','h_F') else 100.*mean/levels[j]
        out.append(dict(key=k,mean=mean,percent=pct,min=v[:,j].min(),max=v[:,j].max(),
                        positive=int((v[:,j]>0.).sum()),negative=int((v[:,j]<0.).sum())))
    return out


def summarize(source,dst,state):
    reports,rows = [],[]
    baseline = None
    for name in PLAN['events']:
        result,labels,x,y = load(source,dst,state,name)
        if name=='none':
            baseline = x
        result['shift0'] = (x-baseline).mean(0).tolist()
        reports.append(result)
        for material in ('sc','mica'):
            contrast = impacts(y,labels,material)
            if name=='none':
                require(max(max(abs(r['min']),abs(r['max'])) for r in contrast)<=1.e-13,'Null direction')
            rows.extend(dict(state=state,event=name,route=material,**r) for r in contrast)
    return labels,reports,rows


def study(source,dst,out):
    reports,rows = [],[]
    for state in PLAN['states']:
        fields,v,values = summarize(source,dst,state)
        reports.extend(v)
        rows.extend(values)
    summary = dict(sha256_lf=fingerprints(FILES),plan=PLAN,reports=reports,variables=fields,
          effects=[row for row in rows if row['event']!='none'],
          passed=all(c['failed']==0 for r in reports for c in r['checks']),permanent=False)
    return finish(private_directory(out),summary,{'changes.csv':rows})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and not v['permanent'] and len(v['effects'])==8*len(v['variables'])
            and len(v['reports'])==6 and v['passed']==all(c['failed']==0 for r in v['reports']
            for c in r['checks']),'Event experiment')
    for env in PLAN['states']:
        cases = [r for r in v['reports'] if r['state']==env]
        require([r['event'] for r in cases]==list(PLAN['events']) and
                len(set((r['policy'],r['correction']) for r in cases))==1,'Same continuation')
    for r in v['reports']:
        require([c['count'] for c in r['checks']]==[16,1024,256],'Event tree')
        for c in r['checks']:
            require(c['peak']==c['worst']['peak'] and
                    (c['failed']==0)==(c['peak']<=PLAN['raw'] and c['cash']<=PLAN['cash']
                                       and c['minimum']>0.),'Audit marks')
    for x in v['effects']:
        require(x['min']-1.e-13<=x['mean']<=x['max']+1.e-13 and
                x['positive']+x['negative']<=512,'Signs and levels')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('source','dst','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    result = validate(study(args.source,args.dst,args.out))
    if args.publish:
        write_json(OUT,result)
    else:
        require(read(OUT)==result,'Replay')
