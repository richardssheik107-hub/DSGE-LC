"""Open the quantities reserved after February only under the archived follow-up design."""
import argparse
from pathlib import Path

import numpy as np

from . import production_followup as prod,reported_market as rm,survey_followup as plant
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,rows,write_json

OUT = VERIFY/'lc_evidence_recent_four_20261225.json'
FILES = list(dict.fromkeys([*prod.FILES,*plant.FILES,*rm.FILES,rm.OUT,prod.OUT,plant.OUT,Path(__file__).resolve()]))
PLAN = dict(pre=read(prod.PLAN),labels=['pq','pi','pb','qi','qb','ib','lag_qi'],primary='10_close',
            clocks=list(range(1,11)),fields=['close','settlement'],early=21,post=4)


def inputs(base,night):
    p = read(prod.OUT)
    s = read(plant.OUT)
    prod.validate(p)
    plant.validate(s)
    amounts = rows(night/'产量延续A/核验/levels.csv',p['local_sha256']['levels.csv'])
    stocks = rows(night/'调查延续A/月度/late.csv',s['local_sha256']['late.csv'])
    dates = PLAN['pre']['window']
    require([r['month'] for r in amounts]==dates==[r['month'] for r in stocks],'Held-out months')
    for a in amounts:
        require(sum(float(a[k]) for k in ('sc','mica','salt'))==float(a['q'])==
                float(a['total'])-float(a['recycle']),'Production ledger')
    prior = rm.validate(read(rm.OUT))
    old = night/'调查扩展A/月度'
    clocks = night/'报价时点E'
    levels = night/'后期核验A'
    original,_ = rm.instruments(base,levels,clocks,old)
    _,extension = rm.ls.inputs(base/'续期联合_20261223/市场核验B',levels)
    b = rows(old/'late.csv',read(rm.se.OUT)['local_sha256']['late.csv'])[-1]
    require(all(b[k]==stocks[0][k] for k in ('month','stock_mysteel','published','source_url')) and
            all(float(amounts[0][k])==float(extension[-1][k]) for k in ('sc','mica','salt','recycle','q')),
            'Common February')
    q,i = [np.diff(np.log([float(row[k]) for row in v])) for v,k in
           ((amounts,'q'),(stocks,'stock_mysteel'))]
    quotes = rows(clocks/'links.csv',read(rm.qc.OUT)['local_sha256']['links.csv'])
    x = {}
    for rank in PLAN['clocks']:
        for field in PLAN['fields']:
            key = f'{rank}_{field}'
            sel = [v for v in quotes if v['kind']=='rank' and int(v['key'])==rank and
                   v['quote']==field and v['month'] in dates]
            require([v['month'] for v in sel]==dates and
                    all(r['previous']==l['current'] and r['old_spot']==l['spot']
                        for l,r in zip(sel,sel[1:])),'Matched quote schedule')
            require(all(r['contract']=='LC'+str(np.datetime64(r['month'])+1)[2:].replace('-','')
                        and r['range_ok']=='True' for r in sel[1:]),'Subsequent contract and range')
            new,old_price,inflation,f = [[float(v[k]) for v in sel[1:]] for k in ('spot','old_spot','inflation','future')]
            p = np.subtract(new,old_price)-inflation
            x[key] = np.column_stack([p,q,i,np.subtract(f,new)])
    np.testing.assert_allclose(rm.statistics(original[PLAN['primary']]),prior['market']['full']['primary'],
                               atol=1.e-12,rtol=0.)
    return original,x


def score(x):
    n = len(x)
    require(n in (4,21),'No concatenation')
    score = np.corrcoef(x.T)[np.triu_indices(4,1)]
    lag = np.corrcoef(x[:-1,2],x[1:,1])[0,1]
    require(np.isfinite([*score,lag]).all(),'Variation')
    return np.r_[score,lag]


def report(original,x):
    tables = []
    output = {}
    for label,data in [('prior',original),('followup',x)]:
        v = []
        for key in x:
            row = score(data[key])
            v.append(row)
            tables.append(dict(period=label,clock=key,dropped=-1,**dict(zip(PLAN['labels'],row,strict=True))))
        output[label] = dict(primary=score(data[PLAN['primary']]).tolist(),
                             low=np.min(v,0).tolist(),high=np.max(v,0).tolist(),
                             positive=(np.array(v)>0).sum(0).tolist())
    dropped = []
    for key,series in x.items():
        for j in range(4):
            a = np.corrcoef(np.delete(series,j,axis=0).T)[np.triu_indices(4,1)]
            require(np.isfinite(a).all(),'Omission')
            tables.append(dict(period='followup',clock=key,dropped=j,
                               **dict(zip(PLAN['labels'],[*a,''],strict=True))))
            dropped.append(a)
    output['omit'] = dict(low=np.min(dropped,0).tolist(),high=np.max(dropped,0).tolist(),
                          positive=(np.array(dropped)>0).sum(0).tolist())
    return output,tables


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['registered']==digest(prod.PLAN,True) and
            v['designs']==20 and v['omit']==80 and v['calendar']==PLAN['pre']['pair_months'],'Plan')
    for k,vals in v['summary'].items():
        n = 80 if k=='omit' else 20
        require(len(vals['low'])==(6 if k=='omit' else 7) and
                all(-1.000000001<=lo<=hi<=1.000000001 and 0<=count<=n for lo,hi,count in
                    zip(vals['low'],vals['high'],vals['positive'],strict=True)),'Ranges')
    return v


def run(base,night,out):
    private_directory(out)
    summary,table = report(*inputs(base,night))
    return validate(finish(out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),registered=digest(prod.PLAN,True),
                          calendar=PLAN['pre']['pair_months'],summary=summary,designs=20,omit=80),
                          {'clock_summary.csv':table}))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('base','night','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    rec = run(a.base,a.night,a.out)
    for k,y in rec['summary'].items():
        print(k,{i:np.round(v,4) for i,v in y.items()})
    if a.publish:
        write_json(OUT,rec)
