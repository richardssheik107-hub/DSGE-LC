"""Reported Mysteel stocks through February 2026, same-date prices and matched frozen paths."""
import argparse
from pathlib import Path

import numpy as np

from . import joint_comparison as jc,late_signs as ls,quote_clock_check as qc,survey_extension as se
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,months,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_reported_market_20261225.json'
FILES = list(dict.fromkeys([*jc.FILES,jc.certificate('ratio'),*ls.FILES,*qc.FILES,qc.OUT,
                            *se.FILES,se.OUT,Path(__file__).resolve()]))
PLAN = dict(months=months('2024-05','2026-02'),clocks=list(range(1,15)),quotes=['close','settlement'],
            primary='10_close',support='Envelope of 28 calendars plus omit one original level at each clock. '
            'Added after noticing that quantity-only moments have zero width across calendars.',starts=[20,42,64,86],share=.5,
            spans={'early':[0,15],'late':[16,21],'full':[0,21]},
            labels=['pq','pi','partial_ib_pq','lag_qi','qi','ib','pb','sd_p','sd_q','sd_i','sd_b'],
            scope='Descriptive support. Includes September in the full period. No blind forecast or refit.')


def instruments(base,added,links,new):
    info = qc.validate(read(qc.OUT))
    survey = se.validate(read(se.OUT))
    early,late = ls.inputs(base/'续期联合_20261223/市场核验B',added)
    prices = rows(links/'links.csv',info['local_sha256']['links.csv'])
    inv = rows(new/'late.csv',survey['local_sha256']['late.csv'])
    levels = early+late
    require([r['month'] for r in inv]==[r['month'] for r in late] and
            [r['month'] for r in levels]==PLAN['months'] and
            float(inv[0]['stock_mysteel'])==float(late[0]['stock_mysteel']),'Months and stock bridge')
    stocks = np.array([float(r['mysteel']) for r in early]+[float(r['stock_mysteel']) for r in inv])
    qty = np.array([float(r['q']) for r in levels])
    require(stocks.min()>0. and qty.min()>0.,'Positive monthly quantities')
    q,i = np.diff(np.log(qty)),np.diff(np.log(stocks))
    fields,flags = {},{}
    for rank in PLAN['clocks']:
        for label in PLAN['quotes']:
            key = f'{rank}_{label}'
            hits = [r for r in prices if r['kind']=='rank' and r['quote']==label and
                    int(r['key'])==rank and r['month'] in PLAN['months'][1:]]
            require([r['month'] for r in hits]==PLAN['months'][1:],'Common sessions')
            for j,r in enumerate(hits):
                require(r['previous'][:7]==PLAN['months'][j] and r['current'][:7]==r['month'] and
                        r['contract']=='LC'+str(np.datetime64(r['month'])+1)[2:].replace('-',''),'Contract')
                if j:
                    require(hits[j-1]['current']==r['previous'] and hits[j-1]['spot']==r['old_spot'],'Spot path')
                if rank==10:
                    right,left = levels[j+1],levels[j]
                    require(r['current']==right['day'] and r['previous']==left['day'],'Tenth day')
                    vals = [right['spot'],left['spot'],right['settle' if label=='settlement' else label]]
                    np.testing.assert_allclose([float(r[k]) for k in ('spot','old_spot','future')],
                                               np.log(np.array(vals,dtype=float)),atol=1.e-12,rtol=0.)
            p,s,f,h = np.array([[float(r[k]) for r in hits] for k in ('spot','old_spot','future','inflation')])
            np.testing.assert_allclose(h,np.diff(np.log([float(v['cpi']) for v in levels])),atol=1.e-12,rtol=0.)
            fields[key] = np.column_stack((p-s-h,q,i,f-p))
            flags[key] = sum(r['range_ok']!='True' for r in hits)
    return fields,flags


def statistics(panel,selection=None):
    indices = np.arange(len(panel)) if selection is None else np.array(selection)
    x = panel[indices]
    require(len(x)>=5 and np.isfinite(x).all(),'Sample')
    p,q,i,b = x.T
    H = np.column_stack([np.ones(len(x)),p,q])
    w = x[:,2:]
    r,t = (w-H@np.linalg.lstsq(H,w,rcond=None)[0]).T
    pair = indices[:-1][np.diff(indices)==1]
    require(len(pair)>=3,'Consecutive lag support')
    a = [(p,q),(p,i),(r,t),(panel[pair,2],panel[pair+1,1]),(q,i),(i,b),(p,b)]
    values = np.r_[[np.corrcoef(j,k)[0,1] for j,k in a],x.std(axis=0,ddof=1)]
    require(np.isfinite(values).all(),'Variation')
    return values


def envelopes(observations):
    selected = PLAN['primary']
    groups = {}
    for key,(lo,hi) in PLAN['spans'].items():
        v = np.stack([statistics(z[lo:hi]) for z in observations.values()])
        groups[key] = dict(n=hi-lo,primary=statistics(observations[selected][lo:hi]).tolist(),
                           low=v.min(0).tolist(),high=v.max(0).tolist(),
                           positive=(v>0).sum(0).tolist())
    x = observations[selected]
    omissions = []
    for j in range(22):
        i = np.arange(21)
        keep = i[(i!=j)&(i+1!=j)]
        omissions.append(statistics(x,keep))
    full = np.stack([statistics(x) for x in observations.values()])
    drops = []
    for x in observations.values():
        for j in range(22):
            i = np.arange(21)
            drops.append(statistics(x,i[(i!=j)&(i+1!=j)]))
    relaxed = np.vstack((full,drops))
    groups['relaxed'] = dict(n=len(relaxed),low=relaxed.min(0).tolist(),high=relaxed.max(0).tolist(),
                             positive=(relaxed>0.).sum(0).tolist())
    clean = np.array([statistics(x) for k,x in observations.items() if not k.startswith('7_')])
    groups['without7'] = dict(n=len(clean),low=clean.min(0).tolist(),high=clean.max(0).tolist())
    return groups,dict(low=np.min(omissions,axis=0).tolist(),high=np.max(omissions,axis=0).tolist(),
                       positive=(np.array(omissions)>0).sum(0).tolist())


def compare(base,old,trial,obs):
    cert = jc.validate(read(jc.certificate('ratio')),jc.groups('ratio'))
    rows0,values = [],[]
    for c in cert['cases']:
        group = c['design']
        info,v,_ = jc.unpack(trial,4,'separate',group,'ratio')
        jc.provenance(base,old,trial,info)
        require(dict(info,market=c['market'])==c and info['failures']==0,'Frozen rules and checks')
        for k in PLAN['starts']:
            block = jc.st.mj.model({key:v[key][:,k:k+22] for key in jc.st.COLS},.5)
            for j,x in enumerate(block):
                r = statistics(x)
                values.append(r)
                rows0.append(dict(group=group,path=j,t=k,**dict(zip(PLAN['labels'],r,strict=True))))
    values = np.asarray(values)
    def within(key):
        return (values>=np.array(obs[key]['low']))&(values<=np.array(obs[key]['high']))
    valid = within('relaxed')
    exact = within('full')
    # A one-point target is not an interval hit test.
    count = [int(a.sum()) if hi>lo else None for lo,hi,a in zip(obs['full']['low'],obs['full']['high'],exact.T,strict=True)]
    sign = np.sign(values)==np.sign(obs['full']['primary'])
    return dict(n=len(values),minimum=values.min(0).tolist(),maximum=values.max(0).tolist(),
                median=np.median(values,0).tolist(),calendar_only=count,same_sign=sign.sum(0).tolist(),
                joint_sign=int(sign[:,:4].all(1).sum()),within=valid.sum(0).tolist(),
                joint=int(valid[:,:4].all(1).sum()),dispersion=int(valid[:,7:].all(1).sum())),rows0


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['flags'])==28 and v['sim']['n']==192,'Design')
    for key,(lo,hi) in PLAN['spans'].items():
        s = v['market'][key]
        require(s['n']==hi-lo and len(s['primary'])==len(PLAN['labels']) and
                (np.array(s['low'])<=s['primary']).all() and (np.array(s['high'])>=s['primary']).all(),'Range')
    require(v['market']['relaxed']['n']==644 and v['market']['without7']['n']==26 and
            all(n==0 for k,n in v['flags'].items() if not k.startswith('7_')),'Audit flags')
    sim = v['sim']
    require(0<=sim['joint']<=min(sim['within'][:4])<=192 and
            0<=sim['dispersion']<=min(sim['within'][7:])<=192,'Counts')
    return v


def study(base,old,trial,added,links,new,out):
    private_directory(out)
    fields,flags = instruments(base,added,links,new)
    cases,drop = envelopes(fields)
    details = [dict(clock=k,period=g,**dict(zip(PLAN['labels'],statistics(data[lo:hi]),strict=True)))
               for k,data in fields.items() for g,(lo,hi) in PLAN['spans'].items()]
    model,windows = compare(base,old,trial,cases)
    return validate(finish(out,dict(plan=PLAN,sha256_lf=fingerprints(FILES),flags=flags,market=cases,
                           omit=drop,sim=model),{'clocks.csv':details,'matched.csv':windows}))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    keys = ['base','old','trial','added','links','new','out']
    for k in keys:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    result = study(*(getattr(a,k) for k in keys))
    for g,values in result['market'].items():
        if 'primary' in values:
            print(g,np.round(values['primary'],4),values['positive'])
    print('market',result['market']['full'])
    print('simulation',result['sim'])
    if a.publish:
        write_json(OUT,result)
