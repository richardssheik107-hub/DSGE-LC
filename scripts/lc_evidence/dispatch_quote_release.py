"""#657. Same histories, alternative contemporaneous quotes and later first releases."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_joint_trace as trace, dispatch_quote_pairs as data, dispatch_quote_score as calc
from .record import ROOT, read, write_json, fingerprints, require

PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_quote_pairs_20261228.json'
FILES = list(dict.fromkeys([*data.FILES,*calc.FILES,*trace.FILES,trace.PUBLIC,Path(__file__).resolve()]))
hash_object = trace.dist.clock.timing.prior.hash_object
LIST = ('steel22','wind22','steel13','wind13','smm13','wind_smm13','range13','wind_range13')


def signature():
    return hash_object(fingerprints(FILES))


def pairs(before,after):
    require(before.shape==after.shape and after.shape[1]==4 and before.dtype==after.dtype==bool,
            'Four like-for-like same-calendar comparisons')
    return {key:values.sum(0).tolist() for key,values in dict(both=before&after,lost=before&~after,
            gained=~before&after,neither=~before&~after).items()}


def evaluate(samples,truth,wind,smm):
    q,lo,hi = np.asarray([smm[d] for d in data.SMM_DATES]).T
    full,small,alt = [],[],[]
    for original in (truth,wind):
        a = calc.score(samples,original)
        s = original[:13].copy()
        b = calc.score(samples[:13],s)
        s[:,1] = q
        c = calc.score(samples[:13],s,lo,hi)
        full.append(a['center'])
        small.append(b['center'])
        alt.append(c)
    tables = [*full,*small,*(a['center'] for a in alt),*(a['interval'] for a in alt)]
    result={}
    for idx,(name,table) in enumerate(zip(LIST,tables,strict=True)):
        n = 22 if idx<2 else 13
        ref = full[0] if n==22 else small[0]
        if n==13:
            for k in calc.MODES:
                np.testing.assert_array_equal(small[idx%2][k]['hits'],full[idx%2][k]['hits'][:13])
                np.testing.assert_array_equal(table[k]['hits'][:,0],small[idx%2][k]['hits'][:,0])
                if idx>=6:
                    require((~tables[idx-2][k]['hits'] | table[k]['hits']).all(),'Rounding retains center')
        result[name]={k:pairs(ref[k]['hits'],table[k]['hits']) for k in calc.MODES}
    return result


def project(base,root):
    stamp=signature()
    truth,rows = trace.load(root)
    a,b = (data.load(base,ed) for ed in ('A','B'))
    require(tuple(data.DATES)==tuple(trace.market.DATES) and a[2]==b[2],'Same measured months')
    for i in (0,1):
        np.testing.assert_array_equal(a[i],b[i])
    # Independent log ratios and log differences need not be bitwise identical.
    np.testing.assert_allclose(truth,a[0],atol=1.e-11,rtol=0.)
    np.testing.assert_array_equal(a[0][:,1:3],a[1][:,1:3])
    wind=truth.copy()
    wind[:,[0,3]]=a[1][:,[0,3]]
    series = {k:evaluate([z[:,:4] for z in panel],truth,wind,a[2]) for k,panel in rows.items()}
    report=dict(id=657,source=stamp,columns=list(calc.COLS),band=calc.screen.BAND,series=series)
    verify(report)
    return report


def counts(table):
    return np.asarray(table['both'])+table['gained']


def verify(report):
    old=read(trace.PUBLIC)
    trace.verify(old)
    require(report['id']==657 and report['source']==signature() and report['columns']==list(calc.COLS)
            and report['band']==.01 and set(report['series'])==set(old['series']),'Same source and series')
    for k,series in report['series'].items():
        require(set(series)==set(LIST),'All measurement alternatives')
        for j,name in enumerate(LIST):
            base = series['steel22' if j<2 else 'steel13']
            n = 22 if j<2 else 13
            require(set(series[name])==set(calc.MODES),'Direction and magnitude')
            for mode,table in series[name].items():
                a=np.array([table[m] for m in ('both','lost','gained','neither')])
                c=counts(table)
                require(a.shape==(4,4) and a.dtype.kind=='i' and (a>=0).all() and (a.sum(0)==n).all()
                        and (a[0]+a[1]==base[mode]['both']).all()
                        and c[3]<=c[2]<=min(c[0],c[1]) and (c<=counts(series[name]['sign'])).all(),
                        'Matched dates, no missing cases')
                if j in (0,2):
                    require(not a[1:3].any(),'Self comparison')
                if j in (1,3):
                    require(not a[1:3,1].any(),'Price source leaves quantity unchanged')
                if j>=6:
                    require((counts(series[LIST[j-2]][mode])<=c).all(),'Outer rounding bound')
        original=old['series'][k]['same_sign']['distance']
        require(series['steel22']['close']['both']==[original[z]['hit'] for z in calc.COLS],
                'Reproduce earlier same-history scores')
    return hash_object(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
