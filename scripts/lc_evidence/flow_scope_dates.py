"""Location of the inventory discrepancy, after inspecting the full-window LPs.

Solve separate one-transition support problems. Condition on all reported
stock levels even when only one change is being challenged. Preserve the full
chronology including the holiday omission exercise.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import flow_scope as scope
from .record import (VERIFY,check_hashes,close,months,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_flow_scope_dates_20261222.json'
FILES = [*scope.FILES,scope.OUT,Path(__file__).resolve()]
PLAN = dict(tests=['feb','holiday','both_months'],directions=['none','dispatch','both','enlarge'],
            precision=1.e-7,calendar=['notice24','notice25'],
            note='After the initial LP. Keep levels and weights constraints on all dates. '
                 'No artificial bridging of omitted changes. Compute a separate lower bound '
                 'for each month even if the other 25 changes are unpriced.')


def support(V,s,i):
    """Maximize the modeled change in the same direction as the observed change.

    V contains path columns as rows. Its entries are all positive. With no
    minimum scale, attainable modeled differences include zero. The direct
    dual has one price per date and one inequality per complete window.
    """
    require(0<=i<len(s)-1 and V.shape[1]==len(s) and s.min()>0 and V.min()>0,'Problem')
    sign = 1 if s[i+1]>=s[i] else -1
    a = sign*(V[:,i+1]-V[:,i])
    ids = np.array([a.argmax()])
    for _ in range(100):
        dual = linprog(s,A_ub=-V[ids],b_ub=-a[ids],method='highs-ipm',
                       options=dict(dual_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
        require(dual.success,dual.message)
        w = np.maximum(-dual.ineqlin.marginals,0.)
        # Contract the witness if roundoff takes any stock above the observed one.
        w /= max(1.,float(max((w@V[ids])/s)))
        optimum = float(w@a[ids])
        z = np.maximum(dual.x,0.)
        gap = a-V@z
        # A uniform addition to the first date's price repairs every violated row.
        z[0] += max(0.,float(np.max(gap/V[:,0])))
        bound = float(s@z)
        if abs(bound-optimum)<1.e-8:
            break
        choices = np.setdiff1d(np.flatnonzero(gap>0),ids)
        require(len(choices)>0,'Unsupported dual')
        ids = np.r_[ids,choices[np.argsort(gap[choices])[-12:]]]
    else:
        raise ValueError('Support iterations')
    err = max(0.,float(np.max(a-V@z)),float(max(w@V[ids]-s)),abs(bound-optimum))
    require(err<1.e-7,'Support certificate')
    magnitude = abs(float(s[i+1]-s[i]))
    return sign*max(0.,magnitude-bound),err


def omissions(dates):
    """An interval qualifies when it intersects at least one notice day."""
    bands = {}
    for key in PLAN['calendar']:
        spans = scope.wl.PLAN['holidays'][key]
        pick = [[scope.wl.date.fromisoformat(t) for t in pair] for pair in spans
                if pair[0][5:7] in ('01','02') and pair[0]!=pair[1]]
        require(len(pick)==1,'Spring notices')
        bands[key] = pick[0]
    days = [(a,b) for a,b in zip(dates,dates[1:])]
    values = dict(feb=[6,18],holiday=[j for j,(a,b) in enumerate(days)
                     if any(a<end and b>=start for start,end in bands.values())],
                  both_months=[5,6,17,18])
    require(len(dates)==27 and len(values['holiday'])==2,'Holiday pairing')
    return values


def check_archive(out,results,panels,days,values,wide):
    """Reconstruct the local allocations from their archived row labels."""
    def load(filename):
        return rows(out/filename,results['local_sha256'][filename])
    saved,alloc,weights = {},{},{}
    for file,target in [('paths.csv',saved),('flows.csv',alloc),('weights.csv',weights)]:
        for r in load(file):
            target.setdefault((r['panel'],int(r['id'])),[]).append(r)
    test = 0.
    full = 0
    for label,(dates,calendar,q,s) in panels.items():
        for idx,record in enumerate(results['results'][label]):
            spec = record['case']
            if spec['n']!=27:
                continue
            full += 1
            key = label,idx
            sequence = saved[key]
            require([r['month'] for r in sequence]==dates and
                    [r['stamp'] for r in sequence]==[t.isoformat() for t in calendar],'Output dates')
            R = wide.reshape(-1,27) if spec['view']=='mix' else wide[:,1]
            y = np.zeros(27)
            for r in weights.get(key,[]):
                j,k = int(r['column']),float(r['value'])
                require(0<=j<len(R) and k>=0,'Coefficients')
                y += k*R[j]
            fitted = q*y
            tolerated = .5 if spec['mode']=='enlarge' else 0.
            remain = np.array([float(r['remainder']) for r in sequence])
            require(np.max(abs(s-remain-fitted))<=tolerated+1.e-5,'Tonnes')
            capped = {(dt,c,d):(cap,slots) for dt,c,d,cap,slots in
                      scope.ledger(days,calendar,values,spec['mode'],spec['days'])}
            flows = np.zeros(26)
            for r in alloc.get(key,[]):
                k = r['stamp'],int(r['external']),int(r['into_smelter'])
                capacity,slots = capped[k]
                j = dates.index(r['month'])-1
                amount = float(r['allocated'])
                require(j in slots and 0<=amount<=capacity+1.e-5,'Reuse or wrong month')
                capped[k] = capacity-amount,slots
                flows[j] += amount*k[-1]
            raw = np.diff(remain)-flows
            valid = [r['constrained']=='True' for r in sequence[1:]]
            require(valid.count(False)==record['open'],'Relaxed endpoints')
            met = np.where(valid,abs(raw),0.)/s.mean()
            value = max(met) if spec['cost']=='peak' else met.mean()
            test = max(test,abs(float(value)-record['value']))
    require(full==184 and test<1.e-7,'Summary reconstruction')
    return dict(cases=full,max_error=test)

def validate(v):
    check_hashes(v,FILES)
    ref = scope.validate(read(scope.OUT))
    prec = PLAN['precision']
    require(v['plan']==PLAN and list(v['panels'])==scope.PLAN['panels'],'Design')
    require(v['replay']['cases']==184 and 0<=v['replay']['max_error']<prec,'Replay')
    for panel,data in v['panels'].items():
        complete = {(r['case']['mode'],r['case']['days']):r['value'] for r in ref['results'][panel]
                    if r['case']['view']=='mix' and r['case']['cost']=='peak' and r['case']['n']==27}
        require(0<=data['error']<prec and list(data['masks'])==PLAN['tests'],'Support')
        for direction in ['up','down']:
            rec = data[direction]
            require(0<rec['value']<=complete['none',0]+prec and
                    1<=rec['count']<=26 and rec['month'] in months('2023-08','2025-09'),'Dates')
        require(data['up']['value']<=complete['dispatch',56]+prec and
                data['up']['count']+data['down']['count']<=26,'Allocation')
        whole = data['masks']['both_months']
        for kind,row in data['masks'].items():
            require(len(row['skipped'])==(4 if kind=='both_months' else 2)
                    and set(row['skipped'])<=set(whole['skipped']),'Mask')
            for mode in PLAN['directions']:
                stat = row[mode]
                width = 56 if mode=='enlarge' else 0
                require(0<=stat['value']<=complete[mode,width]+prec and
                        0<=stat['residual']<prec and stat['columns']==190304 and
                        whole[mode]['value']<=stat['value']+prec,'Bounds')
                close(stat['value'],stat['lower'],prec)
            require(row['none']['value']+prec>=row['dispatch']['value']
                    and row['dispatch']['value']+prec>=row['both']['value']
                    and row['both']['value']+prec>=row['enlarge']['value'],'Order')
    return v


def calculate(base,e,archive,out,w):
    previous = scope.validate(read(scope.OUT))
    keys,values,panels = scope.prepare(base,e)
    replay = check_archive(archive,previous,panels,keys,values,w)
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),replay=replay,panels={})
    R = w.reshape(-1,27)
    logs = []
    for label,(months0,dates,q,s) in panels.items():
        avg = s.mean()
        V = R*(q/avg)
        score,err = np.array([support(V,s/avg,i) for i in range(26)]).T
        stats = dict(error=float(err.max()),masks={})
        for direction,sign in [('up',1),('down',-1)]:
            magnitude = score*sign
            stats[direction] = dict(value=float(magnitude.max()),month=months0[int(magnitude.argmax())+1],
                                    count=int((magnitude>PLAN['precision']).sum()))
        for i in range(26):
            logs.append(dict(panel=label,month=months0[i+1],start=dates[i],end=dates[i+1],
                             support_gap=score[i],tolerance=err[i],amount=score[i]*avg))
        for key,skip in omissions(dates).items():
            row = dict(skipped=[months0[i+1] for i in skip])
            for mode in PLAN['directions']:
                width = 56 if mode=='enlarge' else 0
                moves = [(t,c,d,x/avg,z) for t,c,d,x,z in scope.ledger(keys,dates,values,mode,width)]
                open_rows = set(skip)
                if width:
                    open_rows.update(i for i,(a,b) in enumerate(zip(dates,dates[1:]))
                                     if (a-keys[0]).days<width or (keys[-1]-b).days<width)
                row[mode],_ = scope.optimize(s/avg,q/avg,R,moves,'peak',.5/avg if width else 0.,
                                             sorted(open_rows))
            stats['masks'][key] = row
        result['panels'][label] = stats
        print(label,stats['up'],stats['down'],flush=True)
    return finish(out,validate(result),{'dates.csv':logs})


def run(base,e,archive,out):
    private_directory(out)
    ss = scope.ss
    audit = ss.bridge.replay.validate(read(ss.bridge.replay.OUT))
    require(audit['matched'],'Original replay')
    seq = [ss.histories(e,k,audit['cases'][k]) for k in ss.PLAN['models']]
    w = np.concatenate([ss.windows(*pair,27) for pair in seq],axis=0)
    return calculate(base,e,archive,out,w)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','archive','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.archive,args.out)
    if args.publish:
        write_json(OUT,result)
