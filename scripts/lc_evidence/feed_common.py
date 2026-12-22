"""Can one unrestricted, time-varying delivery or recognition component reconcile the two surveys?"""
import argparse
from pathlib import Path

import numpy as np

from . import feed_sampling as st
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,
                     write_json)

fb,fr,ff = st.fb,st.fr,st.ff
OUT = VERIFY/'lc_evidence_feed_common_20261223.json'
FILES = [*st.FILES,st.OUT,Path(__file__).resolve()]
PLAN = dict(sources=st.PLAN['sources'],dates=st.PLAN['dates'],terms=[.5,-.55],
            perturbations=fb.PLAN['diagnostic'],scale=['mean','median','pooled','minimum','maximum'],
            judgment='Exploratory separators after inspection, not inferred effects. '
                     'Use own survey volumes for steady stock scale only; growth uses identical three-route Q. '
                     'One extra additive time series with constant, possibly signed loadings, same time index.')


def scale(base):
    cm = st.qa.bridge.tp.tc.cm
    out = {}
    targets = read(st.qa.OUT)['sessions']['extended']
    for label,dates,q,_,s in cm.panels(base,base/'排产时点_20261220/库存口径/正式'):
        k = label.replace('weekly','common')
        if k not in PLAN['sources']:
            continue
        a,b = [np.asarray(z)[-17:-1] for z in (s,q)]
        require(list(dates[-17:-1])==PLAN['dates'] and min(a.min(),b.min())>0.,'Aligned surveys')
        x = a/b
        require(k not in out and len(x)==16 and len(targets[k])==10,'Survey')
        out[k] = dict(zip(PLAN['scale'],map(float,[x.mean(),np.median(x),a.sum()/b.sum(),x.min(),x.max()]),
                          strict=True))
    require(list(out)==PLAN['sources'],'Survey order')
    return out


def separator(lo,hi,room,sizes,measured,first):
    """Relax every bucket except the maximum free tonnage. Include the zero background."""
    i_max = max(0.,hi['free'],hi['free_previous'])
    other_max = max(0.,*(v for k,v in hi.items() if k not in ('free','free_previous')))
    floor = min(0.,*lo.values())
    week,month = measured
    margin = week-other_max
    trigger = room*max(0.,i_max-other_max)/margin if margin>0 else None
    comparisons = {}
    for label,s in sizes.items():
        frac = min(room/s,1.)
        high = other_max+frac*max(i_max-other_max,0.)
        # The first coordinate requires nonzero loadings with equal signs.
        # The second, if the two strict inequalities hold, requires opposite signs.
        comparisons[label] = dict(upper=high,free=frac,weekly_gap=week-high,
                                  excluded=bool(first and week>high+1.e-8 and month<floor-1.e-8))
    return dict(upper_free=i_max,upper_else=other_max,lower=floor,trigger=trigger,
                comparisons=comparisons,first=bool(first),monthly_gap=month-floor)


def compute(sizes,record=None):
    first = record is None
    ref,b = read(ff.OUT),read(fb.OUT)
    check_hashes(ref,ff.FILES)
    check_hashes(b,fb.FILES)
    stock,source,levels = ff.sources()
    obs = stock['sessions']['extended']
    goal = [[obs[k][-1][st.qa.QS]+r*obs[k][-1][st.qa.PS] for k in PLAN['sources']] for r in PLAN['terms']]
    if first:
        record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),goal=goal,sizes=sizes,results={})
    else:
        check_hashes(record,FILES)
        require(record['goal']==goal and record['plan']==PLAN and list(record['results'])==
                list(map(str,PLAN['perturbations'])),'Setting')
    for name in PLAN['sources']:
        v = sizes[name]
        require(0.<v['minimum']<=min(v.values())<=max(v.values())<=v['maximum'] and
                list(v)==PLAN['scale'],'Positive stock scale')
    rows = []
    cache = {}
    for d in PLAN['perturbations']:
        ids = fb.candidates(ref,d)
        require(len(ids)==1,'All compatible designs')
        key = ids[0]
        if key not in cache:
            a = fr.fa.Access(*fr.CASES[key])
            _,y = fr.solve(a,fr.derivatives(a),fr.forcing())
            g,t = ff.prepare('extended',key,stock,source)
            names,cols = fb.scores(a,y,g,st.qa.PERIODS['extended'])
            room = float(a.anchor['inv'][0]/a.anchor['q'][0])
            cache[key] = names,cols,room,g,t
        names,cols,room,g,t = cache[key]
        A = fb.constraint(ref['cases'][key],g,t,levels['max'],d)
        if first:
            record['results'][str(d)] = dict(room=room,key=key,low={},high={})
        item = record['results'][str(d)]
        require(item['key']==key and item['room']==room and names==b['measures'],'Design and units')
        lo,hi = {},{}
        passed = max(goal[0])<0.
        for label,(p,q) in zip(names,cols,strict=True):
            f = b['windows'][str(d)][key]['0.5'][label]
            ff.assess(f,q+PLAN['terms'][0]*p,*A)
            passed = passed and f['value']>1.e-8
            for sign,group,values in [(1.,'low',lo),(-1.,'high',hi)]:
                prob = (sign*(q+PLAN['terms'][1]*p),*A)
                if first:
                    item[group][label] = ff.result(*prob)
                cert = item[group][label]
                _,gap = ff.assess(cert,*prob)
                values[label] = sign*cert['value']
                rows.append(dict(component=label,limit=d,side=group,bound=values[label],gap=gap))
        s = separator(lo,hi,room,sizes['common_last'],goal[1],passed)
        if first:
            item['screen'] = s
            print(d,s['trigger'],s['comparisons']['mean']['upper'],s['monthly_gap'],flush=True)
        else:
            for k in ('lower','upper_free','upper_else','monthly_gap'):
                close(item['screen'][k],s[k],1.e-10)
            for label,c in s['comparisons'].items():
                stored = item['screen']['comparisons'][label]
                require(c['excluded']==stored['excluded'],'Consistent classification')
                for n in ('upper','free','weekly_gap'):
                    close(c[n],stored[n],1.e-10)
            if s['trigger'] is None:
                require(item['screen']['trigger'] is None,'No finite level')
            else:
                close(s['trigger'],item['screen']['trigger'],1.e-10)
    return record,rows


def validate(v):
    return compute(v['sizes'],v)[0]


def run(base,out):
    private_directory(out)
    obj,rows = compute(scale(base))
    return finish(out,validate(obj),{'separators.csv':rows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('base','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    report = run(args.base,args.out)
    if args.publish:
        write_json(OUT,report)
