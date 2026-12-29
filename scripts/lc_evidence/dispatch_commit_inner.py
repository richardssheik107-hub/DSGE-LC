"""#792. Verify strict receipts and incentive witnesses before any larger experiment."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_commit_search as trial
from .record import ROOT, read, require, digest, fingerprints


old = trial.old
seq = trial.seq
comparison = trial.theory.comparison
FILES = [*trial.FILES,Path(__file__).resolve()]
SPEC = trial.theory.REG
FOLDER = 'positive792'
TRACK = ('primary','continued')


def signature():
    r = read(SPEC)
    require(r['id']==792 and r['tolerance']==dict(gate=1.e-8,lp=seq.TOL,band=.01,replay=1.e-9)
            and r['budget']==trial.BUDGET,'Same conditional exercise')
    return old.canonical(fingerprints(FILES))


def selected(decisions,days):
    trials = []
    for d in days:
        seen = set()
        for a,z in enumerate(decisions[d]):
            i,j = divmod(a,64)
            s,t = divmod(j,8)
            for band,case in enumerate(z):
                require(case['code']!='prior','No previous joint support in the nine windows')
                if case['code']=='open':
                    key = (i,band)
                    trials.append((d,i,s,t,band,key not in seen))
                    seen.add(key)
    return trials


def roster(lab):
    report = read(comparison.PUBLIC)
    comparison.verify(report)
    path = lab/'flex791_verified'/'manifest.json'
    require(digest(path)==report['archive'],'Same released shipment outcomes')
    days = read(old.cap.PUBLIC)['accumulation']
    out = selected(read(path)['decisions'],days)
    require(len(days)==9 and len(out)==4928 and sum(v[4] for v in out)==1344,
            'All original screening survivors')
    return out


def draw_key(row):
    d,i,s,t,b,_ = row
    return f'{d}_{i}_{s}_{t}_{b}'


def addresses(roster,pilot,lane):
    return [r for r in roster if r[-1]==pilot and r[1]%8==lane]


def evaluate(problem,growth,edition):
    data = {}
    saved = {}
    for ext,name in enumerate(TRACK):
        try:
            result,blob = trial.test(problem,bool(growth),bool(ext),edition)
        except trial.solver.AcceptanceError as failure:
            data[name] = dict(status='numeric',detail=str(failure))
            continue
        data[name] = result
        saved.update({f'{name}_{k}':v for k,v in blob.items()})
    return data,saved


def path_for(lab,pilot,edition,lane):
    require(not lab.is_relative_to(ROOT) and str(lab)==str(lab.resolve())
            and edition in 'AB' and 0<=lane<8,'Local output')
    return lab/FOLDER/('pilot' if pilot else 'remaining')/f'{edition}{lane}.json'


def load(lab,pilot,edition,lane,group,code):
    path = path_for(lab,pilot,edition,lane)
    a = read(path)
    require(a['id']==792 and a['source']==code and a['edition']==edition and a['lane']==lane
            and a['pilot']==pilot and digest(path.with_suffix('.npz'))==a['sha']
            and list(a['results'])==list(map(draw_key,group)),'Paired archive')
    return a


def approval(lab,placed,code):
    for edition in 'AB':
        acted = False
        for lane in range(8):
            raw = load(lab,True,edition,lane,addresses(placed,True,lane),code)
            for r in raw['results'].values():
                if r['primary']['status']=='strict' or r['continued']['status'] in ('strict','outer_reject'):
                    acted = True
        require(acted,'Stop unless an exact recovery or an added exclusion in both editions')


def run(lab,edition,lane,pilot):
    code = signature()
    start = perf_counter()
    placed = roster(lab)
    group = addresses(placed,pilot,lane)
    if not pilot:
        approval(lab,placed,code)
    path = path_for(lab,pilot,edition,lane)
    path.parent.mkdir(parents=True,exist_ok=True)
    require(not path.exists() and not path.with_suffix('.npz').exists(),'Fresh lane only')
    inputs = seq.inputs(lab,edition)
    bundle = {}
    results = {}
    for n,row in enumerate(group):
        d,i,s,t,band,_ = row
        problem = trial.problem(inputs[d],i,s,t)
        data,raw = evaluate(problem,band,edition)
        key = draw_key(row)
        results[key] = data
        bundle.update({key+'_'+k:v for k,v in raw.items()})
        if pilot or n%50==0:
            print(edition,lane,n,len(group),key,*[v['status'] for v in data.values()],
                  round(perf_counter()-start,2),flush=True)
    np.savez(path.with_suffix('.npz'),**bundle)
    out = dict(id=792,source=code,edition=edition,lane=lane,pilot=pilot,
               sha=digest(path.with_suffix('.npz')),results=results)
    old.store(path,out)
    load(lab,pilot,edition,lane,group,code)
    print(edition,lane,'complete',len(group),round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',required=True,choices=('A','B'))
    cli.add_argument('--lane',type=int,choices=range(8),required=True)
    cli.add_argument('--phase',required=True,choices=('pilot','remaining'))
    args = cli.parse_args()
    run(args.lab,args.edition,args.lane,args.phase=='pilot')
