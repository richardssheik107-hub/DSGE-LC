"""#620. Explicit pre-solve inventory rejection for the combined #611 treatment."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_guard_solve as trial, dispatch_guard_receipts as checks
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG = ROOT/'references/lc_evidence_dispatch_opening_20261227.json'
P = read(REG)
ARM = P['arm']
FILES = [*trial.FILES,REG,Path(checks.__file__).resolve(),Path(__file__).resolve()]


def screen(m,state,cover):
    require(m.guard_rho==.5 and m.tau==m.e*2==.5 and m.late==m.e==.25 and
            m.pickup_r==.09375 and m.title_excluded==0.,'Frozen combined conditions')
    due = state[19]
    committed2 = (due-(1.-m.late)*state[5])/m.late
    require(min(m.c0.q,due,committed2,m.loss)>0., 'Positive inherited contracts')
    floor = trial.guard.cover(m,due)
    carried = m.e*due/m.loss + m.pickup_r*committed2
    seller = .5*(1.-m.tau)*(1.-m.e)*due/m.loss
    survey = cover*m.c0.q
    gap = (survey-carried-seller)/m.c0.q
    np.testing.assert_allclose([state[18]+carried,floor,(state[18]-floor)/m.c0.q],
                               [survey,seller,gap],atol=1.e-11,rtol=0.)
    available = bool(state[18]>=floor)
    require(abs(gap)>1.e-10 and available==(gap>0.), 'No roundoff-dependent opening classification')
    return dict(available=available,gap=float(gap),cover=float(cover),
                needed=float((carried+seller)/m.c0.q))


def run(base,root,old,dest,rule,lane,action):
    require(rule in P['rules'] and lane in range(4) and
            not any(dest.resolve().is_relative_to(p.resolve()) for p in (ROOT,base,old,root)),
            'Private separate registration for the interrupted treatment')
    verify = action=='verify'
    stamp = fingerprints(FILES)
    t,get,origin = trial.source(base,root,rule,ARM,'B' if verify else 'A',lane)
    prior = old/ARM/rule/f'lane{lane}'
    folder = dest/ARM/rule/f'lane{lane}'
    header = dict(id=620,arm=ARM,rule=rule,lane=lane,origin=origin,sha256_lf=stamp)
    require(prior.resolve()==old.resolve()/ARM/rule/f'lane{lane}' and
            folder.resolve()==dest.resolve()/ARM/rule/f'lane{lane}', 'Private lane paths')
    if prior.exists():
        require(read(prior/'registration.json')==dict(header,id=611,sha256_lf=fingerprints(trial.FILES)),
                'Identical upstream #611 signature')
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',header)
    require(read(folder/'registration.json')==header,'No drift')
    entries=[]
    for d,k in trial.base_solver.lag.pairs(lane):
        key,x,v,sha = get(d,k)
        previous = prior/d/f'pair{k}'
        fresh = folder/d/f'pair{k}'
        for a,b in ((previous,prior),(fresh,folder)):
            require(a.resolve()==b.resolve()/d/f'pair{k}', 'No redirected witness')
        with trial.guard.installed(t,ARM):
            test = screen(t.m,x[0][0],key['cover'])
        item = dict(day=d,pair=k,source=sha,opening=test)
        existing = (previous/'audit.json').exists()
        if previous.exists() and not existing:
            trial.seals._members(previous)
        if not test['available']:
            require(not existing and not fresh.exists(),'Opening inadmissible before any decision')
            item.update(outcome='opening_rejected',passed=False,reused=False)
        else:
            p = previous if existing else fresh
            if existing:
                require(not fresh.exists(),'Never replace an existing attempt')
            if not verify and not (p/'audit.json').exists():
                trial.attempt(t,p,ARM,key,x,v,sha)
            report,_=trial.replay(t,p,ARM,key,x,v,sha,verify)
            item.update(reused=existing,sha=digest(p/'audit.json'),passed=report['passed'])
            outcome,errors = checks._attempt(p,ARM,item,sha)
            item.update(outcome=outcome,exceptions=errors)
        entries.append(item)
        print('record',action,ARM,rule,lane,d,k,item['outcome'],flush=True)
    require(stamp==fingerprints(FILES) and len(entries)==44, 'Frozen file set and complete declaration')
    if not verify and not (folder/'index.json').exists():
        write_json(folder/'index.json',dict(header,entries=entries))
    review = trial.base_solver.certify(folder,header,entries)
    review['opening_rejected'] = sum(not x['opening']['available'] for x in entries)
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',review)
        require(read(folder/'review.json')==review,'Independent rejection and replay')
    print('complete',action,ARM,rule,lane,review['passed'],review['opening_rejected'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for opt in ('base','root','old','dest'):
        cli.add_argument('--'+opt,type=Path,required=True)
    cli.add_argument('--rule',choices=P['rules'],required=True)
    cli.add_argument('--lane',choices=range(4),type=int,required=True)
    cli.add_argument('--action',choices=('run','verify'),required=True)
    run(**vars(cli.parse_args()))
