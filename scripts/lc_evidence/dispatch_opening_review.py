"""Reconcile the #611 and #620 manifests including physically incompatible openings."""
import argparse
from collections import Counter
from pathlib import Path
from . import dispatch_opening as attempt
from .record import ROOT, read, digest, require, write_json, fingerprints

checks,trial = attempt.checks,attempt.trial
ARM=attempt.ARM
FILES = [*attempt.FILES,Path(__file__).resolve()]


def combined(root,rule,origin=None,upstream=None):
    stamp=fingerprints(attempt.FILES)
    bydate,totals,details={},Counter(),[]
    for lane in range(4):
        location=root/'runs620'/ARM/rule/f'lane{lane}'
        old=root/'runs611'/ARM/rule/f'lane{lane}'
        require(location.resolve()==root.resolve()/'runs620'/ARM/rule/f'lane{lane}' and
                old.resolve()==root.resolve()/'runs611'/ARM/rule/f'lane{lane}', 'Private lanes')
        header=read(location/'registration.json')
        if origin is None:
            origin=header['origin']
        require(header==dict(id=620,arm=ARM,rule=rule,lane=lane,origin=origin,sha256_lf=stamp),
                'A registration')
        entries=read(location/'index.json')['entries']
        cert=trial.base_solver.certify(location,header,entries)
        cert['opening_rejected']=sum(not z['opening']['available'] for z in entries)
        require(read(location/'review.json')==cert,'B review and frozen rejections')
        for (d,k),entry in zip(trial.base_solver.lag.pairs(lane),entries,strict=True):
            require((entry['day'],entry['pair'])==(d,k) and
                    (upstream is None or entry['source']==upstream[d,k]),'Roster and opening source')
            op=entry['opening']
            require(type(op['available']) is bool and (op['gap']>0.)==op['available'] and
                    abs(op['cover']-op['needed']-op['gap'])<=1.e-11 and abs(op['gap'])>1.e-10,
                    'Physical opening inequality')
            if d in bydate:
                require(op==bydate[d],'No sign-specific opening exclusions')
            bydate[d]=op
            item=entry['outcome']
            if op['available']:
                require(item in ('inherited','resolved','unaccepted'),'Attempt every feasible opening')
                if upstream is not None:
                    p=(old if entry['reused'] else location)/d/f'pair{k}'
                    require(checks._attempt(p,ARM,entry,upstream[d,k])==(item,entry['exceptions']),
                            'Matching signed attempt')
            else:
                require(item=='opening_rejected' and entry['passed'] is False and 'sha' not in entry,
                        'No decision invented for an incompatible opening')
                for base in (old,location):
                    p=base/d/f'pair{k}'
                    if p.exists():
                        trial.seals._members(p)
            totals[item]+=1
            totals['reused']+=int(entry['reused'])
            details.append(entry)
    require(len(bydate)==22 and len(details)==176 and
            totals['opening_rejected']==8*sum(not op['available'] for op in bydate.values()),
            'No missing pairs')
    return dict(counts=dict(totals),accepted=totals['resolved']+totals['inherited'],
                rejected_months=totals['opening_rejected']//8,entries=details)


def run(base,root,out):
    require(not out.resolve().is_relative_to(ROOT),'Private census only')
    sig=fingerprints(FILES)
    original=fingerprints(trial.base_solver.lag.FILES)
    earlier=fingerprints(trial.base_solver.FILES)
    stamp=fingerprints(trial.FILES)
    result={}
    for rule in attempt.P['rules']:
        origin,identity=checks._identity_source(base,rule,original)
        _,previous=checks._both_source(root/'runs607',rule,origin,identity,earlier)
        result[rule]={ARM:combined(root,rule,origin,previous)}
        for arm in ('quarter','half'):
            lanes=[checks._lane(root/'runs611',arm,rule,i,origin,identity,stamp) for i in range(4)]
            require(sum(len(z['pairs']) for z in lanes)==176,'All original attempts')
            counts={k:sum(a['counts'][k] for a in lanes) for k in checks.TALLIES}
            result[rule][arm]=dict(counts=counts,accepted=sum(z['passed'] for z in lanes),
                                   rejected_months=0,lanes=lanes)
        print(rule,[(k,v['accepted'],v['rejected_months']) for k,v in result[rule].items()],flush=True)
    require(sig==fingerprints(FILES),'No drift')
    receipt=dict(id=620,attempts=2112,sha256_lf=sig,results=result)
    if not out.exists():
        write_json(out,receipt)
    require(read(out)==receipt,'Same private census')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('base','root','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    run(**vars(cli.parse_args()))
