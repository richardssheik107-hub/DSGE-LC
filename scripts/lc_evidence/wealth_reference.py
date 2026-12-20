"""Unchanged R26 on identical fresh and persistent tapes. No second center or parameter changes."""
import argparse
import json
from pathlib import Path

from . import wealth_rule as wr
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

rr = wr.rr
FILES = [*wr.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_wealth_reference_20261220.json'


def validate(record):
    check_hashes(record,FILES)
    require(record['plan']==wr.PLAN and record['weight']==wr.rp.reference()['weights']['7'],'Plan')
    sets = wr.new_tapes()
    require(list(record['paths'])==[k for k,_,_ in sets],'Tape groups')
    for k,_,tape in sets:
        t = record['paths'][k]
        require(t['requested']==tape.size==t['after_stop']+t['attempted'] and
                t['attempted']==t['failed_rows']+t['passed']==t['domain_stops']+t['audited']
                and bool(t['failed_rows'])==bool(t['failed_paths']),'Coverage')
        if not t['failed_rows']:
            require(t['peak']<=rr.PLAN['limit'] and t['minimum_slack']>0
                    and t['settlement']<=rr.PLAN['settlement'] and not t['after_stop'],'Gate')
    return record


def run(folder,out):
    directory = private_directory(out)
    sig = fingerprints(FILES)
    key = folder/'order7.npz'
    weight = digest(key)
    require(weight==wr.rp.reference()['weights']['7'],'Not the frozen single-center case')
    m = rr.guard.engine().load(key)
    f = wr.rat.Frozen(m,True)
    raw,log,paths = [],[],{}
    for name,initial,tape in wr.new_tapes():
        log.extend(dict(group=name,path=i,initial=initial,tape=json.dumps(u.tolist()))
                   for i,u in enumerate(tape))
        t = paths[name] = rr.follow(m,f,name,initial,tape,raw,[])
        print(name,t['passed'],t['failed_paths'],t['peak'],flush=True)
    result = validate(dict(sha256_lf=sig,plan=wr.PLAN,weight=weight,paths=paths))
    return finish(directory,result,{'observations.csv':raw,'tapes.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.out or a.folder:
        require(a.folder and a.out,'Both directories required')
        v = run(a.folder,a.out)
        if a.publish:
            write_json(OUT,v)
    else:
        require(not a.publish,'Recompute first')
        v = validate(read(OUT))
    print([t['failed_rows'] for t in v['paths'].values()])
