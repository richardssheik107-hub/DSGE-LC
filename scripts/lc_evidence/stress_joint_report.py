"""Compare archived bridge controls with seven systems solved against the same C continuation."""
import argparse
from pathlib import Path

import numpy as np

from . import stress_joint_check as joint, stress_verify as old
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*joint.FILES,*old.FILES,old.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_stress_joint_20261220.json'


def validate(v):
    source = old.validate(read(old.OUT))
    old.validate(v,joint.EXPECTED,FILES)
    require(v['weights']==source['weights']==joint.PLAN['weights'] and v['freeze']==source['freeze']
        and v['original']==source['original'] and v['fit']==source['fit'],'Changed C')
    require(len(v['change'])==7 and v['n']==59136,'Joint replay')
    for i,row in enumerate(v['change']):
        require(row['arm']==i and row['scaled']<=joint.PLAN['scaled'] and
            row['prior_rejected']==source['bridges'][i]['layers'][2]['failed'],'Old handoff')
    return v


def report(base,lab,out):
    sig = fingerprints(FILES)
    root = lab/'扩展重解'
    folder = root/'验证'
    a = read(folder/'design.json')
    idx = read(folder/'index.json')
    check_hashes(a,joint.FILES)
    m,meta = joint.new.trainer.load(base,lab)
    rules,starts = joint.reconstructed(m,root)
    require(idx['design']==digest(folder/'design.json') and a['plan']==joint.PLAN and
        a['weights']==meta['weights'] and a['freeze']==digest(lab/'扩展训练/freeze.json') and
        a['rules']==rules and a['cases']==starts,'New archive')
    trees = old.boundaries(folder,idx,a)
    groups,table = old.blocks(m,folder,idx,a,suite=joint)
    source = old.validate(read(old.OUT))
    require(source['archive']==digest(lab/'扩展验证/index.json'),'Original C test')
    _,earlier = joint.path.design(m,lab/'三期复核')
    traces,change = [],[]
    for arm,rule in enumerate(rules):
        summary = dict(**rule,prior_rejected=source['bridges'][arm]['layers'][2]['failed'])
        for v in joint.path.KEYS:
            x,y = [np.array([subset[f'{arm}_{k}']['levels'][v] for k in range(256)])
                   for subset in (earlier,starts)]
            summary[v] = float(abs(y-x).max())
            traces.extend(dict(arm=arm,variable=v,date=t,original=x[:,t].mean(),
                               corrected=y[:,t].mean(),max_change=abs(y[:,t]-x[:,t]).max()) for t in range(3))
        change.append(summary)
    result = validate(dict(sha256_lf=sig,freeze=a['freeze'],weights=meta['weights'],original=source['original'],
        archive=digest(folder/'index.json'),tree_ledger=digest(root/'联立/index.json'),
        n=idx['n'],bad=idx['failed'],bridges=trees,groups=groups,fit=source['fit'],change=change,
        passed=all(z['passed'] for z in trees) and idx['failed']==0))
    return finish(private_directory(out),result,{'blocks.csv':table,'decisions.csv':traces})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','lab','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'All inputs')
        rec = report(**args)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Publish only new runs')
        rec = validate(read(OUT))
    print(rec['passed'],rec['n'],rec['bad'],max(z['peak'] for z in rec['groups']))
