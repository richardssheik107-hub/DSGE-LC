"""Independent audit of the saved three-date equilibrium. Retain all failures."""
import argparse
from pathlib import Path

import numpy as np

from . import extension_audit as audit, notice_extension as solver
from .record import VERIFY, check_hashes, digest, fingerprints, private_directory, read, require, write_json

OUT = VERIFY/'lc_evidence_notice_extension_20261223.json'
FILES = list(dict.fromkeys([*solver.FILES,*audit.FILES,Path(__file__).resolve()]))
PLAN = dict(solve=solver.PLAN,assessment=audit.PLAN)


def run(root,src,out):
    private_directory(out)
    job = read(src/'solve.json')
    check_hashes(job,solver.FILES)
    index,role = job['index'],job['role']
    require(job['plan']==solver.PLAN and job['controls']==digest(src/'receding.npz') and
            index in solver.PLAN['initial'] and role in solver.PLAN['roles'],'Saved policy')
    m,f = solver.c.load(root,solver.PLAN['roles'][role])
    x = solver.exp.setup(m,'base',index)[0][None]
    entry = dict(plan=PLAN,role=role,index=index,sha256_lf=fingerprints(FILES),
                 source=digest(src/'solve.json'),controls=job['controls'],trace=job['trace'],
                 notice=job['notice'],dated=job['dated'],cases={},files={})
    with np.load(src/'receding.npz',allow_pickle=False) as saved:
        require(saved.files==solver.PLAN['cases'],'Control set')
        for case in saved.files:
            summary,private = audit.audit(m,f,x,saved[case],case)
            file = out/(case+'.json')
            write_json(file,private)
            entry['cases'][case] = summary
            entry['files'][file.name] = digest(file)
            print(role,index,case,summary['passed'],summary['peak'],summary['peak_group'],flush=True)
    write_json(out/'audit.json',entry)


def names():
    return [f'{role}_{sign}' for role in solver.PLAN['roles'] for sign in solver.PLAN['initial']]


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['records'])==names(),'Records')
    for label,entry in v['records'].items():
        check_hashes(entry,FILES)
        require(label==f"{entry['role']}_{entry['index']}" and entry['plan']==PLAN and
                list(entry['cases'])==list(entry['trace'])==solver.PLAN['cases'] and
                list(entry['files'])==[k+'.json' for k in solver.PLAN['cases']],'Cases')
        for case,s in entry['cases'].items():
            log = entry['trace'][case]
            require(s['case']==case and 1<=len(log)<=solver.PLAN['rounds']+1,'Trace')
            for item in log:
                vals = np.array([item['raw'],item['scaled']])
                require(vals.shape==(2,3) and np.isfinite(vals).all() and vals.min()>=0,'Iteration')
            audit.validate(s)
    return v


def collect(folder):
    records = {}
    for label in names():
        d = folder/label
        info = read(d/'audit.json')
        require(all(digest(d/name)==h for name,h in info['files'].items()),'Private evidence changed')
        records[label] = info
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),records=records))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('root','src','out'):
        cli.add_argument('--'+name,type=Path,required=name=='out')
    cli.add_argument('--publish',action='store_true')
    arg = cli.parse_args()
    if arg.publish:
        write_json(OUT,collect(arg.out))
    else:
        run(arg.root,arg.src,arg.out)
