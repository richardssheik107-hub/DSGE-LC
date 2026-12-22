"""Held fixed extremes and a simultaneous sign reversal. No path selection."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

from . import contract_pool_audit as pool
from .record import VERIFY, check_hashes, fingerprints, read, require, write_json

dp = pool.dp
NAMES = [*dp.rd.CASES,'pool']
FILES = [*pool.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_dispatch_runs_20261222.json'
PLAN = dict(horizon=69,flip=34,designs=dict(dp.PLAN['designs'],pool=pool.cp.CASE),
            limit=dp.PLAN['limit'],settlement=dp.PLAN['settlement'],checks=dp.PLAN['checks'],
            note='All sixteen constant sign histories. Repeat all sixteen with a single '
                 'simultaneous reversal after 34 months. Deliberate extremes, not typical paths.')


def tapes():
    s = np.arange(16)[:,None]
    t = np.arange(PLAN['horizon'])
    # The inherited name matched retains the direct 256-branch checks on row 0.
    yield 'matched',np.broadcast_to(s,(16,len(t)))
    yield 'turn',np.where(t<PLAN['flip'],s,15-s)


def driver(name):
    require(name in NAMES,'Unknown design')
    if name=='pool':
        m = pool.driver()
    else:
        spec = importlib.util.spec_from_file_location(__package__+'._extreme',dp.__file__)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    m.PLAN,m.FILES,m.tapes = PLAN,FILES,tapes
    return m


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==NAMES,'Plan')
    for name,c in v['cases'].items():
        require(len(c['policy'])==64 and driver(name).passed(c)==c['accepted'],'Acceptance')
        for tag,tape in tapes():
            a = c['groups'][tag]
            require(a['passed']+a['failed_rows']==a['attempted']==tape.size-a['after_stop']
                    and a['audited']+a['domain_stops']==a['attempted'] and
                    (a['first'] is None)==(a['failed_rows']==0),'Counts')
            if a['passed']==tape.size:
                require(a['peak']<=PLAN['limit'] and a['minimum_slack']>0 and
                        a['settlement']<=PLAN['settlement'],'Tolerance')
    return v


def gather(root):
    cases = {}
    for name in NAMES:
        z,_ = driver(name).archive(root/'压力'/name)
        orig = read(root/'核验'/name/'audit.json')
        require(z['name']==name==orig['name'] and z['policy']==orig['policy'],'Wrong policy')
        cases[name] = {k:z[k] for k in ['policy','direct','groups','accepted','local_sha256']}
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases=cases))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--old',type=Path)
    cli.add_argument('--name',choices=NAMES)
    cli.add_argument('--publish',action='store_true')
    arg = cli.parse_args()
    if arg.name:
        require(not arg.publish and arg.old is not None,'Separate runs from aggregation')
        m = driver(arg.name)
        eng = pool.cp.engine() if arg.name=='pool' else dp.rd.engine(arg.name)
        ref = eng.sr.Starts(eng.CASE)
        require(np.array_equal(ref.eps,-ref.eps[::-1]),'Sign ordering')
        m.replay(arg.name,arg.root/'政策',arg.old,arg.root/'压力'/arg.name)
    else:
        result = gather(arg.root)
        if arg.publish:
            write_json(OUT,result)
        else:
            require(result==read(OUT),'Different stress result')
