"""Exhaust the next dynamic layer after the three jointly solved decisions."""
import argparse
from pathlib import Path

import numpy as np

from . import extension_read as er
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

ea = er.audit
fa = ea.fa
OUT = VERIFY/'lc_evidence_terminal_sweep_20261223.json'
FILES = [*er.FILES,er.OUT,Path(__file__).resolve()]
PLAN = dict(jobs=er.names(),cases=er.solver.PLAN['cases'],limits=ea.PLAN['limits'],
            branches=4096,after=65536,probes=ea.PROBE,
            scope='All fourth decisions with all fifth-date successors. No fifth-date Euler claim.')


def replay(m,f,x,v,case):
    ea.check_pairing(m,x,v,case)
    for t in range(3):
        z = ea.branch(m,x,v,case,t)
        x = m.successors(x,z).reshape(-1,m.ns)
    ids = ea.groups(3)
    terminal = ea.cr.repeat_controls(m,f,x,ids)
    records = [None]*4096
    for start in range(0,512,32):
        take = np.flatnonzero((ids>=start)&(ids<start+32))
        parent = {k:b[take] for k,b in terminal.items()}
        state = x[take]
        y = m.successors(state,parent)
        label = (ids[take,None]-start)*8+np.arange(16)[None,:]//2
        child = ea.cr.repeat_controls(m,f,y,label.ravel())
        flat = y.reshape(-1,m.ns)
        current,following = fa.detail(m,state,parent),fa.detail(m,flat,child)
        rr = fa.branches(m,state,parent,y,child,current,following)
        for j,(idx,r) in enumerate(zip(take,rr,strict=True)):
            require(records[idx] is None,'Duplicate')
            sl = slice(16*j,16*(j+1))
            r.update(at=int(idx),signed=r['raw'][r['binding']],
                     ledger=float(following['peak'][sl].max()),
                     end_slack=float(following['floor'][sl].min()),
                     end_cash=float(abs(child['settlement_error'][sl]).max()))
            r['valid'] = ea.accepted(r['peak'],r['floor'],r['settlement'])
            if not r['valid']:
                r['state'] = x[idx].tolist()
                r['successors'] = y[j].tolist()
            records[idx] = r
    return records


def pack(rows):
    require([r['at'] for r in rows]==list(range(4096)),'All histories')
    top = max(rows,key=lambda r:r['peak'])
    for r in rows:
        require(r['peak']==max(map(abs,r['raw'].values()))>=r['ledger'] and
                r['end_slack']>=r['floor'] and r['end_cash']<=r['settlement'],'Terminal coverage')
    return dict(n=len(rows),critical=top['at'],binding=top['binding'],signed=top['signed'],
                peak=top['peak'],cash=max(r['settlement'] for r in rows),
                slack=min(r['floor'] for r in rows),ledger=max(r['ledger'] for r in rows),
                cross=max(r['raw']['reduced_crosscheck'] for r in rows),
                failed=[r['at'] for r in rows if not r['valid']],
                probes=max(rows[i]['peak'] for i in PLAN['probes']),
                forecast=float(np.mean([r['forecast'] for r in rows])),
                premium=float(np.mean([r['premium'] for r in rows])))


def run(root,src,out,key):
    private_directory(out)
    source = er.validate(read(er.OUT))['records'][key]
    require(source['controls']==digest(src/'receding.npz'),'Controls')
    m,f = er.solver.c.load(root,er.solver.PLAN['roles'][source['role']])
    x = er.solver.exp.setup(m,'base',source['index'])[0][None]
    record = dict(key=key,plan=PLAN,sha256_lf=fingerprints(FILES),controls=source['controls'],cases={})
    with np.load(src/'receding.npz',allow_pickle=False) as data:
        for case in PLAN['cases']:
            rr = replay(m,f,x,data[case],case)
            report = pack(rr)
            path = out/(case+'.json')
            write_json(path,rr)
            report['sha256'] = digest(path)
            record['cases'][case] = report
            print(key,case,report['peak'],len(report['failed']),report['critical'],flush=True)
    write_json(out/'audit.json',record)


def validate(v):
    check_hashes(v,FILES)
    ref = er.validate(read(er.OUT))
    require(v['plan']==PLAN and list(v['results'])==PLAN['jobs'],'Jobs')
    for key,rec in v['results'].items():
        check_hashes(rec,FILES)
        prior = ref['records'][key]
        require(rec['key']==key and rec['plan']==PLAN and rec['controls']==prior['controls']
                and list(rec['cases'])==PLAN['cases'],'Audit identity')
        for case,z in rec['cases'].items():
            prev = prior['cases'][case]
            n = z['n']
            bad = z['failed']
            require(n==PLAN['branches'] and n*16==PLAN['after'] and z['critical'] in range(n) and
                    bad==sorted(set(bad)) and set(bad)<=set(range(n)) and
                    abs(z['signed'])==z['peak']>=max(z['ledger'],z['cross'],z['probes']) and
                    0.<=min(z['ledger'],z['cash'],z['cross']) and
                    ea.accepted(z['peak'],z['slack'],z['cash'])==(not bad),'Acceptance')
            close(z['probes'],prev['probes']['peak'],1.e-13)
            close(z['premium'],z['forecast']-prev['t3']['mean']['forward'],1.e-12)
    return v


def collect(out):
    records = {}
    for key in PLAN['jobs']:
        d = out/key
        record = read(d/'audit.json')
        for case,r in record['cases'].items():
            file = d/(case+'.json')
            require(digest(file)==r['sha256'] and {**pack(read(file)),'sha256':r['sha256']}==r,'Replay')
        records[key] = record
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),results=records))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('root','src','out'):
        cli.add_argument('--'+name,type=Path,required=name=='out')
    cli.add_argument('--key',choices=PLAN['jobs'])
    cli.add_argument('--publish',action='store_true')
    cfg = cli.parse_args()
    if cfg.publish:
        write_json(OUT,collect(cfg.out))
    else:
        run(cfg.root,cfg.src/cfg.key,cfg.out/cfg.key,cfg.key)
