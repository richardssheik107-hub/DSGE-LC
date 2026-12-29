"""#785. Same total demand news at the original D openings, split over two dates."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import (dispatch_gap_review as control, dispatch_local_resolve as direct,
               dispatch_buffer_metrics as metrics, dispatch_split_audit as audit)
from .record import ROOT, read, write_json, digest, fingerprints, require


REG = ROOT/'references/lc_evidence_dispatch_split_demand_20261229.json'
FILES = list(dict.fromkeys([*control.FILES,control.PUBLIC,*direct.FILES,*metrics.FILES,
                            *audit.FILES,REG,Path(__file__).resolve()]))
DAYS = ('2024-11','2025-03','2025-08','2025-11','2025-12','2026-04')
FOCUS = ('2024-11','2025-08','2025-11','2025-12')
CONTRAST = ('2025-03','2026-04')
FIRST = (DAYS[0],0)
canonical = direct.pilot.canonical
saved = direct.retained


def signature():
    spec = read(REG)
    require(spec['id']==785 and tuple(spec['dates'])==DAYS and tuple(spec['focus'])==FOCUS
            and tuple(spec['contrast'])==CONTRAST and tuple(spec['pilot'])==FIRST
            and spec['pairs']==list(range(8)) and spec['limits']==dict(tol=1.e-8,internal=1.e-10,
            iterations=18,backtrack=10,market=.01,score_tie=1.e-10),'Single matched news pilot')
    return canonical(fingerprints(FILES))


def ready(lab,edition):
    path = lab/'review783'
    report = read(control.PUBLIC)
    control.verify(report)
    require(read(path/'summaryA.json')==read(path/'summaryB.json')==report and
            digest(path/'detailsA.json')==digest(path/'detailsB.json')==report['details'],
            'Historical alternatives and private measurement controls')
    raw = read(path/f'details{edition}.json')
    require(tuple(raw['clock']['survive_dates'])==FOCUS and
            all(report['common']['strict'][rule]['persistent_positive']==4
                and set(CONTRAST)<=set(raw['arms']['rules'][rule]['modes']['strict']['pb_monthly_misses'])
                for rule in ('i3_near','i3_free')),'Known price gaps and reverse controls')
    return report['details']


def root(x,shock):
    require(x.shape==(27,) and x[24]==0. and abs(x[0]-x[23]-shock)<1.e-12,
            'Single primitive demand innovation around the inherited history')
    start = x.copy()
    start[0] = x[23]+.5*shock
    return start


@contextmanager
def treatment(t,opening,key):
    """Change the new signal only, leaving all fitted constants and the terminal rule alone."""
    m,b,prior = t.m,t.m.base_model,t.s
    par = direct.pilot.par
    before,constants = par._fixed(t),par.values(t)
    require(t.lam==1. and t.ix==1 and t.mode=='near' and
            not any(k in vars(m) for k in ('now','later','end','p','primitive')) and
            m.p is b.p and (m.now,m.later,m.end)==(1.,0.,0.) and m.p.shock_persistence[0]==.8
            and np.array_equal(prior,opening),'Unmodified D anchor')
    p,primitive = b.p,tuple(b.primitive)
    now,later = b.now,b.later
    u = primitive[0]*m.eps[key['sign'],0]
    new = root(opening,u)
    changed = replace(p,shock_scales=(.5*primitive[0],*primitive[1:])).validate()
    try:
        b.now,b.later,b.p = .5,.5,changed
        t.s = new.copy()
        require(m.p is changed and (m.now,m.later,m.end)==(.5,.5,0.) and
                tuple(m.primitive)==primitive and par.values(t)==constants and
                np.array_equal(t.s[1:],opening[1:]),'Same history and total innovation')
        yield new
    finally:
        b.now,b.later,b.p = now,later,p
        t.s = prior
        require(par._fixed(t)==before and m.p is p and tuple(m.primitive)==primitive
                and par.values(t)==constants,'Original transition restored')


def one(folder,t,x,v,j,key,entry,edition):
    verify = edition=='B'
    t.s = x[0][0].copy()
    require(t.measure(x,v)['limit']<=1.e-8,'Original signed baseline')
    faces = direct.pilot.obs.faces(t,x,v)
    frozen = audit.freeze(t,t.s,key)
    init = folder/'registration.json'
    if not verify and not init.exists():
        write_json(init,entry)
    require(read(init)==entry,'Identical original control and kernel')
    trial_file = folder/'trial.json'
    with treatment(t,x[0][0],key) as opening:
        if not verify and not trial_file.exists():
            attempt = direct.attempt(t,folder,v,j,opening,faces)
            require(signature()==entry['source'],'No source change during direct correction')
            write_json(trial_file,attempt)
        trial = read(trial_file)
        solution = direct.replay(t,folder,trial,v,j,opening,faces)
        print('Solved',trial['numerical'],len(trial['trace'])-1,flush=True)
        if verify:
            checks = [] if solution is None else audit.verify(t,*solution,key,frozen)
            ok = bool(trial['numerical'] and len(checks)==2 and
                      all(r['passed'] and r['branches']==9360 for r in checks))
            require(signature()==entry['source'],'Same independent audit')
            saved(folder/'verify.json',dict(input=entry,trial=digest(trial_file),checks=checks,passed=ok))
            print('Accepted',ok,flush=True)


def run(lab,edition,pilot=False,lane=None):
    code = signature()
    study,output = lab.parent.parent,lab/'split785'
    require(edition in ('A','B') and not output.is_relative_to(ROOT) and output.resolve()==output and
            ((pilot and lane is None) or (not pilot and lane in range(8))),'Private pilot or lane')
    witness = ready(lab,edition)
    if not pilot:
        first = read(output/FIRST[0]/'pair0'/'verify.json')
        require(first['passed'] and first['input']['source']==code,'First signed test before remaining pairs')
    slot = 0 if pilot else lane
    tasks = [d for d in DAYS if ((d,slot)==FIRST)==pilot]
    source = direct.pilot.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                         edition,slot,8)
    for d,k,j,t,(x,v),seal,_,key in source:
        if d not in tasks:
            continue
        require(k==slot and tasks[0]==d and j==1,'Fixed dates and full controls')
        print(edition,d,k,flush=True)
        folder = output/d/f'pair{k}'
        with direct.original.model.installed(t,'both'),direct.pilot.tangent.parallel._single_thread(),\
                np.errstate(all='raise',under='ignore'):
            entry = dict(id=785,source=code,origin=seal,prior=witness,layer=j)
            one(folder,t,x,v,j,key,entry,edition)
        tasks.pop(0)
        if not tasks:
            break
    source.close()
    require(not tasks,'Every planned start included')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    select = cli.add_mutually_exclusive_group(required=True)
    select.add_argument('--pilot',action='store_true')
    select.add_argument('--lane',type=int,choices=range(8))
    run(**vars(cli.parse_args()))
