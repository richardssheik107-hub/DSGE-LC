"""#571. Independent conditional-mean sensitivity at a single-lag scale."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from . import delivery_memory_solve as prev
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_delivery_lag_20261226.json'
FILES = list(dict.fromkeys([*prev.FILES,REG,Path(__file__).resolve()]))
DAYS = prev.DAYS
LANES = 4


def proposal(t,terms):
    m = t.m
    rho,cost = m.p.shock_persistence[:2]
    a,b = m.primitive[:2]
    radius = [(rho*m.now+m.later)*a,cost*b]
    np.testing.assert_allclose(radius,prev.verify.bounds(t)*np.array([1.-rho,1.-cost]),
                               rtol=0.,atol=1.e-12)
    require(min(radius)>0. and set(terms)==set(DAYS),'Registered scales and full cohort')
    adjusted = {}
    for d,x in terms.items():
        response = prev.support.box.inspect(x['slope'],x['gap'],radius)
        adjusted[d] = dict(x,radii=radius,response=response)
    return adjusted


def prepare(base,ix,mode,edition):
    require(read(REG)['id']==571 and len(DAYS)==22,'Fixed one-lag design')
    t,source,stamp,news,terms = prev.prepare(base,ix,mode,edition)
    updated = proposal(t,terms)
    seal = dict(stamp,id=571,sha256_lf=fingerprints(FILES))
    def obtain(d,k):
        old,x,v = source(d,k)
        delta = updated[d]['response']['nearest']['control']
        key = dict(old,**seal,delta=delta)
        prev.identity(t,x[0][0],prev.root(t,key,1.),delta)
        return key,x,v
    return t,obtain,seal,news,updated


def pairs(lane):
    require(type(lane) is int and 0<=lane<LANES,'One fixed lane')
    return [(d,k) for d in DAYS for k in range(lane,8,LANES)]


def run(base,dest,ix,mode,lane,action):
    folder = prev.path(dest,ix,mode,lane)
    require(folder.resolve().is_relative_to(base.resolve()) and not folder.resolve().is_relative_to(ROOT)
            and (action!='run' or not folder.exists()),'Separate study outside Git')
    t,source,seal,_,_ = prepare(base,ix,mode,'B' if action=='verify' else 'A')
    log = []
    for d,k in pairs(lane):
        key,x,v = source(d,k)
        p = folder/d/f'pair{k}'
        if action=='run' or (action=='resume' and not (p/'audit.json').exists()):
            prev.attempt(t,p,key,v)
        r,_ = prev.load(t,p,key,action=='verify')
        log.append(dict(day=d,pair=k,passed=r['passed'],receipt=digest(p/'audit.json')))
        print('record',action,ix,mode,lane,d,k,r['passed'],len(r['steps']),datetime.now().isoformat(),flush=True)
    require(seal['sha256_lf']==fingerprints(FILES) and len(log)==44,'Full receipt')
    record = dict(**seal,lane=lane,items=log)
    if action!='verify' and not (folder/'index.json').exists():
        write_json(folder/'index.json',record)
    require(read(folder/'index.json')==record,'Same inputs and ordered attempts')
    if action=='verify':
        report = dict(first=digest(folder/'index.json'),edition='B',accepted=sum(v['passed'] for v in log))
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',report)
        require(read(folder/'review.json')==report,'Recheck statement')
    print('verified',action,ix,mode,lane,len(log),sum(v['passed'] for v in log),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--lane',type=int,choices=range(LANES),required=True)
    cli.add_argument('--action',choices=('run','verify','resume'),required=True)
    run(**vars(cli.parse_args()))
