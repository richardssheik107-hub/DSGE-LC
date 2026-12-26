"""#544. Replace one inherited plan with an earlier published plan/volume ratio."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from . import (delivery_horizon_signs as h, delivery_informed_vintage as data,
               delivery_informed_verify as verify)
from .record import (ROOT, read, digest, fingerprints, private_directory,
                     require, write_json)

a,b = h.a,h.b
REG = ROOT/'references/lc_evidence_delivery_informed_20261226.json'
FILES = list(dict.fromkeys([*h.FILES,*data.FILES,*verify.FILES,REG,Path(__file__).resolve()]))


def calendar(info,observations):
    require(len(observations)==21 and set(observations)=={m for m,z in info.items() if z['where']=='book'},
            'Dated book only')
    seen = set()
    for m,news in observations.items():
        row = info[m]
        require(news['first']==row['first'] and news['dates']==row['dates']
                and news['cover']==row['amount'] and np.isfinite(news['ratio']) and news['ratio']>0.
                and news['first'] not in news['dates'] and not seen.intersection(news['dates']),
                'Use only earlier plan, no new opening')
        seen.update(news['dates'])
    require(seen==set(b.DATES),'All real market targets')


def system(study,base,ix,mode,version):
    require(read(REG)['id']==544 and a.H==4,'Fixed experiment')
    t,info,archive,indices,stamp = h.cv.sol.inputs(study,base,version,ix,mode)
    news = data.observations(study,version)
    calendar(info,news)
    stamp = dict(stamp,sha256_lf=fingerprints(FILES),leaf=h.certificate(t,base))
    return t,info,news,archive,indices,stamp


def root(t,key):
    # Construct the shift independently of the second inspection.
    x = a.root(t,key['cover'],key['sign'],1.)
    require(x[4]==x[17] and abs(x[4]-t.m.c0.q)<=1e-11,'Original neutral plan')
    x[17] = x[4]*key['ratio']
    h.cv.rr.close(x,verify.root(t,key['cover'],key['sign'],key['ratio']),1e-11)
    return x


def solve(t,folder,key,guess):
    private_directory(folder)
    rec = dict(key=key,passed=False)
    t.trace = []
    t.s = root(t,key)
    try:
        with np.errstate(all='raise',under='ignore'):
            with h.speed.accelerated(t) as counters:
                x,v = t.correct(a.H,[q.copy() for q in guess])
        rec['artifact'] = a.s.deep.snapshot(folder/'solution.npz',x,v)
        rec['counters'] = counters
        checks = verify.verify(t,x,v,key['cover'],key['sign'],key['ratio'])
        rec.update(checks=checks,passed=all(y['passed'] for y in checks))
    except (ArithmeticError,AssertionError,RuntimeWarning,ValueError,np.linalg.LinAlgError) as error:
        rec.update(failure=type(error).__name__,detail=str(error)[:256])
    rec['trace'] = t.trace
    write_json(folder/'audit.json',rec)


def load(t,folder,key,recheck):
    z = read(folder/'audit.json')
    target = folder/'solution.npz'
    require(z['key']==key and type(z['passed']) is bool and target.exists()==('artifact' in z),
            'Frozen input and retained attempt')
    if 'artifact' not in z:
        require(not z['passed'] and 'failure' in z,'Explicit missing tree')
        return z,None
    require(digest(target)==z['artifact'],'Receipt and controls')
    if 'failure' in z:
        require(not z['passed'],'Failure misclassified')
        return z,None
    with np.load(target,allow_pickle=False) as arr:
        require(set(arr.files)=={w+str(j) for w in 'xv' for j in range(a.H+1)},'Full witness')
        x,v = [[arr[w+str(j)] for j in range(a.H+1)] for w in 'xv']
    t.s = root(t,key)
    for left,right in zip(x,b.states(t,v),strict=True):
        h.cv.rr.close(left,right,1.e-11)
    checks = z['checks']
    k = key['sign']
    require([y['sign'] for y in checks]==[k,k-1] and z['passed']==all(y['passed'] for y in checks)
            and z['trace'][-1]['limit']==checks[0]['limit']
            and all(y['scan']['branches']==9360 for y in checks),'Same full signed decisions')
    if recheck:
        require(checks==verify.verify(t,x,v,key['cover'],k,key['ratio']),'Original recheck, controls fixed')
    return z,(x,v) if z['passed'] else None


def process(t,src,info,news,indices,stamp,dest,m,j,action):
    item = news[m]
    prior = h.seed(t,src,info[m],m,j,indices[j])
    require(prior is not None,'Signed #489 witness required')
    full = item['ratio']
    events = []
    def trial(name,ratio,artifact,guess):
        where = dest/m/f'pair{j}'/name
        key = dict(month=m,sign=2*j+1,attempt=name,news=item,cover=item['cover'],ratio=ratio,
                   previous=artifact,**stamp)
        if action=='run' or (action=='resume' and not (where/'audit.json').exists()):
            solve(t,where,key,guess)
        z,tree = load(t,where,key,action=='verify')
        events.append(dict(name=name,receipt=digest(where/'audit.json'),passed=z['passed']))
        return z,tree
    final,tree = trial('direct',full,prior[2],prior[1])
    if tree is None:
        half,intermediate = trial('half',0.5*(1.+full),prior[2],prior[1])
        if intermediate is not None:
            final,tree = trial('retry',full,half['artifact'],intermediate[1])
    require(final['key']['ratio']==full and final['key']['attempt']!='half','Full plan only')
    return dict(month=m,pair=j,events=events,passed=final['passed'],selected=final['key']['attempt']),tree


def run(study,base,dest,ix,mode,action,stop=None):
    path = b.group(dest,ix,mode,a.H)
    require(not path.resolve().is_relative_to(ROOT) and path.resolve().is_relative_to(base.resolve())
            and (action!='run' or not path.exists()),'Fresh private run')
    version = 'B' if action=='verify' else 'A'
    t,info,news,src,indices,stamp = system(study,base,ix,mode,version)
    log = []
    for m in sorted(news):
        for j in range(8):
            item,_ = process(t,src,info,news,indices,stamp,path,m,j,action)
            log.append(item)
            print('case',ix,mode,m,j,item['passed'],item['selected'],datetime.now().isoformat(),flush=True)
            if stop and len(log)>=stop:
                return
    index = dict(**stamp,events=log)
    require(len(log)==168 and stamp['sha256_lf']==fingerprints(FILES),'All assigned trials')
    if action in ('run','resume') and not (path/'index.json').exists():
        write_json(path/'index.json',index)
    require(read(path/'index.json')==index,'Reproduce ordered trials and failed cases')
    if action=='verify':
        seal = dict(edition='B',first=digest(path/'index.json'),accepted=sum(z['passed'] for z in log))
        if not (path/'review.json').exists():
            write_json(path/'review.json',seal)
        require(read(path/'review.json')==seal,'Reproduced inspection receipt')
    print('complete',action,ix,mode,len(log),sum(z['passed'] for z in log),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('study','base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--action',choices=('run','verify','resume'),required=True)
    cli.add_argument('--stop',type=int,help='Unsealed prefix for smoke tests')
    run(**vars(cli.parse_args()))
