"""#558. Re-solve all branches at the single inherited shift selected by #557."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from . import delivery_memory_support as support
from .record import ROOT, read, digest, fingerprints, require, write_json, private_directory, check_hashes

REG = ROOT/'references/lc_evidence_delivery_memory_solve_20261226.json'
FILES = list(dict.fromkeys([*support.FILES,REG,Path(__file__).resolve()]))
old,verify = support.local.old,support.verify
DAYS = tuple(old.b.DATES)


def path(dest,ix,mode,lane):
    return dest/f'i{ix}_{mode}'/f'lane{lane}'


def identity(t,state,new,delta):
    required = state.copy()
    required[[0,23]] += delta[0]
    required[1] += delta[1]
    old.h.cv.rr.close(required,new,1.e-11)
    require(abs((new[0]-new[23])-(state[0]-state[23]))<=1.e-11 and len(new)==27
            and np.all(abs(np.asarray(delta))<=verify.bounds(t)),'Only inherited components change')


def prepare(base,ix,mode,edition):
    require(read(REG)['id']==558,'Original design')
    t,news,original,stamp = support.local.setup(base,ix,mode,edition)
    slopes = base/'开盘切线557'
    audit = base/'历史支撑557'/f'i{ix}_{mode}'/'audit.json'
    proof = read(audit)
    check_hashes(proof,support.FILES)
    supplied = support.inputs.inputs(base.parent,edition)
    measured = support.local.collect(slopes,stamp,news)
    terms = support.subset(t,supplied,measured)
    require(proof['manifest']==digest(slopes/f'i{ix}_{mode}'/'index.json') and
            terms==proof['details'] and support.summary(terms)==proof['summary'],
            'Use only the authenticated fitted inputs and original tangent proposal')
    lookup = {d:m for m,r in news.items() for d in r['dates']}
    require(len(lookup)==22 and set(lookup)==set(DAYS),'Unaltered calendar')
    seal = dict(id=558,ix=ix,mode=mode,origin=stamp['earlier'],local=digest(audit),
                sha256_lf=fingerprints(FILES))
    def inputs(d,k):
        m = lookup[d]
        item = news[m]
        shift = terms[d]['response']['nearest']['control']
        key = dict(**seal,month=m,day=d,layer=item['layers'][d]+1,sign=2*k+1,
                   cover=item['cover'],ratio=item['ratio'],delta=shift)
        x,v = original(m,k)
        identity(t,x[0][0],root(t,key,1.),shift)
        return key,x,v
    return t,inputs,seal,news,terms


def root(t,key,fraction):
    require(fraction in (.5,1.),'Continuation rule')
    return verify.root(t,key['cover'],key['sign'],key['ratio'],fraction*np.asarray(key['delta']))


def probe(t,key,x,v,fraction):
    return verify.verify(t,x,v,key['cover'],key['sign'],key['ratio'],fraction*np.asarray(key['delta']))


def attempt(t,p,key,v):
    private_directory(p)
    rec = dict(key=key,passed=False,steps=[])
    seed = v
    for label,alpha in (('direct',1.),('half',.5),('retry',1.)):
        row = dict(label=label)
        rec['steps'].append(row)
        t.s = root(t,key,alpha)
        t.trace = []
        try:
            with np.errstate(all='raise',under='ignore'):
                with old.h.speed.accelerated(t) as counters:
                    X,V = t.correct(4,[u.copy() for u in seed])
            row['artifact'] = old.a.s.deep.snapshot(p/(label+'.npz'),X,V)
            row['counters'] = counters
            checks = probe(t,key,X,V,alpha)
            row['checks'] = checks
            if all(z['passed'] for z in checks):
                if alpha==1.:
                    rec['passed'] = True
                    break
                seed = V
            elif alpha!=1.:
                break
        except (ValueError,AssertionError,RuntimeWarning,ArithmeticError,np.linalg.LinAlgError) as err:
            row.update(failure=type(err).__name__,detail=str(err)[:250])
            if alpha!=1.:
                break
        finally:
            row['trace'] = t.trace
    write_json(p/'audit.json',rec)


def load(t,p,key,replay=False):
    row = read(p/'audit.json')
    steps = row['steps']
    require(row['key']==key and type(row['passed']) is bool and 1<=len(steps)<=3
            and [z['label'] for z in steps]==['direct','half','retry'][:len(steps)],
            'Fixed inputs, original initialization and continuation order')
    solution = None
    for note in steps:
        tag = note['label']
        f = p/(tag+'.npz')
        require(f.is_file()==('artifact' in note),'Retain all computed candidates')
        if f.is_file():
            require(digest(f)==note['artifact'],'Immutable decision array')
        if 'failure' in note:
            require('checks' not in note and (tag!='half' or len(steps)==2),'Unsuccessful attempt')
            continue
        alpha = .5 if tag=='half' else 1.
        with np.load(f,allow_pickle=False) as w:
            require(set(w.files)=={q+str(j) for j in range(5) for q in 'xv'},'Complete candidate')
            X,V = [[w[q+str(j)] for j in range(5)] for q in 'xv']
        t.s = root(t,key,alpha)
        for left,right in zip(X,old.b.states(t,V),strict=True):
            old.h.cv.rr.close(left,right,1.e-11)
        checks = note['checks']
        require([q['sign'] for q in checks]==[key['sign'],key['sign']-1] and
                checks[0]['limit']==note['trace'][-1]['limit'] and
                all(q['scan']['branches']==9360 for q in checks),'Same full control decisions')
        if replay:
            require(checks==probe(t,key,X,V,alpha),'Independent full signed replay')
        ok = all(q['passed'] for q in checks)
        if alpha!=1.:
            require(ok==(len(steps)==3),'Only admissible continuation seeds')
        elif ok:
            require(note is steps[-1],'Use first valid target')
            solution = X,V
    require(row['passed']==(solution is not None),'No suppressed failures or halfway candidates')
    return row,solution


def run(base,dest,ix,mode,lane,action,stop=None):
    folder = path(dest,ix,mode,lane)
    require(folder.resolve().is_relative_to(base.resolve()) and not folder.resolve().is_relative_to(ROOT)
            and (action!='run' or not folder.exists()),'Separate study outside Git')
    t,source,seal,_,_ = prepare(base,ix,mode,'B' if action=='verify' else 'A')
    log = []
    for d in DAYS:
        for k in range(lane,8,2):
            key,x,v = source(d,k)
            p = folder/d/f'pair{k}'
            if action=='run' or (action=='resume' and not (p/'audit.json').exists()):
                attempt(t,p,key,v)
            r,_ = load(t,p,key,action=='verify')
            log.append(dict(day=d,pair=k,passed=r['passed'],receipt=digest(p/'audit.json')))
            print('record',action,ix,mode,lane,d,k,r['passed'],len(r['steps']),
                  datetime.now().isoformat(),flush=True)
            if stop and len(log)>=stop:
                return
    require(seal['sha256_lf']==fingerprints(FILES) and len(log)==88,'Complete immutable experiment')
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
    cli.add_argument('--lane',type=int,choices=(0,1),required=True)
    cli.add_argument('--action',choices=('run','verify','resume'),required=True)
    cli.add_argument('--stop',type=int,help='Unsealed prefix only')
    run(**vars(cli.parse_args()))
