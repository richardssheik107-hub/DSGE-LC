"""#638. Independent whole-tree sensitivity for the first #636 terminal rejection."""
import argparse
from pathlib import Path
import numpy as np

from . import (dispatch_high as high, dispatch_violation as check, dispatch_terminal_parallel as tp,
               dispatch_terminal_guard as guard)
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG=ROOT/'references/lc_evidence_dispatch_terminal_20261228.json'
FILES=list(dict.fromkeys([*check.FILES,*tp.FILES,*guard.FILES,REG,Path(__file__).resolve()]))
six=high.six
PAIR=4


def verify_projection(t,x,v,ids):
    """Differentiate the projected terminal row at every former violation, including interior blocks."""
    require(len(ids)>0 and list(ids)==sorted(set(ids)),'Registered terminal breaches')
    m=t.m
    x,v=x[ids],v[ids]
    slope=tp.parallel.live_tree.P['step']
    widths=t.ns+t.nu
    delta=1j*slope*np.eye(widths)
    maximum=0.
    for j in range(0,len(v),16):
        a,b=x[j:j+16],v[j:j+16]
        X=(a[:,None,:]+delta[:,:t.ns]).reshape(-1,t.ns)
        V=(b[:,None,:]+delta[:,t.ns:]).reshape(-1,t.nu)
        direct=(t.allocation(X,V)['next_bonds'][:,0]-m.p.debt_floors[0])/m.c0.output
        actual=t.residual(X,V)[:,10]
        require(max(direct.real)<0.,'Same negative terminal slack')
        maximum=max(maximum,float(max(abs(direct.real-actual.real))),
                    float(max(abs((actual.imag-direct.imag)/slope))))
    require(maximum<1.e-11,'Terminal derivative on every previously offending branch')
    return maximum


def prepare(base,root,edition):
    t,key,_,reference=high.prepare(base,root,PAIR,edition)
    origin=root/'runs636'/f'pair{PAIR}'
    signed=six.signed(origin,reference)
    control=root/f'violation637_{PAIR}.json'
    diagnosis=read(control)
    require(all(read(root/'runs636'/f'pair{k}'/'review.json')['passed'] for k in range(1,PAIR))
            and not signed['passed'] and diagnosis['receipt']==digest(origin/'review.json')
            and diagnosis['sha256_lf']==fingerprints(check.FILES)
            and diagnosis['summary']==check.summarize(diagnosis['results'])
            and list(diagnosis['summary'])==['debt_W'] and list(diagnosis['summary']['debt_W'])==['6']
            and all(not z['failed'] and list(z['bad'])==['strict'] and z['limit']<=1.e-8
                    for z in signed['checks']),'First rejection isolated to the worker boundary')
    indexes=[q['issues']['debt_W']['6']['rows'] for q in diagnosis['results']]
    require(len(indexes)==2 and indexes[0]==indexes[1],'Same negative locations on both signs')
    x,v=six.load(origin/'tree.npz',read(origin/'trial.json')['sha'])
    np.testing.assert_array_equal(x[0][0],t.s)
    with six.d5.model.installed(t,'both'):
        i=indexes[0]
        old=t.residual(x[-1][i],v[-1][i])
        with tp.terminal(t):
            changed=t.residual(x[-1][i],v[-1][i])
            derivative=verify_projection(t,x[-1],v[-1],i)
        other=np.arange(32)!=10
        np.testing.assert_array_equal(old[:,other],changed[:,other])
        require(np.max(abs(old))<=1.e-8 and max(changed[:,10])<0. and min(changed[:,10])< -1.e-8,
                'Worker projection detects violation of the old terminal controls')
        before=six.d5.snapshot(t,x,v,key)
    return t,key,v,dict(id=638,pair=PAIR,sha256_lf=fingerprints(FILES),
                     source=digest(control),offending=len(i),prior=before,derivative=derivative,
                     initial_peak=float(np.max(abs(changed[:,10]))))


def inspect(t,folder,key):
    trial=read(folder/'trial.json')
    six.trace(trial)
    result=dict(trial=digest(folder/'trial.json'),kernel=digest(folder/'kernel.json'))
    require(('error' in trial)!=('sha' in trial),'Recorded numerical result')
    if 'error' in trial:
        return dict(result,passed=False,error=trial['error'])
    x,v=six.load(folder/'tree.npz',trial['sha'])
    checks=guard.verify(t,x,v,key)
    passed=high.release.review.check_pair(checks,PAIR,six.EDGES)
    require(checks[0]['limit']==trial['trace'][-1]['limit'],'Original step verification')
    return dict(result,passed=passed,checks=checks,after=six.d5.snapshot(t,x,v,key) if passed else None)


def run(base,root,action,workers):
    verify=action=='verify'
    t,key,seed,head=prepare(base,root,'B' if verify else 'A')
    folder=root/'runs638'/'pair4'
    require(folder.resolve()==root.resolve()/'runs638'/'pair4','Separate closure test')
    if action=='preflight':
        with six.d5.model.installed(t,'both'),tp.terminal(t),tp.installed(t,base,'both',workers):
            require(t.lam==1.,'Full shocks')
        print('Matched old failure',head['offending'],'derivative',head['derivative'])
        return
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Registered comparison')
    with six.d5.model.installed(t,'both'),tp.terminal(t):
        if not verify and not (folder/'trial.json').exists():
            with tp.installed(t,base,'both',workers) as counts:
                six.correct(t,folder,seed)
            write_json(folder/'kernel.json',dict(workers=workers,counts=counts))
        del seed
        record=inspect(t,folder,key)
    require(head['sha256_lf']==fingerprints(FILES),'Stable code')
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',record)
    require(record==read(folder/'audit.json'),'Stable projected-closure audit')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',source=digest(folder/'registration.json'),
                       audit=digest(folder/'audit.json'),passed=record['passed']))
        six.signed(folder,head)
    print('terminal',action,record['passed'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--action',choices=('preflight','run','verify'),required=True)
    cli.add_argument('--workers',type=int,default=6,choices=range(1,9))
    run(**vars(cli.parse_args()))
