"""#773. One registered, finite re-clearing pilot. Separate A solve and B audit."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import (dispatch_buffer_branch as pre, dispatch_buffer_model as model,
               dispatch_buffer_linear as linear, dispatch_buffer_audit as audit)
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_buffer_solve_20261229.json'
FILES = list(dict.fromkeys([*linear.FILES,*audit.FILES,REG,Path(__file__).resolve()]))
DAYS = ('2024-10','2025-05','2026-03')
FIRST = (DAYS[0],0)
SPEC = read(REG)
canonical = linear.canonical


def plain(o):
    return json.loads(json.dumps(o,default=lambda v:v.tolist(),allow_nan=False))


def ready(lab, edition):
    require((SPEC['id'],SPEC['maxiter'],SPEC['backtrack'],SPEC['target'],SPEC['tol']) ==
            (773,18,10,1e-10,1e-8) and tuple(SPEC['dates']) == DAYS and
            SPEC['pairs'] == list(range(8)) and tuple(SPEC['priority']) == FIRST,
            'Fixed dates, all paid-title and collateral branches and stopping rule')
    pre.verify(read(pre.PUBLIC))
    q = read(lab/'linear772'/'checkA.json')
    body = q['body']
    require(read(lab/'linear772'/'checkB.json') == q and canonical(body)==q['sha256'] and
            body['source']==canonical(fingerprints(linear.FILES)) and
            (body['id'],body['day'],body['pair'],body['tol'])==(772,*FIRST,1e-8),
            'Independent zero embedding and two-step local derivative receipts')
    folder = lab/'solve773'
    require(lab.is_absolute() and folder.resolve()==folder and not folder.is_relative_to(ROOT)
            and edition in ('A','B'), 'No local trial arrays in repository')
    path = lab/'buffer770'/f'nodes{edition}.npz'
    require(digest(path)==body['panel']==read(pre.PUBLIC)['private_sha'],'Matched marginal panels')
    with np.load(path,allow_pickle=False) as arrays:
        require(np.array_equal(arrays['layer'],pre.LAYER) and np.array_equal(arrays['index'],pre.INDEX),
                'Matched all branch addresses')
        panel = {k:arrays[k] for k in ('day','pair','target_layer','input_seals','g')}
    stamp = canonical(fingerprints(FILES))
    return folder,panel,dict(source=stamp,jacobian=q['sha256'],panel=body['panel'])


def correct(t,X,V):
    status = t.measure(X,V)
    trial_log = []
    trace = [dict(alpha=0.,**status)]
    reason = 'cap'
    if status['limit'] <= SPEC['tol']:
        return X,V,dict(reason='zero',trace=trace,trials=trial_log)
    for it in range(1,SPEC['maxiter']+1):
        try:
            step = t.eliminate(X,V)
        except (ArithmeticError,np.linalg.LinAlgError,ValueError,RuntimeWarning) as exc:
            reason = f'linear: {type(exc).__name__}: {exc}'
            break
        for j in range(SPEC['backtrack']+1):
            alpha = 2.**(-j)
            attempt = dict(step=it,alpha=alpha)
            trial_log.append(attempt)
            try:
                x,v = t.trial(X,V,step,alpha)
                candidate = t.measure(x,v)
                attempt['merit'] = candidate['merit']
            except (ValueError,ArithmeticError,RuntimeWarning) as exc:
                attempt['rejected'] = f'{type(exc).__name__}: {exc}'
                continue
            if candidate['merit']<status['merit']:
                X,V,status = x,v,candidate
                trace.append(dict(alpha=alpha,**status))
                print('Newton',it,alpha,status['limit'],flush=True)
                break
        else:
            reason = 'no descent'
            break
        del step
        if status['limit']<=SPEC['target']:
            reason = 'internal'
            break
    return X,V,dict(reason=reason,trace=trace,trials=trial_log)


def load(folder, control, verified=False):
    policy = folder/'policy.npz'
    receipt = read(folder/'solve.json')
    require(control == receipt['input'] and digest(policy)==receipt['policy'],'Unchanged A run')
    if verified:
        check = read(folder/'verify.json')
        require(check['passed'] and check['input']==control and check['solve']==digest(folder/'solve.json')
                and check['policy']==receipt['policy'],'No partial scoring')
    with np.load(policy,allow_pickle=False) as f:
        require(set(f.files)=={f'{p}{j}' for p in 'xv' for j in range(5)},'Complete attempted policy')
        X,V = ([f[f'{p}{j}'] for j in range(5)] for p in 'xv')
    return receipt,X,V


def controls(t,x,v,panel,stamp,day,k,j,seal):
    idx, = np.flatnonzero((panel['day']==day)&(panel['pair']==k))
    require(panel['input_seals'][idx]==canonical(seal) and
            panel['target_layer'][idx]==j==(2 if day==DAYS[-1] else 1),'Exact input and timing')
    expected = panel['g'][idx,:,0]
    zero = linear.embedding(t,x,v,expected)
    error = max(float(val) for row in zero for name,val in row.items() if name!='n')
    require(error<=SPEC['tol'] and np.isfinite(expected).all(),'Zero transfer into 33-equation tree')
    require((day,k)!=FIRST or expected[0]<-SPEC['tol'],'Original profitable carry deviation')
    return plain(dict(**stamp,date=day,pair=k,layer=j,control=canonical(seal),zero=zero,
                      fail_count=int(np.sum(expected < -SPEC['tol'])),g_min=expected.min()))


def job(out,t,inputs,x,v,key,edition):
    if edition=='A' and not (out/'solve.json').exists():
        out.mkdir(parents=True,exist_ok=True)
        X,V,attempt = correct(t,linear._extend(x),linear._extend(v))
        with (out/'policy.npz').open('xb') as f:
            np.savez(f,**{f'{p}{j}':a for p,items in zip('xv',(X,V)) for j,a in enumerate(items)})
        require(inputs['source']==canonical(fingerprints(FILES)),'Fixed code during Newton')
        write_json(out/'solve.json',plain(dict(input=inputs,policy=digest(out/'policy.npz'),**attempt)))
    solved,X,V = load(out,inputs)
    if edition=='A':
        return dict(reason=solved['reason'],limit=solved['trace'][-1]['limit'])
    rows = audit.verify(t,X,V,key)
    peak = [float(np.max(a[:,32])) for a in V]
    result = plain(dict(input=inputs,solve=digest(out/'solve.json'),policy=solved['policy'],
                        passed=all(r['passed'] for r in rows) and len(rows)==2,
                        checks=rows,peak_to_qref=peak))
    require(inputs['source']==canonical(fingerprints(FILES)),'Fixed code during B validation')
    if not (out/'verify.json').exists():
        write_json(out/'verify.json',result)
    require(result==read(out/'verify.json'),'Reproducible B audit')
    return dict(passed=result['passed'],peak=peak,limit=max(r['limit'] for r in rows))


def run(lab,edition,pilot=False,lane=None):
    folder,panel,stamp = ready(lab,edition)
    study = lab.parent.parent
    require((pilot and lane is None) or (not pilot and lane in range(8)),'Pilot or one fixed lane')
    if not pilot:
        check = read(folder/FIRST[0]/'pair0'/'verify.json')
        require(check['passed'] and check['input']['source']==stamp['source'],'First pair back-check')
    slot = 0 if pilot else lane
    sequence = pre.legacy.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',
                                        edition,slot,8)
    completed = []
    for day,k,j,core,(x,v),seal,_,key in sequence:
        if day not in DAYS or ((day,k)==FIRST)!=pilot:
            continue
        require(k==slot,'Original lane')
        s = core.s
        print(edition,day,k,flush=True)
        try:
            core.s = x[0][0].copy()
            with pre.legacy.model.installed(core,'both'),np.errstate(all='raise',under='ignore'):
                t = model.Buffer(core)
                inputs = controls(t,x,v,panel,stamp,day,k,j,seal)
                result = job(folder/day/f'pair{k}',t,inputs,x,v,key,edition)
                print(edition,day,k,result,flush=True)
                completed.append(day)
        finally:
            core.s = s
        if pilot:
            break
    require(completed==[d for d in DAYS if ((d,slot)==FIRST)==pilot],'Registered pilot calendar')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',required=True,type=lambda s:Path(s).resolve())
    parser.add_argument('--edition',choices=('A','B'),required=True)
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument('--pilot',action='store_true')
    selector.add_argument('--lane',type=int,choices=range(8))
    run(**vars(parser.parse_args()))
