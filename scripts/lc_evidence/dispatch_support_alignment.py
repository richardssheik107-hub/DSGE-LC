"""#969. Join the signed #967 and #968 results for one original opening."""
import csv
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npy

from . import dispatch_support_neighborhood as tangent, dispatch_support_pilot as solved
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_csv, write_json


REG = ROOT/'references/lc_evidence_dispatch_support_alignment_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_alignment.py',
         solved.PUBLIC, tangent.PUBLIC]
TOL, EPS = tangent.TOL, tangent.EPS
OWNERS = ('I','D')
SIGNS = (1,0)
BOOKS = (2,3)
LAYERS = {2:3,3:2}
STEPS = solved.ARCHIVE.STEPS
TAG = ('H+','H-','J+','J-')
ARCHIVE_FIELDS = tuple(f'{leg}{key}' for leg in ('H','J') for key in ('base','gradient','lines','actual')) + ('faces','residuals')
seal = tangent.seal


def signature():
    z = read(REG)
    require(z['id']==969 and (z['month'],z['pair'])==(solved.ARCHIVE.DAY,0) and z['endpoints']==len(solved.CASES)==32
            and tuple(z['log_steps'])==STEPS and z['step_signs']==[1,-1] and tuple(z['collateral_signs'])==SIGNS
            and tuple(z['owners'])==OWNERS and z['maturity_choice']==dict(two=list(TAG[:2]),three=list(TAG)),
            'Exact registered first pair and both kinds of sign')
    return seal(fingerprints(FILES))


def first_row(archive,key):
    """Read a C-order NPY member's first row without expanding the other 175."""
    with archive.open(key+'.npy') as stream:
        readers = {(1,0):npy.read_array_header_1_0,(2,0):npy.read_array_header_2_0}
        version = npy.read_magic(stream)
        require(version in readers,'Supported NPY header')
        shape,fortran,dtype = readers[version](stream)
        require(len(shape)>1 and shape[0]==176 and not fortran and dtype.kind in 'fb', 'Dated numeric rows')
        size = int(np.prod(shape[1:]))*dtype.itemsize
        chunk = stream.read(size)
        require(len(chunk)==size,'Complete first row')
        return np.frombuffer(chunk,dtype).reshape(shape[1:])


def first_pair(lab,receipt):
    require(tangent.i.ref.PAIRS[0]==(solved.ARCHIVE.DAY,0),'Original tangent ordering')
    root = tangent.folder(lab)
    for prefix,count in (('first',1),('full',176)):
        a,b = [root/(prefix+side+'.npz') for side in 'AB']
        hash_a = digest(a)
        require(hash_a==digest(b) and all(read(p.with_suffix('.json'))==dict(code=receipt['code'],sha=hash_a,n=count)
                                          for p in (a,b)), 'Sealed A/B tangent archives')
        if prefix=='full':
            require(hash_a==receipt['private'],'The full panel is the published #968 artifact')
    with np.load(root/'firstA.npz',allow_pickle=False) as first, ZipFile(root/'fullA.npz') as panel:
        rows = {k:first[k][0] for k in ARCHIVE_FIELDS}
        require(all(first[k].shape[0]==1 and np.array_equal(row,first_row(panel,k)) for k,row in rows.items()),
                'Pilot equals the first observation in the full A/B release')
    return rows


def solved_rows(lab,receipt):
    root = (lab/'结构续验_20261230/估值资格/已解点').resolve()
    artifact = root/'support.csv'
    audit = read(root/'audit.json')
    require(digest(root/'audit.json')==receipt['private'] and digest(artifact)==audit['csv']
            and audit['source']==receipt['source'] and audit['rows']==16236,'Original #967 signed worksheet')
    cases = {}
    base = lab/'resolve736'
    for (name,step),r in zip(solved.CASES,audit['input'],strict=True):
        path = solved.ARCHIVE.address(base,name,step)
        prior,trial = read(path/'review.json'),read(path/'trial.json')
        require((r['parameter'],r['log_step'])==(name,step) and r['review']==digest(path/'review.json')
                and prior['trial']==digest(path/'trial.json') and prior['signed'] and trial['numerical']
                and digest(path/'tree.npz')==r['sha']==trial['sha'] and r['peak']<=TOL,
                'Each original nonlinear receipt and control archive')
        cases[name,step] = trial['result']['faces']
    rows = {}
    with artifact.open(encoding='utf-8-sig',newline='') as stream:
        for raw in csv.DictReader(stream):
            owner = raw['owner']
            if owner not in OWNERS:
                continue
            name,step = raw['parameter'],float(raw['log_step'])
            require((name,step)==('D',0.) or (name,step) in cases,'No replaced case')
            sign,n,j,k = (int(raw[f]) for f in ('collateral_sign','contracts','layer','address'))
            require(sign in SIGNS and n in BOOKS and j in range(LAYERS[n]) and k in range(8**j),
                    'Dated maturity and native address')
            h,limit,near = (float(raw[f]) for f in ('near_h','limit','d1'))
            direction = -1. if owner=='I' else 1.
            require(limit>0 and abs(h/limit-direction)<=EPS and abs(float(raw['near_gain']))<=TOL
                    and int(raw['eligible'])==1 and int(raw['invalid'])==0,
                    'Original signed near choice and valuation access')
            extras = np.array([float(raw[f'd{i}']) for i in range(2,n+1)])
            signed = margin(near*direction,extras)
            require(abs(signed.min()-float(raw['margin']))<=EPS and np.isfinite(signed).all(),
                    'Recover the signed gains behind #967 competition')
            index = name,step,sign,n,j,k,owner
            require(index not in rows,'One solved signed value per key')
            rows[index] = signed,limit,int(raw['violation']),int(raw['inherited_two_out'])
    require(len(rows)==33*2*82*2,'Complete industrial endpoints and D')
    return rows,cases


def margin(near,far):
    """For each far leg, compare buying and selling to the signed near holding."""
    return (near+np.asarray(far)[:,None]*np.array([-1.,1.])).ravel()


def changed(a,b):
    """Do the two sets of tightest alternatives have no vertex in common?"""
    return int(not np.any((a<=a.min()+EPS)&(b<=b.min()+EPS)))


def support(a,limit):
    best = max(0.,-float(a.min()))
    return int(max(best,best*limit)>TOL)


def compare(rows,cases,local):
    comparisons = []
    lookup = {name:j for j,name in enumerate(tangent.g.NAMES)}
    layer_start = (0,1,9)
    max_base = max_twin = 0.
    for name,step in solved.CASES:
        slot = 2*lookup[name]+STEPS.index(abs(step))
        side = int(step<0)
        for n in BOOKS:
            for j in range(LAYERS[n]):
                for k in range(8**j):
                    at = layer_start[j]+k
                    for owner in OWNERS:
                        i = OWNERS.index(owner)
                        keys = ('H',) if n==2 else ('H','J')
                        baseline = np.concatenate([local[key+'base'][at,i] for key in keys])
                        grad = np.concatenate([local[key+'gradient'][slot,at,i] for key in keys])
                        linear = np.concatenate([local[key+'lines'][side,slot,at,i] for key in keys])
                        affine = np.concatenate([local[key+'actual'][side,slot,at,i] for key in keys])
                        require(np.array_equal(linear,baseline+step*grad),'Exact signed #968 linear endpoint')
                        old_twin = rows[name,step,1,n,j,k,owner][0]
                        for sign in SIGNS:
                            old = rows['D',0.,sign,n,j,k,owner][0]
                            actual,limit,prior,old_out = rows[name,step,sign,n,j,k,owner]
                            gap = np.max(abs(old-baseline))
                            twin = np.max(abs(old_twin-actual))
                            require(max(gap,twin)<=EPS and prior==support(actual,limit),
                                    'Reconcile the same signed baseline, twins and resolved criterion')
                            max_base,max_twin = max(max_base,float(gap)),max(max_twin,float(twin))
                            for label,a in (('baseline',baseline),('linear',linear),('actual',actual),('affine',affine)):
                                require(np.isfinite(a).all(),f'Complete {label} signed values')
                            err = actual-linear
                            rival = float(actual[2:].min()-actual[:2].min()) if n==3 else ''
                            csv_values = {label+'_'+tag:float(a[q]) for label,a in
                                          (('base',old),('linear',linear),('actual',actual),('affine',affine),('error',err))
                                          for q,tag in enumerate(TAG[:n*2-2])}
                            if n==2:
                                for label in ('base','linear','actual','affine','error'):
                                    csv_values[label+'_J+']=csv_values[label+'_J-']=''
                            result = dict(parameter=name,log_step=step,collateral_sign=sign,contracts=n,layer=j,
                                          address=k,owner=owner,base=float(old.min()),prediction=float(linear.min()),
                                          solved=float(actual.min()),affine=float(affine.min()),minimum_error=float(actual.min()-linear.min()),
                                          max_vertex_error=float(abs(err).max()),sum_squared_vertex_error=float(err@err),
                                          max_affine_error=float(abs(affine-linear).max()),
                                          max_nonlin_affine_error=float(abs(actual-affine).max()),j_minus_h=rival,
                                          selected_changed_from_D=changed(old,actual),selected_changed_from_linear=changed(linear,actual),
                                          prediction_failure=support(linear,limit),solved_failure=prior,
                                          inherited_two_failure=old_out,face_linear=int(local['faces'][slot,side]),
                                          face_solved=int(bool(cases[name,step])),linear_residual=float(local['residuals'][slot,side]))
                            comparisons.append(dict(result,**csv_values))
    return comparisons,max_base,max_twin


def summarize(records,cases,local):
    summary = {}
    for step in STEPS:
        block = {}
        signed = [(name,h) for name,h in solved.CASES if abs(h)==step]
        flags = [(bool(local['faces'][2*tangent.g.NAMES.index(name)+STEPS.index(step),int(h<0)]),
                  bool(cases[name,h])) for name,h in signed]
        residual = [float(local['residuals'][2*tangent.g.NAMES.index(name)+STEPS.index(step),int(h<0)])
                    for name,h in signed]
        for n in BOOKS:
            select = [r for r in records if abs(r['log_step'])==step and r['contracts']==n]
            count = len(select)
            block[str(n)] = dict(count=count, min_base=min(r['base'] for r in select),
                                 min_prediction=min(r['prediction'] for r in select),min_solved=min(r['solved'] for r in select),
                                 min_j_minus_h=min(r['j_minus_h'] for r in select) if n==3 else None,
                                 max_vertex=max(r['max_vertex_error'] for r in select),
                                 rms_vertex=(sum(r['sum_squared_vertex_error'] for r in select)/(count*(2*n-2)))**.5,
                                 max_joint=max(abs(r['minimum_error']) for r in select),
                                 max_affine=max(r['max_affine_error'] for r in select),
                                 max_solved_affine=max(r['max_nonlin_affine_error'] for r in select),
                                 prediction_failures=sum(r['prediction_failure'] for r in select),
                                 solved_failures=sum(r['solved_failure'] for r in select),
                                 inherited_two_failures=sum(r['inherited_two_failure'] for r in select),
                                 disagreements=sum(r['prediction_failure']!=r['solved_failure'] for r in select),
                                 winner_changes=sum(r['selected_changed_from_D'] for r in select),
                                 winner_disagreements=sum(r['selected_changed_from_linear'] for r in select))
        block.update(linear_switches=sum(a for a,b in flags),solved_switches=sum(b for a,b in flags),
                     switch_disagreements=sum(a!=b for a,b in flags),
                     linear_residual=max(residual),linear_residual_failures=sum(a>TOL for a in residual))
        summary[str(step)] = block
    return summary


def build(lab):
    out = (lab/'结构续验_20261230/估值资格/已解对照').resolve()
    require(out.is_relative_to(lab) and not out.is_relative_to(ROOT) and
            digest(out/'登记.md')==read(REG)['local_registration'],'Pre-existing private registration')
    src = signature()
    a,b = read(solved.PUBLIC),read(tangent.PUBLIC)
    solved.verify(a)
    tangent.verify(b)
    rows,cases = solved_rows(lab,a)
    local = first_pair(lab,b)
    points,base,twin = compare(rows,cases,local)
    report = summarize(points,cases,local)
    path = out/'alignment.csv'
    if not path.exists():
        write_csv(path,points)
    else:
        with path.open(encoding='utf-8-sig',newline='') as stream:
            require(list(csv.DictReader(stream))==[{k:str(v) for k,v in r.items()} for r in points],'Durable signed alignment')
    audit = out/'audit.json'
    solved.ARCHIVE.retained(audit,dict(source=src,registration=read(REG)['local_registration'],
                                      solved=a['hash'],linear=b['sha'],rows=len(points),sha=digest(path)))
    body = dict(id=969,source=src,private=digest(audit),rows=len(points),baseline_error=base,twin_error=twin,
                endpoints=32,results=report,delay_separate=a['delay'],
                classification_change=any(q[str(n)]['disagreements'] for q in report.values() for n in BOOKS))
    return dict(body,sha=seal(body))


def verify(z):
    require(z['id']==969 and z['source']==signature() and z['sha']==seal({k:v for k,v in z.items() if k!='sha'})
            and z['rows']==10496 and z['endpoints']==32 and len(bytes.fromhex(z['private']))==32
            and 0<=max(z['baseline_error'],z['twin_error'])<=EPS and z['delay_separate']==read(solved.PUBLIC)['delay'],
            'Sealed comparison and independent #964 result')
    require(set(z['results'])=={str(h) for h in STEPS},'Both signed step sizes')
    for a in z['results'].values():
        require(all(0<=a[k]<=16 for k in ('linear_switches','solved_switches','switch_disagreements','linear_residual_failures')),
                'Whole-tree active-set flags')
        for n,count in ((2,4672),(3,576)):
            b = a[str(n)]
            require(b['count']==count and 0<=b['rms_vertex']<=b['max_vertex']+EPS
                    and 0<=b['max_joint']<=b['max_vertex']+EPS and np.isfinite(b['min_base']) and b['min_base']>0
                    and all(0<=b[k]<=count for k in ('prediction_failures','solved_failures','inherited_two_failures',
                                                     'disagreements','winner_changes','winner_disagreements')),
                    'Complete same-node comparisons and bounded attribution')
    require(z['classification_change']==any(a[str(n)]['disagreements'] for a in z['results'].values() for n in BOOKS),
            'A change requires a paired incentive classification difference')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Read-only verification or authorized reuse to publish')
    with solved.curve.s.tangent.parallel._single_thread():
        result = build(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(read(PUBLIC)==result,'Exact published aggregation')
    print(result['results'])
