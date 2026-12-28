"""#697. Conditional schedule growth and basis across all local inherited positions."""
import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_signal_release as earlier, dispatch_ceiling_exact as proof,
               dispatch_ceiling_search as optimizer)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_ceiling_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_ceiling_20261228.json'
FILES=list(dict.fromkeys([*earlier.FILES,earlier.PUBLIC,*proof.FILES,*optimizer.FILES,REG,Path(__file__).resolve()]))
GROUPS=earlier.GROUPS
METHODS=('tangent','lag','dispatch')


def signature():
    return earlier.m.advance.hash_object(fingerprints(FILES))


def largest(reference,points):
    return max(abs(a-b) for p,q in zip(reference,points,strict=True)
               for a,b in zip(p,q,strict=True))


def compute(label,mask,vertices,center,actual,estimates,budgets):
    ids=np.flatnonzero(mask)
    measure=proof.cov([actual[i] for i in ids])
    earlier.same(float(measure),read(earlier.PUBLIC)['panels'][label]['moments']['observed']['cov'])
    records={}
    for method,budget in budgets.items():
        grid=[proof.expand(vertices[i],budget) for i in ids]
        c,z=optimizer.search(np.array(grid,dtype=float))
        value=proof.check(grid,c,z)
        point=proof.cov([estimates[method][i] for i in ids])
        require(all(largest([estimates[method][i]],[center[i]])<=budget for i in ids) and
                point<=value,'Signed point covered at its actual displacement')
        target='both' if method=='tangent' else method
        earlier.same(float(point),read(earlier.PUBLIC)['panels'][label]['moments'][target]['cov'])
        upper=proof.upward(value)
        records[method]=dict(upper=upper,point=float(point),exclude_actual=proof.exact(upper)<measure,
                             exclude_positive=upper<=0.,miss_lower=-proof.upward(value-measure))
    return dict(n=len(ids),observed=float(measure),results=records)


def project(base,root):
    stamp=signature()
    earlier.verify(read(earlier.PUBLIC))
    terms,solved=earlier.inputs.load(base,root,'B')
    clock=earlier.m.clock.observed(base)
    days=earlier.m.advance.DAYS
    data=earlier.intent.load(root)['D']
    d=np.stack([v[:,[4,0]].mean(0) for v in data])
    vertices,center=zip(*(proof.projection(terms[k]) for k in days),strict=True)
    def levels(x):
        return [tuple(map(proof.exact,row)) for row in x]
    actual=levels([terms[k]['request'] for k in days])
    estimates=dict(tangent=center,lag=levels(solved),dispatch=levels(d))
    budgets={method:largest(v,center) for method,v in estimates.items()}
    require(budgets['tangent']==Fraction(0),'Exact reference point')
    masks=dict(all=np.ones(22,bool),regular=~clock['expanded'],joint=clock['joint'])
    result=dict(id=697,source=stamp,errors={k:proof.upward(v) for k,v in budgets.items()},
                groups={k:compute(k,mask,vertices,center,actual,estimates,budgets)
                        for k,mask in masks.items()})
    verify(result)
    return result


def verify(report):
    old=read(earlier.PUBLIC)
    earlier.verify(old)
    require(report['id']==read(REG)['id']==697 and report['source']==signature() and
            set(report['groups'])==set(GROUPS) and set(report['errors'])==set(METHODS) and
            report['errors']['tangent']==0. and min(report['errors'].values())>=0.,
            'One registered box and two sensitivity exercises')
    for k,x in report['groups'].items():
        y=old['panels'][k]['moments']
        require(x['n']==GROUPS[k] and set(x['results'])==set(METHODS),'Common observations')
        earlier.same(x['observed'],y['observed']['cov'])
        for method,row in x['results'].items():
            target='both' if method=='tangent' else method
            earlier.same(row['point'],y[target]['cov'])
            require(np.isfinite([row['upper'],row['point'],row['miss_lower']]).all()
                    and row['upper']>=row['point'] and row['exclude_positive']==(row['upper']<=0.)
                    and row['exclude_actual']==(x['observed']>row['upper']),
                    'Exact witness values and conservative claims')
            earlier.same(row['miss_lower'],x['observed']-row['upper'])
    return earlier.m.advance.hash_object(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
