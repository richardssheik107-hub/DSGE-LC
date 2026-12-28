"""#667. Four environments paired on states, decisions and original shocks."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_advance_joint as advance, dispatch_revoke_release as release,
               dispatch_revoke_compare as compare)
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_revoke_joint_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_revoke_joint_20261228.json'
FILES=list(dict.fromkeys([*advance.FILES,advance.PUBLIC,*release.FILES,release.PUBLIC,
                          *compare.FILES,REG,Path(__file__).resolve()]))
KEYS=advance.KEYS
DAYS=advance.DAYS
trace=advance.trace


def signature():
    return advance.hash_object(fingerprints(FILES))


def paired(a,b):
    for name in ('old_ratio','old_base','new_base','new_scale'):
        for x,y in zip(a[name],b[name],strict=True):
            trace.same(x,y)
    exercise=advance.difference(a['response'],b['response'])
    for za,zb,c in zip(a['response'],b['response'],exercise,strict=True):
        trace.same(c[:,-len(compare.PREV):],np.zeros_like(c[:,-len(compare.PREV):]))
        def get(k):
            return c[:,KEYS.index(k)]
        trace.same(zb[:,KEYS.index('defer')],np.zeros(len(c)))
        trace.same(get('picked'),-get('defer'))
        trace.same(get('next_picked'),get('defer')+.65625*get('c'))
        trace.same(get('gate'),get('q')-get('stock'))
        trace.same(get('next_backlog'),get('defer'))
        trace.same(za,zb+c)
    return exercise


def project(base,root):
    stamp=signature()
    rows=advance.complete(release,root)
    earlier=advance.complete(advance.release,root)
    old=advance.capacity.panel(root)
    prior=read(advance.PUBLIC)
    advance.verify(prior)
    announced=advance.panel(root,665,prior)
    truth,_=trace.load(root)
    def reader(d,k,j,t,x,v,prob,X,V):
        folder,head,trial,audit=rows[d,k]
        Z,W=release.solve.load(folder,trial['sha'],j)
        np.testing.assert_array_equal(Z[0],X[j])
        return compare.paths(prob,x,v,X,V,Z,W)
    data,worst=advance.matched(base,root,old,advance.release.stream(base,root,earlier),reader)
    exercise=paired(announced,data)
    interaction=advance.difference(exercise,advance.surprise(old))
    real=advance.joint.stock._survey(base,truth)[:,0]
    body=dict(id=667,source=stamp,worst=worst,A0_minus_D=advance.impact(data['response']),
              A_minus_A0=advance.impact(exercise),interaction=advance.impact(interaction),
              common_state=advance.stock.evaluate(real,data['new_ratio'],announced['new_ratio']),
              **advance.evaluate(base,truth,old,data))
    verify(body)
    advance.persist(root,667,data,body)
    return body


def verify(body):
    parent=read(release.PUBLIC)
    release.verify(parent)
    earlier=read(advance.PUBLIC)
    advance.verify(earlier)
    require(body['id']==read(REG)['id']==667 and body['source']==signature()
            and parent['summary']['passed']==176,'All four arms, frozen comparisons')
    advance.check(body)
    advance.reconcile(earlier['A_minus_D'],body['A_minus_A0'],body['A0_minus_D'])
    advance.reconcile(earlier['A_minus_S'],body['interaction'],body['A0_minus_D'])
    for g in ('all','low','high'):
        state,exercise=(body[k][g]['mean'] for k in ('A0_minus_D','A_minus_A0'))
        require(max(abs(exercise[k]) for k in compare.PREV)<=1.e-10 and abs(state['defer'])<=1.e-10
                and abs(exercise['picked']+exercise['defer'])<=1.e-10
                and abs(exercise['next_picked']-exercise['defer']-.65625*exercise['c'])<=1.e-10,
                'Common state and direct reversal')
    return advance.hash_object(body)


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
