"""#666. Authenticate the no-option continuation at each frozen target."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_revoke_solve as solve
from .record import ROOT, read, require, write_json, fingerprints

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_revoke_20261228.json'
prior=solve.prior
FILES=list(dict.fromkeys([*solve.FILES,Path(__file__).resolve()]))


def signature():
    return prior.source.hash_object(fingerprints(FILES))


def review(root):
    ref=read(prior.PUBLIC)
    prior.verify(ref)
    earlier=prior.review(root)
    require(prior.tally(earlier)==ref['summary'],'Same announced cohort')
    return prior.review_panel(root,666,solve.FILES,earlier,'announced')


def project(base,root):
    stamp=signature()
    rows=review(root)
    for k in range(8):
        count=0
        for d,pair,j,problem,record in solve.create(base,root,k,'B'):
            folder,head,trial,audit=rows[d,k]
            require(d==prior.DAYS[count] and k==pair and head==record,'Same state after revocation')
            if 'sha' in trial:
                Z,_=solve.load(folder,trial['sha'],j)
                np.testing.assert_array_equal(problem.start,Z[0])
            count+=1
        require(count==22,'All announcements retained')
    body=dict(id=666,source=stamp,summary=prior.tally(rows))
    verify(body)
    return body


def verify(body):
    old=read(prior.PUBLIC)
    prior.verify(old)
    require(old['summary']['passed']==176 and body['source']==signature() and body['id']==666,
            'All original trees accepted')
    prior.check(body['summary'],666)
    return prior.source.hash_object(body)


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
