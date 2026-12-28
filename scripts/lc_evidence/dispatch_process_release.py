"""#675. Signed contributions to primary-output errors and a separate coverage bridge."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_intent_market as test, dispatch_process_clock as clock
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_process_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_process_20261228.json'
FILES=list(dict.fromkeys([*test.FILES,test.PUBLIC,*clock.FILES,REG,Path(__file__).resolve()]))
ARMS=test.ARMS


def signature():
    return test.advance.hash_object(fingerprints(FILES))


def project(base,root):
    stamp=signature()
    test.verify(read(test.PUBLIC))
    truth,markets,accounts=test.inputs(base,root)
    observed=clock.observed(base)
    require(tuple(observed)==test.intent.ROUTES,'Identical ordering of processes')
    routes=np.column_stack([observed[k] for k in test.intent.ROUTES])
    gap=truth[:,1]-routes.sum(1)
    scope=dict(all=np.ones(22,bool),build=truth[:,2]>test.TOL)
    result={}
    for a in ARMS:
        pred=accounts[a][:,8:11]
        px=markets[a][:,0]
        result[a]={}
        for group,m in scope.items():
            narrow=test.error(pred[m],routes[m],px[m],truth[m,0])
            broad=test.error(np.column_stack([pred[m],np.zeros(m.sum())]),
                             np.column_stack([routes[m],gap[m]]),px[m],truth[m,0])
            result[a][group]=test.reported(dict(primary=narrow,steel=broad))
    body=dict(id=675,source=stamp,panels=result)
    verify(body)
    return body


def verify(body):
    earlier=read(test.PUBLIC)
    test.verify(earlier)
    require(body['id']==read(REG)['id']==675 and body['source']==signature()
            and set(body['panels'])==set(ARMS),'Frozen process results')
    for a,d in body['panels'].items():
        require(set(d)=={'all','build'},'Both groups')
        for g,n in (('all',22),('build',11)):
            native,steel=d[g]['primary'],d[g]['steel']
            test.check(native,n,3)
            test.check(steel,n,4)
            for k in ('hits','mae','mse','market_cov','model_cov'):
                require(native[k][:3]==steel[k][:3],'Primary process comparison unchanged')
                if g=='all':
                    require(abs(steel[k][-1]-earlier['panels'][a]['all'][k][-1])<=1.e-9,
                            'Same original total')
            for s in ('primary','steel'):
                require(d[g][s]['market_cov']==body['panels']['D'][g][s]['market_cov'],'One survey comparator')
            require(steel['model_cov'][3]==0. and steel['model_cov'][-1]==native['model_cov'][-1],
                    'No model proxy for the coverage difference')
    return test.advance.hash_object(body)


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
