"""#666. Surprise cancellation at exactly the previously announced target state."""
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_advance_release as prior, dispatch_revoke_problem as model, dispatch_revoke_audit as guard
from .record import ROOT, digest, read, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_revoke_20261228.json'
FILES=list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*model.FILES,*guard.FILES,REG,Path(__file__).resolve()]))
s,runner=prior.s,prior.solve


def load(folder,sha,j):
    path=folder/'tree.npz'
    require(digest(path)==sha,'Signed no-option tree')
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==2*(5-j),'All remaining levels')
        X,V=([f[k+str(i)] for i in range(5-j)] for k in ('x','v'))
    for l,(x,v) in enumerate(zip(X,V,strict=True)):
        n=8**(l+j)
        require(x.shape==(n,27) and v.shape==(n,32) and x.dtype==v.dtype==np.float64
                and np.isfinite(x).all() and np.isfinite(v).all(),'Original states and controls')
    return X,V


def inspect(problem,folder,head):
    trial=read(folder/'trial.json')
    s.check_trace(trial['trace'],4-problem.j)
    require(dict(alpha=0.,**head['first'])==trial['trace'][0] and ('sha' in trial)!=('error' in trial),
            'Exact starting point and one outcome')
    report=dict(trial=digest(folder/'trial.json'),source=digest(folder/'registration.json'))
    if 'error' in trial:
        return dict(report,passed=False,error=trial['error'])
    X,V=load(folder,trial['sha'],problem.j)
    require(np.array_equal(X[0],problem.start),'Inherited target state')
    status=problem.measure(X,V)
    require(status=={k:v for k,v in trial['trace'][-1].items() if k!='alpha'},'Identical saved residual')
    maxima,minima,branches,counts=guard.audit(problem,X,V)
    failed={k:v for k,v in maxima.items() if v>s.limit(k)}
    bad={k:v for k,v in minima.items() if v<=0.}
    ok=not failed and not bad and status['limit']<=s.TOL
    return dict(report,passed=bool(ok),maxima=maxima,minima=minima,failed=failed,bad=bad,
                counts=dict(branches,**counts),limit=status['limit'])


def create(base,root,lane,edition):
    old=fingerprints(s.FILES)
    new=fingerprints(runner.FILES)
    stamp=fingerprints(FILES)
    for d,k,j,t,(x,v),seal in s.inputs.generate(base,root,s.RULE,edition,lane,8):
        parent=root/'runs664'/f'lane{k}'/d
        with runner.model.prior.model.installed(t,'both'):
            advance,record=runner.create(root,d,k,j,t,x,v,seal,new,old)
            require(read(parent/'registration.json')==record,'Signed announced tree')
            trial,audit=prior.validate(664,parent,record,j)
            require(audit['passed'],'Only from the accepted full announced solution')
            X,V=runner.load(parent,trial['sha'],advance)
            low=runner.prefix.audit(advance,X,V)[3]
            problem=model.Revoke(t,X,V,j,low)
            head=dict(id=666,parent=seal,announced=digest(parent/'review.json'),sha256_lf=stamp,
                      first=problem.measure(*problem.init(4-j,problem.seed)))
            yield d,k,j,problem,head


def run(base,root,lane,action):
    require(action in ('run','verify') and lane in range(8) and read(REG)['id']==666
            and not root.resolve().is_relative_to(ROOT),'Authorized separate family')
    ref=read(prior.PUBLIC)
    prior.verify(ref)
    require(ref['summary']['passed']==176,'No selection of candidates')
    verify=action=='verify'
    stamp=fingerprints(FILES)
    output=root/'runs666'/f'lane{lane}'
    require(output.resolve()==root.resolve()/'runs666'/f'lane{lane}','Dedicated archive')
    records=[]
    for d,k,j,problem,head in create(base,root,lane,'B' if verify else 'A'):
        require(k==lane and d==prior.DAYS[len(records)],'Ordered dates')
        folder=output/d
        require(folder.resolve()==output.resolve()/d,'Private case')
        audit=runner.process(folder,problem,head,4-j,inspect,verify)
        records.append(digest(folder/'audit.json'))
        print(action,k,len(records),audit['passed'],audit.get('limit'),
              list(audit.get('failed',{})),list(audit.get('bad',{})),flush=True)
    require(stamp==fingerprints(FILES),'Frozen source')
    runner.finish(666,output,lane,stamp,records,verify)


if __name__=='__main__':
    runner.cli(run)
