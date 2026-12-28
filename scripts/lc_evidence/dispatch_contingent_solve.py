"""#689. Solve a one-date binary production schedule from each original D opening."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_advance_solve as baseline, dispatch_contingent_problem as model,
               dispatch_contingent_schur as schur, dispatch_contingent_prefix as prefix,
               dispatch_contingent_suffix as suffix)
from .record import ROOT, digest, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_contingent_20261228.json'
FILES=list(dict.fromkeys([*baseline.FILES,*model.FILES,*prefix.FILES,*suffix.FILES,*schur.FILES,
                         REG,Path(__file__).resolve()]))
s=baseline.s
PLAN=read(REG)
DAYS=baseline.DAYS
ARMS=('demand','material')


def limit(field):
    if field in ('menu_plan_raw','menu_plan_scaled','menu_allocation'):
        return s.TOL
    return s.limit(field)


def load(folder,sha,problem):
    path=folder/'tree.npz'
    require(digest(path)==sha,'Signed contingent tree')
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==10,'All five levels')
        output=[[f[k+str(i)] for i in range(5)] for k in ('x','v')]
    schur._layout(problem,*output)
    return output


def inspect(problem,folder,head):
    trial=read(folder/'trial.json')
    s.check_trace(trial['trace'],4)
    require(dict(alpha=0.,**head['first'])==trial['trace'][0] and ('sha' in trial)!=('error' in trial),
            'Same registered starting point')
    report=dict(trial=digest(folder/'trial.json'),source=digest(folder/'registration.json'))
    if 'error' in trial:
        return dict(report,passed=False,error=trial['error'])
    X,V=load(folder,trial['sha'],problem)
    require(np.array_equal(X[0],problem.start),'Unchanged initial state')
    status=problem.measure(X,V)
    require(status=={k:v for k,v in trial['trace'][-1].items() if k!='alpha'},'Saved residual replicates')
    maxima,minima,early,low=prefix.audit(problem,X,V)
    other,strict,counts=suffix.audit(problem,X,V,low)
    s.combine(maxima,other)
    s.combine(minima,strict,True)
    require(early['leaves']==counts['roots']==8**problem.j and counts['terminal_nodes']==16384 and
            early['edges']+counts['edges']==32*585,'Full original dynamic edges and terminal cohort')
    failed={k:v for k,v in maxima.items() if v>limit(k)}
    bad={k:v for k,v in minima.items() if v<=0.}
    ok=not failed and not bad and status['limit']<=s.TOL
    return dict(report,passed=bool(ok),maxima=maxima,minima=minima,failed=failed,bad=bad,
                early=early,counts=counts,limit=status['limit'])


def create(t,x,v,j,arm,seal,stamp):
    problem=model.Contingent(t,x,v,j,arm)
    X,V=problem.init(4,problem.seed)
    schur._layout(problem,X,V)
    peak=0.
    for a,b,c,d in zip(X,V,x,v,strict=True):
        z=problem.allocation(a,b)
        y=t.allocation(c,d)
        peak=max(peak,s.peak(a-c,b[:,:32]-d,*(z[key]-u for key,u in y.items())))
        if b.shape[1]==33:
            require(np.all(b[:,32]==0.) and np.all(z['menu']==0.),'Zero spread at the D controls')
    require(peak<=1.e-11 and problem.axis==PLAN['arms'][arm] and j==seal['layer'],
            'Same D levels, depth, information and dated condition')
    head=dict(id=689,parent=seal,sha256_lf=stamp,arm=arm,nesting=peak,first=problem.measure(X,V))
    return problem,head


def run(base,root,lane,arm,action,cases=22):
    require(PLAN['id']==689 and PLAN['tol']==s.TOL and PLAN['depth']==4 and
            PLAN['rule']==s.RULE and arm in ARMS and lane in range(8) and
            not root.resolve().is_relative_to(ROOT) and action in ('run','verify','check'),
            'Authorized private four-step archive')
    check=action=='check'
    verify=action=='verify'
    stamp=fingerprints(FILES)
    output=root/'runs689'/arm/f'lane{lane}'
    require(output.resolve()==root.resolve()/'runs689'/arm/f'lane{lane}','Dedicated lane')
    records=[]
    for d,k,j,t,(x,v),seal in s.inputs.generate(base,root,s.RULE,'B' if verify else 'A',lane,8):
        require(k==lane and d==DAYS[len(records)],'All 22 target dates in sequence')
        folder=output/d
        require(folder.resolve()==output.resolve()/d,'Dedicated case')
        with s.model.model.installed(t,'both'):
            problem,head=create(t,x,v,j,arm,seal,stamp)
            if check:
                xx,vv=problem.init(4,problem.seed)
                hi,lo,pre,lower=prefix.audit(problem,xx,vv)
                hh,ll,post=suffix.audit(problem,xx,vv,lower)
                s.combine(hi,hh)
                print('zero menu initial check',arm,lane,j,pre,post,head['first']['limit'],
                      [k for k,x in hi.items() if x>limit(k)],flush=True)
                return
            audit=baseline.process(folder,problem,head,4,inspect,verify)
        records.append(digest(folder/'audit.json'))
        print(action,arm,lane,len(records),audit['passed'],audit.get('limit'),
              list(audit.get('failed',{})),list(audit.get('bad',{})),flush=True)
        if len(records)==cases<22:
            return
    require(stamp==fingerprints(FILES),'Frozen source')
    baseline.finish(689,output,lane,stamp,records,verify)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','root'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    p.add_argument('--arm',choices=ARMS,required=True)
    p.add_argument('--action',choices=('run','verify','check'),required=True)
    p.add_argument('--cases',type=int,choices=range(1,23),default=22)
    run(**vars(p.parse_args()))
