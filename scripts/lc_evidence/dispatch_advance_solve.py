"""#664. Re-optimize the entire original four-step tree with one known exercise date."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_advance_problem as model, dispatch_advance_prefix as prefix,
               dispatch_advance_suffix as suffix, dispatch_advance_schur as schur,
               dispatch_defer_release as source)
from .record import ROOT, digest, read, write_json, require, fingerprints, private_directory

FILES=list(dict.fromkeys([*source.FILES,source.PUBLIC,*model.FILES,*prefix.FILES,*suffix.FILES,
                          *schur.FILES,Path(__file__).resolve()]))
s=source.solve
RULE=s.RULE
PARTS=s.PARTS
DAYS=source.DAYS


def load(folder,sha,problem):
    path=folder/'tree.npz'
    require(digest(path)==sha,'Signed announced tree')
    with np.load(path,allow_pickle=False) as f:
        require(len(f.files)==10,'All five levels')
        output=[[f[k+str(i)] for i in range(5)] for k in ('x','v')]
    schur._layout(problem,*output)
    return output


def receipt(folder,header,depth=4):
    require(read(folder/'registration.json')==header,'Paired identity')
    trial=read(folder/'trial.json')
    s.check_trace(trial['trace'],depth)
    audit=read(folder/'audit.json')
    require(audit['trial']==digest(folder/'trial.json') and audit['source']==digest(folder/'registration.json')
            and read(folder/'review.json')==dict(edition='B',audit=digest(folder/'audit.json'),
            passed=audit['passed']) and (('sha' not in trial and not audit['passed']) or
            ('sha' in trial and digest(folder/'tree.npz')==trial['sha'])),'Signed trial and review')
    return audit


def inspect(problem,folder,head):
    trial=read(folder/'trial.json')
    s.check_trace(trial['trace'],4)
    require(dict(alpha=0.,**head['first'])==trial['trace'][0] and ('sha' in trial)!=('error' in trial),
            'Exact starting point and one outcome')
    report=dict(trial=digest(folder/'trial.json'),source=digest(folder/'registration.json'))
    if 'error' in trial:
        return dict(report,passed=False,error=trial['error'])
    X,V=load(folder,trial['sha'],problem)
    require(np.array_equal(X[0],problem.start),'Unchanged initial state')
    status=problem.measure(X,V)
    require(status=={k:v for k,v in trial['trace'][-1].items() if k!='alpha'},'Saved residual replicates')
    maxima,minima,early,low=prefix.audit(problem,X,V)
    other,strict,counts,choice=suffix.audit(problem,X,V,low)
    s.combine(maxima,other)
    s.combine(minima,strict,True)
    require(early['leaves']==counts['roots']==8**problem.j and counts['terminal_nodes']==16384 and
            early['edges']+counts['edges']==32*585,'All interior edges and terminal checks')
    failed={k:v for k,v in maxima.items() if v>s.limit(k)}
    bad={k:v for k,v in minima.items() if v<=0.}
    ok=not failed and not bad and status['limit']<=s.TOL
    return dict(report,passed=bool(ok),maxima=maxima,minima=minima,failed=failed,bad=bad,
                early=early,counts=counts,choice=choice,limit=status['limit'])


def create(root,d,k,j,t,x,v,seal,stamp,old_stamp):
    path=root/'runs659'/f'lane{k}'/d
    header=read(path/'registration.json')
    require(header['id']==659 and header['parent']==seal and header['sha256_lf']==old_stamp,
            'Matched surprise identity')
    audit=s.receipt(path,header)
    trial=read(path/'trial.json')
    source.check(audit,trial,header)
    require(audit['passed'],'Verified warm start')
    X,V=s.load(path,trial['sha'],4-j)
    problem=model.Advance(t,x,v,j,X,V)
    first=problem.measure(*problem.init(4,problem.seed))
    head=dict(id=664,parent=seal,surprise=digest(path/'review.json'),sha256_lf=stamp,first=first)
    return problem,head


def process(folder,problem,head,depth,checker,verify):
    if not verify and not folder.exists():
        write_json(private_directory(folder)/'registration.json',head)
    require(read(folder/'registration.json')==head,'Registered input and initial controls')
    if not verify and not (folder/'trial.json').exists():
        s.attempt(problem,folder,depth)
    audit=checker(problem,folder,head)
    if not verify and not (folder/'audit.json').exists():
        write_json(folder/'audit.json',audit)
    require(audit==read(folder/'audit.json'),'Independent A/B replay')
    if verify:
        if not (folder/'review.json').exists():
            write_json(folder/'review.json',dict(edition='B',audit=digest(folder/'audit.json'),
                                               passed=audit['passed']))
        receipt(folder,head,depth)
    return audit


def finish(num,output,lane,stamp,records,verify):
    require(len(records)==len(DAYS)==22,'No dropped months')
    index=dict(id=num,lane=lane,sha256_lf=stamp,records=records)
    path=output/'index.json'
    if not verify and not path.exists():
        write_json(path,index)
    require(read(path)==index,'Complete immutable lane')
    if verify:
        file=output/'review.json'
        review=dict(index=digest(path),receipts=[digest(output/d/'review.json') for d in DAYS])
        if not file.exists():
            write_json(file,review)
        require(read(file)==review,'Signed lane')


def run(base,root,lane,action):
    require(action in ('run','verify') and lane in range(PARTS) and model.PLAN['id']==664
            and not root.resolve().is_relative_to(ROOT),'Private registered lane')
    verify=action=='verify'
    source.verify(read(source.PUBLIC))
    stamp=fingerprints(FILES)
    old_stamp=fingerprints(s.FILES)
    output=root/'runs664'/f'lane{lane}'
    require(output.resolve()==root.resolve()/'runs664'/f'lane{lane}','Dedicated archive')
    records=[]
    for d,k,j,t,(x,v),seal in s.inputs.generate(base,root,RULE,'B' if verify else 'A',lane,PARTS):
        require(k==lane and d==DAYS[len(records)],'All target dates in order')
        folder=output/d
        require(folder.resolve()==output.resolve()/d,'Private case')
        with model.prior.model.installed(t,'both'):
            problem,head=create(root,d,k,j,t,x,v,seal,stamp,old_stamp)
            audit=process(folder,problem,head,4,inspect,verify)
        records.append(digest(folder/'audit.json'))
        print(action,lane,len(records),audit['passed'],audit.get('limit'),audit.get('choice'),
              list(audit.get('failed',{})),list(audit.get('bad',{})),flush=True)
    require(stamp==fingerprints(FILES),'Frozen source')
    finish(664,output,lane,stamp,records,verify)


def cli(func):
    parser=argparse.ArgumentParser()
    for key in ('base','root'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--lane',type=int,choices=range(PARTS),required=True)
    parser.add_argument('--action',choices=('run','verify'),required=True)
    func(**vars(parser.parse_args()))


if __name__=='__main__':
    cli(run)
