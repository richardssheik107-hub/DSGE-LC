"""#670. Child-specific local starting guesses, stored separately from the solves."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import dispatch_renew_source as src, dispatch_renew_local as local
from .record import ROOT, digest, read, require, fingerprints, write_json, private_directory

REG=ROOT/'references/lc_evidence_dispatch_renew_20261228.json'
FILES=list(dict.fromkeys([*src.FILES,*local.FILES,REG,Path(__file__).resolve()]))
six,tp=src.six,src.tp


def source(base,root,k,edition):
    require(read(REG)['pair']==4 and type(k) is int and k in range(8)
            and not root.resolve().is_relative_to(ROOT),'Authorized case')
    stamp=fingerprints(FILES)
    t,x,v,head=src.prepare(base,root,edition)
    opening,seed,token=src.child(x,v,k)
    require(head['children'][k]==token,'Exact child order')
    return t,opening,seed,dict(parent=head,child=token,sha256_lf=stamp)


def folder(root,k):
    path=root/'leaf670'/f'child{k}'
    require(path.resolve()==root.resolve()/'leaf670'/f'child{k}','Storage outside repository')
    return path


def prepare(base,root,k):
    place=folder(root,k)
    t,opening,seed,head=source(base,root,k,'A')
    with six.d5.model.installed(t,'both'),tp.terminal(t),np.errstate(all='raise',under='ignore'):
        t.s=opening.copy()
        x,v=t.init(6,seed)
        six.layout(x,v)
        registered=dict(head,leaf=src._array_sha(x[-1],v[-1]))
        if not place.exists():
            write_json(private_directory(place)/'source.json',registered)
        require(read(place/'source.json')==registered,'Verified source order')
        if (place/'initial.json').is_file():
            return read(place/'initial.json')
        print('Local begin',k,len(x[-1]),flush=True)
        leaf,report=local.initialize(t,x[-1],v[-1])
        print('Local result',k,report,flush=True)
        require(head['sha256_lf']==fingerprints(FILES),'Stable local derivative implementation')
        output=place/'terminal.npy'
        with output.open('xb') as f:
            np.save(f,leaf,allow_pickle=False)
        result=dict(source=digest(place/'source.json'),array=digest(output),report=report)
        write_json(place/'initial.json',result)
        return result


def initial(t,seed,head,place):
    """Replay all initial states and local errors without recalculating Newton steps."""
    x,v=t.init(6,seed)
    six.layout(x,v)
    source_file=place/'source.json'
    token=read(place/'initial.json')
    path=place/'terminal.npy'
    require(read(source_file)==dict(head,leaf=src._array_sha(x[-1],v[-1]))
            and token['source']==digest(source_file) and digest(path)==token['array'],'Bound appended layer')
    w=np.load(path,allow_pickle=False)
    require(w.shape==v[-1].shape and w.dtype==v[-1].dtype and np.isfinite(w).all(),'Complete stored guesses')
    report=token['report']
    start,finish=(local.warm.errors(t,x[-1],q) for q in (v[-1],w))
    require(report['nodes']==262144 and report['initial']==float(start.max()) and
            report['limit']==float(finish.max()) and len(report['steps'])<=18 and
            all(step in [2.**-j for j in range(11)] for step in report['steps']) and
            len(report['active'])==len(report['steps'])+1 and
            report['active'][0]==int((start>local.warm.TOL).sum()) and
            report['active'][-1]==int((finish>local.warm.TOL).sum()) and
            report['converged']==(report['active'][-1]==0) and
            0<=report['parity']<=1.e-10 and (report['verified']>0 or report['blocks']==0),
            'All initial and final residuals authenticated')
    if report['converged']:
        v[-1]=w
    return v,dict(head,initializer=digest(place/'initial.json'),report=report,first=t.measure(x,v))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--child',type=int,choices=range(8),required=True)
    args=cli.parse_args()
    prepare(args.base,args.root,args.child)
