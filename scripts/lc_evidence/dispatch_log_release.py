"""#693. Keep the original merit and compare directions on eight fixed worst blocks."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_edge_release as source, dispatch_log_schur as schur, dispatch_boundary_blocks as blocks
from .record import ROOT, read, require, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_log_local_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_log_local_20261228.json'
FILES=list(dict.fromkeys([*source.FILES,source.PUBLIC,*blocks.FILES,*schur.FILES,REG,Path(__file__).resolve()]))
init=source.init


class Direction:
    """Delegate every other method, including all checks, to the unmodified system."""
    def __init__(self,t):
        self.t=t
        self.eliminate=schur.SchurView(t).eliminate

    def __getattr__(self,key):
        return getattr(self.t,key)


def worst(t,x,v,reference):
    chunks=[]
    require(len(x)==len(v)==7 and len(x[5])==32768,'Complete terminal parents')
    for start in range(0,32768,128):
        s=slice(start,start+128)
        f=slice(8*start,8*(start+128))
        z=t.allocation(x[5][s],v[5][s])
        later=t.allocation(x[6][f],v[6][f])
        chunks.append(t.equations(x[5][s],z,later,False)[:,9])
    gap=np.concatenate(chunks)
    i=int(np.argmax(abs(gap)))
    require(np.isfinite(gap).all() and abs(gap[i]-reference['f_peak_signed'])<1.e-11 and
            int(np.sum(abs(gap)>.1))==reference['f_over'],'Same unprojected F peak as the full signed census')
    return blocks.subset(x,v,[i*8],1)


def compare(t,x,v):
    require(len(x)==len(v)==2 and len(x[0])==len(v[0])==1 and len(x[1])==len(v[1])==8,
            'Single fixed current state and all retained children')
    start=init.src._array_sha(*x,*v)
    output={}
    for name,view in (('original',t),('log',Direction(t))):
        r=blocks.solve(view,x,v)
        require(start==init.src._array_sha(*x,*v),'No mutation across alternatives')
        output[name]=dict(stop=r['stop'],steps=r['steps'],final=r['final'],initial=r['initial'])
    return output


def signature():
    return source.canonical(fingerprints(FILES))


def project(base,root):
    stamp=signature()
    census=read(source.PUBLIC)
    source.verify(census)
    t,x,v,parent=init.src.prepare(base,root,'B')
    rows=[]
    with init.six.d5.model.installed(t,'both'),init.tp.terminal(t),np.errstate(all='raise',under='ignore'):
        for k in range(8):
            state,seed,token=init.src.child(x,v,k)
            t.s=state.copy()
            registration=dict(parent=parent,child=token,sha256_lf=fingerprints(init.FILES))
            b,h=init.initial(t,seed,registration,init.folder(root,k))
            states,controls=t.init(6,b)
            require(h['report']['converged'] and h['first']['limit']==census['children'][k]['initial'],
                    'Same local initializer')
            xx,vv=worst(t,states,controls,census['children'][k])
            del states,controls,b
            row=compare(t,xx,vv)
            print(k,[(a,r['stop'],len(r['steps']),r['final']['limit']) for a,r in row.items()],flush=True)
            rows.append(dict(child=k,**row))
    data=dict(id=693,source=stamp,children=rows)
    verify(data)
    return data


def verify(data):
    census=read(source.PUBLIC)
    source.verify(census)
    plan=read(REG)
    require(data['id']==plan['id']==693 and data['source']==signature()
            and plan['iterations']==18 and plan['backtrack']==10 and plan['internal']==1.e-10
            and [r['child'] for r in data['children']]==list(range(8)),'Matched eight parent blocks')
    for row,ref in zip(data['children'],census['children'],strict=True):
        require(set(row)=={'child','original','log'} and row['original']['initial']==row['log']['initial']
                and row['original']['initial']+1.e-11>=ref['peaks']['F'],'Common starting errors')
        for a in ('original','log'):
            r=row[a]
            f=r['final']
            require(r['stop'] in ('internal','backtrack','cap') and len(r['steps'])<=18
                    and all(s in [2.**-i for i in range(11)] for s in r['steps'])
                    and np.isfinite([r['initial'],f['limit'],f['dynamic_min'],f['leaf_min']]).all()
                    and f['limit']>=0. and 0<=f['bound']<=8
                    and (r['stop']!='internal' or f['limit']<=1.e-10),'Original residual and margins')
    return source.canonical(data)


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
