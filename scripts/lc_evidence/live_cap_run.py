"""Local checkpoints of the capacity-constrained trees. Economic audit is independent."""
import argparse
from pathlib import Path
import numpy as np
from . import live_cap as cap
from .record import require,fingerprints,read,write_json,digest,private_directory

FILES = [*cap.FILES,Path(__file__).resolve()]
P = cap.P


def levels(t,x,v):
    out = []
    for a,u in zip(x,v,strict=True):
        total = np.zeros(6,dtype=int)
        high = np.zeros(6)
        low = np.full(6,np.inf)
        error,nodes = 0.,0
        for start in range(0,len(u),2048):
            sl = slice(start,start+2048)
            z = t.allocation(a[sl],u[sl])
            w,b = z['mult'],z['space']
            active = w>1e-8
            total += active.sum(0)
            nodes += int(active.any(1).sum())
            high = np.maximum(high,w.max(0))
            low = np.minimum(low,b.min(0))
            err = max(abs(w*b).max(),abs(np.minimum(w,b)).max())
            require(np.isfinite(err) and np.isfinite(high).all() and np.isfinite(low).all(),'Finite')
            error = max(error,float(err))
        out.append(dict(n=len(u),active=total.tolist(),any=nodes,high=high.tolist(),low=low.tolist(),gap=error))
    return out


def load(t,folder,depth,full=False):
    meta = read(folder/'audit.json')
    require(meta['sha256_lf']==fingerprints(FILES) and meta['case']==t.id and meta['depth']==depth and
            meta['policy']==t.artifact and meta['closure']==t.closure and
            digest(folder/'solution.npz')==meta['artifact'],'Stored horizon')
    with np.load(folder/'solution.npz',allow_pickle=False) as s:
        v = [s[f'v{j}'] for j in range(depth+1)]
        if full:
            return meta,[s[f'x{j}'] for j in range(depth+1)],v
    return meta,v


def run(run,local,out,parts,id,closure,last,resume=False):
    t = cap.Cap(run,local,parts,id,closure)
    parent = out/f'c{id:03}'/closure
    v = None
    for depth in range(1,last+1):
        folder = parent/f'd{depth}'
        if resume and (folder/'audit.json').exists():
            info,v = load(t,folder,depth)
        else:
            private_directory(folder)
            print('Start',id,closure,depth,flush=True)
            try:
                with np.errstate(all='raise',under='ignore'):
                    x,v = t.solve(depth,v)
                    stages = levels(t,x,v)
                    errors = t.errors(x,v)
            except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as e:
                write_json(folder/'failure.json',dict(case=id,depth=depth,closure=closure,
                    error=type(e).__name__,detail=str(e),trace=t.trace,sha256_lf=fingerprints(FILES)))
                print('Unsolved',id,closure,depth,str(e),flush=True)
                return
            source = folder/'solution.npz'
            with source.open('xb') as f:
                np.savez_compressed(f,**{k+str(j):u for k,a in [('x',x),('v',v)] for j,u in enumerate(a)})
            info = dict(sha256_lf=fingerprints(FILES),case=id,depth=depth,closure=closure,trace=t.trace,
                        artifact=digest(source),policy=t.artifact,levels=stages,errors=errors,
                        solved=max(errors['limit'],max(r['gap'] for r in stages))<=cap.t.STOP['raw'])
            write_json(folder/'audit.json',info)
            load(t,folder,depth)
        print('Saved',id,closure,depth,info['solved'],info['trace'][-1]['limit'],
              [r['any'] for r in info['levels']],flush=True)
        if not info['solved']:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['run','local','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--id',type=int,choices=P['ids'],nargs='+',required=True)
    p.add_argument('--closure',choices=P['terminal'],required=True)
    p.add_argument('--last',type=int,choices=range(1,7),default=5)
    p.add_argument('--resume',action='store_true')
    args = vars(p.parse_args())
    for case in args.pop('id'):
        run(id=case,**args)
