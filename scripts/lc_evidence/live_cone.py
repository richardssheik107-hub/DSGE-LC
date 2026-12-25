"""Finite-calendar second moments conditional on the frozen linear response matrices."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from . import live_buffer_stats as stats
from .record import ROOT,VERIFY,read,require,check_hashes,fingerprints,finish,private_directory,write_json

DOC = ROOT/'references/lc_evidence_live_cone_20261225.json'
P,OUT = read(DOC),VERIFY/DOC.name
FILES = list(dict.fromkeys([*stats.FILES,stats.OUT,DOC,Path(__file__).resolve()]))
H,B = P['window'],P['burn']


def cov(y):
    a = y-y.mean(-2,keepdims=True)
    return a.swapaxes(-1,-2)@a/(y.shape[-2]-1)


def values(x,j,down):
    d = np.diff(x,axis=-2)
    f = x[...,1:,6]
    fields = [d[...,5],d[...,4],d[...,7+j]]
    if down:
        fields.append(d[...,17])
    fields += [f-x[...,1:,5],x[...,1:,-1]-f]
    return np.stack(fields,axis=-1)


def design(z,j,down):
    x = z['W']
    impulse = []
    for _ in range(B+H):
        impulse.append(z['M']@x)
        x = z['T']@x
    age = np.arange(B,B+H)[:,None]-np.arange(B+H)
    a = np.where((age>=0)[:,:,None,None],np.array(impulse)[age],0.)
    v = values(a.transpose(1,3,0,2),j,down)
    v -= v.mean(axis=2,keepdims=True)
    require(abs(v[:,3]).max()<1e-13,'Slack collateral is locally inactive')
    v = v[:,np.arange(v.shape[1])!=3]
    return v.transpose(3,0,2,1).reshape(v.shape[-1],-1,v.shape[1])/np.sqrt(H-2)


def normed(g,y):
    scale = 1./np.sqrt(y.diagonal())
    require(np.isfinite(scale).all(),'Variable with zero variance')
    units = np.outer(scale,scale)
    target = y*units
    m = g*scale[:,None,None]
    return m/np.linalg.norm(m,axis=(0,1)),target


def independent(op,target):
    a = np.einsum('ita,jta->ija',op,op).reshape(target.size,-1)
    x,dist = nnls(a,target.ravel(),maxiter=2000)
    residual = target.ravel()-a@x
    scale = np.linalg.norm(target)
    require(np.max(a.T@residual)<1e-8 and abs(residual@(a@x))<1e-8 and
            abs(np.linalg.norm(residual)-dist)<1e-8,'NNLS primal and dual')
    return float(dist/scale)


def positive(a):
    eigen,q = np.linalg.eigh((a+a.T)*.5)
    return (q*np.maximum(eigen,0.))@q.T


def bounds(op,target,iters=None):
    """Inner PSD witness and outer polar-cone separating plane.

    A residual Y is dual feasible when L*(Y)<=0. Subtract enough times I
    from any candidate Y to satisfy this property. Bound is valid even if
    projected gradient has not converged. Coordinates are orthonormalized with a thin QR.
    """
    # Orthonormalize the actual dated response columns instead of inverting
    # their Gram matrix. Two economically distinct inputs can be nearly parallel.
    n,k = op.shape[0],op.shape[-1]
    u,r = np.linalg.qr(op.reshape(-1,k),mode='reduced')
    d = np.linalg.svd(r,compute_uv=False)[::-1]
    require(d[0]>1e-12 and np.max(abs(u@r-op.reshape(-1,k)))<1e-12,'QR support')
    b = u.reshape(op.shape)
    m = np.einsum('ita,jtb->ijab',b,b,optimize=True)
    m = .5*(m+m.swapaxes(-1,-2))
    require(np.max(abs(np.einsum('iiab->ab',m)-np.eye(k)))<1e-11,'Trace unit')
    a = L = m.reshape(n*n,k*k)
    y = target.ravel()
    R = np.linalg.norm(y)
    S,v = L.T@L,L.T@y
    step = 1./np.linalg.eigvalsh(S)[-1]
    x = h = np.zeros((k,k))
    eye = np.eye(n)
    lo,hi = 0.,1.
    primal,dual = np.zeros_like(x),np.zeros((n,n))
    for iter_no in range(1,1+(P['iterations'] if iters is None else iters)):
        cand = positive(h-step*(S@h.ravel()-v).reshape(k,k))
        h,x = cand+((iter_no-1)/(iter_no+2))*(cand-x),cand
        if iter_no not in (1,5) and iter_no%25:
            continue
        X = x
        res = y-a@X.ravel()
        score = np.linalg.norm(res)/R
        if score<hi:
            hi,primal = score,X
        if score<1e-11:
            break
        U = res.reshape(n,n)
        b = (a.T@res).reshape(k,k)
        lam = max(0.,np.linalg.eigvalsh(b)[-1])+2.e-12
        V = U-lam*eye
        val = V/np.linalg.norm(V)
        dual_value = (y@val.ravel())/R
        J = (a.T@val.ravel()).reshape(k,k)
        if dual_value>lo and np.linalg.eigvalsh((J+J.T)/2)[-1]<0:
            lo,dual = dual_value,val
        if hi-lo<2.e-8:
            break
    require(0<=lo<=hi+1e-9 and np.linalg.eigvalsh(primal)[0]>=-1e-9*max(1.,np.linalg.norm(primal))
            and abs(np.linalg.norm(y-a@primal.ravel())/R-hi)<1e-8,'PSD bounds')
    return float(lo),float(hi),int(iter_no),float(d[0]),primal,dual


def score(g,data,subset):
    idx = P['subset'][subset]
    op,target = normed(g[idx],data[idx][:,idx])
    ind = independent(op,target)
    lo,hi,i,d,X,V = bounds(op,target)
    require(lo<=ind+1.e-8,'Relaxation')
    return dict(ind=ind,lo=lo,hi=min(hi,ind),psd=hi,steps=i,smallest=d),X,V


def survey(table,spot,tag):
    links = stats.split.links(table,spot,tag)
    return cov(np.array([[x[k] for k in ('p','qg','U','D','b','s')] for x in links]))


def benchmark(z,idx,op,tape):
    x = stats.screen.simulate(z,idx,tape)
    a = cov(values(x,1,True))
    result = np.array([independent(*normed(op,t)) for t in a])
    return result


def job(study,run,local,out,part):
    dest = private_directory(out/str(part))
    label = stats.P['indices'][part]
    cfg = stats.validate(read(stats.OUT))
    pairs = [r for r in cfg['ranking'] if r['index']==label]
    require(len(pairs)==3,'Complete training families')
    tables = stats.split.load(study)
    market = {(n,spot,tag):survey(tables[n],spot,tag) for n in range(1,11)
              for spot in ('spot','wind') for tag in ('close','settle')}
    require(H==17 and B==stats.screen.B,'Calendar')
    tape = np.random.default_rng(P['seed']).choice([-1.,1.],size=(P['reps'],B+H,8))
    results,checks = [],[]
    for item in [None,*pairs]:
        down = item is not None
        if down:
            number = item['chosen']
            info,z = stats.buf.load(local/str(part),number)
            key,source = str(number),item['scale']
        else:
            info,z = stats.buf.supply.load(run/'局部B',label)
            z['M'] = np.vstack((z['M'],z['M'][6]@z['T']))
            key,source = 'base'+str(label),'base'
        require(info['artifact']==cfg['scenarios'][key]['artifact'],'Same response')
        for j,scope in enumerate(stats.SCOPE):
            g = design(z,j,down)
            if not down:
                index = [0,1,2,4,5]
                full = np.zeros((6,*g.shape[1:]))
                full[index] = g
                g = full
            for (rank,spot,tag),data in market.items():
                main = (rank,spot,tag)==(10,'spot','close')
                for subset in P['subset']:
                    if not down and subset!='market':
                        continue
                    if subset=='market' and j!=1:
                        continue
                    if not main and subset!='core':
                        continue
                    row,X,V = score(g,data,subset)
                    meta = dict(index=label,scale=source,case=key,view=scope,rank=rank,
                                spot=spot,quote=tag,subset=subset)
                    results.append(dict(meta,**row))
                    if main:
                        checks.append(dict(meta,primal=X.tolist(),dual=V.tolist()))
            if down and j==1 and source=='primary':
                test = benchmark(z,label,g,tape)
                value = next(r['ind'] for r in results if r['scale']==source and r['rank']==10 and
                          r['view']==scope and r['spot']=='spot' and r['quote']=='close' and r['subset']=='core')
                simulation = dict(count=len(test),exceed=int((test>=value).sum()),
                                  levels=np.quantile(test,[.05,.5,.95,.99]).tolist(),actual=value)
                with (dest/'draws.npy').open('xb') as f:
                    np.save(f,test,allow_pickle=False)
            print(part,key,scope,len(results),flush=True)
    write_json(dest/'extrema.json',checks)
    return finish(dest,dict(sha256_lf=fingerprints(FILES),simulation=simulation,
                             part=part,label=label,count=len(results)),{'scores.csv':results})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['study','run','local','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--part',type=int,choices=range(4),required=True)
    job(**vars(p.parse_args()))
