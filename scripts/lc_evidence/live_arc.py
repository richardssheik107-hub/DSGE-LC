"""One-parameter numerical continuation at the first failed loading step of #373."""
import argparse
from pathlib import Path
import numpy as np

from . import live_continuation as path
from .record import ROOT,read,require,write_json,private_directory,fingerprints,digest

DOC = ROOT/'references/lc_evidence_live_arc_20261225.json'
P = read(DOC)
FILES = [*path.FILES,DOC,Path(__file__).resolve()]
K = 8


def inner(a,b):
    return float(a[0]*b[0]+sum(np.sum(x*y)/len(x) for x,y in zip(a[1],b[1],strict=True)))


def add(a,b,h):
    return (a[0]+h*b[0],[x+h*y for x,y in zip(a[1],b[1],strict=True)])


def unit(a):
    d = np.sqrt(inner(a,a))
    require(d>0 and np.isfinite(d),'Nonzero direction')
    return float(a[0]/d),[x/d for x in a[1]]


class Arc(path.Continuation):
    def shift(self):
        extra = np.zeros((K,self.ns))
        extra[:,:2] = self.change*self.m.eps[1::2,:2]
        return extra

    def block(self,x,v,child):
        n = len(x)
        k = self.ns+self.nu+2
        step = path.root.cap.P['step']
        delta = np.eye(k,k-2)*1j*step
        X = (x[:,None,:]+delta[:,:self.ns]).reshape(n*k,self.ns)
        U = (v[:,None,:]+delta[:,self.ns:]).reshape(n*k,self.nu)
        if child is None:
            r = self.residual(X,U)
        else:
            cv,g,H,L = child
            z = self.allocation(X,U)
            Y = self.move(X,z).reshape(n,k,K,self.ns)
            Y[:,-1] += 1j*step*self.shift()
            change = np.einsum('nlbs,nbas->nlba',Y.imag,H)
            change[:,-2] += step*g
            change[:,-1] += step*L
            child_z = self.allocation(Y.reshape(-1,self.ns),(cv[:,None]+1j*change).reshape(-1,self.nu))
            r = self.equations(X,z,child_z,True)
        q = r.reshape(n,k,self.nu)
        jac = q.imag.transpose(0,2,1)/step
        jac[:,:,-2] += q[:,-1].real
        matrix = jac[:,:,self.ns:-2]
        answer = np.linalg.solve(matrix,-np.concatenate([jac[:,:,:self.ns],jac[:,:,-2:]],axis=2))
        return answer[:,:,-2],answer[:,:,:self.ns],answer[:,:,-1]

    def eliminate(self,x,v):
        depth = len(v)-1
        update = [None]*len(v)
        for j in range(depth,-1,-1):
            n = len(v[j])
            g,H,L = np.empty_like(v[j]),np.empty((n,self.nu,self.ns)),np.empty_like(v[j])
            chunk = 70 if j==depth else 8
            for t in range(0,n,chunk):
                sl = slice(t,min(t+chunk,n))
                future = None
                if j!=depth:
                    future = [a[t*K:sl.stop*K].reshape(sl.stop-t,K,*a.shape[1:])
                              for a in (v[j+1],*update[j+1])]
                g[sl],H[sl],L[sl] = self.block(x[j][sl],v[j][sl],future)
            update[j] = g,H,L
        return update

    def responses(self,x,v,updates):
        # Differentiate both through the predetermined stocks and through
        # the arrival of new shocks at the next layer. Same residual step.
        d = np.zeros((1,2,self.ns))
        fixed,sensitivity = [],[]
        h = 1e-23
        for j,(g,H,L) in enumerate(updates):
            change = np.stack([g,L],axis=1)+np.einsum('nas,nks->nka',H,d)
            fixed.append(change[:,0])
            sensitivity.append(change[:,1])
            if j+1<len(x):
                X = (x[j][:,None]+1j*h*d).reshape(-1,self.ns)
                V = (v[j][:,None]+1j*h*change).reshape(-1,self.nu)
                b = self.move(X,self.allocation(X,V)).imag.reshape(len(g),2,K,self.ns)/h
                b[:,1] += self.shift()
                d = b.transpose(0,2,1,3).reshape(-1,2,self.ns)
        return (0.,fixed),(1.,sensitivity)

    def follow(self,point,normal,step):
        predicted = add(point,normal,step)
        z = predicted
        self.trace = []
        for it in range(P['max_iterations']+1):
            self.lam,v = z
            x = self.state(v)
            r = self.measure(x,v)
            w = inner(normal,add(z,predicted,-1.))
            error = max(abs(w),r['limit'])
            self.trace.append(dict(lam=float(self.lam),plane=w,**r))
            print(self.closure,it,self.lam,error,flush=True)
            if error<=P['internal'] or it==P['max_iterations']:
                return z,x,error<=P['gate']
            update = self.eliminate(x,v)
            g,f = self.responses(x,v,update)
            dot = inner(normal,f)
            require(abs(dot)>1e-12,'Local tangent orthogonal to plane')
            dl = -(w+inner(normal,g))/dot
            self.trace[-1]['tangent'] = float(np.sign(dot)*unit(f)[0])
            self.trace[-1]['response'] = float(np.sqrt(inner(f,f)))
            for j in range(P['backtracks']+1):
                alpha = 2.**-j
                self.lam = z[0]+dl*alpha
                if self.lam<=0:
                    continue
                trial = [(u+dl*k,H) for u,H,k in update]
                try:
                    X,V = self.trial(x,v,trial,alpha)
                    candidate = self.lam,V
                    plane = inner(normal,add(candidate,predicted,-1.))
                    new = self.measure(X,V)
                except (ValueError,ArithmeticError,RuntimeWarning):
                    continue
                if max(abs(plane),new['merit'])<max(abs(w),r['merit']):
                    self.trace[-1]['alpha'] = alpha
                    z = candidate
                    break
            else:
                return z,x,False
            del update,trial


def origin(o,folder):
    require(o.id==P['case'],'Frozen focus')
    points,sources = [],[]
    for j in P['seed_rows']:
        sub = folder/f'c{o.id:03}'/o.closure/'d4'/f't{j:03}'
        rec = read(sub/'audit.json')
        require(rec['sha256_lf']==fingerprints(path.FILES) and rec['policy']==o.artifact and
                rec['nominal'] and rec['accounts_ok'] and rec['artifact']==digest(sub/'solution.npz'),
                'Validated starting point')
        sources.append(rec['artifact'])
        with np.load(sub/'solution.npz',allow_pickle=False) as f:
            v = [f[f'v{k}'] for k in range(P['depth']+1)]
        o.lam = rec['lam']
        require(o.errors(o.state(v),v)['limit']<=P['gate'],'Reconstructed seed')
        points.append((o.lam,v))
    return *points,sources


def continue_arc(o,folder,out):
    previous,point,sources = origin(o,folder)
    step = P['step']
    count,j,after = 0,0,-1
    while count<P['max_points']:
        normal = unit(add(point,previous,-1.))
        dest = private_directory(out/o.closure/f't{j:03}')
        row = dict(closure=o.closure,case=o.id,step=step,normal=normal[0],origin=point[0],previous=previous[0],
                   sources=sources,sha256_lf=fingerprints(FILES),policy=o.artifact,converged=False)
        try:
            with np.errstate(all='raise',under='ignore'):
                y,x,ok = o.follow(point,normal,step)
                o.lam = y[0]
                v = y[1]
                if ok and y[0]>=1.:
                    o.lam = 1.
                    x,v = o.correct(P['depth'],v)
                    y = o.lam,v
                    ok = o.errors(x,v)['limit']<=P['gate']
                cap = path.root.levels(o,x,v)
                levels = path.accounts(o,x,v)
                ok = ok and max(u['gap'] for u in cap)<=P['gate']
                file = dest/'solution.npz'
                with file.open('xb') as f:
                    np.savez_compressed(f,**{k+str(a):l for k,d in [('x',x),('v',v)] for a,l in enumerate(d)})
                row.update(lam=y[0],artifact=digest(file),converged=ok,levels=levels,active=cap,
                           feasible=ok and all(u['bad']==0 for u in levels))
        except (ArithmeticError,ValueError,RuntimeWarning,np.linalg.LinAlgError) as e:
            row.update(exception=type(e).__name__,reason=str(e))
        row['trace'] = o.trace
        write_json(dest/'audit.json',row)
        print('Point',o.closure,j,row.get('lam'),row['converged'],row.get('feasible'),flush=True)
        j += 1
        if not row['converged']:
            step *= .5
            if step<P['min']:
                break
            continue
        if after>=0:
            after += 1
        elif y[0]<point[0]:
            after = 0
        if after>=4 or y[0]>=1. or not row['feasible']:
            break
        count += 1
        previous,point = point,y
        if len(o.trace)<=5:
            step = min(P['max'],2*step)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['run','local','folder','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--closure',choices=P['closures'],required=True)
    a = p.parse_args()
    continue_arc(Arc(a.run,a.local,a.parts,P['case'],a.closure),a.folder,a.out)
