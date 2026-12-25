"""Conditional historical compatibility with one common innovation sequence."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from . import emp216_source as src
from .record import (ROOT,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

DOC = ROOT/'references/lc_evidence_emp_pathfit_20261225.json'
PLAN = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*src.FILES,src.OUT,DOC,Path(__file__).resolve()]))
S = src.e.S
CHECK = PLAN['checks']
FACTORS = PLAN['factors']
BLOCKS = PLAN['blocks']
BURN = S.B


def observed(root,key,join):
    panel = {}
    for (j,q),_,p,w,_,_ in src.prices(root,join,key):
        if j==PLAN['day']:
            for label,v in zip(PLAN['sources'],[p,w],strict=True):
                panel[label,q] = v-v.mean(0)
    main = panel['original','close']
    sd = np.sqrt(np.mean(main**2,axis=0))
    require(len(panel)==4 and sd.shape==(6,) and sd.min()>0,'Observation panel')
    return list(panel),np.stack(list(panel.values()))/sd,sd


def map_response(z,n,offset,sd):
    m,w,t = z['M'],z['W'],z['T']
    h = n+BURN
    v = w
    all_ir = []
    for _ in range(h):
        all_ir.append(m@v)
        v = t@v
    all_ir = np.stack(all_ir)
    require(np.max(abs(all_ir[:,:,3]))<CHECK['collateral'],'Unused collateral sign')
    g = np.delete(all_ir,3,axis=2)
    levels = np.stack((g[:,5],g[:,4],g[:,7+offset],g[:,6]-g[:,5],
                       g[:,0]-g[:,3],g[:,1]-g[:,2]),axis=1)
    age = np.arange(BURN,h)[:,None]-np.arange(h)
    a = np.where((age>=0)[:,:,None,None],levels[age],0.)
    y = a[1:]-a[:-1]
    y[:,:,3] = a[1:,:,3]
    r = y.transpose(0,2,1,3).reshape(n-1,6,-1)
    return (r-r.mean(0))/sd[:,None]


def best(A,Y):
    """Primal fit and explicit lower bound, including numerically unused directions."""
    u,s,vh = np.linalg.svd(A,full_matrices=False)
    use = s>s[0]*1.e-13
    require(use.any(),'Nonzero directions')
    u,s,vh = u[:,use],s[use],vh[use]
    dim = A.shape[1]
    for row,y in enumerate(Y):
        rhs = s*(y@u)
        def coeff(lam):
            return rhs/(s*s+lam)
        for factor in FACTORS:
            bound = factor*np.sqrt(dim)
            def slack(lam):
                return np.linalg.norm(coeff(lam))-bound
            lam = 0.
            if slack(0.)>0.:
                hi = 2.*np.linalg.norm(rhs)/bound
                lam = brentq(slack,0.,hi,xtol=1.e-40,rtol=1.e-14)
            a = coeff(lam)@vh
            length = np.linalg.norm(a)
            a = a*min(1.,bound/max(length,1.e-50))
            residual = y-A@a
            size = np.linalg.norm(residual)
            # All feasible histories have distance >= d'y - R ||A' d||
            # for any vector d in the unit ball. Avoid unstable normalization
            # near an exact fit by using the zero lower bound there.
            dual = residual/size if size>CHECK['gap']*np.sqrt(len(y))*.95 else np.zeros_like(y)
            dual /= max(1.,np.linalg.norm(dual))
            lower = max(0.,dual@y-bound*np.linalg.norm(dual@A))
            rms = float(size/np.sqrt(len(y)))
            gap = float((size-lower)/np.sqrt(len(y)))
            require(-1.e-10<=gap<CHECK['gap'] and
                    np.linalg.norm(a)<=bound+CHECK['feasibility'],'Verify primal and dual '+str(gap))
            yield row,factor,rms,gap,a,dual


def trial(A,X,meta,stash):
    indiv = np.zeros((len(FACTORS),len(X),6))
    blocks = [('x'+str(j),[j]) for j in range(6)]
    blocks.extend((k,q) for k,q in BLOCKS.items() if len(q)>1)
    fitted = []
    for group,q in blocks:
        mat = A[:,q].reshape(-1,A.shape[-1])
        y = X[:,:,q].reshape(len(X),-1)
        all_params = []
        for row,factor,rms,gap,a,d in best(mat,y):
            fid = FACTORS.index(factor)
            all_params.append(np.r_[a,d])
            if group.startswith('x'):
                indiv[fid,row,q[0]] = rms
                if q not in ([0],[1]):
                    continue
                name = 'spot' if q==[0] else 'volume'
            else:
                name = group
            separate = float(np.sqrt(np.mean(indiv[fid,row,q]**2)))
            require(rms+CHECK['gap']>=separate and np.isfinite(rms),'Subset restriction')
            fitted.append(dict(**meta,group=name,factor=factor,source=row,rms=rms,
                         separate=separate,penalty=float(np.sqrt(max(0.,rms*rms-separate**2))),
                         use=float(np.linalg.norm(a)/np.sqrt(len(a))),gap=gap))
        stash[meta['key']+'_'+str(meta['inv'])+'_'+group] = np.array(all_params)
    return fitted

def summarize(results):
    summary = []
    for key in PLAN['calendars']:
        for block in BLOCKS:
            by = [a for a in results if a['key']==key and a['group']==block]
            for f in FACTORS:
                choices = [a for a in by if a['factor']==f]
                main = [a for a in choices if a['source']==0 and a['inv']==1]
                require(len(main)==37 and len(choices)==444,'Balanced membership')
                low = min(choices,key=lambda x:x['rms'])
                pick = min(main,key=lambda x:x['rms'])
                summary.append(dict(key=key,group=block,factor=f,
                        primary=pick['rms'],case=pick['i'],separate=pick['separate'],
                        primary_penalty=pick['penalty'],floor=low['rms'],inv=low['inv'],
                        source=low['source'],index=low['i'],separate_here=low['separate'],
                        families={k:min(r['rms'] for r in main if S.KEYS[r['i']]==k)
                                  for k in dict.fromkeys(S.KEYS)}))
    return summary


def run(root,join,folder,out):
    private_directory(out)
    datasets = {k:observed(root,k,join) for k in PLAN['calendars']}
    sources = datasets['prior'][0]
    require(all(t[0]==sources for t in datasets.values()) and sources[0]==('original','close')
            and BURN==20,'Frozen series')
    records,archives = [],[]
    for i in range(37):
        _,z = S.sp.load(folder,i)
        stash = {}
        for key,(_,x,sd) in datasets.items():
            stash[key+'_panel'] = x
            stash[key+'_sd'] = sd
            for k in range(3):
                A = map_response(z,x.shape[1]+1,k,sd)
                records.extend(trial(A,x,dict(i=i,key=key,inv=k),stash))
        file = out/f'fit{i:02}.npz'
        with file.open('xb') as stream:
            np.savez_compressed(stream,**stash)
        archives.append(digest(file))
        print(i,len(records),max(a['gap'] for a in records),flush=True)
    report = dict(plan=PLAN,sha256_lf=fingerprints(FILES),archives=archives,
                  sources=[list(a) for a in sources],results=summarize(records),
                  gap=max(a['gap'] for a in records),count=len(records),
                  nonlinear=False,estimation=False)
    return finish(out,report,{'fits.csv':records})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['count']==37*2*3*4*7*4 and len(v['archives'])==37 and
            v['gap']<CHECK['gap'] and not v['estimation'] and not v['nonlinear'],'Coverage')
    table = v['results']
    require(len(table)==56,'Blocks')
    for k in PLAN['calendars']:
        for block in BLOCKS:
            subset = [r for r in table if r['key']==k and r['group']==block]
            require([a['factor'] for a in subset]==FACTORS and
                    all(n['primary']<=p['primary']+CHECK['gap'] for p,n in zip(subset,subset[1:])),
                    'Increasing ball')
            for q in subset:
                require(0<=q['floor']<=q['primary']<=1+CHECK['gap'] and
                        q['primary']+CHECK['gap']>=q['separate']>=0 and
                        abs(q['primary']-min(q['families'].values()))<1.e-10,'Lower envelope')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','join','folder','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.root,a.join,a.folder,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(v==read(OUT),'Reproduction')
