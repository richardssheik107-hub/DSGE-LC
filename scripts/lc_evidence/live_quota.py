"""State-contingent portfolio KKT with a real-market position scale scenario."""
import argparse
from pathlib import Path
import numpy as np

from . import live_limits as limits,live_floor as inv
from .record import ROOT,read,require,digest,private_directory,write_json,fingerprints

DOC = ROOT/'references/lc_evidence_live_quota_20261225.json'
P = read(DOC)
FILES = list(dict.fromkeys([*limits.FILES,*inv.FILES,DOC,Path(__file__).resolve()]))


def values(m,z,f):
    # Positive payoff for the long. Today's consumption and beta cancel
    # in a normalized, equal-probability valuation.
    N = len(z['h'])
    p = f['spot'].reshape(N,-1)
    c = f['consumption'].reshape(N,-1,4)
    a = c[:,:,1:]**(-np.array(m.p.gamma[1:]))
    return (p[:,:,None]*a).sum(1)/a.sum(1)


def projected(h,quote,valuations,capacity,unit):
    chosen,shadow = limits.project(h+(valuations-quote[:,None])/unit,capacity)
    return np.column_stack((unit*shadow,h[:,:2]-chosen[:,:2]))


class Quota(inv.Floor):
    def __init__(self,run,local,parts,i,closure,hedges,kind):
        super().__init__(run,local,parts,i,closure)
        r,z = limits.load(hedges,(i,kind,P['size']))
        self.position_source = r['artifact']
        self.volume = float(r['limit'])
        self.kind = kind
        self.h = z['h']
        self.policy = z['G']
        self.center = limits.base.s.center(self.m,self.h)
        self.unit = r['var']/(self.m.c0.spot*self.m.c0.q)
        require(abs(self.h.sum())<1.e-12 and abs(self.h).max()<=self.volume+1.e-12 and
                abs(self.policy[:,[3,14,15]]).max()<1e-10 and self.unit>0,'Boundary rule')
        require(abs(self.volume/self.m.c0.q-limits.sizes()[(kind,P['size'])])<1e-12,'Historical scale')
        self.adjust = 1.

    def equations(self,x,z,future,scaled):
        eq = super().equations(x,z,future,scaled)
        r = projected(z['h'],z['forward'],values(self.m,z,future),self.volume,self.unit)
        if scaled:
            r /= np.r_[self.m.c0.spot,self.m.c0.q,self.m.c0.q]
        eq[:,10:13] = r
        return eq


def check(t,x,v):
    # Test the inequality signs via the endpoints of the payoff interval.
    # Measurements in raw normalized prices; also open the 16-way kernel.
    layers = []
    for j,u in enumerate(v):
        count = np.zeros(3,dtype=int)
        maxerr = mismatch = settlement = shadow = 0.
        interior = j+1<len(v)
        lower = np.inf
        for k in range(0,len(u),192):
            sl = slice(k,k+192)
            a,b = x[j][sl],u[sl]
            z = t.allocation(a,b)
            h = z['h']
            count += (abs(h)>=t.volume-1.e-9).sum(0)
            maxerr = max(maxerr,float((abs(h)-t.volume).max()))
            settlement = max(settlement,float(abs(h.sum(1)).max()))
            lower = min(lower,float((z['next_bonds'][:,3]*z['bond_price']-
                                     z['collateral']*z['spot']*abs(h[:,2])).min()))
            if not interior:
                continue
            m = t.m
            y = m.successors(a,z)
            s = slice(k*8,(k+192)*8)
            y8 = x[j+1][s].reshape(len(z['spot']),8,t.ns)
            delta = y-np.repeat(y8,2,axis=1)
            delta[:,::2,3] += 2*m.p.shock_scales[3]
            mismatch = max(mismatch,float(abs(delta).max()))
            future = t.allocation(y.reshape(-1,t.ns),np.repeat(v[j+1][s],2,axis=0))
            gap = future['spot'].reshape(len(a),16)-z['forward'][:,None]
            c = future['consumption'].reshape(len(a),16,4)
            for owner in range(3):
                r = owner+1
                kernel = (m.p.beta*m.prob*(c[:,:,r]/z['consumption'][:,None,r])**(-m.p.gamma[r]))
                surplus = (kernel*gap).sum(1)/kernel.sum(1)
                q = h[:,owner]
                # Each pair must have zero nonnegative min. This avoids a
                # discontinuous 'near active' threshold for acceptance.
                long = np.minimum(t.volume-q,np.maximum(0.,surplus))
                short = np.minimum(t.volume+q,np.maximum(0.,-surplus))
                prod = np.maximum(surplus,0.)*(t.volume-q)+np.maximum(-surplus,0.)*(t.volume+q)
                maxerr = max(maxerr,float(np.max(abs(np.column_stack([long,short,prod])))))
                shadow = max(shadow,float(abs(surplus).max()))
        layers.append(dict(level=j,n=len(u),active=count.tolist(),dynamic=interior,price=shadow,
                           kkt=maxerr,transition=mismatch,clearing=settlement,collateral=lower))
    return layers


def job(run,local,parts,hedges,out,i,kind,closure,last,resume):
    t = Quota(run,local,parts,i,closure,hedges,kind)
    v = None
    for depth in range(1,last+1):
        dest = out/f'c{i:03}'/kind/closure/f'd{depth}'
        file = dest/'solution.npz'
        if resume and (dest/'audit.json').exists():
            row = read(dest/'audit.json')
            require(row['sha256_lf']==fingerprints(FILES) and row['position']==t.position_source and
                    (row['case'],row['depth'],row['kind'],row['closure'])==(i,depth,kind,closure),'Resume')
            if row['passed']:
                require(digest(file)==row['artifact'],'Resume solution')
                with np.load(file,allow_pickle=False) as z:
                    v = [z[f'v{j}'] for j in range(depth+1)]
        else:
            private_directory(dest)
            row = dict(case=i,depth=depth,kind=kind,closure=closure,limit=t.volume,
                       sha256_lf=fingerprints(FILES),position=t.position_source,policy=t.artifact,passed=False)
            try:
                with np.errstate(all='raise',under='ignore'):
                    x,v = t.correct(depth,v)
                    cap = inv.path.root.levels(t,x,v)
                    layers = inv.review(t,x,v)
                    original = t.errors(x,v)
                    risk = check(t,x,v)
                    z = t.allocation(x[0],v[0])
                with file.open('xb') as f:
                    np.savez_compressed(f,**{k+str(j):u for k,a in [('x',x),('v',v)] for j,u in enumerate(a)})
                ok = (original['limit']<=P['stop']['raw'] and max(a['gap'] for a in cap)<=P['stop']['raw']
                      and all(a['bad']==0 for a in layers) and all(a['kkt']<=P['stop']['raw']
                      and a['clearing']<=P['stop']['settlement'] and a['transition']<=1.e-11
                      and a['collateral']>0 for a in risk))
                summary = {k:z[k][0].tolist() for k in ['spot','forward','q','inv','physical','h','c']}
                if t.extra:
                    summary['down'] = float(z['down'][0])
                row.update(active=cap,levels=layers,risk=risk,errors=original,root=summary,
                           artifact=digest(file),passed=bool(ok))
            except (ValueError,ArithmeticError,RuntimeWarning,np.linalg.LinAlgError) as e:
                row.update(error=type(e).__name__,detail=str(e))
            row.update(trace=t.trace)
            write_json(dest/'audit.json',row)
        print('Saved',i,kind,closure,depth,row['passed'],row.get('errors',{}).get('limit'),
              row.get('detail','')[:160],flush=True)
        if not row['passed']:
            break


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['run','local','hedges','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--cases',nargs='+',type=int,choices=P['cases'],default=P['cases'])
    p.add_argument('--kinds',nargs='+',choices=P['settings'],default=P['settings'])
    p.add_argument('--closure',choices=P['closures'],required=True)
    p.add_argument('--last',type=int,choices=P['depths'],default=4)
    p.add_argument('--resume',action='store_true')
    args = vars(p.parse_args())
    kinds = args.pop('kinds')
    for i in args.pop('cases'):
        for name in kinds:
            job(i=i,kind=name,**args)
