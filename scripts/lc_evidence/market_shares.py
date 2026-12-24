"""Bound the four-market comparison over a continuum of fixed vintage shares."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import market_overlap as ov
from .record import (ROOT,VERIFY,check_hashes,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

mc,rj = ov.mc,ov.mc.rj
DOC = ROOT/'references/lc_evidence_market_shares_20261225.json'
OUT = VERIFY/'lc_evidence_market_shares_20261225.json'
FILES = [*ov.FILES,ov.OUT,DOC,Path(__file__).resolve()]
PLAN = read(DOC)
EPS,PAD = PLAN['tolerance'],PLAN['pad']
CORNERS = np.array(list(product((0.,1.),repeat=2)))


def directions(grid):
    # Do not rely on the fitted offset. Any chosen direction gives a valid inequality.
    obs = grid.reshape(-1,4)
    a = ConvexHull(obs).equations[:,:4]
    H = np.vstack([np.eye(4),-np.eye(4),a])
    H /= np.abs(H).sum(1)[:,None]
    return H,(H@obs.T).max(1)


def unit(x):
    n = np.linalg.norm(x)
    require(n>1.e-11,'Nonconstant signal')
    return x/n


def cosine_range(mid,radius,v):
    norm = np.linalg.norm(mid,axis=-1)
    ok = norm>radius+PAD
    safe = np.where(ok,norm,1.)
    center = np.arccos(np.clip((mid@v)/safe,-1.,1.))
    width = np.arcsin(np.minimum(1.,(radius+PAD)/safe))
    low = np.cos(np.minimum(np.pi,center+width))-PAD
    high = np.cos(np.maximum(0.,center-width))+PAD
    return np.where(ok,low,-1.),np.where(ok,high,1.)


class Window:
    def __init__(self,z):
        a = z['inv']
        b = .25*.75*z['c']/.99
        c = .25*.25*z['state'][:,5]/.99
        np.testing.assert_allclose(a+b+c,z['physical'],rtol=0.,atol=1.e-12)
        self.components = np.stack([a,b,c])
        require(a.shape==(22,) and self.components.min()>0,'Ledger')
        p,q = [np.diff(np.log(z[k])) for k in ('spot','q')]
        basis = np.log(z['forward'][1:]/z['spot'][1:])
        model = np.column_stack([np.ones_like(p),p,q])
        require(np.linalg.cond(model)<1.e6,'Controls')
        qr = np.linalg.qr(model)[0]
        self.P = np.eye(21)-qr@qr.T
        self.p = unit(p-p.mean())
        self.b = unit(self.P@basis)
        self.next_q = unit(q[1:]-q[1:].mean())
        self.pq = float(self.p@unit(q-q.mean()))

    def growth(self,w):
        return np.diff(np.log(self.components[0]+w@self.components[1:]),axis=-1)

    def bound(self,ij,depth):
        W = (ij[:,None,:]+CORNERS)/(2**depth)
        x = self.growth(W)
        lo,hi = x.min(1)-PAD,x.max(1)+PAD
        mid,half = .5*(lo+hi),.5*(hi-lo)
        r = np.linalg.norm(half,axis=-1)
        lag = mid[:,:-1]-mid[:,:-1].mean(1,keepdims=True)
        fixed = np.full(len(ij),self.pq)
        limits = [(fixed-PAD,fixed+PAD),
                  cosine_range(mid-mid.mean(1,keepdims=True),r,self.p),
                  cosine_range(mid@self.P,r,self.b),
                  cosine_range(lag,np.linalg.norm(half[:,:-1],axis=-1),self.next_q)]
        return np.stack(limits,axis=-1).transpose(1,0,2)

    def at(self,w):
        x = self.growth(np.array(w))
        return np.array([self.pq,self.p@unit(x-x.mean()),self.b@unit(self.P@x),
                         self.next_q@unit(x[:-1]-x[:-1].mean())])


def cover(window,grid,planes):
    H,u = planes
    hp,hn = np.maximum(0,H),np.minimum(0,H)
    cells = np.zeros((1,2),dtype=int)
    leaves = []
    for d in range(PLAN['max_depth']+1):
        keep = []
        for start in range(0,len(cells),256):
            ij = cells[start:start+256]
            box = window.bound(ij,d)
            G = box[:,0]@hp.T+box[:,1]@hn.T-u
            j = G.argmax(1)
            gap = G[np.arange(len(ij)),j]
            for cell,k,margin,limits in zip(ij,j,gap,box,strict=True):
                if margin<=EPS:
                    ab = (cell+.5)/(2**d)
                    y = window.at(ab)
                    if (H@y-u).max()<=EPS:
                        cert = ov.support(grid,y)
                        if cert['distance']<=EPS:
                            return [],dict(shares=ab.tolist(),values=y.tolist(),proof=cert)
                    if d<PLAN['max_depth']:
                        keep.append(cell)
                        continue
                row = dict(depth=d,i=int(cell[0]),j=int(cell[1]),excluded=bool(margin>EPS),gap=float(margin))
                row.update({f'v{i}':float(v) for i,v in enumerate(H[k])})
                row.update({f'lo{i}':float(v) for i,v in enumerate(limits[0])})
                row.update({f'hi{i}':float(v) for i,v in enumerate(limits[1])})
                leaves.append(row)
        if not keep:
            break
        cells = (2*np.array(keep)[:,None,:]+CORNERS.astype(int)).reshape(-1,2)
    require(sum(4.**(-r['depth']) for r in leaves)==1.,'Entire square')
    return leaves,None


def assemble(grid,root,market):
    v = rj.validate(read(rj.OUT))
    look = {(int(a['s']),a['label'],a['design'],int(a['start']),int(a['path']),float(a['weight'])):
            np.array([float(a[k]) for k in mc.PLAN['early'][:4]]) for a in market}
    require(len(look)==6336,'All prior scores')
    H = directions(grid)
    reports,rows,items = [],[],[]
    for r in v['cases']:
        s,l,d = r['s'],r['label'],r['design']
        old,z,_ = mc.jc.unpack(root,s,l,d,'ratio')
        require(old['archive']==r['archive'],'Archive')
        tag = dict(s=s,label=l,design=d)
        sub,proofs = [],[]
        for t,i in product(mc.PLAN['starts'][d],range(r['paths'])):
            data = {k:z[k][i,t:t+22] for k in ('spot','q','inv','c','physical','state','forward')}
            window = Window(data)
            for w in mc.PLAN['weights']:
                np.testing.assert_allclose(window.at([w,w]),look.pop((s,l,d,t,i,w)),rtol=0.,atol=1.e-10)
            leaves,found = cover(window,grid,H)
            meta = dict(**tag,start=t,path=i)
            rows.extend(dict(**meta,**a) for a in leaves)
            issue = sum(4.**(-a['depth']) for a in leaves if not a['excluded'])
            result = 'inside' if found else 'unresolved' if issue else 'excluded'
            if found:
                proofs.append(dict(start=t,path=i,**found))
            sub.append(dict(**meta,flag=not bool(z['passed'][i,t:t+22].all()),result=result,
                            cells=len(leaves),unknown=issue,
                            min_gap=min((a['gap'] for a in leaves if a['excluded']),default=0.)))
        info = {k:sum(a['result']==k for a in sub) for k in ('excluded','unresolved','inside')}
        margins = [a['min_gap'] for a in sub if a['result']=='excluded']
        reports.append(dict(**tag,**info,n=len(sub),flags=sum(a['flag'] for a in sub),
                            leaves=sum(a['cells'] for a in sub),proofs=proofs,
                            smallest=min(margins,default=None),max_unknown=max(a['unknown'] for a in sub)))
        items.extend(sub)
        print(s,l,d,info,reports[-1]['leaves'],flush=True)
    require(not look,'All windows checked')
    return reports,rows,items


def validate(v):
    check_hashes(v,FILES)
    ref = mc.validate(read(mc.OUT))
    ov.validate(read(ov.OUT))
    require(v['plan']==PLAN and len(v['reports'])==12,'Protocol')
    for r,b in zip(v['reports'],ref['reports'][::3],strict=True):
        require(all(r[k]==b[k] for k in ['s','label','design']) and
                r['n']==b['stats']['n']==r['excluded']+r['unresolved']+r['inside'] and
                r['flags']==b['stats']['bad'][0] and r['inside']==len(r['proofs']),'Coverage')
        require((r['smallest'] is not None and r['smallest']>EPS) if r['excluded'] else
                r['smallest'] is None,'Exclusion margin')
        require((0.<r['max_unknown']<=1.) if r['unresolved'] else r['max_unknown']==0.,'Unknown cells')
        for a in r['proofs']:
            require(all(0.<=x<=1. for x in a['shares']) and a['proof']['distance']<=EPS,'Witness')
    return v


def run(base,night,out):
    private_directory(out)
    ref = mc.validate(read(mc.OUT))
    market = rows(night/'六组市场A/windows.csv',ref['local_sha256']['windows.csv'])
    grid = ov.targets(base,night)[:,:,:4]
    reports,leaves,items = assemble(grid,night/'交互A',market)
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,reports=reports))
    return finish(out,v,{'windows.csv':items,'leaves.csv':leaves})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('base','night','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.base,a.night,a.out)
    if a.publish:
        write_json(OUT,v)
