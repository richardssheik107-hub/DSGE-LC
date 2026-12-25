"""#472. Direct report-level tests, endpoint enumeration and separate coverage bounds."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_coverage_direction as m
from scripts.lc_evidence.record import VERIFY,read,rows,require
from tests.test_lc_live_joint_inventory import archive


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0.)


def reload(study,v):
    obs,names,forecasts,series,support = archive(study,v)
    live = study/'实据校核_20261225'
    def source(folder,file,key):
        signed = read(VERIFY/f'lc_evidence_live_{key}_20261225.json')
        return rows(live/(folder+v)/file,signed['local_sha256'][file])
    layer = source('双约货权','change.csv','dual_custody')
    old = source('客户调查','curves.csv','custody_range')
    nodes = ['kernel','joint','diagonal']
    shape = (30,len(nodes)*len(names),12)
    curves = np.full(shape,np.nan)
    for row in layer:
        j = int(row['index'])
        if j<30 or j==256:
            i = nodes.index(row['method'])*14+names.index(row['name'])
            value = [float(row['m'+str(z)]) for z in range(12)]
            if j<30:
                require(np.isnan(curves[j,i]).all(),'No duplicate observations')
                curves[j,i] = value
            else:
                same(value,forecasts['pooled'][i,:,1])
    for row in old:
        j = int(row['step'])
        if j<30:
            same(curves[j,names.index(row['name'])],[float(row['m'+str(z)]) for z in range(12)])
    require(np.isfinite(curves).all(),'Every measured branch')
    error = max(float(row['curvature']) for row in old)/(8*256**2)
    return obs,forecasts['pooled'],series['movable'],curves,error


def face(vertices,basis):
    projection = vertices@basis
    positive = np.flatnonzero(projection>0.)
    negative = np.flatnonzero(projection<0.)
    require(len(positive)+len(negative)==len(projection),'No exact tie')
    ids = np.eye(len(projection))
    points = list(ids[positive])
    for i,j in product(positive,negative):
        # Solve for the zero-basis intersection directly.
        x = np.linalg.solve([[projection[i],projection[j]],[1.,1.]],[0.,1.])
        points.append(x@ids[[i,j]])
    w = np.array(points)
    same(w.sum(1),1.)
    require(np.min(w)>=0. and np.min(w@projection)>=-1.e-12,'Allowed weights')
    return w


def audit_upper(obs,pred,actual,curves,err):
    edge = face(pred[:,:,2],obs['basis'])
    y = edge@pred[:,:,0]
    inv = edge@curves
    cases = actual-obs['total']+obs['g']
    # Explicit common levels for every vertex and date, including the April base.
    lin = np.stack([(u@cases.T).max(1) for u in inv])
    mag = (abs(cases[0])+abs(cases[2**np.arange(11)]-cases[0]).sum(0)).sum()
    zero,one = [],[]
    for i,vec in enumerate(inv):
        const = lin[i][:,None]+lin[i][None,:]
        zero.append(const)
        # Equivalent via ||Y||^2 - ||Y-U||^2 instead of cross terms.
        one.append(const+y@y.T-(y-vec)@(y-vec).T)
    upper = []
    for k,(first,last) in enumerate(zip(inv[:-1],inv[1:],strict=True)):
        start = np.maximum(zero[k],zero[k+1])+2*err*mag
        finish = np.maximum(one[k],one[k+1])+2*err*mag
        # Per-date rounding and the exact remainder for a product of two lines.
        for j in range(inv.shape[-1]):
            p = np.maximum(abs(first[:,j]),abs(last[:,j]))+abs(y[:,j])
            slope = (first[:,j]-last[:,j])*.5
            finish += err*(p[:,None]+p[None,:]+err)+abs(np.outer(slope,slope))
        upper.append([max(finish.max(),np.max(start+a*(finish-start)))/obs['den'][3]
                      for a in [0.,1/256,1/128,1/64,1/32,1/16,1/8,1/4,1/2,1.]])
    return len(edge),np.array(upper)


def direct(obs,pred,paths,curve,proof,method):
    w = np.asarray(proof['weights'])
    a = float(proof['alpha'])
    z = proof['endpoint']
    require(len(z)==11 and all(j in (0.,1.) for j in z),'Shared observed endpoints')
    i = int(''.join(str(int(t)) for t in z),2)
    require(0.<a<=1. and min(w)>=0. and abs(sum(w)-1.)<1.e-12 and len(w)==len(pred),'Mixture')
    s = paths[i]
    g,m,q,t = [obs[k] for k in ['g','steel','sq','total']]
    truth = np.vstack([m,s,m-q,s-t,q,obs['primary'],obs['basis']])
    h = g+a*(w@pred[:,:,0])
    u = a*(w@curve)
    steel = u if method=='common' else a*(w@pred[:,:,1])
    null = np.zeros_like(truth)
    null[2:4] = -h
    null[4:6] = g
    new = np.vstack([steel,u,steel-h,u-h,h,h,a*(w@pred[:,:,2])])
    ref = null.copy()
    ref[2:4] = -g
    den = np.maximum(obs['den'],np.square(truth-ref).sum(1))
    result = np.square(truth-null).sum(1)
    return (result-np.square(truth-new).sum(1))/den,result,den


def continuous(obs,pred,paths,curves,proof,method,err):
    x,b,d = direct(obs,pred,paths,curves[0],proof,method)
    y,c,e = direct(obs,pred,paths,curves[1],proof,method)
    same(b,c)
    same(d,e)
    # Reconstruct the maximum endpoint residual from actual SSE reductions.
    r = np.sqrt(np.maximum(0.,b-np.minimum(x,y)*d))
    keys = [1,3] if method=='steel_full' else [0,1,2,3]
    r[keys] += proof['alpha']*np.sqrt(12)*err
    return (b-r*r)/d



def independent(study,v,report,tables):
    obs,forecast,paths,all_curves,err = reload(study,v)
    index = {(z['group'],int(z['cell'])):json.loads(z['upper']) for z in tables['directions.csv']}
    grid = {(z['group'],z['method'],int(z['index'])):json.loads(z['proof']) if z['proof'] else None
            for z in tables['grid.csv']}
    intervals = {(z['group'],z['method'],int(z['cell'])):z for z in tables['intervals.csv']}
    require((len(index),len(grid),len(intervals))==(58,120,116),'All cases')
    proofs = shared = 0
    retained = [t for (group,method,t),p in grid.items() if group=='kernel' and method=='steel_full' and p]
    node = max(retained)
    original = grid['kernel','steel_full',node]
    for group,n in [('kernel',14),('combined',42)]:
        pred,curves = forecast[:n],all_curves[:,:n]
        nedge,bounds = audit_upper(obs,pred,paths,curves,err)
        same(bounds,[index[group,k] for k in range(29)])
        rejected = bounds<-1.e-8
        result = report['panels'][group]
        require(result['vertices']==nedge and result['exclusions']==rejected.sum(0).tolist(),'Cell exclusions')
        for method in ('steel_full','common'):
            count = small = 0
            for k in range(30):
                witness = grid[group,method,k]
                if not witness:
                    continue
                gain = direct(obs,pred,paths,curves[k],witness,method)[0]
                same(witness['gains'],gain)
                require(min(gain)>1.e-8,'Seven actual squared losses all strictly lower')
                count += 1
                small += int(witness['alpha']<.01)
            proofs += count
            exists = []
            success = []
            for k in range(29):
                row = intervals[group,method,k]
                check = dict(original,weights=original['weights']+[0.]*(n-14))
                require(int(row['common_node'])==node,'One weight vector for all cases')
                guarantee = continuous(obs,pred,paths,curves[k:k+2],check,method,err)
                same(float(row['common_min']),min(guarantee))
                success.append(min(guarantee)>1.e-8)
                if str(row['node']) in ('','None'):
                    require(not row['lower'],'No invented witness')
                    exists.append(False)
                    continue
                t = int(row['node'])
                require(t in (k,k+1),'Neighboring proof')
                z = continuous(obs,pred,paths,curves[k:k+2],grid[group,method,t],method,err)
                same(z,json.loads(row['lower']))
                require(min(z)>1.e-8 and not rejected[k,0],'Guaranteed closure')
                exists.append(True)
            shared += sum(success)
            leading = lambda states:next((i for i,value in enumerate(states) if not value),29)
            cutoff = max([-1]+[k for k in range(29) if not rejected[k,0]])+1
            expect = dict(grid=count,below_percent=small,feasible=sum(exists),leading=leading(exists),
                          excluded=int(rejected[:,0].sum()),tail=cutoff,shared_leading=leading(success))
            expect['open'] = 29-expect['feasible']-expect['excluded']
            require(result['cases'][method]==expect,'Every registered interval and grid point')
    return proofs,shared


def local(study,v,dest):
    c = m.validate(read(dest/'audit.json'))
    require(c==read(m.OUT),'Public receipt')
    values = {fn:rows(dest/fn,ref) for fn,ref in c['local_sha256'].items()}
    print(v,'seven-way grid and common cell checks',independent(study,v,c,values))


class CoverageDirection(unittest.TestCase):
    def test_curvature_and_quadratic(self):
        rng = np.random.default_rng(472)
        y = rng.normal(size=(4,6))
        a,b = rng.normal(size=(2,4,6))
        s = rng.normal(size=(9,6))
        err = .015
        upper = m.bounds(a,b,y,(a@s.T).max(1),(b@s.T).max(1),err,np.abs(s).sum(1).max(),1.)
        for _ in range(150):
            w = rng.dirichlet(np.ones(4))
            t = rng.uniform()
            u = w@(t*a+(1-t)*b+rng.uniform(-err,err,size=a.shape))
            actual = s[rng.integers(len(s))]
            for floor,ceiling in zip(m.FLOORS,upper,strict=True):
                alpha = rng.uniform(floor,1.)
                score = 2.*(u@actual)+alpha*(2.*u@(w@y)-u@u)
                self.assertLessEqual(score,ceiling+1.e-10)

    def test_shared_levels_and_common_comparator(self):
        rng = np.random.default_rng(123)
        r = rng.normal(size=(7,5))
        moves = np.diff(np.eye(6),axis=0)
        x = np.array([1.,0.,1.,0.,0.,1.])
        v = rng.normal(size=(2,5,3))
        u = rng.normal(size=(2,5))
        w = np.array([.2,.8])
        a = .1
        actual,d = m.allocations(r,moves,x,v,u,'steel_full')
        same(actual[[1,3]]-r[[1,3]],np.tile(np.diff(x),(2,1)))
        gain,baseline,delta,den = m.criteria(r,actual,d,w,a)
        same(delta[0],a*(w@v[:,:,1]))
        same(delta[1],a*(w@u))
        same(baseline[3],actual[3]+a*(w@v[:,:,0]))
        same(gain*den,(2*baseline*delta-delta**2).sum(1))
        with self.assertRaises(ValueError):
            m.criteria(r,actual,d,w,0.)

    def test_direction_without_comparable_weight(self):
        r = np.ones((7,3))
        v = np.ones((2,3,3))*.5
        x = np.zeros(2)
        jumps = np.zeros((3,2))
        u = np.ones((2,3))*.25
        example = m.witness(r,jumps,x,v,u,'common')
        self.assertIsNotNone(example)
        lower = m.guarantee(r,jumps,v,u,u,'common',example,0.)
        same(lower,example['gains'])
        self.assertIsNone(m.witness(r,jumps,x,v,-u,'common'))

    def test_published(self):
        c = m.validate(read(m.OUT))
        for key in ('endpoint','private'):
            changed = deepcopy(c)
            changed[key] = ['unexpected']
            with self.assertRaises(ValueError):
                m.validate(changed)
        bad = deepcopy(c)
        bad['panels']['kernel']['cases']['common']['tail'] += 30
        with self.assertRaises(ValueError):
            m.validate(bad)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--dest',type=Path,required=True)
    args = p.parse_args()
    local(args.study,args.version,args.dest)
