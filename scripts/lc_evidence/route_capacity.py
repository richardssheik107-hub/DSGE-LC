"""Smallest year-to-year availability-ratio change not rejected by necessary orderings."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import route_margin as rm
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_route_capacity_20261222.json'
FILES = [*rm.FILES,rm.OUT,Path(__file__).resolve()]
PLAN = dict(window=rm.PLAN['windows']['recent'],year=2025,rounding_pp=.5,
            designs=['common','sc','mica','both'],range='physical only',
            note='k=(available/statistical in 2025)/(available/statistical in 2024). '
                 'Exact breakpoints, also test equality at interval contact. No inference on actual shutdowns.')
ONE = Fraction(1)


def knots(values, later):
    """Only order changes can improve joint feasibility. Include the physical endpoints."""
    start = Fraction(2*int(max(values[later]))-1,200)
    end = Fraction(200,2*int(max(values[~later]))-1)
    cut = {ONE,start,end}
    for a in values[~later]:
        for b in values[later]:
            for sign in (-1,1):
                q = Fraction(2*int(b)+sign,2*int(a)-sign)
                if start<=q<=end:
                    cut.add(q)
    return sorted(cut)


def ordering(col,later,ratio,touch=False):
    # Multiply all normalized rates by k. Cross products avoid equality errors.
    scale = np.where(later,ratio.denominator,ratio.numerator)
    lo = (2*col-1)*scale
    hi = np.minimum((2*col+1)*scale,200*min(ratio.denominator,ratio.numerator))
    require((lo<=hi).all(),'Physical bound')
    compare = np.greater_equal if touch else np.greater
    mask = compare(lo[:,None],hi[None,:])
    np.fill_diagonal(mask,False)
    return mask


def split(grid,touch):
    # Each open interval is represented by its midpoint; the objective uses the infimum.
    cells = {k:abs(k-1) for k in grid}
    if touch:
        for a,b in zip(grid,grid[1:]):
            cells[(a+b)/2] = min(abs(a-1),abs(b-1))
    return dict(sorted(cells.items()))


def search(x,u,later,design,touch=False):
    require(design in PLAN['designs'] and u.shape==(len(x),2) and later.dtype==bool and
            later.shape==(len(x),) and 0<later.sum()<len(x) and np.all(u==np.rint(u)) and
            np.all((u>=1)&(u<=99)),'Grid inputs')
    u = u.astype(np.int64)
    grids = [knots(col,later) for col in u.T]
    if design=='common':
        lo,hi = max(g[0] for g in grids),min(g[-1] for g in grids)
        grids = [sorted(k for k in set(grids[0]+grids[1]) if lo<=k<=hi)]
    elif design in ('sc','mica'):
        grids[int(design=='sc')] = [ONE]
    scores = [split(g,touch) for g in grids]
    grids = [list(g) for g in scores]
    mats = [np.array([ordering(col,later,k,touch) for k in grids[min(j,len(grids)-1)]])
            for j,col in enumerate(u.T)]
    best = None
    witness = None
    calls = 0

    def visit(box):
        nonlocal calls,best,witness
        # Every point in a box respects all inequalities in the intersection.
        # A positive lower bound on this relaxation rules out the entire box.
        least = [min(range(i,j),key=lambda h:s[g[h]]) for g,s,(i,j) in zip(grids,scores,box)]
        point = [g[h] for g,h in zip(grids,least)]
        distance = max(s[z] for s,z in zip(scores,point))
        if best is not None and distance>=best:
            return
        pairs = box*2 if design=='common' else box
        order = np.stack([np.all(m[i:j],axis=0) for m,(i,j) in zip(mats,pairs)],axis=2)
        calls += 1
        lower = rm.joint_bound(x,order)
        if lower>rm.TOL:
            return
        if all(i+1==j for i,j in box):
            best = distance
            witness = point*2 if design=='common' else point
            return
        axis = max(range(len(box)),key=lambda t:box[t][1]-box[t][0])
        i,j = box[axis]
        mid = (i+j)//2
        parts = [(i,mid),(mid,j)]
        if least[axis]>=mid:
            parts.reverse()
        for part in parts:
            visit(box[:axis]+[part]+box[axis+1:])

    visit([(0,len(g)) for g in grids])
    if witness is not None:
        k = np.array(list(map(float,witness)))
        require(all(np.max(u[later,j]-.5)<=100*k[j]+1e-9 and
                    k[j]*np.max(u[~later,j]-.5)<=100+1e-9 for j in (0,1)),
                'This relaxed witness violates the physical upper bound')
        matrices = [ordering(col,later,r,touch) for col,r in zip(u.T,witness)]
        close(rm.joint_bound(x,np.stack(matrices,axis=2)),0.,rm.TOL)
    return dict(grids=[len(g) for g in grids],calls=calls,
                distance=float(best) if best is not None else None,
                example=list(map(str,witness)) if witness is not None else None)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(v['results'])=={k+s for k in rm.PLAN['measures']
            for s in ('','_touch')},'Design')
    for label,cases in v['results'].items():
        diag = v['within'][label]
        require(diag['fixed']+rm.TOL>=max(diag['by_year']),'Annual lower bound')
        if diag['fixed']>rm.TOL:
            require(cases['both']['distance'] is None,'Inconsistent within-year ranks')
        require(set(cases)==set(PLAN['designs']),'Alternatives')
        d = cases['both']['distance']
        for k,r in cases.items():
            if r['distance'] is None:
                require(r['example'] is None,'Missing')
                continue
            s,m = map(Fraction,r['example'])
            distance = max(abs(float(s)-1),abs(float(m)-1))
            if label.endswith('_touch'):
                weak = v['results'][label[:-6]][k]['distance']
                require(weak is not None and weak<=r['distance']<=distance+1.e-10,'Touch')
            else:
                close(distance,r['distance'])
            require(d is not None and 0<=d<=r['distance'],'Nested')
            require(k=='both' or (k=='sc' and m==1) or (k=='mica' and s==1)
                    or (k=='common' and s==m),'Grid')
    return v


def run(base,book,out):
    private_directory(out)
    parent = rm.validate(read(rm.OUT))
    raw,_ = rm.original(book,base/'第一阶段_产业依据与方程检验/研究复核')
    data = rm.summer.cost.panel(base)
    labels = months(*PLAN['window'])
    require([r['month'] for r in data[-len(labels):]]==labels,'Years')
    u = np.array([[float(r[k+'_pct']) for k in ('sc','mica')] for r in data[-len(labels):]])
    later = np.array([int(t[:4])==PLAN['year'] for t in labels])
    report = dict(sha256_lf=fingerprints(FILES),plan=PLAN,results={},within={})
    private = []
    for key in rm.PLAN['measures']:
        x = rm.invoices(raw,data,key,'average')[-len(u):]
        close(rm.joint(x,u),parent['cases']['recent_'+key+'_average']['joint'],rm.TOL)
        for touch in (False,True):
            label = key+('_touch' if touch else '')
            # The same-year screen is invariant to any constant year multiplier.
            order = np.stack([ordering(col.astype(int),later,ONE,touch) for col in u.T],axis=2)
            annual = [rm.joint_bound(x[t],order[t][:,t]) for t in (~later,later)]
            within = order & (later[:,None]==later[None,:])[:,:,None]
            report['within'][label] = dict(fixed=rm.joint_bound(x,within),by_year=annual)
            found = {design:search(x,u,later,design,touch) for design in PLAN['designs']}
            report['results'][label] = found
            for design,r in found.items():
                if not r['example']:
                    private.append(dict(field=label,design=design,route=None,month=None,factor=None,
                                        higher_than=None,lower_than=None))
                else:
                    for j,factor in enumerate(map(Fraction,r['example'])):
                        mask = ordering(u[:,j].astype(int),later,factor,touch)
                        for i,t in enumerate(labels):
                            private.append(dict(field=label,design=design,route=['sc','mica'][j],month=t,
                                                factor=str(factor),higher_than=int(mask[i].sum()),
                                                lower_than=int(mask[:,i].sum())))
    return finish(out,validate(report),{'ordering_counts.csv':private})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['base','book','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.book,args.out)
    if args.publish:
        write_json(OUT,result)
