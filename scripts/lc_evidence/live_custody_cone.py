"""#468. A common positive stock and basis gain needs two positive inner products."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import live_custody_checks as ck
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_custody_cone_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*ck.FILES,ck.OUT,DOC,Path(__file__).resolve()]
K = 2*ck.cr.N
T = P['margin']
CLOCKS = ['last','proportional','movable']


def vertices(value):
    """The clipped simplex has only pure vertices and intersections on its edges."""
    eye = np.eye(len(value))
    keep = list(eye[value>=0.])
    for i in np.flatnonzero(value>0.):
        for j in np.flatnonzero(value<0.):
            keep.append((value[i]*eye[j]-value[j]*eye[i])/(value[i]-value[j]))
    if not keep:
        return np.empty((0,len(value)))
    w = np.stack(keep)
    require(w.min()>=0. and (w@value).min()>=-1.e-12,'Face intersections')
    ck.cr.equal(w.sum(1),1.)
    return w


def envelope(u,base,moves,edge):
    y = edge@u
    return y@base+np.maximum(y@moves,0.).sum(-1)


def point(weight,u,b,stock,basis,moves,den):
    """Move from a face into the strictly positive halfspace, then verify both SSEs."""
    change = (weight@u@moves>0.).astype(float)
    target = stock+moves@change
    v = np.eye(len(b))[np.argmax(b@basis)]
    x0 = weight@u@target
    x1 = v@u@target
    if x0<=0. or v@b@basis<=0.:
        return None
    gamma = .5 if x1>=0. else x0/(2.*(x0-x1))
    w = (1.-gamma)*weight+gamma*v
    y = np.stack([target,basis])
    forecast = np.stack([w@u,w@b])
    a = float(min(1.,np.min((y*forecast).sum(1)/(forecast**2).sum(1))))
    gain = ((y*y)-(y-a*forecast)**2).sum(1)/den
    if not (0.<a<=1. and min(gain)>T):
        return None
    ck.cr.equal(w.sum(),1.)
    require(w.min()>=0. and np.array_equal(change,change**2),'A common witness')
    return dict(weights=w.tolist(),endpoints=change.tolist(),alpha=a,gains=gain.tolist())


def segment(a,safety):
    cells = np.maximum(a[:-1],a[1:])+safety
    excluded = cells< -T
    # Upper bound for each closed cell. Display a contiguous terminal interval only.
    cutoff = K if not np.any(excluded) else (int(np.flatnonzero(~excluded)[-1]+1)
                      if not np.all(excluded) else 0)
    return cells,dict(excluded=int(excluded.sum()),tail=cutoff,
                       upper=float(np.ceil(cells.max()*1.e5)/1.e5))


def inspect(scope,grid,curvature,r,p,b,moves,ledger):
    basis = r[6]
    den = np.array([r[1]@r[1],basis@basis])
    score = (b@basis)/den[1]
    edge = vertices(score)
    require(score.max()>T and min(abs(score))>T,'Observed basis signs separated from zero')
    out = dict(vertices=len(edge),cases={})
    for clock in CLOCKS:
        values = p[1] if clock=='proportional' else r[1]
        dates = moves if clock=='movable' else np.zeros_like(moves)
        limit = envelope(grid,values,dates,edge)/den[0]
        # Interpolation error is uniform over positive mixtures and shared endpoints.
        err = curvature/(8.*K*K)
        safety = float(err*(abs(values)+abs(dates).sum(1)).sum()/den[0])
        best = limit.max(1)
        cells,result = segment(best,safety)
        witnesses = []
        for i,top in enumerate(best):
            witness = None
            j = np.argmax(limit[i])
            if top>0.:
                witness = point(edge[j],grid[i],b,values,basis,dates,den)
            if witness:
                witnesses.append(i)
            ledger.append(dict(scope=scope,clock=clock,index=i,max_dot=top,
                         safety=safety,next_bound=cells[i] if i<K else '',
                         witness=json.dumps(witness) if witness else ''))
        out['cases'][clock] = dict(**result,witnesses=len(witnesses),
                    largest=max(witnesses,default=-1))
    return out


def run(study,version):
    prior = ck.validate(read(ck.OUT))
    names,r,p,pred,moves,sparse = ck.inputs(study,version)
    data = study/'实据校核_20261225'
    cert = read(ck.cr.OUT)
    raw = rows(data/('客户调查'+version)/'curves.csv',cert['local_sha256']['curves.csv'])
    require([(a['name'],int(a['step'])) for a in raw]==[(n,i) for n in names for i in range(K+1)],
            'No skipped grid points')
    grid = np.array([[float(a['m'+str(i)]) for i in range(12)] for a in raw]).reshape(
        len(names),K+1,12).transpose(1,0,2)
    ck.cr.equal(sparse,grid[::K//4])
    curvature = max(float(a['curvature']) for a in raw)
    ck.cr.equal(curvature/(8.*ck.cr.N**2),cert['max_error'])
    summary,ledger = {},[]
    for scope in ck.cr.mb.SETS:
        mask = np.asarray([scope=='all' or n.endswith('_6_3') for n in names])
        summary[scope] = inspect(scope,grid[:,mask],curvature,r,p,pred[mask,:,2],moves,ledger)
    recovered = 0
    earlier = rows(data/('客户口径'+version)/'checks.csv',prior['local_sha256']['checks.csv'])
    for z in earlier:
        answer = summary[z['scope']]['cases'][z['clock']]
        if answer['excluded']==K:
            require(z['status']!='feasible','Reject inconsistency with fixed grid')
            recovered += int(z['status']=='undetermined')
    return dict(sha256_lf=fingerprints(FILES),steps=K,groups=summary,resolved=recovered),{'limits.csv':ledger}


def validate(report):
    check_hashes(report,FILES)
    previous = ck.validate(read(ck.OUT))
    require(report['steps']==K and list(report['groups'])==list(ck.cr.mb.SETS),'Shared support')
    for group in report['groups'].values():
        require(group['vertices']>=1 and list(group['cases'])==CLOCKS,'Clipped simplexes')
        for v in group['cases'].values():
            require(set(v)=={'excluded','tail','upper','witnesses','largest'}
                    and 0<=K-v['tail']<=v['excluded']<=K and
                    0<=v['witnesses']<=v['largest']+1<=K+1,'Bounds and witness')
            require((v['witnesses']==0)==(v['largest']==-1) and
                    (v['upper']>=0. or v['excluded']==K) and
                    (v['largest']<v['tail'] or v['tail']==K),'No overlapping certificates')
            if v['excluded']==K:
                require(v['tail']==v['witnesses']==0,'Closed continuous interval')
    require(0<=report['resolved']<=previous['totals'][-1],'Earlier grid reconciliation')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(not args.dest.resolve().is_relative_to(ROOT),'Keep witnesses private')
    result,tables = run(args.study,args.version)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
