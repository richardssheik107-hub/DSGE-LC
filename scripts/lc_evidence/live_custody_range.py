"""#463. Bound the full interval of survey inclusion of customer-owned stock."""
import argparse
from pathlib import Path

import numpy as np

from . import live_news_channels as channels, live_month_bound as mb
from .record import (ROOT, VERIFY, read, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_custody_range_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*channels.FILES,channels.OUT,*mb.FILES,mb.OUT,DOC,Path(__file__).resolve()]))
N = P['cells']
c = channels.c
equal = channels.equal


def evaluate(nodes,weights,grid):
    before,client0,after,client1 = nodes
    require(min(before.min(),after.min())>0. and min(client0.min(),client1.min())>=0.,
            'Both reported totals positive including the no-customer case')
    equal(weights.sum(1),1.)
    require(weights.min()>=0.,'Nonnegative weights')
    # A difference of two nonpositive log curvatures, each bounded by its value at zero.
    curvature = max(float((client0/before).max()),float((client1/after).max()))**2
    u = []
    for x in grid:
        branch = np.log((after+x*client1)/(before+x*client0))
        u.append(weights@branch)
    return np.asarray(u),curvature


def forecasts(study,version,archive,names,pred):
    ref = channels.validate(read(channels.OUT))
    plans,_ = c.sc.sources()
    dates,_,source,quotes,_ = c.load(study,version)
    require(dates[:12].tolist()==mb.stock.T[:12] and ref['sizes'][0]==12,'Same weekly coverage')
    y = source['spot_close'][:12]
    ok,change,width = quotes['close']
    require(ok.all(),'All dual-leg close prices')
    grid = np.linspace(0.,1.,2*N+1)
    curves,curvatures = [],[]
    last = None
    for idx,(name,(tag,mode,h,j,key,_)) in enumerate(zip(names,plans,strict=True)):
        if last!=(tag,mode,h):
            if last:
                del t,x,v
            t,x,v,frozen = c.sc.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(frozen==key and name==f'{tag}_{mode}_{h}_{j}','No replacement of layer')
        z,raw = c.layer(t,x,v,j)
        p = c.sc.probabilities(z,y[:,1],y[:,0],'both')
        weights = []
        for i in range(len(y)):
            w = p[i,:,None]*c.likelihood(raw[:,:,0],change[i,0],width[i],'kernel')
            weights.append(w.ravel()/w.sum())
        weights = np.stack(weights)
        equal(weights@raw[:,:,1:].reshape(-1,3),pred[idx])
        old,new = [t.allocation(x[k],v[k]) for k in [j,j+1]]
        nodes = []
        for position,z0 in enumerate([old,new]):
            own = z0['inv']+z0['earmarked']
            client = z0['client']
            equal(own+client,z0['physical'])
            nodes.extend([a if position else np.repeat(a,8) for a in (own,client)])
        curve,maximum = evaluate(nodes,weights,grid)
        equal(curve[-1],pred[idx,:,1])
        curves.append(curve)
        curvatures.append(maximum)
        print(name,flush=True)
    return np.stack(curves,axis=1),np.array(curvatures)


def pairs(u,target,moves):
    """Loss coefficient matrices for common alpha=0 and 1, then minimize over endpoints."""
    d = -u@target
    shift = -u@moves
    linear = d[:,None]+d[None,:]+np.minimum(shift[:,None,:]+shift[None,:,:],0.).sum(2)
    return np.stack([linear,linear+u@u.T])/(target@target)


def remainder(a,b,errors,target,moves):
    """Uniform interpolation remainder of the paired coefficients on one cell."""
    worst = abs(target)+abs(moves).sum(1)
    total = np.maximum(abs(a),abs(b)).sum(1)
    # Products of two interpolated lines need not interpolate the endpoint products.
    lines = abs(b-a)@abs(b-a).T/4.
    first = errors[:,None]*(worst.sum()+total[None,:])
    return (first+first.T+errors[:,None]*errors[None,:]*len(target)+lines)/(target@target)


def interval(lo,mid,hi,err,target,moves):
    require(np.all(abs(mid-(lo+hi)/2.)<=err[:,None]+1.e-12),'Midpoint log-growth bound')
    bound = remainder(lo,hi,err,target,moves)
    a = pairs(lo,target,moves)
    b = pairs(hi,target,moves)
    # Endpoint choices can differ between these two minima, relaxing the comparison.
    middle = pairs(mid,target,moves)
    require(np.all(middle>=(a+b)/2.-bound-1.e-11),'Midpoint paired loss bound')
    return np.minimum(a,b)-bound


def screen(curves,curvature,target,basis,market,moves,flexible,records,scope):
    err = curvature/(8.*N*N)
    basis_coeff = pairs(basis,market,np.zeros_like(moves))
    margins = []
    for k in range(N):
        a,mid,b = curves[2*k:2*k+3]
        stock = interval(a,mid,b,err,target,moves)
        coef = np.stack([stock,basis_coeff])
        use = coef if flexible else coef[:,1:]
        matrix = use.reshape(2,-1)
        v = mb.optimize(matrix,[0,1])
        require(v.min()>=0. and abs(v.sum()-1.)<=1.e-12,'Nonnegative separator')
        val = float((v@matrix).min())
        equal(val,(v[0]*use[0]+v[1]*use[1]).min())
        margins.append(val)
        records.append(dict(scope=scope,scale='flexible' if flexible else 'fixed',cell=k,
                            stock=v[0],basis=v[1],lower=val))
    n = int((np.asarray(margins)>P['margin']).sum())
    return dict(excluded=n,open=N-n,lower=round(float(min(margins)),5))

def run(study,version,archive):
    mb.validate(read(mb.OUT))
    names,r,pred,moves,_ = mb.data(study,version)
    curves,curvature = forecasts(study,version,archive,names,pred)
    require(np.max(curvature)>0.,'Changing client share')
    records,scenarios,local = [],{},[]
    for j,key in enumerate(names):
        for i,value in enumerate(curves[:,j]):
            local.append(dict(name=key,step=i,curvature=curvature[j],
                         **{f'm{k}':u for k,u in enumerate(value)}))
    for scope in mb.SETS:
        mask = np.array([scope=='all' or k.endswith('_6_3') for k in names])
        require(mask.sum()==(14 if scope=='all' else 4),'Full support')
        scenarios[scope] = {k:screen(curves[:,mask],curvature[mask],r[1],pred[mask,:,2],r[6],
                                    moves,k=='flexible',records,scope) for k in mb.SCALES}
    return dict(sha256_lf=fingerprints(FILES),settings=scenarios,cells=N,
                records=[len(records),len(local)],max_error=float(curvature.max()/(8*N*N))),{
                'bounds.csv':records,'curves.csv':local}


def validate(report):
    check_hashes(report,FILES)
    mb.validate(read(mb.OUT))
    channels.validate(read(channels.OUT))
    require(report['cells']==N==128 and report['records']==[4*N,14*(2*N+1)] and
            report['max_error']>0. and list(report['settings'])==list(mb.SETS),'Sample and intervals')
    for case in report['settings'].values():
        require(list(case)==list(mb.SCALES),'All common scales')
        for entry in case.values():
            require(set(entry)=={'excluded','open','lower'} and entry['excluded']+entry['open']==N
                    and min(entry['excluded'],entry['open'])>=0 and np.isfinite(entry['lower']),
                    'Cell accounting')
            if abs(entry['lower'])>1.e-5:
                require((entry['lower']>0.)==(entry['open']==0),'Margin and scope')
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(all(not f.resolve().is_relative_to(ROOT) for f in [args.dest,args.archive]),'Separate inputs')
    result,tables = run(args.study,args.version,args.archive)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
