"""#653. Separate sign coverage from joint magnitude, with and without stock accounting."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_free_limit as prev
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_joint_screen_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_joint_screen_20261228.json'
FILES = [*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve()]
market,dist,prior = prev.market,prev.dist,prev.prior
EPS,BAND = (read(REG)[k] for k in ('threshold','band'))
COLS = ('none','P','Q','PQ','B','PB','QB','PQB')
MODES = ('sign','sign_stock','close','close_stock')


def masks(y,target,stock):
    n = len(y)
    require(y.shape==(n,3) and target.shape==(3,) and stock.shape==(n,) and
            stock.dtype.kind=='b' and np.isfinite(y).all() and np.isfinite(target).all() and n>0,
            'P, Q and log F/P on the same history')
    sign = prior.directions(y)==prior.directions(target)
    strict = sign & (np.abs(y-target)<=BAND)
    columns = (np.arange(8)[:,None] & np.array([1,2,4]))!=0
    a,b = [(test[:,None,:] | ~columns).all(2) for test in (sign,strict)]
    return np.stack([a,a&stock[:,None],b,b&stock[:,None]],axis=1)


def evaluate(panel,limits,survey,truth):
    sets = {key:[] for key in prev.SETS}
    for i,d in enumerate(market.DATES):
        y,x = [np.concatenate(parts) for parts in zip(*panel[d],strict=True)]
        free,batch = np.concatenate(limits[d]).T
        amount = survey[d][1]
        require(len(y) in (64,512) and len(y)==len(x),'Same within-date weights')
        # Direct flexible endpoints on physical stock only, rechecked against #652.
        room = .25*x[:,6]
        stock = ((x[:,4]>=batch-EPS) & (x[:,0]+room>=amount-EPS)
                 & (x[:,0]-np.minimum(free+EPS,room)<=amount+EPS))
        ix = [0,1,3]
        z = masks(y[:,ix],truth[i,ix],stock)
        ref = prev.admissible(x,free,batch,x[:,4],amount,z[:,0,7])['physical']
        np.testing.assert_array_equal(z[:,1,7],ref[:,-1])
        sets['all'].append(z)
        if amount>EPS:
            sets['build'].append(z)
    out = {}
    for key,dates in sets.items():
        require(len(dates)==prev.SETS[key],'Complete window')
        out[key] = dict(support=np.stack([z.any(0) for z in dates]).sum(0).tolist(),
                        mass=np.stack([z.mean(0) for z in dates]).sum(0).tolist())
    return out


def code():
    return dist.clock.timing.prior.hash_object(fingerprints(FILES))


def project(base,root):
    stamp = code()
    reference = read(prev.PUBLIC)
    prev.verify(reference)
    a,b = [market.old.score.seq.market.panel(base.parent,e) for e in ('A','B')]
    truth = market.market.observed(a,market.DATES,'steel')
    np.testing.assert_array_equal(truth,market.market.observed(b,market.DATES,'steel'))
    survey = {d:market.old.physical.survey(a[d],0.).tolist() for d in market.DATES}
    require(survey=={d:market.old.physical.survey(b[d],0.).tolist() for d in market.DATES},
            'Same dated outcomes')
    summary = read(root/'pool625.json')
    require(summary['sha256_lf']==fingerprints(dist.pool.FILES),'Signed sources')
    result = {}
    for rule in dist.pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(summary['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Same private case')
        record = read(g)
        require(record['sha256_lf']==fingerprints(market.FILES) and record['survey']==survey,
                'Quantity and inventory scale')
        panels,limits = prev.pull(base,root,rule)
        for arm,rows in panels.items():
            k = arm+'_'+rule
            result[k] = evaluate(rows,limits[arm],survey,truth)
        print('signs and magnitudes',rule,flush=True)
    require(stamp==code(),'Stable program')
    return dict(id=653,sha256_lf=stamp,windows=prev.SETS,columns=list(COLS),rows=list(MODES),
                band=BAND,series=result)


def validate(rows,n):
    counts,weights = (np.asarray(rows[k]) for k in ('support','mass'))
    require(counts.shape==weights.shape==(4,8) and counts.dtype.kind=='i' and
            np.isfinite(weights).all() and (0.<=weights).all() and (weights<=counts).all()
            and (counts<=n).all() and (counts<=512*weights).all() and
            np.equal(weights*512,np.rint(weights*512)).all(),
            'Dyadic agreement of coverage and opportunity')
    for x in (counts,weights):
        require(x[0,0]==x[2,0]==n and x[1,0]==x[3,0] and
                (x[[0,0,1,2]]>=x[[1,2,3,3]]).all(),'Direction, magnitude and stock nesting')
        for j in range(8):
            for bit in (1,2,4):
                require((x[:,j]>=x[:,j|bit]).all(),'Adding a direction never increases support')


def verify(data):
    old = read(prev.PUBLIC)
    prev.verify(old)
    require(data['id']==653 and data['sha256_lf']==code() and data['windows']==prev.SETS and
            data['columns']==list(COLS) and data['rows']==list(MODES) and data['band']==BAND==.01
            and EPS==1.e-10 and set(data['series'])==set(old['series']),'Scope')
    for k,panels in data['series'].items():
        require(set(panels)==set(prev.SETS),'Both calendar windows')
        for key,n in prev.SETS.items():
            validate(panels[key],n)
            for field in ('support','mass'):
                z = np.asarray(panels[key][field])
                ref = old['series'][k]['model'][key]['physical'][field]
                require(z[0,7]==ref[0] and z[1,7]==ref[-1] and (z<=panels['all'][field]).all(),
                        'Exact #652 comparison on physical stock')
    return dist.clock.timing.prior.hash_object(data)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(bool(args.base)==bool(args.private),'Both private archives')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private replay required')
        verify(data)
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    signed=read(PUBLIC)
    if data is not None:
        require(signed==data,'Same history support')
    print('Verified markets' if data else 'Portable checks',verify(signed))
