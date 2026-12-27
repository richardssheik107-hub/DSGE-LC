"""#651. Check fixed ownership and sign-matched stock opportunities on the original discrete law."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_flex_support as prev
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_fixed_title_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_fixed_title_20261228.json'
FILES = [*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve()]
EPS = read(REG)['threshold']
market,dist,prior = prev.market,prev.dist,prev.prior
GROUPS = {'build':11,'draw':10,'flat':1}
TITLES = ('physical','seller','range')
TESTS = ('signed','fixed','cut','increase','either')


def indicators(x,amount,matched):
    """A retained unit increases both physical and seller stock. Never reassign the price signs."""
    require(np.isfinite(amount) and x.ndim==2 and x.shape==(len(matched),7) and len(x)>0 and
            matched.shape==(len(x),) and matched.dtype.kind=='b' and np.isfinite(x).all() and
            x[:,6].min()>=0.,'One signed observation and all branch opportunities')
    delta = .25*x[:,6]
    corners = x[:,1,None]+x[:,2:4]@prior.CORNERS.T
    np.testing.assert_allclose(corners[:,-1],x[:,0],rtol=0.,atol=EPS)
    out = {}
    for name,(low,high) in zip(TITLES,((x[:,0],x[:,0]),(x[:,1],x[:,1]),
                                      (corners.min(1),corners.max(1))),strict=True):
        enough = high >= amount-EPS
        below = low <= amount+EPS
        up = high+delta >= amount-EPS
        down = low-delta <= amount+EPS
        out[name] = np.column_stack([matched,matched&below&enough,matched&below&up,
                                     matched&down&enough,matched&down&up])
        a,b,c,d,e = out[name].T
        require(np.array_equal(c&d,b) and np.array_equal(c|d,e) and (a>=e).all(),
                'Intersection and union must use the very same history')
    for name in TITLES[:2]:
        require((out[name]<=out['range']).all(),'Relaxing ownership preserves each opportunity')
    return out


def aggregate(dates):
    out = {}
    for g,n in GROUPS.items():
        require(len(dates[g])==n,'Every observed transition included')
        panel = {}
        for title in TITLES:
            outcomes = [a[title] for a in dates[g]]
            support = np.stack([a.any(0) for a in outcomes]).sum(0)
            mass = np.stack([a.mean(0) for a in outcomes]).sum(0)
            panel[title] = dict(support=support.tolist(),mass=mass.tolist())
        out[g] = panel
    return out


def evaluate(panel,survey,observed):
    dates = {key:[] for key in GROUPS}
    for i,d in enumerate(market.DATES):
        y,x = [np.concatenate(parts) for parts in zip(*panel[d],strict=True)]
        require(len(panel[d])==8 and len(x)==len(y) in (64,512) and np.isfinite(y).all(),
                'Equal-probability support within date')
        idx = [0,1,3]
        signs = prior.directions(observed[i,idx])
        matches = (prior.directions(y[:,idx])==signs).all(1)
        amount = survey[d][1]
        key = 'build' if amount>EPS else 'draw' if amount < -EPS else 'flat'
        dates[key].append(indicators(x,amount,matches))
    return aggregate(dates)


def code():
    return dist.clock.timing.prior.hash_object(fingerprints(FILES))


def project(base,root):
    stamp = code()
    receipt = read(prev.PUBLIC)
    prev.verify(receipt)
    a,b = [market.old.score.seq.market.panel(base.parent,edition) for edition in ('A','B')]
    truth = market.market.observed(a,market.DATES,'steel')
    np.testing.assert_array_equal(truth,market.market.observed(b,market.DATES,'steel'))
    survey = {d:market.old.physical.survey(a[d],0.).tolist() for d in market.DATES}
    require(survey=={d:market.old.physical.survey(b[d],0.).tolist() for d in market.DATES},
            'Independent copies of the observations')
    summary = read(root/'pool625.json')
    require(summary['sha256_lf']==fingerprints(dist.pool.FILES),'Signed comparisons')
    out = {}
    for rule in dist.pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(summary['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Same date comparison')
        record = read(g)
        require(record['sha256_lf']==fingerprints(market.FILES) and record['survey']==survey,
                'Inventory and production observations')
        panel = prior.pull(base,root,rule)
        for arm,rows in panel.items():
            k = arm+'_'+rule
            require(prev.evaluate(rows,survey,truth)==receipt['series'][k],'Complete #650 comparison')
            out[k] = evaluate(rows,survey,truth)
        print('ownership opportunities',rule,flush=True)
    require(stamp==code(),'Stable inputs')
    return dict(id=651,sha256_lf=stamp,groups=GROUPS,columns=list(TESTS),series=out)


def check_counts(cell,n):
    counts,weight = (np.asarray(cell[k]) for k in ('support','mass'))
    require(counts.shape==weight.shape==(5,) and counts.dtype.kind=='i' and np.isfinite(weight).all()
            and (0.<=weight).all() and (weight<=counts).all() and (counts<=n).all()
            and (counts<=512*weight).all() and np.equal(weight*512,np.rint(weight*512)).all(),
            'Complete counts, dyadic probability and positive support')
    for sign,fixed,cut,increase,either in (counts,weight):
        require(fixed<=min(cut,increase)<=max(cut,increase)<=either<=sign,'Nested support')
    require(weight[2]+weight[3]==weight[1]+weight[4] and
            counts[2]+counts[3]>=counts[1]+counts[4],
            'Union across histories differs from union within a history')


def verify(data):
    before = read(prev.PUBLIC)
    prev.verify(before)
    require(data['id']==651 and data['sha256_lf']==code() and data['groups']==GROUPS
            and data['columns']==list(TESTS) and set(data['series'])==set(before['series']),
            'Signed scope')
    for k,rows in data['series'].items():
        require(set(rows)==set(GROUPS),'Every observed group')
        for g,n in GROUPS.items():
            table = rows[g]
            require(set(table)==set(TITLES),'Three survey treatments')
            for cell in table.values():
                check_counts(cell,n)
                for name in ('support','mass'):
                    bound = table['range'][name]
                    require(cell[name][0]==bound[0] and np.less_equal(cell[name],bound).all(),
                            'Original signs and nested title checks')
        anchor = before['series'][k]['customer_range']['same_signs']
        require(rows['build']['range']['support'][:3]==[11-anchor['failures']['no_sign'],
                anchor['hits'][0],anchor['hits'][2]],'Recover the original build-month screen')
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
        require(signed==data,'Same private comparison')
    print('Verified branch mass' if data else 'Portable checks',verify(signed))
