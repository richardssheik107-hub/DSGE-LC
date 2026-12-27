"""#652. Re-check dispatch accounting without allowing sales of committed goods."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_fixed_title as prev
from .record import ROOT, read, require, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_free_limit_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_free_limit_20261228.json'
FILES = [*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve()]
EPS = read(REG)['threshold']
market,dist,prior = prev.market,prev.dist,prev.prior
OUTPUT = ('model','substitution')
SETS = {'build':11,'all':22}


def actual_bounds(t,X,V,j):
    old,new = (t.allocation(X[i],V[i]) for i in (j-1,j))
    unit = np.repeat(old['q'],8)
    free = new['inv']/unit
    batch = ((1.-t.m.e)*new['due']+new['earmarked']+new['client'])/unit
    from_stock = (new['plant_stock']-new['held']-new['client']-new['earmarked'])/unit
    from_flow = (t.m.loss*np.repeat(old['inv'],8)+new['q']-new['ds'])/unit-batch
    for calc in (from_stock,from_flow):
        np.testing.assert_allclose(free,calc,atol=EPS,rtol=0.)
    require(free.min()>=-EPS and batch.min()>0. and (new['q']/unit-batch).min()>=-EPS,
            'Original seller stock and production coverage')
    return np.column_stack([free,batch])


def admissible(x,free,batch,q,amount,matched):
    """r>0 is retained volume. One r must fit the stock report and both physical bounds."""
    n = len(x)
    require(x.shape==(n,7) and n>0 and matched.shape==free.shape==batch.shape==(n,)
            and matched.dtype.kind=='b' and np.isfinite(x).all() and np.isfinite([free,batch]).all()
            and free.min()>=-EPS and batch.min()>=0. and x[:,6].min()>=0. and
            q.shape==(n,) and q.min()>0. and np.isfinite(q).all() and np.isfinite(amount),'Matched branch panel')
    cap = .25*x[:,6]
    delta = q-x[:,4]
    # Feasible r with no adjustment, a cut, an increase, or either.
    zero = np.zeros(n)
    lower = np.column_stack([zero,zero,-cap,-cap])
    upper = np.column_stack([zero,cap,zero,cap])
    valid = matched & (q>=batch-EPS)
    floor = -free-delta-EPS
    basic = np.maximum(lower,floor[:,None])
    corners = x[:,1,None]+x[:,2:4]@prior.CORNERS.T
    limits = [(x[:,0],x[:,0]),(x[:,1],x[:,1]),(corners.min(1),corners.max(1))]
    out = {}
    for name,(lo,hi) in zip(prev.TITLES,limits,strict=True):
        low = np.maximum(basic,(amount-hi-delta-EPS)[:,None])
        high = np.minimum(upper,(amount-lo-delta+EPS)[:,None])
        hits = valid[:,None] & (low<=high)
        # Independent intersection: reconstruct attainable stock endpoints.
        independent = (valid[:,None] & (basic<=upper) &
                       (lo[:,None]+delta[:,None]+basic<=amount+EPS) &
                       (hi[:,None]+delta[:,None]+upper>=amount-EPS))
        require(np.array_equal(hits,independent),'Two signed tests of available seller stock')
        require(np.array_equal(hits[:,0],hits[:,1]&hits[:,2]) and
                np.array_equal(hits[:,3],hits[:,1]|hits[:,2]),'Within-branch set identities')
        out[name] = np.column_stack([matched,hits])
    return out


def pull(base,root,rule):
    panel = {arm:{d:[] for d in market.DATES} for arm in dist.clock.ARMS}
    limits = {arm:{d:[] for d in market.DATES} for arm in dist.clock.ARMS}
    for d,k,j,t,first,second in dist.clock.inputs.generate(base,root,rule):
        for arm,trees in zip(dist.clock.ARMS,(first,second),strict=True):
            with market.model.installed(t,arm):
                y,z = market.path(t,*trees,j)
                x = np.column_stack([z[f] for f in prior.FIELDS])
                require(len(panel[arm][d])==k and x.shape==(8**j,7),'Signed order')
                panel[arm][d].append((y[0],x))
                limits[arm][d].append(actual_bounds(t,*trees,j))
    return panel,limits


def groups(panel,limits,survey,truth):
    dates = {name:{key:[] for key in SETS} for name in OUTPUT}
    for i,d in enumerate(market.DATES):
        y,x = [np.concatenate(parts) for parts in zip(*panel[d],strict=True)]
        free,batch = np.concatenate(limits[d]).T
        q,amount = survey[d][:2]
        idx = [0,1,3]
        selected = (prior.directions(y[:,idx])==prior.directions(truth[i,idx])).all(1)
        reference = prev.indicators(x,amount,selected)
        for name,output in zip(OUTPUT,(x[:,4],np.full(len(x),q)),strict=True):
            case = admissible(x,free,batch,output,amount,selected)
            if name=='model':
                for title,cell in case.items():
                    old = reference[title]
                    require((cell<=old).all() and np.array_equal(cell[:,:3],old[:,:3]),
                            'Only increases can exhaust current free stock')
            dates[name]['all'].append(case)
            if amount>EPS:
                dates[name]['build'].append(case)
    result = {}
    for name,windows in dates.items():
        row = {}
        for key,items in windows.items():
            require(len(items)==SETS[key],'Complete comparison')
            row[key] = {}
            for title in prev.TITLES:
                table = [a[title] for a in items]
                row[key][title] = dict(support=np.stack([a.any(0) for a in table]).sum(0).tolist(),
                                       mass=np.stack([a.mean(0) for a in table]).sum(0).tolist())
        result[name] = row
    return result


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
            'Matched copies')
    summary = read(root/'pool625.json')
    require(summary['sha256_lf']==fingerprints(dist.pool.FILES),'Original receipts')
    result = {}
    for rule in dist.pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(summary['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Matched history')
        record = read(g)
        require(record['sha256_lf']==fingerprints(market.FILES) and record['survey']==survey,
                'Inventory and production observations')
        panels,limits = pull(base,root,rule)
        for arm,rows in panels.items():
            k = arm+'_'+rule
            require(prev.evaluate(rows,survey,truth)==receipt['series'][k],'Same #651 checks')
            result[k] = groups(rows,limits[arm],survey,truth)
        print('free-stock check',rule,flush=True)
    require(stamp==code(),'Stable computation')
    return dict(id=652,sha256_lf=stamp,windows=SETS,columns=list(prev.TESTS),series=result)


def verify(data):
    before = read(prev.PUBLIC)
    prev.verify(before)
    require(data['id']==652 and data['sha256_lf']==code() and data['windows']==SETS and
            data['columns']==before['columns'] and set(data['series'])==set(before['series']),
            'Same support, windows and clocks')
    for k,entries in data['series'].items():
        require(set(entries)==set(OUTPUT),'Both scenarios')
        for name,windows in entries.items():
            require(set(windows)==set(SETS),'Both windows')
            for key,n in SETS.items():
                titles = windows[key]
                require(set(titles)==set(prev.TITLES),'All ownership gauges')
                for title,cell in titles.items():
                    prev.check_counts(cell,n)
                    for field in ('support','mass'):
                        all_cases = windows['all'][title][field]
                        require(np.less_equal(cell[field],titles['range'][field]).all()
                                and np.less_equal(cell[field],all_cases).all(),'Nested coverage')
                        old = before['series'][k]
                        prior_counts = np.sum([old[g][title][field] for g in
                                               (prev.GROUPS if key=='all' else ['build'])],0)
                        require(cell[field][0]==prior_counts[0],'Same signs before intervention')
                        if name=='model':
                            require(np.equal(cell[field][:3],prior_counts[:3]).all() and
                                    np.less_equal(cell[field],prior_counts).all(),'Free-stock bound')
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
    print('Verified free-stock checks' if data else 'Portable checks',verify(signed))
