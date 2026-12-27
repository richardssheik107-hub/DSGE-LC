"""#646. Stock-build support at the actual build dates across every signed target history."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_distribution as dist
from .record import ROOT, read, digest, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_stock_reach_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_stock_reach_20261228.json'
FILES = [*dist.FILES,dist.PUBLIC,REG,Path(__file__).resolve()]
EPS = read(REG)['threshold']
market = dist.market
CASES = ('physical','customer_range','observed_production','also_no_loss')
FIELDS = ('physical','entitled','toll_change','held','output','loss','flexible')
CORNERS = np.array([[0,0],[1,0],[0,1],[1,1]])


def options(x,q):
    require(x.ndim==2 and x.shape[1]==7 and len(x)>0 and np.isfinite(x).all()
            and x[:,4:].min()>=0. and np.isfinite(q) and q>0., 'One common positive denominator')
    physical,own,client,held,ratio,loss,flex = x.T
    np.testing.assert_allclose(physical,own+client+held,rtol=0.,atol=EPS)
    vertices = own[:,None]+x[:,2:4]@CORNERS.T
    lo = own+np.minimum(client,0.)+np.minimum(held,0.)
    hi = own+np.maximum(client,0.)+np.maximum(held,0.)
    np.testing.assert_allclose([lo,hi],[vertices.min(1),vertices.max(1)],atol=EPS,rtol=0.)
    delta = q-ratio
    return [(physical,physical),(lo,hi),(lo+delta,hi+delta),(lo+delta+loss,hi+delta+loss)]


def classify(x,q,amount,matches):
    require(np.isfinite(amount) and amount>EPS and matches.shape==(len(x),)
            and matches.dtype.kind=='b','Positive observed change and aligned sign comparisons')
    out = {}
    for j,(lo,hi) in enumerate(options(x,q)):
        gap = max(float(amount-hi.max()),0.)
        found = dict(build=bool((hi>EPS).any()),
                     inside=bool(((lo<=amount+EPS)&(hi>=amount-EPS)).any()),
                     reaches=gap<=EPS,gap=gap,
                     beyond_flex=bool((hi+x[:,6]<amount-EPS).all()))
        if j<2:
            found['all_directions']=bool(((hi>EPS)&matches).any())
        out[CASES[j]]=found
    return out


def summarize(rows):
    require(len(rows)==11,'All actual build dates, including every unsupported case')
    out = {}
    for k in CASES:
        a = [r[k] for r in rows]
        out[k] = {name:sum(v[name] for v in a) for name in a[0] if name!='gap'}
        out[k].update(short=11-out[k]['reaches'],worst=max(v['gap'] for v in a))
    return out


def pull(base,root,rule):
    table = {arm:{d:[] for d in market.DATES} for arm in dist.clock.ARMS}
    for day,k,j,t,original,new in dist.clock.inputs.generate(base,root,rule):
        for arm,trees in zip(dist.clock.ARMS,(original,new),strict=True):
            with market.model.installed(t,arm):
                paths,values = market.path(t,*trees,j)
                branch = np.column_stack([values[f] for f in FIELDS])
                require(len(table[arm][day])==k and branch.shape==(8**j,len(FIELDS)),
                        'Every prior and child address')
                table[arm][day].append((paths[0],branch))
    return table


def directions(x):
    return np.where(x>EPS,1,np.where(x< -EPS,-1,0))


def evaluate(rows,reference,values,truth,survey,support):
    all_branches,average = [],[]
    possible = 0
    for i,d in enumerate(market.DATES):
        require(len(rows[d])==8,'Entire opening distribution')
        y,x = [np.concatenate(parts) for parts in zip(*rows[d],strict=True)]
        require(y.shape==(len(x),4) and np.isfinite(y).all(),'Finite paired observations')
        np.testing.assert_allclose(y.mean(0),reference[d],atol=EPS,rtol=0.)
        np.testing.assert_allclose(x.mean(0),[values[d][k] for k in FIELDS],atol=EPS,rtol=0.)
        np.testing.assert_array_equal(directions(y[:,2]),directions(x[:,0]))
        possible += int((y[:,2]>EPS).any())
        q,amount = survey[d][:2]
        require(directions(amount)==directions(truth[i,2]),'Consistent observed direction')
        if amount>EPS:
            idx = [0,1,3]
            match = (directions(y[:,idx])==directions(truth[i,idx])).all(1)
            mean_match = (directions(y[:,idx].mean(0))==directions(truth[i,idx])).all()
            all_branches.append(classify(x,q,amount,match))
            average.append(classify(x.mean(0,keepdims=True),q,amount,np.array([mean_match])))
    require(possible==support['possible'][2],'Same baseline stock support as #644')
    return dict(history=summarize(all_branches),mean=summarize(average))


def stamp():
    f = fingerprints(FILES)
    return dict(files=len(f),sha256_lf=dist.clock.timing.prior.hash_object(f))


def project(base,root):
    saved = stamp()
    prior = read(dist.PUBLIC)
    dist.verify(prior)
    summary = read(root/'pool625.json')
    require(summary['sha256_lf']==fingerprints(dist.pool.FILES),'Original support summaries')
    a,b = [market.old.score.seq.market.panel(base.parent,ed) for ed in ('A','B')]
    truth = market.market.observed(a,market.DATES,'steel')
    np.testing.assert_array_equal(truth,market.market.observed(b,market.DATES,'steel'))
    survey = {d:market.old.physical.survey(a[d],0.).tolist() for d in market.DATES}
    require(survey=={d:market.old.physical.survey(b[d],0.).tolist() for d in market.DATES},
            'Both survey editions')
    results = {}
    for rule in dist.pool.RULES:
        f,g = root/'hull617'/(rule+'.json'),root/'score608/both'/(rule+'.json')
        require(summary['sources'][rule]==digest(f) and read(f)['seals']['both']==digest(g),
                'Matched receipt')
        record = read(g)
        require(record['sha256_lf']==fingerprints(market.FILES) and record['survey']==survey,
                'Same solved market and physical reference')
        panel = pull(base,root,rule)
        for arm in dist.clock.ARMS:
            key = arm+'_'+rule
            target = record['means'] if arm=='both' else record['references']['571']
            fields = record['fields' if arm=='both' else 'source_fields']
            results[key] = evaluate(panel[arm],target,fields,truth,survey,prior['series'][key]['inventory'])
        print(rule,'build cases verified',flush=True)
    require(saved==stamp(),'Stable programs')
    return dict(id=646,source=saved,dates=22,builds=11,series=results)


def verify(data):
    earlier = read(dist.PUBLIC)
    dist.verify(earlier)
    require(data['id']==646 and data['dates']==22 and data['builds']==11 and
            data['source']==stamp() and set(data['series'])==set(earlier['series']),
            'Same reference stocks')
    for k,entry in data['series'].items():
        require(entry['history']['physical']['build']<=earlier['series'][k]['inventory']['possible'][2],
                'Actual overlap below total support')
        for unit in ('history','mean'):
            rows = entry[unit]
            require(set(rows)==set(CASES),'All fixed cases')
            for case,z in rows.items():
                require(0<=z['inside']<=z['reaches']<=z['build']<=11 and
                        0<=z['beyond_flex']<=z['short']==11-z['reaches'] and
                        np.isfinite(z['worst']) and z['worst']>=0 and (z['worst']>EPS)==(z['short']>0)
                        and ('all_directions' in z)==(case in CASES[:2])
                        and 0<=z.get('all_directions',0)<=z['build'],'Inventory support and joint checks')
            for a,b in ((CASES[0],CASES[1]),(CASES[2],CASES[3])):
                require(rows[a]['build']<=rows[b]['build'] and rows[a]['reaches']<=rows[b]['reaches']
                        and rows[a]['worst']+EPS>=rows[b]['worst'],'Nesting of upper bounds')
        for k in CASES:
            require(entry['history'][k]['worst']<=entry['mean'][k]['worst']+EPS,
                    'Maximum over histories covers the mean')
    return dist.clock.timing.prior.hash_object(data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(bool(a.base)==bool(a.private),'Both private archives together')
    data=project(a.base,a.private) if a.private else None
    if a.publish:
        require(data is not None,'Private replay required')
        verify(data)
        write_json(PUBLIC,data)
    body=read(PUBLIC)
    if data is not None:
        require(data==body,'Same stock bounds')
    print('Verified private windows' if data else 'Portable checks',verify(body))
