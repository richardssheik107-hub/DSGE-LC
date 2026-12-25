"""Summarize the registered local diagnostics of fixed policies, without refitting."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_wealth_check as w
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/w.DOC.name
FILES = [*w.FILES,Path(__file__).resolve()]
PRODUCER = 'E35.bond_euler_WID[1]'
FOCS = ['E35.bond_euler_WID['+str(j)+']' for j in range(3)]+['E35.bond_euler_F']
G = w.PLAN['groups']
LIMIT = w.TOL['raw']


def history(z, labels, base, widths, design):
    """Measure relative to existing expansion widths, without estimating data scales."""
    x = z['state']
    deviation = (x-base)/widths
    wealth = np.linalg.norm(deviation[:,:,11:14],axis=2)
    peak = z['peak']
    idx = list(labels).index(PRODUCER)
    bond = z['raw'][:,:,idx]
    residual = np.delete(z['raw'],[idx,list(labels).index('raw_reduced')],axis=2)
    other = abs(residual).max(2)
    F = -(x-base)[:,:,11:14].sum(2)
    position = np.searchsorted(-np.sort(wealth.ravel())[::-1],-wealth)+1
    bad = ~z['passed']
    require(np.array_equal(bad,abs(bond)>LIMIT) and other.max()<=LIMIT,
            'Producer Euler row is the only direct violation')
    records = [dict(design=design,path=i,t=t,wealth=float(wealth[i,t]),rank=int(position[i,t]),
                    inventory=float(abs(deviation[i,t,18])),F=float(F[i,t]),
                    peak=float(peak[i,t]),I=float(bond[i,t]),other=float(other[i,t]),
                    passed=int(not bad[i,t])) for i,t in np.ndindex(wealth.shape)]
    largest = np.unravel_index(int(np.argmax(wealth)),wealth.shape)
    counts = dict(archived=len(records),failed=int(bad.sum()),largest=[int(j) for j in largest],
                  largest_value=float(wealth.max()),largest_residual=float(peak[largest]),
                  rank_max_failure=int(position[bad].max()),outside_I=float(other.max()),
                  other_wealth_max=float(np.delete(wealth,w.K,axis=0).max()),
                  other_max_residual=float(np.delete(peak,w.K,axis=0).max()),
                  F_min=float(F.min()),F_max=float(F.max()),
                  tail=[r['t'] for r in records if r['path']==w.K and r['rank']<=16],
                  focus=[r for r in records if r['path']==w.K and r['t'] in w.DATES])
    return records,counts


def cash(z, beta):
    """Post-hoc balance-sheet identity on every original transition, not extra simulation."""
    x = z['state']
    b = x[:,:,11:14]
    balances = np.concatenate((b,-b.sum(2,keepdims=True)),axis=2)
    anchor = balances[:,:1]
    old = x[:,:-1,14:16]
    positions = np.concatenate([np.zeros_like(old[:,:,:1]),old,-old.sum(2,keepdims=True)],2)
    settle = positions*(z['spot'][:,:-1]-x[:,:-1,16])[:,:,None]
    price = z['bond_price'][:,:-1,None]
    discount = (1.-price)*balances[:,1:]-(1.-beta)*anchor
    rest = price*balances[:,1:]-balances[:,:-1]-settle+(1.-beta)*anchor
    deviation = balances[:,1:]-anchor
    totals = [a.cumsum(1) for a in (settle,discount,rest)]
    err = abs(deviation-sum(totals)).max()
    # F only consumes its net financial income. Check its budget independently.
    budget = abs(z['consumption'][:,:-1,3]+rest[:,:,3]-(1.-beta)*anchor[:,:,3]).max()
    require(err<1.e-13 and abs(settle.sum(2)).max()<1.e-13 and budget<LIMIT, 'Accumulation')
    accounts = [dict(t=t,net=deviation[w.K,t-1].tolist(),
                     settlement=totals[0][w.K,t-1].tolist(),discount=totals[1][w.K,t-1].tolist(),
                     remainder=totals[2][w.K,t-1].tolist()) for t in w.DATES]
    return dict(post_hoc=True,transitions=16*119,identity=float(err),F_budget=float(budget),
                beta=beta,accounts=accounts)


def repeated(d, row, step):
    """Directly compute E35 from 16 consumption ratios. Include the funding investor."""
    c = d['consumption']
    nxt = d['next_consumption']
    require(c.shape==(12,16,4) and nxt.shape==(12,16,16,4)
            and c.min()>0 and nxt.min()>0, 'Four positive consumptions per branch')
    np.testing.assert_array_equal(row['weights'],np.full(16,1/16.))
    sdf = row['beta']*(c[:,:,None,:]/nxt)**np.array(row['gamma'])
    predicted = d['price'][:,:,None]-sdf.mean(2)
    idx = [list(d['labels']).index(k) for k in FOCS]
    discrepancy = max(abs(predicted-d['red'][:,:,6:10]).max(),
                      abs(predicted-d['raw'][:,:,idx]).max())
    require(discrepancy<1.e-13 and np.max(abs(d['bonds'].sum(2)))<1.e-13,
            'Bond equations and clearing')
    require(d['y'].shape==(12,16,16,27) and d['raw'].shape==(12,16,560),
            'All states and tests')
    np.testing.assert_allclose(d['y'][:,:,:,11:14],
                              np.repeat(d['bonds'][:,:,None,:3],16,axis=2),rtol=0.,atol=1.e-13)
    np.testing.assert_allclose(d['raw'][0],step,rtol=0.,atol=1.e-13)
    measured = abs(d['raw']).max(2)
    np.testing.assert_array_equal(measured,d['peak'])
    flags = (measured<=LIMIT)&(d['floor']>0)&(d['settlement']<=w.TOL['settlement'])
    np.testing.assert_array_equal(flags,d['passed'])
    return predicted[:,:,1],float(discrepancy)


def cases(d, t, design, euler):
    records = []
    for j,h in np.ndindex(d['peak'].shape):
        mode = list(w.COMMON)[j] if j<len(w.COMMON) else list(w.EXTRA)[h]
        i = h if j<len(w.COMMON) else w.K
        x = d['x'][j,h]
        source = d['x'][0,i]
        restart = d['x'][list(w.COMMON).index('restart'),i]
        np.testing.assert_array_equal(w.hybrid(source[None],restart[None],mode)[0],x)
        raw = d['raw'][j,h]
        v = d['red'][j,h]
        tag = str(d['labels'][abs(raw).argmax()])
        records.append(dict(design=design,path=i,t=t,mode=mode,sign=int(d['sign'][i]),
                            peak=float(d['peak'][j,h]),passed=int(d['passed'][j,h]),
                            settlement=float(d['settlement'][j,h]),floor=float(d['floor'][j,h]),
                            euler=float(euler[j,h]),binding=tag,reduced=int(abs(v).argmax()),
                            F=float(-(x-d['base'])[11:14].sum())))
    return records


def interaction(v, F):
    full,wealth,only,restart = [v[k]['euler'] for k in ('original','wealth','only_wealth','restart')]
    # Exact two-block contrast of the signed producer Euler row, not of the max statistic.
    cross = full-wealth-only+restart
    state = v['original']
    other = {}
    for k in G:
        if k!='wealth':
            other[k] = full-wealth-v[k]['euler']+v['wealth_'+k]['euler']
    singles = [v[k]['F'] for k in ('W','I','D','WI','WD','ID')]
    return dict(t=state['t'],base=restart,wealth=only-restart,remainder=wealth-restart,cross=cross,
                exact=full,pairwise=other,
                outside_F=sum(float(h<F[0] or h>F[1]) for h in singles),
                off_min=min(map(abs,singles)),off_max=max(map(abs,singles)),
                monotone=all(v[a]['peak']>=v[b]['peak'] for a,b in zip(
                    ('original','wealth25','wealth50','wealth75'),('wealth25','wealth50','wealth75','wealth'))))


def report(rows, stats):
    collection = {}
    for r in rows:
        collection.setdefault((r['path'],r['t']),{})[r['mode']] = r
    require(len(rows)==1728 and len(collection)==144 and all(
            set(v)==set(w.COMMON).union(w.EXTRA if p==w.K else {})
            for (p,_),v in collection.items()), 'Full registered population')
    groups = dict(focus=[(w.K,t) for t in w.PLAN['known']],
                  controls=[(w.K,t) for t in w.PLAN['controls']],
                  other=[tag for tag in collection if tag[0]!=w.K])
    stats['contrasts'] = {}
    for name,sel in groups.items():
        summary = {}
        for key in (w.COMMON if name=='other' else w.COMMON|w.EXTRA):
            row = [collection[j][key] for j in sel]
            raw = np.array([r['peak'] for r in row])
            before = np.array([collection[j]['original']['peak'] for j in sel])
            entry = dict(n=len(row),peak=float(raw.max()),med=float(np.median(raw)),
                         failures=sum(1-r['passed'] for r in row),lower=int(sum(raw<before)))
            if name!='other':
                entry['peaks'] = raw.tolist()
            summary[key] = entry
        stats['contrasts'][name] = summary
    stats['interaction'] = [interaction(collection[w.K,t],(stats['F_min'],stats['F_max']))
                            for t in w.DATES]
    stats.update(points=len(rows),branches=16*len(rows),floor=min(r['floor'] for r in rows),
                 settlement=max(r['settlement'] for r in rows))
    return stats


def process(parent,enlarged,out,design):
    folder = out/design
    signature = read(folder/'audit.json')
    meta = signature['meta']
    check_hashes(meta,w.FILES)
    source,z,labels = w.load(parent,enlarged,design)
    require(meta['source']==source and meta['plan']==w.PLAN,'Matched source')
    rows,err,alias,other = [],0.,0.,0.
    for t,h in zip(w.DATES,signature['hashes'],strict=True):
        file = folder/f't{t}.npz'
        require(h==digest(file) and read(file.with_suffix('.json'))==dict(meta=meta,t=t,sha=h),
                'Saved block')
        with np.load(file,allow_pickle=False) as archive:
            d = dict(archive)
        np.testing.assert_array_equal(labels,d['labels'])
        np.testing.assert_array_equal(d['x'][0],z['state'][:,t])
        np.testing.assert_array_equal(d['x'][list(w.COMMON).index('restart')],
                                      z['state'][z['sign'][:,t],0])
        np.testing.assert_array_equal(d['sign'],z['sign'][:,t])
        euler,gap = repeated(d,meta,z['raw'][:,t])
        err = max(err,gap)
        if t in w.PLAN['known']:
            eq = d['red'][0,w.K]
            require(abs(eq).argmax()==7, 'Direct producer Euler also leads the reduced equations')
            alias = max(alias,float(abs(eq[7]-d['raw'][0,w.K,list(labels).index(PRODUCER)])))
            other = max(other,float(abs(np.delete(eq,7)).max()))
        rows.extend(cases(d,t,design,euler))
    full,stats = history(z,labels,d['base'],d['widths'],design)
    stats.update(error=err,reduced_gap=alias,reduced_other=other,cash=cash(z,meta['beta']),summary=source,signature=digest(folder/'audit.json'),
                 widths=d['widths'][11:14].tolist())
    return report(rows,stats),rows,full


def run(parent,enlarged,out,dest):
    results,detail,ledger = {},[],[]
    for design in w.PLAN['sources']:
        stats,samples,full = process(parent,enlarged,out,design)
        results[design] = stats
        detail.extend(samples)
        ledger.extend(full)
    record = dict(plan=w.PLAN,sha256_lf=fingerprints(FILES),results=results,
                  trained=False,accepted=False,estimated=False)
    return finish(private_directory(dest),record,{'probes.csv':detail,'path_states.csv':ledger})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==w.PLAN and not (v['trained'] or v['accepted'] or v['estimated'])
            and list(v['results'])==['paired','replay'],'Interpretation')
    a,b = [c['summary'] for c in v['results'].values()]
    require(a['policy']==b['policy'] and a['correction']!=b['correction'] and
            a['training']!=b['training'], 'Common G6 and distinct frozen projections')
    for label,c in v['results'].items():
        n = 5 if label=='paired' else 4
        require(c['archived']==1920 and c['points']==1728 and c['branches']==27648
                and c['summary']['points']==1920 and c['failed']==c['summary']['failures']==n
                and c['summary']['complete']==15 and c['error']<1.e-13
                and c['outside_I']<=LIMIT and c['reduced_gap']<1.e-13 and c['reduced_other']<=LIMIT
                and c['floor']>0. and c['settlement']<=1.e-12,
                'Original gates and coverage')
        require(c['rank_max_failure']<=16 and c['tail']==list(range(104,120))
                and c['largest']==[2,111] and c['largest_residual']<LIMIT and
                c['widths']==[.02,.016,.016],'Wealth rank within saved histories')
        require([r['t'] for r in c['focus']]==sorted(w.DATES) and
                [r['t'] for r in c['focus'] if not r['passed']]==w.PLAN['known'][:n]
                and [r['t'] for r in c['interaction']]==w.DATES, 'Fixed probes')
        ledger = c['cash']
        require(ledger['post_hoc'] and ledger['transitions']==1904 and ledger['identity']<1.e-13
                and ledger['F_budget']<LIMIT and [a['t'] for a in ledger['accounts']]==w.DATES,
                'Cumulative flows')
        for item in ledger['accounts']:
            np.testing.assert_allclose(sum(np.array(item[k]) for k in ('settlement','discount','remainder')),
                                       item['net'],rtol=0.,atol=1.e-13)
        for z in c['interaction']:
            require(abs(z['base']+z['wealth']+z['remainder']+z['cross']-z['exact'])<1.e-14
                    and set(z['pairwise'])==set(G)-{'wealth'}, 'Interaction identity')
        for k,count in [('focus',5),('controls',4),('other',135)]:
            rows = c['contrasts'][k]
            require(set(rows)==set(w.COMMON if k=='other' else w.COMMON|w.EXTRA)
                    and rows['original']['failures']==(n if k=='focus' else 0),
                    'Fixed control and failure groups')
            for val in rows.values():
                require(val['n']==count and 0<=val['failures']<=count and
                        0<=val['lower']<=count and 0<=val['med']<=val['peak'] and
                        (val['peak']>LIMIT)==(val['failures']>0), 'Numerical groups')
                if k!='other':
                    x = val['peaks']
                    require(len(x)==count and max(x)==val['peak'] and np.median(x)==val['med']
                            and sum(q>LIMIT for q in x)==val['failures'],'Retain each test')
    return v


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('parent','enlarged','out','dest'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    verified = validate(run(args.parent,args.enlarged,args.out,args.dest))
    if args.publish:
        write_json(OUT,verified)
    else:
        require(verified==read(OUT),'Exact recheck')
