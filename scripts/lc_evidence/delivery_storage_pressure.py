"""#530. Post hoc alternative E24 identity and two frozen-policy marginal cost checks."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import delivery_storage_terms as old
from .record import ROOT, check_hashes, digest, finish, fingerprints, private_directory, read, require, rows

DOC = ROOT/'references/lc_evidence_delivery_storage_pressure_20261226.json'
P = read(DOC)
EPS = P['tolerance']
GROUP = ('inherited_convex','inherited_adjustment','future_stock_adjustment')
PRESSURES = ('fixed_next','flat','flat_fixed_urgency')


def diagnose(rule,anchor,u,J,current,future,prob):
    """Prices, producer SDF, output, orders and toll charges remain at the accepted solution."""
    original = old.split(rule,anchor,J,current,future,prob)
    a,d,k,b = rule.survival,rule.share,rule.adjustment,rule.convex
    qref,pref = rule.output,anchor.spot
    require(pref>0 and u>=0 and 0<d<1 and a>0 and k>0 and b>=0,'Marginal cost domain')
    I,N = current['inv'],future['inv']
    spot,spot_next = current['spot'],future['spot']
    weight = prob*rule.beta*(current['producer_c'][:,None]/future['producer_c'])**rule.gamma

    def pv(v):
        return (weight*v).sum(axis=1)

    mass = weight.sum(axis=1)
    D = b+k*(1.+mass)
    delta = (I-J)/qref
    parts = original['contributions']
    grouped = sum(parts[key] for key in GROUP)
    mechanical = k*mass/D*delta
    moved = (-b*(J-anchor.stock)+k*pv(N-I[:,None]))/(b+k)/qref
    remainder = sum(parts[key] for key in old.TERMS if key not in GROUP)*D/(b+k)
    errors = dict(group=abs((grouped-mechanical)*D/(b+k)-moved),
                  identity=abs(moved+remainder-delta))
    require(max(old.peak(v) for v in errors.values())<=old.ACCOUNT,'Equivalent re-arrangement')

    def signed(i,n):
        return (d*(current['available']-i)-(1.-d)*a*J,
                d*(future['available']-n)-(1.-d)*a*i[:,None])

    def gap(i,n):
        r,s = signed(i,n)
        return (spot-d*u*np.maximum(r,0.)+rule.linear+b*i+k*(i-J)
                -pv(a*(spot_next+(1.-d)*u*np.maximum(s,0.))+k*(n-i[:,None])))

    def physical(z,i,previous):
        sales_pool = z['available']+a*previous-i
        rush = u*np.maximum(0.,d*sales_pool-a*previous)
        return ((i>=-old.RAW)&(sales_pool>z['fresh'])&((1.-d)*sales_pool>z['toll_fresh'])
                &(z['spot']>d*rush)&(z['fee']>d*rush))

    def valid(n):
        return (physical(current,J,J)&np.all(physical(future,n,J[:,None]),axis=1))

    def expense(i,n):
        r,s = signed(i,n)
        return ((spot+rule.linear)*i+.5*b*i**2+.5*k*(i-J)**2+.5*u*np.maximum(r,0.)**2
                +pv(-a*spot_next*i[:,None]+.5*k*(n-i[:,None])**2+.5*u*np.maximum(s,0.)**2))

    def right(n):
        # Stable changes in squared positive parts, including crossings of either kink.
        r,s = signed(J,n)

        def change(z,shift):
            y = z-shift
            return np.where((z>0.)&(y>0.),shift*(shift-2.*z),
                            np.maximum(y,0.)**2-np.maximum(z,0.)**2)

        def increment(h):
            local = spot+rule.linear+b*(J+.5*h)+.5*k*h
            later = pv(k*(J[:,None]-n+.5*h)-a*spot_next)
            return h*(local+later)+.5*u*(change(r,h*d)+pv(change(s,h*a*(1.-d))))
        h = qref*1.e-10
        return (4.*increment(.5*h)-increment(h))/h

    now,later = signed(I,N)
    errors.update(now=abs(u*np.maximum(now,0.)-current['U']),
                  later=np.max(abs(u*np.maximum(later,0.)-future['U']),axis=1),
                  replay=abs(gap(I,N)-original['gap']))
    trial = {'fixed_next':N,'flat':J[:,None]}
    pressure = {name:gap(J,n) for name,n in trial.items()}
    crossing = np.zeros(len(I),dtype=bool)
    for name,n in trial.items():
        expected = pressure[name]
        errors['right_'+name] = abs(right(n)-expected)
        for label,step in [('wide',1.e-5),('fine',1.e-6)]:
            h = step*qref
            centered = (expense(J+h,n)-expense(J-h,n))/(2*h)
            errors[label+'_'+name] = abs(centered-expected)
        r,s = signed(J,n)
        crossing |= ((abs(r)<1.e-5*qref*d)
                     |np.any(abs(s)<1.e-5*qref*(1.-d)*a,axis=1))
    pressure['flat_fixed_urgency'] = (spot-d*current['U']+rule.linear+b*J
                                      -a*pv(spot_next+(1.-d)*future['U']))
    require(max(old.peak(v) for key,v in errors.items() if not key.startswith(('wide_','fine_')))<=EPS,
            'Rebuilt derivative and stable directional differences')
    old.peak(np.stack(list(pressure.values())))
    values = dict(delta=delta,grouped=grouped,mechanical=mechanical,moved=moved,remainder=remainder,
                  **{'prior_'+key:parts[key] for key in old.TERMS},
                  **{key:value/pref for key,value in pressure.items()})
    flags = dict(crossing=crossing,corner=original['corner'],
                 **{key+'_physical_failure':~valid(n) for key,n in trial.items()})
    for key in PRESSURES:
        flags[key+'_positive'] = values[key]>EPS
        flags[key+'_negative'] = values[key]<-EPS
    return values,flags,errors


def layer(t,rule,anchor,x,v,j,signed_rows):
    m = t.m
    z,f = (t.allocation(x[i],v[i]) for i in (j,j+1))
    parent = t.allocation(x[j-1],v[j-1])
    require(old.peak(t.move(x[j],z).reshape(x[j+1].shape)-x[j+1])<=old.LINK and
            old.peak(np.repeat(parent['inv'],8)-x[j][:,18])<=old.LINK,'Actual inherited stocks and successors')
    n = len(x[j])
    require(len(signed_rows)==n,'Complete signed observations')
    for key in ('physical','inv','earmarked','client','spot','q'):
        for prefix,expected in [('p_',np.repeat(parent[key],8)),('c_',z[key])]:
            require(old.peak(np.array([float(r[prefix+key]) for r in signed_rows])-expected)<=old.LINK,
                    'Same scored predecessor and decision')

    def columns(state,choice):
        fresh = (1.-m.e)*state[:,19]
        booked = m.e*((1.-m.late)*choice['c']+m.late*state[:,5])/rule.survival
        return dict(available=choice['q']-booked, fresh=fresh,toll_fresh=m.tau*fresh,
                    producer_c=choice['consumption'][:,1],**{k:choice[k] for k in ('spot','inv','U','fee')})

    now = columns(x[j],z)
    future = {key:value.reshape(n,8) for key,value in columns(x[j+1],f).items()}
    values,flags,errors = diagnose(rule,anchor,m.u,x[j][:,18],now,future,t.prob)
    shaped = {key:a.reshape(n,8,*a.shape[1:]) for key,a in f.items()}
    raw = m.conditions(x[j],z,shaped,False,t.prob).reshape(n,m.nu)[:,19]
    checked = old.split(rule,anchor,x[j][:,18],now,future,t.prob)['gap']
    errors.update(raw=abs(raw-checked),kkt=abs(np.minimum(z['inv']/m.qref,raw/m.pref)))
    require(max(old.peak(errors[k]) for k in ('raw','kkt'))<=EPS,'Original derivative and complementarity')
    return values,flags,errors


def group(source,study,base,report,ix,mode):
    left,right = [source.observations(base,v,ix,mode,report) for v in 'AB']
    require(left==right,'Signed #489 A/B input panels')
    dates = source.b.DATES
    good,_ = left
    require(set(dates)<=good.keys(),'Complete main window only')
    t,openings = source.a.setup(study,base,'A',ix,mode)
    source.a.s.old.direct.center(t)
    rule,anchor = old.stock_rule(t)
    results = defaultdict(list)
    for rec in report['cases']:
        if (rec['ix'],rec['mode'])!=(ix,mode):
            continue
        folder = source.a.group(base/'首月创新A',ix,mode,rec['pair'])
        require(digest(folder/'index.json')==rec['index'],'Unchanged arrival index')
        index = read(folder/'index.json')
        require(index['pair']==rec['pair'],'Registered pair')
        for start,meta in openings.items():
            layers = {d:2 if d==old.DELAYED else 1 for d in meta['dates'] if d in dates}
            if not layers:
                continue
            x,v = old.accepted_witness(source,t,index,folder,start,meta['amount'],max(layers.values()))
            for d,j in layers.items():
                signed = [r for r in good[d] if int(r['root_pair'])==rec['pair']]
                require(d in index['ledger'][start]['dates'] and
                        all(r['opening_month']==start for r in signed),'Matched balance date')
                results[d].append(layer(t,rule,anchor,x,v,j,signed))
    require(set(results)==set(dates) and all(len(blocks)==8 for blocks in results.values()),
            'Every main date with all eight signed pairs')
    return results


def combine(blocks):
    values,flags,errors = zip(*blocks,strict=True)
    def pool(items):
        return {k:np.concatenate([row[k] for row in items]) for k in items[0]}
    v,b,e = pool(values),pool(flags),pool(errors)
    return dict(nodes=len(v['delta']),means={k:float(x.mean()) for k,x in v.items()},
                counts={k:int(x.sum()) for k,x in b.items()},maxima={k:old.peak(x) for k,x in e.items()})


def summarize(rows):
    n = len(rows)
    means = {k:sum(r['means'][k] for r in rows)/n for k in rows[0]['means']}
    ratios = {k:means[k]/means['delta'] if abs(means['delta'])>EPS else None
              for k in ('grouped','mechanical','moved')}
    labels = rows[0]['counts']
    return dict(groups=n,nodes=sum(r['nodes'] for r in rows),means=means,ratios=ratios,
                node_counts={k:sum(r['counts'][k] for r in rows) for k in labels},
                equal_group_rates={k:sum(r['counts'][k]/r['nodes'] for r in rows)/n for k in labels},
                positive_groups={k:sum(r['means'][k]>EPS for r in rows) for k in PRESSURES},
                maxima={k:max(r['maxima'][k] for r in rows) for k in rows[0]['maxima']})


def run(study,base,dest,family):
    require(str(family)=='489','The reserved #495 adapter needs its own upstream receipt')
    old.require_private(base,dest)
    from . import delivery_arrival_verify as source
    report = source.validate()
    prior = base/'库存分项527组489'
    receipt = read(prior/'audit.json')
    inputs = [old.REG,Path(old.__file__).resolve(),*source.FILES,source.a.OUT]
    check_hashes(receipt,inputs)
    require(receipt['id']==527 and receipt['family']==489 and
            receipt['inherited_receipts']==old.inherited_receipt(base)[1],'Bound #527 calculation')
    table = [r for r in rows(prior/'monthly.csv',receipt['local_sha256']['monthly.csv']) if r['window']=='main']
    indexed = {(r['setting'],r['month']):r for r in table}
    require(len(indexed)==len(table)==88,'Unique date and rule records')
    details,results = [],[]
    for ix,mode in source.keys():
        name = f'i{ix}_{mode}'
        for d,blocks in group(source,study,base,report,ix,mode).items():
            original = indexed[name,d]
            row = combine(blocks)
            total = sum(float(original[key]) for key in GROUP)
            others = sum(float(original[key]) for key in old.TERMS if key not in GROUP)
            require(all(abs(row['means']['prior_'+k]-float(original[k]))<=old.ACCOUNT
                        for k in old.TERMS),'Every original #527 term')
            require(row['nodes']==int(original['nodes'])==(512 if d==old.DELAYED else 64) and
                    row['counts']['corner']==int(original['corners']) and
                    max(abs(row['means']['delta']-float(original['flexible'])),
                        abs(row['means']['grouped']-total),
                        abs(row['means']['delta']-total-others))<=old.ACCOUNT,'Same #527 stock decomposition')
            details.append(dict(setting=name,month=d,nodes=row['nodes'],**row['means'],**row['counts'],
                                **{'max_'+k:v for k,v in row['maxima'].items()}))
            results.append(row)
        print('Verified #530',name,flush=True)
    summary = summarize(results)
    require(summary['groups']==88 and summary['nodes']==7424,'Exact registered support')
    record = dict(id=P['id'],family=489,version=P['version'],retrospective=True,
                  frozen_policy=True,market_clearing_rechecked=False,summary=summary,
                  prior_audit=digest(prior/'audit.json'),prior_monthly=receipt['local_sha256']['monthly.csv'],
                  sha256_lf=fingerprints([*inputs,DOC,Path(__file__).resolve()]))
    return finish(private_directory(dest),record,{'monthly.csv':details})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('study','base','dest'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--family',choices=('489','495'),required=True)
    print(json.dumps(run(**vars(parser.parse_args()))['summary'],ensure_ascii=False))
