"""#615. Historical national material balance. Use no future value in a decision."""
import argparse
from collections import Counter
from decimal import Decimal as D
from pathlib import Path

import numpy as np
from . import delivery_use as old, delivery_flow as flow, supplement_20261227 as catalog
from .record import ROOT, require, read, rows, mapped, write_json, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_gap_20261227.json'
MODES = ('outer','main','check')


def bounds(r,factor,mode):
    require(mode in MODES and factor in (1,4), 'Registered precision variants')
    def one(k):
        p,h = D(str(r[k])),D(str(r[k+'_half']))*factor
        require(h>0 and h.is_finite() and p.is_finite(),'Published step sizes in tonnes')
        return p-h,p+h
    if mode=='outer':
        a,b = one('main'),one('check')
        return min(a[0],b[0]),max(a[1],b[1])
    return one(mode)


def advantage(b,alt,current):
    """Exact range |b-alt| - |b-current| for one shared b, independent net-flow bands."""
    def knots(x):
        return (*x,(x[0]+x[1])/2)
    def distance(t,x):
        return max(D(0),t-x[1],x[0]-t),max(abs(t-x[0]),abs(t-x[1]))
    k = [t for t in (*b,*knots(alt),*knots(current)) if b[0]<=t<=b[1]]
    diff = [old.subtract(distance(x,alt),distance(x,current)) for x in k]
    lo,hi = min(z[0] for z in diff),max(z[1] for z in diff)
    require(lo<=hi,'Ordered extrema')
    return lo,hi


def material(study,v):
    out = mapped(rows(study/'实据校核_20261225'/('排产'+v)/'issues.csv',
                      read(old.PLAN)['local_sha256']['issues.csv']),'target')
    stocks = mapped(rows(study/'真实校准_20261225'/('市场'+v)/'monthly.csv',
                         read(old.MARKET)['local_sha256']['monthly.csv']),'month')
    verified = flow.panel(study,v,1.)
    extra = {r['month']:r for r in old.sources(study,v)}
    result = {}
    for d in catalog.months(2025,23):
        prev = old.previous(d)
        r = out[d]
        require(D(r['prior'])==D(out[prev]['reported']),'Consecutive survey output')
        prior = D(r['prior'])
        q = D(r['reported']),D(r['actual_half'])
        if d in stocks and prev in stocks:
            i,i0 = [(D(stocks[m]['mysteel']),old.TONNE_HALF) for m in (d,prev)]
        else:
            i,i0 = extra[d]['i'],extra[d]['i0']
        if d in extra:
            require((q,i,i0)==tuple(extra[d][k] for k in ('q','i','i0')), 'Same #498 tons')
        if d in verified:
            delta = i[0]-i0[0]
            np.testing.assert_allclose([float(z/prior) for z in (q[0],delta,q[0]-delta)],
                                       verified[d][:3],atol=1.e-12,rtol=0.)
        result[d] = dict(q=q,i=i,i0=i0,report=r['report_source'])
    return result


def comparison(m,uses,imports,factor,mode):
    n = {d:bounds(x,factor,mode) for d,x in imports.items()}
    result = {}
    for d,x in m.items():
        if d not in uses:
            continue
        u = uses[d]
        require(u['url']!=x['report'],'Separate report for consumption')
        Q,I,I0 = (old.band(x[k],factor) for k in ('q','i','i0'))
        U = old.band((D(str(u['value'])),D(str(u['half']))),factor)
        Y = old.subtract(old.add(Q,I0),I)
        B = old.subtract(U,Y)
        R = old.subtract(B,n[d])
        gain = old.prefer(B,n[d])
        require(gain==old.prefer_check(B,n[d])==advantage(B,(D(0),D(0)),n[d]),
                'Same B under both options')
        adj = [old.previous(d),old.next_month(d)]
        clean = not imports[d]['conflict']
        metrics = dict(strict=u['strict'],clean=clean,original=d in flow.b.DATES,
                       gap=old.classify(B),remaining=old.classify(R),gain=old.classify(gain),
                       before=B,net=n[d])
        if all(t in n for t in adj):
            metrics['clean_neighbors'] = clean and all(not imports[t]['conflict'] for t in adj)
            for label,t in zip(('lag','lead'),adj,strict=True):
                metrics[label] = advantage(B,n[t],n[d])
                metrics[label+'_gain'] = old.classify(old.prefer(B,n[t]))
        result[d] = metrics
    return result


def signs(items):
    c = Counter(items)
    out = {k:c[k] for k in ('positive','negative','crosses_zero')}
    require(sum(out.values())==sum(c.values()),'Only three interval signs')
    return out


def broader(table,clean=False):
    kept = {d:r for d,r in table.items() if not clean or r['clean']}
    common = {d:r for d,r in kept.items() if 'lag' in r and (not clean or r['clean_neighbors'])}
    def compete(field):
        def aggregate(rows_):
            return old.classify(tuple(sum(r[field][i] for r in rows_) for i in (0,1)))
        # The sum is a conservative outer band due to shared observations across dates.
        return dict(gain=signs(r[field+'_gain'] for r in common.values()),
                    current_better=signs(old.classify(r[field]) for r in common.values()),
                    total=aggregate(common.values()),
                    leave_one_out=signs(aggregate([r for k,r in common.items() if k!=drop])
                                        for drop in common))
    adjacent = []
    for d,row in kept.items():
        if old.previous(d) not in kept:
            continue
        other = kept[old.previous(d)]
        x,y = [old.classify(old.subtract(row[k],other[k])) for k in ('before','net')]
        adjacent.append('unknown' if 'crosses_zero' in (x,y) else ('same' if x==y else 'opposite'))
    require(min(len(kept),len(common))>=6,'No disclosure for tiny sets')
    return dict(n=len(kept),**{k:signs(r[k] for r in kept.values()) for k in ('gap','remaining','gain')},
                consecutive={k:adjacent.count(k) for k in ('same','opposite','unknown')},
                neighbors=len(common),lag=compete('lag'),lead=compete('lead'))


def evaluate(m,uses,net):
    out = {}
    for mode in MODES:
        for factor in (1,4):
            table = comparison(m,uses,net,factor,mode)
            strict = {d:r for d,r in table.items() if r['strict']}
            matching = {d:r for d,r in strict.items() if r['original']}
            late = {d:r for d,r in table.items() if not r['strict']}
            historic = {d:table[d] for group in old.GROUPS.values() for d in group}
            require((len(m),len(table),len(strict),len(matching),len(historic))==(23,21,14,12,6),
                    'Fixed national and matched panel counts')
            report = dict(strict=broader(strict),no_conflict=broader(strict,True),
                          market=broader(matching),inclusive=broader(table))
            for scope,subset in [('date_caveat',late),('old_six',historic)]:
                report[scope] = dict(n=len(subset),**{k:signs(r[k] for r in subset.values())
                                                       for k in ('remaining','gain')})
            out[mode+str(factor)] = report
    return out


def run(study,archive,out):
    from . import dispatch_use_bridge as use, dispatch_trade_bridge as trade
    require(not out.resolve().is_relative_to(ROOT) or
            out.resolve().is_relative_to(ROOT/'local'),'Private receipt location')
    raw,seal = catalog.project(archive)
    require(seal==catalog.verify() and raw==catalog.INDEX.read_bytes().replace(b'\r\n',b'\n'),
            'Verified new archive and public metadata')
    first,second = (material(study,v) for v in 'AB')
    require(first==second,'Both factory editions match')
    m,n = use.use(archive),trade.net(archive)
    a = evaluate(first,m,n)
    require(a==evaluate(second,m,n),'Reproducible aggregate classification')
    files = list(dict.fromkeys([*flow.FILES,*old.SOURCE_FILES,REG,Path(__file__).resolve(),
                                  catalog.INDEX,catalog.RECEIPT,
                                  *(Path(z.__file__).resolve() for z in (catalog,trade,use))]))
    record = dict(id=615,sha256_lf=fingerprints(files),results=a)
    if not out.exists():
        write_json(out,record)
    require(read(out)==record,'No changes to an existing result')
    print('Verified',a['outer1']['strict']['n'],'strict months')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','archive','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    run(**vars(cli.parse_args()))
