"""One tonne held to one-time delivery. Reconcile marks, the invoice and terminal value."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_predictable as pr
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_feed_cashflows_20261223.json'
FILES = [*pr.FILES, pr.OUT, doc('gfex_extra'), Path(__file__).resolve()]
PLAN = dict(windows={k:pr.PLAN['samples'][k] for k in ['short','extended']},
            basis='Prior month session 10. One tonne, opening price proxied by close. '
                  'Settlement field denotes an existing position after first marking.',
            endpoint='Monthly turnover/volume, not a verified official delivery settlement. '
                     'Tick sensitivity uses two adjacent grid levels for each contract.',
            real='Monthwise CPI held constant within each trading month. No interest, costs or taxes.',
            change='Long minus short centered cross-product of quoted basis and terminal error. '
                   'Opposite sign from G in section 167.')


def inputs(base, contracts):
    for module in (pr.ct, pr):
        check_hashes(read(module.OUT), module.FILES)
    meta = read(doc('gfex_extra'))
    archive = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货/数据表'
    bars = rows(archive/'market.csv', meta['local_sha256']['market.csv'])
    sheet = rows(contracts/'contracts.csv', read(pr.ct.OUT)['local_sha256']['contracts.csv'])
    require(len(sheet)==20, 'Contract count')
    index = {(x['contract'],x['trade_date']):x for x in bars}
    require(len(index)==len(bars), 'Unique contract-day')
    control = []
    for r in sheet:
        month = r['start'][:7]
        last = max(t for _,t in index if t[:7]==month)
        z = index[r['contract'],last]
        require(r['start']<last<r['expiry'] and r['expiry'][:7]==r['delivery'][:7]
                and z['expiry_rule_proxy']==r['expiry'] and float(z['volume'])>0
                and z['settlement_flag']=='in_range', 'Last prior settlement')
        close(float(z['settlement_price']), float(z['settlement_raw']))
        start = index[r['contract'],r['start']]
        close(float(start['settlement_raw']),float(r['settle10']))
        close(float(start['close_price']),float(r['close10']))
        control.append(dict(r, last=last, mark=z['settlement_raw']))
    return control


def cash(F, S, Z, D, V, R, A=0.):
    first, prior, end = S-F, Z-S, D-Z
    invoice = D+A
    nominal = first+prior+end
    marked = first+prior+R*end
    net = marked+R*(V-invoice)
    close(abs(nominal-invoice+F+A).max(), 0., 1.e-9)
    close(abs(net-(Z-F+R*(V-Z-A))).max(), 0., 1.e-9)
    return dict(first=first, prior=prior, end=end, nominal=nominal, marked=marked,
                cross_gap=R*D-F-marked, terminal_gap=R*(D-F)-marked,
                net_proxy=net, delivery_gap=D-V)


def cross(b, e):
    def centered(n):
        z = b[:n]
        return e[..., :n] @ (z-z.mean())
    return centered(15)-centered(11)


def score(b,e):
    """Scalar or vectorized over independent choices of rounding for each terminal price."""
    def sums(n):
        v = b[:n]
        return (v-v.mean())@(v-v.mean()), n*np.var(e[..., :n], axis=-1, ddof=1)
    t,v = sums(11)
    u,w = sums(15)
    require(u>t and (w>=v).all(), 'Nested variance totals')
    j = v*(1/11-1/15)+(w-v)*(1/12-1/15)
    return abs(cross(b,e))/np.sqrt((u-t)*j)


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and v['valid_quotes']==20 and set(v['cash'])==set(PLAN['windows']), 'Scope')
    x = v['increment']
    close(x['expiry'], x['vwap']+x['timing']+x['same_weights'], 1.e-12)
    close(x['settled'], x['expiry']+x['basis_switch']+x['error_switch']+x['interaction'], 1.e-12)
    require(set(v['scores'])=={'close10','settle10'}, 'Both start prices')
    for name, rec in v['scores'].items():
        require(name in ('close10','settle10') and len(rec)==3, 'Quotes')
        require(set(rec)=={'nominal','cross','marks'}, 'Deflators')
        for row in rec.values():
            lo, hi = row['tick_range']
            require(row['corners']==2**15 and 0.<=lo<=hi and np.isfinite(list(row['ratios'].values())).all(),
                    'Grid comparison')
    for w, (lo,hi) in PLAN['windows'].items():
        entry = v['cash'][w]
        require(entry['n']==hi-lo and 0<=entry['opposite']<=hi-lo, 'Path count')
        a = entry['measures']
        for item in a.values():
            require(abs(item['mean'])<=item['mae']+1.e-10 and item['mae']<=item['peak']+1.e-10,
                    'Cash range')
        close(a['nominal']['mean'], sum(a[k]['mean'] for k in ('first','prior','end')), 1.e-10)
    return v


def run(base, contracts, out):
    private_directory(out)
    sheet = inputs(base, contracts)
    data = sheet[5:]
    def col(k):
        return np.array([float(x[k]) for x in data])
    P,F,S,Z,D,E,V,W = [col(k) for k in ['spot10','close10','settle10','mark','vwap',
                                        'expiry_spot','delivery_spot','weighted_spot']]
    R = col('before_cpi')/col('end_cpi')
    entries = cash(F,S,Z,D,V,R)
    entries['expiry_gap'] = D-E
    log = [dict(contract=r['contract'], month_end=r['last'], **{k:t[i] for k,t in entries.items()})
           for i,r in enumerate(data)]
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), valid_quotes=len(sheet), cash={}, scores={})
    for name, (lo, hi) in PLAN['windows'].items():
        n = hi-lo
        require(lo==5 and n in (11,15), 'Fixed prefix')
        measures = {}
        for k, vals in entries.items():
            y = vals[:n]
            measures[k] = dict(mean=float(y.mean()), mae=float(abs(y).mean()), peak=float(abs(y).max()))
        flip = (D-F)*(E-F)<0
        v['cash'][name] = dict(n=n, measures=measures, opposite=int(flip[:n].sum()))
    b, e, u = F/P-1., (R*E-F)/P, (S-F)/P
    pairs = dict(expiry=(b,e), vwap=(b,(R*D-F)/P), timing=(b,R*(E-W)/P), same_weights=(b,R*(W-D)/P),
                 settled=(b+u,e-u), basis_switch=(u,e), error_switch=(b,-u), interaction=(u,-u))
    v['increment'] = {k:float(cross(*pair)) for k,pair in pairs.items()}
    grid = col('grid')+((np.arange(2**15)[:,None]>>np.arange(15))%2)*col('tick')
    reference = read(pr.OUT)['evidence']
    for name,K in [('close10',F),('settle10',S)]:
        quote = K/P-1.
        records = v['scores'][name] = {}
        for label, payoff in [('nominal',lambda y:y-K), ('cross',lambda y:R*y-K),
                              ('marks',lambda y:Z-K+R*(y-Z))]:
            ratios = {}
            for end, y in [('expiry_spot',E), ('vwap',D)]:
                err = payoff(y)/P
                ratios[end] = float(score(quote,err))
                if label!='marks':
                    unit = 'real' if label=='cross' else 'nominal'
                    for w,(lo,hi) in PLAN['windows'].items():
                        ref = reference['/'.join([w, unit, name, end])]
                        cov = np.cov(quote[:hi-lo],err[:hi-lo])
                        for a,k in zip([cov[0,0],cov[0,1],cov[1,1]],['bb','be','ee'],strict=True):
                            close(a,ref[k],1.e-12)
            trials = score(quote,payoff(grid)/P)
            records[label] = dict(ratios=ratios, corners=len(trials),
                                  tick_range=[float(trials.min()),float(trials.max())])
    return finish(out,validate(v),{'cash.csv':log})


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    for name in ('base','contracts','out'):
        cmd.add_argument('--'+name, type=Path, required=True)
    cmd.add_argument('--publish', action='store_true')
    args = cmd.parse_args()
    obj = run(args.base,args.contracts,args.out)
    if args.publish:
        write_json(OUT,obj)
