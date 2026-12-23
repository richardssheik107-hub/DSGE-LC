"""Same-contract liquidation, settlement and a fixed one-tonne spot requirement.

All prices and per-contract scores are local. Published diagnostics cover forecast
errors and cash-budget deviations, which have different economic meanings.
"""
import argparse
from pathlib import Path
from statistics import mean, median, pstdev
from math import sqrt

from . import feed_cashflows as fc
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, mapped,
                     measurement, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_quote_use_20261223.json'
FILES = [*fc.FILES, fc.OUT, doc('measurement'), fc.pr.ct.ec.st.SUP, Path(__file__).resolve()]
WINDOWS = {**fc.pr.PLAN['samples'], 'expiry_2025':[11,20]}
ROUTES = ['prior15','prior_end','day1','day5','day10']
ENTRY = ['close10','settle10','next_open_bar']
TARGETS = ['expiry_spot','vwap']
PLAN = dict(windows=WINDOWS, routes=ROUTES, entries=ENTRY, targets=TARGETS, min_history=4,
            units='RMB / tonne; nominal, one tonne long vs one tonne cash requirement on expiry.',
            availability='Prior contracts must expire strictly before the decision date. '
                         'Corrections are expanding medians with a zero start. Same-day spot is a '
                         'date-matched comparator, not a claim about intraday publication.',
            execution='Last positive-volume 5-minute bar on the named session. Flag all late '
                      'bar gaps separately. Next open bar is the following 09:05 close. '
                      'No quote guarantees a fill. Settlement is a mark on an existing position.',
            sensitivity='Price rectangle of actual entry and pre-delivery exit bars. Allow each cash '
                         'change a symmetric error in RMB/t, independently. Thresholds freeze tapes.',
            exclusion='Never fill missing trades. Primary comparison uses pre-delivery exits. '
                      'Delivery-month trading and reconstructed VWAP are diagnostic only.')


def median_forecast(data, target, source):
    """Use only prior errors observed strictly before the quote date."""
    z = []
    for i, r in enumerate(data):
        coll = [float(old[target])-float(old[source]) for old in data[:i] if old['expiry'] < r['start']]
        correction = median(coll) if len(coll) >= PLAN['min_history'] else 0.
        z.append((len(coll), float(r[source])+correction))
    return z


def paired(base, residual):
    require(len(base)==len(residual) and len(base)>=2, 'Paired observations')
    gains = [abs(b)-abs(e) for b,e in zip(base, residual, strict=True)]
    def delete(block):
        # Influence of the scored months, freezing forecasts at their original vintages.
        trial = [mean(gains[:i]+gains[i+block:]) for i in range(len(base)-block+1)]
        return [min(trial),max(trial)]
    return dict(n=len(base), base_mae=mean(map(abs, base)), mae=mean(map(abs, residual)),
                base_rms=sqrt(mean(x*x for x in base)), rms=sqrt(mean(x*x for x in residual)),
                base_sd=pstdev(base), sd=pstdev(residual),
                signed=mean(residual), improvement=mean(gains), median_gain=median(gains),
                win=sum(x>0 for x in gains), tie=sum(x==0 for x in gains),
                drop_one=delete(1), drop_three=delete(3) if len(base)>3 else None)


def positive(bars, ref):
    active = [r for r in bars if float(r['vol'])>0.]
    require(len(set(r['date'] for r in active))==len(active) and
            active==sorted(active,key=lambda r:r['date']), 'Unique ordered bars')
    close(sum(float(r['vol']) for r in active), float(ref['vol']))
    close(sum(float(r['amount']) for r in active), float(ref['amount']))
    if not active:
        return None
    return active


def load(base, contracts, bars):
    fc.validate(read(fc.OUT))
    main = fc.inputs(base,contracts)
    days = rows(contracts/'delivery_days.csv',read(fc.pr.ct.OUT)['local_sha256']['delivery_days.csv'])
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    histories, tick = fc.pr.ct.archive(home)
    spots = mapped(measurement(home,'daily_local.csv','计算结果'),'date')
    quotes = rows(home/'补采_期货/数据表/market.csv',read(doc('gfex_extra'))['local_sha256']['market.csv'])
    price = {(r['contract'],r['trade_date']):r for r in quotes}
    calendar = sorted(set(r['trade_date'] for r in quotes))
    require(len(days)==200 and len(price)==len(quotes)==6119 and len(calendar)==535, 'Calendar')
    result, log = [], []
    for i,r in enumerate(main):
        key, start = r['contract'],r['start']
        seq = [d for d in calendar if d[:7]==start[:7]]
        due = [d['date'] for d in days if d['contract']==key]
        require(i==int(r['index']) and start==seq[9] and r['update']==seq[14] and seq[-1]==r['last']
                and len(due)==10 and due==[d for d in calendar if d[:7]==r['expiry'][:7]][:10]
                and due[-1]==r['expiry'] and start<seq[10]<seq[14]<=seq[-1]<due[0]
                and (i==0 or start==main[i-1]['expiry']) and
                histories[key,'5min']['sha256']==r['bars_sha'], 'Matched contracts')
        route = dict(zip(ROUTES, [seq[14],seq[-1],due[0],due[4],due[9]],strict=True))
        grid = fc.pr.ct.bars_by_day(bars,histories[key,'5min'],key,[start,seq[10],*route.values()])
        market = {}
        for d, series in grid.items():
            act = positive(series,tick[key,d])
            market[d] = act
            if act:
                q = price[key,d]
                require(q['expiry_rule_proxy']==r['expiry'], 'Expiration')
                close(float(q['close_price']),float(act[-1]['close']))
        require(market[start][-1]['date'][11:16]=='15:00' and
                market[seq[10]][0]['date'][11:16]=='09:05', 'Entry proxy')
        close(float(market[start][-1]['close']),float(r['close10']))
        close(float(spots[start]['P']),float(r['spot10']))
        close(float(spots[due[-1]]['P']),float(r['expiry_spot']))
        x = {k:float(r[k]) for k in ['spot10','close10','settle10',*TARGETS]}
        x.update(start=start,contract=key,expiry=r['expiry'], next_open_bar=float(market[seq[10]][0]['close']))
        for label, d in route.items():
            last = market[d][-1] if market[d] else None
            x[label] = float(last['close']) if last else None
            x[label+'_on_time'] = bool(last and last['date'][11:16]=='15:00')
            x[label+'_spot'] = float(spots[d]['P'])
            log.append(dict(contract=key, route=label, date=d, entry_day=seq[10],
                            final_bar=last['date'] if last else '', volume=float(tick[key,d]['vol'])))
        for label,bar in [('close10',market[start][-1]), ('next_open_bar',market[seq[10]][0]),
                          *[(t,market[route[t]][-1]) for t in ROUTES[:2]]]:
            lo,hi = float(bar['low']),float(bar['high'])
            require(0.<lo<=x[label]<=hi and float(bar['vol'])>=1., 'Positive-volume interval')
            x[label+'_lo'],x[label+'_hi'] = lo,hi
        result.append(x)
    return result, log


def forecasts(data):
    stats, raw = {}, []
    for target in TARGETS:
        for method in ['level','median']:
            errors = {}
            for source in ['spot10','close10','settle10']:
                estimates = median_forecast(data,target,source)
                err = []
                for r, (n,hat) in zip(data,estimates,strict=True):
                    prediction = hat if method=='median' else r[source]
                    err.append(r[target]-prediction)
                    raw.append(dict(contract=r['contract'], target=target, method=method, source=source,
                                    available=n, estimate=prediction, outcome=r[target], error=err[-1]))
                errors[source]=err
            for window,(a,b) in WINDOWS.items():
                for source in ['close10','settle10']:
                    k = '/'.join([window,target,method,source])
                    stats[k]=paired(errors['spot10'][a:b],errors[source][a:b])
    return stats,raw


def account(r, entry, exit_):
    """Expiry spot purchase net of one long, less spot budget set on the issue date."""
    upfront = r[entry]-r['spot10']
    later = r['expiry_spot']-r[exit_+'_spot']
    spread = r[exit_+'_spot']-r[exit_]
    cash = r['expiry_spot']-r['spot10']
    hedged = cash-(r[exit_]-r[entry])
    close(hedged,upfront+later+spread)
    return dict(cash=cash, hedged=hedged, upfront=upfront, later=later, spread=spread)


def weakest(delta, low, high, uncertainty):
    """Sharp lower bound on |delta| - |delta-pnl| over the two closed intervals."""
    require(uncertainty>=0 and low<=high, 'Price rectangle')
    return min(abs(x)-abs(x-pnl) for x in (delta-uncertainty,delta+uncertainty)
               for pnl in (low,high))


def lower_envelope(data,entry,route):
    terms = [(r['expiry_spot']-r['spot10'], r[route+'_lo']-r[entry+'_hi'],
              r[route+'_hi']-r[entry+'_lo']) for r in data]
    def bounds(u):
        a=[weakest(*t,u) for t in terms]
        return [mean(a)]+[min(mean(a[:i]+a[i+q:]) for i in range(len(a)-q+1)) for q in [1,3]]
    raw=bounds(0.)
    def radius(j):
        if raw[j] <= 0.:
            return None
        lo,hi=0.,max(abs(t[0]) for t in terms)
        require(bounds(hi)[j]<=0., 'Upper bracket')
        for _ in range(40):
            m=(lo+hi)/2
            if bounds(m)[j]>0.:
                lo=m
            else:
                hi=m
        return lo
    return dict(bar_gain=raw, error_radius=[radius(j) for j in range(3)])


def cash_flows(data):
    stats, raw = {}, []
    for entry in ENTRY:
        for route in ROUTES:
            ledger=[]
            for r in data:
                if r[route] is None:
                    ledger.append(None)
                    continue
                u=account(r,entry,route)
                raw.append(dict(contract=r['contract'],entry=entry,route=route,**u))
                ledger.append(u)
            for window,(a,b) in WINDOWS.items():
                scored = [t for t in ledger[a:b] if t is not None]
                s = paired([x['cash'] for x in scored],[x['hedged'] for x in scored])
                proj = {k:mean(x[k]*x['hedged'] for x in scored)/s['rms']**2
                        for k in ['upfront','later','spread']}
                stats['/'.join([window,entry,route])] = dict(
                    score=s, envelope=lower_envelope(data[a:b],entry,route)
                    if entry!='settle10' and route in ROUTES[:2] else None,
                    unavailable=b-a-len(scored),
                    final_bar=sum(r[route+'_on_time'] for r in data[a:b]), rms_projection=proj)
    return stats, raw


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(v['hedge'])==len(ENTRY)*len(WINDOWS)*len(ROUTES)
            and len(v['price'])==len(TARGETS)*len(WINDOWS)*4, 'Scope')
    def check(s,n):
        require(n==s['n'] and 0<=s['win']<=s['win']+s['tie']<=n and
                abs(s['signed'])<=s['mae']+1.e-8 and 0<=s['mae']<=s['rms']+1.e-8 and
                0<=s['base_mae']<=s['base_rms']+1.e-8, 'Score')
        close(s['base_mae']-s['mae'],s['improvement'])
        lo,hi=s['drop_one']
        require(lo-1.e-8<=s['improvement']<=hi+1.e-8,'Leave-one bounds')
    for window,(a,b) in WINDOWS.items():
        for entry in ENTRY:
            for route in ROUTES:
                rec = v['hedge']['/'.join([window,entry,route])]
                n=b-a-rec['unavailable']
                require(0<=rec['final_bar']<=n<=b-a and
                        (route not in ROUTES[:2] or rec['final_bar']==b-a), 'Exit availability')
                check(rec['score'],n)
                close(sum(rec['rms_projection'].values()),1.)
                envelope=rec['envelope']
                if route in ROUTES[:2] and entry!='settle10':
                    require(len(envelope['bar_gain'])==len(envelope['error_radius'])==3, 'Bounds')
                    for gain,radius,limit in zip(envelope['bar_gain'],envelope['error_radius'],
                                                 [rec['score']['improvement'],rec['score']['drop_one'][0],
                                                  rec['score']['drop_three'][0]],strict=True):
                        require(gain<=limit+1.e-8 and (radius is None if gain<=0 else radius>0),
                                'Conservative gain')
                else:
                    require(envelope is None, 'No substitution')
        for source in ['close10','settle10']:
            for method in ['level','median']:
                for target in TARGETS:
                    check(v['price']['/'.join([window,target,method,source])],b-a)
        for route in ROUTES[:2]:
            close(v['hedge'][window+'/close10/'+route]['score']['base_mae'],
                  v['price'][window+'/expiry_spot/level/close10']['base_mae'])
    return v


def run(base,contracts,bars,out):
    private_directory(out)
    observations, log = load(base,contracts,bars)
    price,err = forecasts(observations)
    hedge,flows = cash_flows(observations)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),price=price,hedge=hedge)
    return finish(out,validate(v),{'contracts.csv':observations,'exits.csv':log,
                                  'errors.csv':err,'flows.csv':flows})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ['base','contracts','bars','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    v=run(args.base,args.contracts,args.bars,args.out)
    if args.publish:
        write_json(OUT,v)
