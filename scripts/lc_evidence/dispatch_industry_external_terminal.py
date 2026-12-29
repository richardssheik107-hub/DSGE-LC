"""#883. Realized third-month endpoints on the unchanged #878 price paths."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_industry_payoff_span as paths, dispatch_industry_delivery as delivery,
               dispatch_industry_sequence as sequence)
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require


REG = ROOT/'references/lc_evidence_dispatch_industry_external_terminal_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*paths.FILES, paths.PUBLIC, *delivery.FILES, delivery.PUBLIC,
                            *sequence.FILES, sequence.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_external_terminal.py']))
DAYS = paths.book.payoff.DAYS
MARKS = paths.roll.MARKS
SHIFTS = paths.spot.c.strip_shift
VIEWS = {'tape':'delivery_vwap_tape', 'strict':'delivery_vwap_strict', 'clean':'delivery_vwap_clean'}
FOCUS = ('2025-10','2025-12','2026-03')
BAND, ID = .01, 1.e-10


def signature():
    require(read(REG)['id'] == 883 and len(DAYS) == 20 and set(FOCUS) <= set(DAYS)
            and paths.roll.bound.BAND == paths.roll.bound.D.from_float(BAND), 'Original bands and starts')
    return delivery.basis.canonical(fingerprints(FILES))


def _bar(row):
    a,b,cpi = (row[k] for k in ('issue_spot','next_spot_same_source','log_cpi_change'))
    if None in (a,b,cpi):
        return None
    require(min(a,b) > 0. and np.isfinite([a,b,cpi]).all(), 'Positive same-source nominal spot and CPI')
    return float(np.log(b/a)-cpi)


def benchmarks(day, contracts, market, dynamic):
    """Use just the consecutive contract pair settling in the third month."""
    second = SHIFTS(day)
    third = SHIFTS(second)
    previous = str(np.datetime64(day,'M')-np.timedelta64(1,'M'))
    require(second in market and day in market and contracts[second]['terminal_month'] == third,
            'Common adjacent months and exact third terminal date')
    first = market[day]['actual']['close'][0]
    later = market[second]['actual']['close'][0]
    for mo, change in ((previous,first),(day,later)):
        expected = _bar(contracts[mo])
        require(expected is not None and abs(expected-change) <= ID, 'Same real #854 and #873 spot change')
    row = contracts[second]
    require(row['official_delivery'] is None, 'Revisit if actual delivery becomes available')
    g3 = _bar(row)
    if third in market:
        require(g3 is not None and abs(g3-market[third]['actual']['close'][0]) <= ID,
                'Same third-month spot change on scored dates')
    require(not dynamic or (third in market and g3 is not None), 'Third scored observation for dynamic triples')
    moves = {'spot':None if g3 is None else paths.growth(g3)}
    after = {'spot':g3}
    observed = dict(official_delivery=False, tier=row['tier'], terminal=row['terminal_month'],
                    contract=row['same_contract'], first_pair=float(first+later),
                    timing=dict(day=row['expiry_session_10'], scheduled=row['scheduled_delivery_session_13']),
                    daily_outside=row['daily_outside'], five_outside=row['five_outside'])
    for k,field in VIEWS.items():
        x = row[field]
        require(x is None or (np.isfinite(x) and x > 0.), 'Positive #854 VWAP')
        change = None if x is None or g3 is None else float(g3+np.log(x/row['next_spot_same_source']))
        after[k] = change
        moves[k] = None if change is None else np.array([change-BAND,change+BAND])
    # Real issue quote in second-month units minus the observed third payoff.
    # This is a retrospective spread, with no claim about the expectation at issue.
    retrospective = {}
    for m,field in [('close','F_close'),('settle','F_same_day_settle')]:
        quote = row[field]
        require(np.isfinite(quote) and quote > 0., 'Positive matched second-month quote')
        basis = None if g3 is None else float(np.log(quote/row['issue_spot']))
        if basis is not None:
            require(abs(basis-market[second]['actual'][m][3]) <= ID,
                    'Same contract and quote convention as #878')
        retrospective[m] = {k:None if change is None else basis-change for k,change in after.items()}
    return dict(prefix=paths.growth(first)+paths.growth(later), bands=moves, after=after,
                observed=observed, quote_less_terminal=retrospective)


def _range(lo, hi, target):
    """Disjoint distance and direction between closed real log intervals."""
    gap = np.maximum(0., np.maximum(target[0]-hi,lo-target[1]))
    return gap == 0., gap, hi < target[0], lo > target[1]


def _market_overlap(candidate, selected):
    return {m:{k:int((candidate & mask).sum()) for k,mask in a.items()} for m,a in selected.items()}


def _describe(value, target, selected):
    hit,gap,below,above = _range(value,value,target)
    lo,hi = value.min(1),value.max(1)
    hull,_,_,_ = _range(lo,hi,target)
    address = hit.any(1)
    require(np.all(~address | hull), 'Discrete supports nest within their conditional intervals')
    return dict(branches=int(hit.sum()), addresses=int(address.sum()), hull=int(hull.sum()),
                minimum=float(gap.min()), all_below=int(below.all(1).sum()), all_above=int(above.all(1).sum()),
                overlap=_market_overlap(address,selected), overlap_hull=_market_overlap(hull,selected)), hit


def compare(p0, p2, p3, prefix, bands, selected):
    """One exact date. Each address has one P0, one P2 and eight same-tree P3s."""
    n = len(p0)
    require(p0.shape == p2.shape == (n,) and p3.shape == (n,8)
            and all(np.isfinite(a).all() and (a>0.).all() for a in (p0,p2,p3))
            and prefix.shape == (2,) and prefix[0] <= prefix[1], 'Positive same-address price paths')
    require(all(mask.shape == (n,) and mask.dtype == bool for a in selected.values() for mask in a.values()),
            'Same address ordering for #878 observations')
    cum2 = np.log(p2/p0)
    cumulative = np.log(p3/p0[:,None])
    final = np.log(p3/p2[:,None])
    require(np.max(abs(cumulative-final-cum2[:,None])) <= ID, 'Real price growth telescopes')
    hit, gap, below, above = _range(cum2,cum2,prefix)
    out = dict(addresses=n, branches=n*8,
               prefix=dict(addresses=int(hit.sum()), minimum=float(gap.min()),
                           below=int(below.sum()), above=int(above.sum()),
                           overlap=_market_overlap(hit,selected)), terminal={})
    for k,target in bands.items():
        if target is None:
            out['terminal'][k] = None
            continue
        require(target.shape == (2,) and np.isfinite(target).all() and target[0] <= target[1],
                'One terminal observation or no terminal observation')
        c,c_hit = _describe(cumulative,prefix+target,selected)
        f,f_hit = _describe(final,target,selected)
        same = c_hit & f_hit
        components = None
        if c['all_below'] == n or c['all_above'] == n:
            lower = c['all_below'] == n
            i,branch = np.unravel_index(np.argmax(cumulative) if lower else np.argmin(cumulative),cumulative.shape)
            end = 0 if lower else 1
            sign = 1. if lower else -1.
            early = float(sign*(prefix[end]-cum2[i]))
            late = float(sign*(target[end]-final[i,branch]))
            require(abs(early+late-c['minimum']) <= ID, 'Same-continuation cumulative gap decomposition')
            components = dict(side='below' if lower else 'above', prefix=early, final=late)
        out['terminal'][k] = dict(cumulative=c, final=f, both_branches=int(same.sum()),
                                  both_addresses=int(same.any(1).sum()),
                                  both_overlap=_market_overlap(same.any(1),selected),
                                  final_only_addresses=int((f_hit.any(1)&~c_hit.any(1)).sum()),
                                  closest_components=components)
    return out


def _receipts(lab,edition):
    seal = read(paths.PUBLIC)
    paths.verify(seal)
    home = paths.book.home(lab)
    require(read(home/f'report{edition}.json') == seal, 'Certified #878 edition')
    hashes, payoffs = paths.read_payoffs(lab,edition)
    detail = home/f'detail{edition}.json'
    require(hashes == seal['lanes'] and digest(detail) == seal['details'], 'Frozen #878 payoff and support rows')
    src = lab/'夜间_20261229'/'同码现货'/f'rows{edition}.json'
    market_seal = read(paths.spot.PUBLIC)
    paths.spot.verify(market_seal)
    require(digest(src) == market_seal['private'], 'Frozen #873 market and timing data')
    tape = mapped(delivery.load(lab,edition),'issue_month')
    cal = read(sequence.PUBLIC)
    sequence.verify(cal)
    return payoffs,read(detail),read(src),tape,dict(payoffs=hashes,support=seal['details'],
                market=market_seal['private'],delivery=read(delivery.PUBLIC)['private'],sequence=cal['levels'])


def _arrays(day,z,rows):
    n = len(z['P'])
    j = 1+int(day == '2026-03')
    require(n == 8**j and (z['lag'] == j).all(), 'Same target layer and original opening count')
    p3s = []
    for i in range(n):
        pair,parent = int(z['pair'][i]),int(z['parent'][i])
        a = rows[pair][day]
        k = slice(8*parent,8*(parent+1))
        require(i == pair*8**(j-1)+parent and a['j'] == j, 'Unchanged original history ordering')
        for name in ('P1','F1','F2'):
            require(np.max(abs(np.asarray(a[name][k])-z[name][i])) <= ID, 'Same original '+name)
        p3 = np.asarray(a['P3'][k])
        require(p3.shape == (8,8,8), 'One third spot per original continuation')
        p3s.append(p3)
    require(z['P2'].shape == (n,8,8), 'Old second spot for each realized address')
    return np.repeat(z['P'],64),z['P2'].reshape(-1),np.concatenate(p3s).reshape(n*64,8)


def _select(day,records,n):
    selected = {}
    order = [(day,i,s,t) for i in range(n) for s in range(8) for t in range(8)]
    for mark,a in records.items():
        require([tuple(r['address']) for r in a] == order, 'Same #878 optimization address order')
        hit = np.asarray([r['passages'] for r in a],bool)
        require(hit.shape == (n*64,3), 'Original support tests')
        pre = np.asarray([r['pre'] for r in a],bool)
        post = np.asarray([r['post'] for r in a],bool)
        selected[mark] = dict(joint=hit[:,2], pre_joint=pre&hit[:,2], post_joint=post&hit[:,2],
                              basis=hit[:,0], move=hit[:,1])
    return selected


def replay(lab,edition):
    payoffs,raw,market,contracts,proof = _receipts(lab,edition)
    calendar = sequence.calendar()
    by_day = {d:{m:[r for r in raw[m] if r['address'][0] == d] for m in MARKS} for d in DAYS}
    result, observations = {},{}
    for day,z in paths.wd.inputs.load(lab,edition):
        dynamic = calendar[day] == 3
        b = benchmarks(day,contracts,market,dynamic)
        selected = _select(day,by_day[day],len(z['P']))
        row = compare(*_arrays(day,z,payoffs),b['prefix'],b['bands'],selected)
        result[day] = dict(dynamic=dynamic, closed_leaf=day=='2026-03',
                           external_only=b['observed']['terminal']=='2025-04',
                           tier=b['observed']['tier'], **row)
        observations[day] = {k: v.tolist() if isinstance(v,np.ndarray) else v
                             for k,v in b.items() if k != 'bands'}
    require(tuple(result) == DAYS and sum(v['dynamic'] for v in result.values()) == 17
            and sum(v['terminal']['spot'] is not None for v in result.values()) == 19
            and [d for d,r in result.items() if r['external_only']] == ['2025-02']
            and [d for d,r in result.items() if r['terminal']['spot'] is None] == ['2026-05'],
            'All windows retained with the original gap, horizon and missing endpoint')
    return dict(proof=proof,windows=result,private_observations=observations)


def _group(rows):
    out = dict(windows=len(rows),addresses=sum(r['addresses'] for r in rows),
               branches=sum(r['branches'] for r in rows),terminal={})
    for label in ('spot',*VIEWS):
        g = [r for r in rows if r['terminal'][label] is not None]
        x = [r['terminal'][label] for r in g]
        flags = {}
        for k in ('cumulative','final'):
            a = [r[k] for r in x]
            flags[k] = dict(windows=sum(v['addresses']>0 for v in a),
                            addresses=sum(v['addresses'] for v in a),branches=sum(v['branches'] for v in a),
                            hull_windows=sum(v['hull']>0 for v in a),hull_addresses=sum(v['hull'] for v in a),
                            overlap={m:{j:dict(windows=sum(v['overlap'][m][j]>0 for v in a),
                                                addresses=sum(v['overlap'][m][j] for v in a))
                                        for j in ('joint','pre_joint','post_joint')} for m in MARKS})
        out['terminal'][label] = dict(windows=len(g),addresses=sum(r['addresses'] for r in g),
                                      branches=sum(r['branches'] for r in g),
                                      both_addresses=sum(v['both_addresses'] for v in x),**flags)
    return out


def summarize(detail,code,receipt):
    rows = detail['windows']
    # Publish minimum missed-band distances and support counts only. Market
    # levels, growth observations and VWAPs remain in the private replay.
    windows = {d:dict(addresses=q['addresses'],dynamic=q['dynamic'],closed_leaf=q['closed_leaf'],
                      external_only=q['external_only'],tier=q['tier'],
                      prefix=q['prefix']['minimum'],terminal={k:None if v is None else
                          {m:dict(gap=v[m]['minimum'],count=v[m]['addresses'],hull=v[m]['hull'])
                           for m in ('cumulative','final')} for k,v in q['terminal'].items()})
               for d,q in rows.items()}
    focus = {d: rows[d] for d in FOCUS}
    return dict(id=883,code=code,source=detail['proof'],private=receipt,official_delivery=0,
                all=_group(list(rows.values())),dynamic=_group([q for q in rows.values() if q['dynamic']]),
                windows=windows,focus=focus)


def verify(body):
    require(body['id'] == 883 and body['code'] == signature() and body['official_delivery'] == 0
            and len(bytes.fromhex(body['private'])) == 32 and tuple(body['windows']) == DAYS
            and (body['all']['windows'],body['all']['addresses'],body['all']['branches']) == (20,13824,110592)
            and (body['dynamic']['windows'],body['dynamic']['addresses'],body['dynamic']['branches']) ==
                (17,8704,69632), 'Signed original branch populations')
    pay = read(paths.PUBLIC)
    require(body['source'] == dict(payoffs=pay['lanes'],support=pay['details'],
                market=read(paths.spot.PUBLIC)['private'],delivery=read(delivery.PUBLIC)['private'],
                sequence=read(sequence.PUBLIC)['levels']), 'Same public upstream receipts')
    require(body['all']['terminal']['spot']['windows'] == 19
            and body['dynamic']['terminal']['spot']['windows'] == 17 and tuple(body['focus']) == FOCUS,
            'Retain 20 starts and 17 complete dynamic windows')
    for d,q in body['focus'].items():
        require(q['addresses'] == body['windows'][d]['addresses'] and q['branches'] == q['addresses']*8,
                'Same window address counts')
        for term in (v for v in q['terminal'].values() if v is not None):
            c = term['closest_components']
            require(c is None or (c['side'] in ('below','above')
                         and abs(c['prefix']+c['final']-term['cumulative']['minimum']) <= ID),
                    'Same-continuation cumulative gap components')
    for group in (body['all'],body['dynamic']):
        tiers = group['terminal']
        require(tiers['clean']['windows'] <= tiers['strict']['windows'] <= tiers['tape']['windows']
                <= tiers['spot']['windows'] <= group['windows'], 'Nested VWAP evidence')
        for z in tiers.values():
            for k in ('cumulative','final'):
                a = z[k]
                require(0 <= a['windows'] <= a['hull_windows'] <= z['windows']
                        and 0 <= a['addresses'] <= a['branches'] <= z['branches']
                        and a['addresses'] <= a['hull_addresses'] <= z['addresses'], 'Discrete and interval support')
                for q in a['overlap'].values():
                    require(0 <= q['post_joint']['addresses'] <= q['pre_joint']['addresses']
                            <= q['joint']['addresses'] <= a['addresses'], 'Same-address joint overlap')
    return {g: {k: (v['windows'],v['cumulative']['windows'],v['final']['windows'])
                for k,v in body[g]['terminal'].items()} for g in ('all','dynamic')}


def compute(lab):
    require(lab.is_absolute() and lab.resolve() == lab and not lab.is_relative_to(ROOT), 'Private lab')
    code = signature()
    home = lab/'夜间_20261229'/'实际终值883'
    home.mkdir(parents=True,exist_ok=True)
    signed = []
    for edition in ('A','B'):
        x = replay(lab,edition)
        path = home/f'terminal_replay{edition}.json'
        delivery.basis.seal(path,x)
        signed.append(summarize(x,code,digest(path)))
    require(signed[0] == signed[1] and code == signature(), 'Both archived editions agree')
    return signed[0]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda raw:Path(raw).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab is not None or not a.publish,'Private double replay required for publication')
    body = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(body))
    if a.publish:
        delivery.basis.seal(PUBLIC,body)
