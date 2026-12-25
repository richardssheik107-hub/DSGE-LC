"""Reconcile sections 246/248/251/252/253 using date keys and explicit publication clocks."""
from datetime import datetime
from math import log
from pathlib import Path

import numpy as np

from . import recent_four as rf, scale_cost as costs
from .record import ROOT, VERIFY, close, mapped, months, read, require, rows

DOC = ROOT / 'references/lc_evidence_emp_market_20261225.json'
PLAN = read(DOC)
OUT = VERIFY / DOC.name
rm = rf.rm
quote = rm.qc.q
DATES = months(*PLAN['blocks']['prior']) + months(*PLAN['blocks']['followup'])
ROUTES = ['sc', 'mica', 'salt', 'recycle']
FILES = [DOC, Path(__file__).resolve(), costs.em.OUT, quote.lo.CHAIN, quote.lo.REG,
         rf.OUT, rm.OUT, rm.qc.OUT, rm.se.OUT, rf.plant.OUT, rf.prod.OUT, rm.ls.early.OUT,
         rm.ls.late.OUT, *[Path(m.__file__).resolve() for m in (costs, rf, rm, quote, rm.ls)]]


def shift(t, k):
    return str(np.datetime64(t, 'M')+k)


def signed(module, path):
    return rows(path, read(module.OUT)['local_sha256'][path.name])


def surveys(night):
    old = night/'调查扩展A/月度'
    a = signed(rm.se, old/'articles.csv')
    b = signed(rf.plant, night/'调查延续A/月度/late.csv')
    require(a[-1]['month'] == b[0]['month'] == '2026-02' and
            all(a[-1][k] == b[0][k] for k in ('stock_mysteel','source_url','published')),
            'February source bridge')
    steel = mapped(a+b[1:], 'month')
    smm = mapped(signed(rm.se, old/'weekly_last.csv'), 'month')
    require(list(steel) == months('2024-01','2026-06') and list(smm) == months('2023-06','2025-09'),
            'Complete calendars')
    for t, row in steel.items():
        stamp = datetime.strptime(row['published'], '%Y-%m-%d %H:%M')
        require(stamp.strftime('%Y-%m') > t and float(row['stock_mysteel']) > 0, 'Later page')
    for t, row in smm.items():
        require(t == row['date'][:7] and float(row['stock_smm']) > 0, 'Monthly SMM label')
    return steel, smm


def stock_changes(steel):
    """Visibility of a growth rate requires BOTH adjoining stock reports."""
    change = {}
    for t, row in steel.items():
        prev = shift(t, -1)
        if prev not in steel:
            continue
        before = steel[prev]
        now = float(row['stock_mysteel'])
        change[t] = dict(month=t, published=max(row['published'], before['published']),
                         mysteel=now, di=log(now/float(before['stock_mysteel'])))
    return change


def asof(change, cutoff):
    eligible = [t for t, r in change.items() if r['published'][:10] < cutoff]
    require(eligible, 'No eligible adjacent reports')
    return change[max(eligible)]


def route_table(base, night):
    early, middle = rm.ls.inputs(base/'续期联合_20261223/市场核验B', night/'后期核验A')
    older = mapped(costs.panel(base), 'month')
    tail = signed(rf.prod, night/'产量延续A/核验/levels.csv')
    for k in ROUTES:
        close(float(older['2025-09'][k+'_t']), float(middle[0][k]))
        close(float(middle[-1][k]), float(tail[0][k]))
    levels = mapped(early+middle+tail[1:], 'month')
    require(list(levels) == DATES, '26 levels, 22 + 4')
    result = {}
    for t, row in levels.items():
        if t < '2025-09':
            y = [float(older[t][k+'_t']) for k in ROUTES]
            source = 'phase1'
        else:
            y = [float(row[k]) for k in ROUTES]
            source = 'TH2603' if t <= '2026-02' else 'TH2607'
        require(min(y) > 0 and sum(y[:3]) == float(row['q']), 'Production by process')
        result[t] = dict(zip(ROUTES, y, strict=True), q=sum(y[:3]), q_source=source)
    return result


def panel(base, book):
    night = base/'改期与市场_20261225'
    rf.validate(read(rf.OUT))
    original, tail = rf.inputs(base, night)
    calendar, spot, cpi, contracts, futures = quote.inputs(base, book)
    require(DATES == quote.M and len(original) == 28 and len(tail) == 20, 'Original support')
    steel, smm = surveys(night)
    change = stock_changes(steel)
    output = route_table(base, night)
    links = {(int(r['key']),r['month']):r for r in signed(rm.qc,night/'报价时点E/links.csv')
             if r['kind']=='rank' and r['quote']=='close'}
    data = {}
    for rank in range(1, PLAN['clocks']['prior']+1):
        table = []
        for t in DATES:
            block = 'prior' if t <= PLAN['blocks']['prior'][1] else 'followup'
            if rank > PLAN['clocks'][block]:
                continue
            day = calendar[t][rank-1]
            code = contracts[t]
            require(code == 'LC'+shift(t,1)[2:].replace('-','') and day[:7] == t, 'Next month')
            price = float(spot[day])
            end, settle, in_range = quote.lo.quote(futures[code, day])
            start = asof(change,t+'-01')
            cut = asof(change,day)
            lag = change[shift(t,-1)]
            previous = table[-1] if table else None
            q, stock = output[t], steel[t]
            sm = smm.get(t,{})
            d = dict(month=t, block=block, day=day, contract=code, spot=price, close=end,
                     settle=settle, cpi=cpi[t], **{k:q[k] for k in ROUTES+['q']},
                     mysteel=change[t]['mysteel'], published=stock['published'],
                     smm=sm.get('stock_smm',''), smm_label=sm.get('date',''),
                     dp='', dq='', di='', basis=log(end/price), basis_settle=log(settle/price),
                     rank=rank, dp_nominal='', lag_di=lag['di'], lag_published=lag['published'],
                     lag_before_day=lag['published'][:10] < day,
                     **{'open_'+k:v for k,v in start.items()},
                     **{'pre_day_'+k:v for k,v in cut.items()},
                     pre_day_change='', smm_di='', settle_in_range=in_range, link_in_range='',
                     q_source=q['q_source'], stock_url=stock['source_url'], stock_sha256=stock['sha256'])
            if previous:
                link = links[rank,t]
                require((link['previous'],link['current']) == (previous['day'],day), 'Dated quote')
                d['dp_nominal'] = log(price/previous['spot'])
                d['dp'] = d['dp_nominal']-log(cpi[t]/previous['cpi'])
                d['dq'] = log(q['q']/previous['q'])
                d['di'] = change[t]['di']
                d['pre_day_change'] = log(cut['mysteel']/previous['pre_day_mysteel'])
                d['link_in_range'] = link['range_ok'] == 'True'
                if sm:
                    d['smm_di'] = log(float(d['smm'])/float(previous['smm']))
            table.append(d)
        for label, key in [('close','basis'), ('settlement','basis_settle')]:
            name = f'{rank}_{label}'
            x = np.array([[z[k] for k in ('dp','dq','di',key)] for z in table[1:]])
            np.testing.assert_allclose(x[:21], original[name], atol=1.e-12, rtol=0.)
            if name in tail:
                np.testing.assert_allclose(x[21:], tail[name], atol=1.e-12, rtol=0.)
            require(len(table) == (26 if name in tail else 22), 'Block length')
        data[rank] = table
    return data
