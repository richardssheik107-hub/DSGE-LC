"""#403. Separate physical dispatch, invoiced quantities, survey balances and chain use."""
import argparse
from calendar import monthrange
from datetime import date
from itertools import product, groupby
from pathlib import Path

import numpy as np

from . import live_ownership as owner, live_plan as plan, live_stock as stock
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, intake, mapped,
                     months, private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_offtake_20261225.json'
P, OUT = read(DOC), VERIFY/DOC.name
T = P['tolerance']
old, cover = owner.old, owner.cover
FILES = list(dict.fromkeys([*owner.FILES, owner.OUT, *plan.FILES, plan.OUT, *cover.FILES, *stock.FILES,
                           stock.OUT, DOC, Path(__file__).resolve()]))
DATES = months('2024-05','2025-09')
KEYS = ['production', 'dispatch', 'loss', 'inventory', 'ratio', 'excess', 'change', 'turnover']
# Only a full-chain boundary uses trade. Weekly observations have their own calendar.
DESIGN = dict(primary=('U','q',True,False), total=('U','total',True,False),
              interval=('U','q',True,True), interval_total=('U','total',True,True),
              simple=('U','q',False,False), simple_total=('U','total',False,False),
              days=('U','q',False,True), days_total=('U','total',False,True),
              steel=('I','steel',True,False), steel_zero_loss=('I','steel',False,False),
              steel_common=('I','q',True,False), steel_same_simple=('I','q',False,False),
              both=('T','q',False,False), chain=('A','q',False,False),
              chain_domestic=('A','total',False,False), chain_book=('A','worksheet',False,False),
              availability=('A','available',False,False))
MODEL = list(DESIGN)[:12]


def inputs(study, label):
    live = study/'实据校核_20261225'
    route = study/'真实校准_20261225'/('工艺'+label)
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    c = rows(live/('覆盖'+label)/'coverage.csv', read(cover.OUT)['local_sha256']['coverage.csv'])
    route_by_month = mapped(rows(route/'routes.csv', read(cover.ROUTES)['local_sha256']['routes.csv']), 'month')
    prior = float(np.median([float(r['smelter_t'])/float(r['primary_t']) for r in c[:11]]))
    require([r['month'] for r in c]==months('2023-06','2025-09'), 'Predetermined denominator')
    trade = mapped(intake(home,'monthly_context.csv'), 'month')
    files = read(plan.OUT)['local_sha256']
    steel = rows(live/('排产'+label)/'issues.csv', files['issues.csv'])
    articles = mapped(stock.signed(study/'改期与市场_20261225/调查扩展A/月度/articles.csv',
                                   'survey_extension'), 'month')
    book = {r['target']:(r['reported'], r['release'], r['flags']) for r in steel}
    require(steel[0]['target']=='2024-07', 'Earlier issue')
    book['2024-06'] = (steel[0]['prior'], steel[0]['forecast'], 'prior-actual')
    panel = old.data.panel(study)
    levels = []
    for z, r, t in zip(panel, c[11:], DATES, strict=True):
        item = route_by_month[t]
        require(z['month']==r['month']==t and z['label']==r['label'] and
                float(articles[t]['stock_mysteel'])==z['I'] and r['report_hash']==item['sha256'],
                'Source month, report or publication')
        line = {k:float(item[k+'_t']) for k in ('sc','mica','salt','recycle','total','sum_gap')}
        reported, released, flags = book.get(t, (None, '', 'missing'))
        Mi, Ex = (float(trade[t][k+'_t']) for k in ('M','X'))
        values = dict(month=t, label=z['label'], lag=int(r['lag']), U=z['U'], D=z['D'], O=z['O'],
                      A=z['A'], T=z['T'], I=z['I'], q=z['q'], **line,
                      worksheet=float(r['worksheet_t']), M=Mi, exports=Ex, net=Mi-Ex,
                      trade=r['trade_source'], available=float(r['availability_t']),
                      balance=float(r['balance_t']), material=float(r['survey_t']),
                      steel=float(reported) if reported is not None else None, production_issue=released,
                      stock_issue=articles[t]['published'], steel_flags=flags)
        s = values
        checks = [s[k]-float(r[v+'_t']) for k,v in zip('UDOA',('smelter','downstream','other','chain'))]
        checks += [s['q']-sum(s[k] for k in ('sc','mica','salt')), s['q']-float(r['primary_t']),
                   s['total']-float(r['total_t']), s['q']+s['recycle']-s['total']-s['sum_gap'],
                   s['T']-s['U']-s['D'], s['A']-s['T']-s['O'], s['net']-float(r['net_t']),
                   s['available']-s['worksheet']-s['net']]
        require(max(map(abs, checks))<=T['tonnes'], 'Source cross-check')
        levels.append(s)
    return panel, levels, prior


def interval(a, b, key):
    """Integral over (last label of month 1, last label of month 2] under flat daily production."""
    first, last = (date.fromisoformat(r['label']) for r in (a, b))
    n, k = (monthrange(d.year, d.month)[1] for d in (first, last))
    require(n-first.day == a['lag'] and k-last.day == b['lag'] and
            n-first.day+last.day == (last-first).days, 'Actual observation interval')
    return a[key]*((n-first.day)/n)+b[key]*(last.day/k)


def accounts(levels, survival):
    balances = {}
    for name, (stage, flow, lossy, adjust) in DESIGN.items():
        table = []
        for a, b in zip(levels, levels[1:]):
            days = (date.fromisoformat(b['label'])-date.fromisoformat(a['label'])).days
            q = interval(a,b,flow) if adjust else b[flow]
            require(q is not None and q>0., 'Monthly inflow')
            opening, stock_end = a[stage], b[stage]
            rate = survival**(days/30. if adjust else 1.) if lossy else 1.
            delta, loss = stock_end-opening, (1.-rate)*opening
            implied = q+opening*rate-stock_end
            require(abs(implied+delta+loss-q) < T['tonnes'], 'Stock identity')
            if name=='availability':
                require(abs(implied-b['balance'])<T['tonnes'], 'Chain check')
            lag = table[-1]['inflow'] if table else (a[flow] if not adjust else None)
            last = table[-1]['implied'] if table else None
            table.append(dict(case=name, month=b['month'], stage=stage, flow=flow,
                              gap_days=None if stage=='I' else days, rate=rate, inflow=q,
                              opening=opening, closing=stock_end, delta=delta,
                              loss_t=loss, implied=implied, ratio=implied/q, turnover=implied/opening,
                              production=q/lag-1. if lag else None, dispatch=implied/lag-1. if lag else None,
                              loss=loss/lag if lag else None, inventory=delta/lag if lag else None,
                              excess=(implied-q)/lag if lag else None,
                              change=(implied-last)/lag if lag and last is not None else None))
        balances[name] = table
    return balances


def bridge(levels, balances, prior):
    links = []
    for i,(a,b) in enumerate(zip(levels, levels[1:])):
        d = {k:b[k]-a[k] for k in ('U','D','O','T','A','I')}
        x = {k:v[i]['implied'] for k,v in balances.items()}
        require(max(abs(x['simple']-x['both']-d['D']), abs(x['both']-x['chain']-d['O']),
                    abs(x['chain_domestic']-x['chain']-b['recycle']+b['sum_gap']),
                    abs(x['chain_book']-x['chain_domestic']-b['worksheet']+b['total']),
                    abs(x['availability']-x['chain_book']-b['net']),
                    abs(x['steel_same_simple']-x['simple']+d['I']-d['U'])) < T['tonnes'],
                'Nested boundaries')
        links.append(dict(month=b['month'], **d, high=int(a['U']/a['q']>=prior), draw=int(d['U']<0),
                          prior_q=a['q'], downstream_other=d['D']+d['O'], material=b['material'],
                          chain=x['availability'], remainder=x['availability']-b['material']))
    return links


def physical(m, x, v):
    """End-of-period stock and physical flows for the common three-route economy."""
    require(m.ns==27 and m.npositive==24 and x.shape==(len(v),27) and v.shape[1]>=24,
            'Three-route layout')
    y = m.positive_anchor*np.exp(v[:, :24])
    q, c, i = y[:, 0], y[:, 2], y[:, 17]-m.qref
    due, a = x[:, 19], m.p.inventory_survival
    protected = m.e*((1.-m.late)*c+m.late*x[:, 5])/a
    previous = m.e*due/a
    opening = x[:, 18]+previous
    closing = i+protected
    fresh = (1.-m.e)*due
    available = q+a*x[:, 18]-i
    flexible = available-fresh-protected
    shipment = flexible+due
    invoice = flexible+fresh+protected
    require(min(q.min(), due.min(), flexible.min(), opening.min(), closing.min()) > 0. and
            i.min()>=-1.e-8 and owner.peak(shipment-q-a*opening+closing,
            shipment-invoice-m.e*due+protected, invoice-available) <= T['ledger'], 'Owner quantities')
    return dict(q=q, opening=opening, stock=closing, free=i, protected=protected, client=m.tau*protected,
                earmarked=(1.-m.tau)*protected, due=due, flexible=flexible, shipment=shipment,
                matured=m.e*due, fresh=fresh, invoice=invoice, loss=(1.-a)*opening)


def pair(m, x3, v3, x4, v4):
    """Use the actual date-3 parent of each date-4 node. Return two aligned dictionaries."""
    past = physical(m, x3, v3)
    earlier = {k:np.repeat(u, 8) for k,u in past.items()}
    later = physical(m, x4, v4)
    require(owner.peak(earlier['stock']-later['opening'], earlier['q']-x4[:,4],
            earlier['protected']*m.p.inventory_survival-later['matured']) <= T['ledger'], 'Inheritance')
    return earlier, later


def moments(past, now, lossy=True):
    """Pathwise, so no change of denominator by taking an expectation too early."""
    q, q0 = now['q'], past['q']
    loss = now['loss'] if lossy else np.zeros_like(q)
    # The no-loss case is an accounting comparison, not a new physical decision.
    ship = now['shipment']+(now['loss']-loss)
    last = past['shipment'] if lossy else past['shipment']+past['loss']
    out = np.column_stack((q/q0-1., ship/q0-1., loss/q0, (now['stock']-now['opening'])/q0,
                           ship/q, (ship-q)/q0, (ship-last)/q0, ship/now['opening']))
    require(owner.peak(out[:, 0]-out[:, 1]-out[:, 2]-out[:, 3], out[:, 5]-out[:, 1]+out[:, 0])
            <= T['ledger'], 'Flow-scale identity')
    return out


def decomposition(observed, predicted):
    """Signed inner products. These are accounting cross-terms, not structural shares."""
    miss = predicted-observed
    components = miss[:, :3]*np.array([1., -1., -1.])
    residual = miss[:, 3]
    require(owner.peak(components.sum(1)-residual) <= T['ledger'], 'Inconsistent scales')
    energy = residual@residual
    share = components.T@residual/energy if energy>1.e-24 else None
    if share is not None:
        require(abs(share.sum()-1.)<=T['scores'], 'Cross products')
    return dict(n=len(miss), shares=None if share is None else share.tolist(),
                rmse=np.sqrt((miss**2).mean(0)).tolist(),
                means=predicted.mean(0).tolist(), inventory_rms=owner.rms(observed[:, 3]),
                ratio_mean=float(observed[:, 4].mean()), ratio_above=int((predicted[:, 4]>1.).sum()),
                direction=int((predicted[:, 3]*observed[:, 3]>0.).sum()),
                shipment_change_direction=int((predicted[:, 6]*observed[:, 6]>0.).sum()))



def groups(links):
    draw = np.array([bool(r['draw']) for r in links])
    high = np.array([bool(r['high']) for r in links])
    sequences = [list(g) for k,g in groupby(range(len(links)), key=lambda j:draw[j]) if k]
    longest = max(sequences, key=len, default=[])
    repeated = [t for part in sequences if len(part)>=2 for t in part]
    spells = [[links[part[0]]['month'], links[part[-1]]['month'], len(part)] for part in sequences]
    return dict(all=np.ones(len(links), bool), draw=draw, build=~draw, high=high, high_draw=draw&high,
                repeated=np.isin(np.arange(len(links)), repeated),
                longest=np.isin(np.arange(len(links)), longest)), spells


def scan(links, books):
    selection, spells = groups(links)
    flags = {}
    for name, use in selection.items():
        n = int(use.sum())
        stats = dict(n=n)
        # Seven drawdowns and six repeated ones differ by just one link.
        # Suppress arithmetic complements of that link in the portable results.
        if n>=2:
            U,D,O,A,I,material,chain = [np.array([r[k] for r in links])[use] for k in
                                       ('U','D','O','A','I','material','chain')]
            withdrawn = -U.sum()
            changes = {k:float(np.mean([links[t][k]/links[t]['prior_q'] for t in np.flatnonzero(use)]))
                       for k in ('U','D','O','A','I')}
            stats.update(changes=changes, down_gain=int((D>0).sum()), other_gain=int((O>0).sum()),
                         outside_gain=int((D+O>0).sum()), chain_decline=int((A<0).sum()),
                         steel_decline=int((I<0).sum()), steel_same=int((I*U>0).sum()),
                         offset=float((D+O).sum()/withdrawn) if (U<0).all() else None,
                         material_above=int((material>chain).sum()),
                         material_over_chain=float(material.sum()/chain.sum()) if chain.sum() else None)
            flows = {}
            for k,r in books.items():
                a = [r[i] for i in np.flatnonzero(use)]
                ratio = np.array([q['ratio'] for q in a])
                growth = [p for p in a if p['change'] is not None]
                flows[k] = dict(above=int((ratio>1.).sum()), nonpositive=int((ratio<=0.).sum()),
                                growth_n=len(growth), growth_count=sum(p['change']>0 for p in growth),
                                q_higher=sum(p['production']>0 for p in growth),
                                mean_dX=float(np.mean([p['change'] for p in growth])) if len(growth)>1 else None,
                                mean_dQ=float(np.mean([p['production'] for p in growth])) if len(growth)>1 else None,
                                average=float(ratio.mean()), rms=owner.rms(ratio-1.),
                                pooled=float(sum(p['implied'] for p in a)/sum(p['inflow'] for p in a)),
                                turnover=float(np.mean([p['turnover'] for p in a])))
            if name in ('draw','build'):
                del stats['changes'], stats['material_over_chain']
                flows = {k:{field:rec[field] for field in ('above','nonpositive','growth_n',
                         'growth_count','q_higher')} for k,rec in flows.items()}
            stats['flows'] = flows
        flags[name] = stats
    return dict(spells=spells, groups=flags)


def load_tree(live, m, case, trial):
    path = owner.archive(live, case)/'solution.npz'
    require(trial['passed'] and trial['solution']==digest(path), 'Original accepted archive')
    with np.load(path, allow_pickle=False) as a:
        first, last = pair(m, a['x3'], a['v3'], a['x4'], a['v4'])
        x = [a[f'x{j}'] for j in range(5)]
    seq = np.stack([np.repeat(x[j+1][:, :2], 8**(3-j), axis=0)-
                    np.repeat(x[j][:, :2], 8**(4-j), axis=0)*m.p.shock_persistence[:2]
                    for j in range(4)], axis=1)
    require(seq.shape==(4096,4,2), 'Full support')
    return first, last, seq


def flatten(stats):
    return dict(**{k:v for k,v in stats.items() if k not in ['means','shares','rmse']},
                **{'share_'+k:u for k,u in zip(KEYS[:3], stats['shares'] or [None]*3, strict=True)},
                **{'mean_'+k:u for k,u in zip(KEYS, stats['means'], strict=True)},
                **{'error_'+k:u for k,u in zip(KEYS, stats['rmse'], strict=True)})


def distribution(table):
    items = {}
    require(table, 'Missing group')
    names = [k for k in table[0] if k in {'n','direction','ratio_above','inventory_rms','ratio_mean',
             'shipment_change_direction'} or k.startswith(('share_','mean_','error_'))]
    for name in names:
        if table[0].get('group') in ('draw', 'build') and name=='ratio_mean':
            continue
        data = [r[name] for r in table if r[name] is not None]
        if data:
            items[name] = [float(min(data)), float(np.median(data)), float(max(data))]
    return dict(n=len(table), intervals=items)


def run(study, label, dest):
    private_directory(dest)
    live = study/'实据校核_20261225'
    m = owner.emp_supply.Local(0).core
    panel, levels, threshold = inputs(study, label)
    expected = read(owner.OUT)
    check_hashes(expected, owner.FILES)
    dated = rows(live/('归属'+label+'2')/'months.csv', expected['local_sha256']['months.csv'])
    archive = old.validate(read(old.OUT))
    related = read(live/('实绩代入'+label)/'audit.json')
    require(archive==related, 'Weight records')
    survival = m.p.inventory_survival
    books = accounts(levels, survival)
    links = bridge(levels, books, threshold)
    limited = {k:v[2:] for k,v in books.items()}
    selected, _ = groups(links[2:])
    obs = {k:np.array([[r[col] for col in KEYS] for r in limited[k]], dtype=float) for k in MODEL}
    require(all(x.shape==(14,8) and np.isfinite(x).all() for x in obs.values()), 'Paired months')
    demand = old.news.filtered()
    cost = read(old.tree.sc.cost.OUT)['settings']['composite']['sigma']
    scores, sensitivity, calendar = [], [], []
    bridge_error = loss_error = 0.
    for case, trial in zip(old.TRIALS, archive['trials'], strict=True):
        pre, now, paths = load_tree(live, m, case, trial)
        columns = {b:moments(pre, now, b) for b in (True,False)}
        values = {k:trial[k] for k in ('profile','mode','term')}
        compare = [r for r in dated if all(r[k]==v for k,v in values.items())]
        require([r['month'] for r in compare]==owner.END, 'Month correspondence')
        for source, lag in product(old.P['proxies'], old.P['memory']):
            d,c = old.deviations(paths, old.windows(panel, source), (demand[source],cost), lag)
            for width in old.P['width']:
                primary = (source,lag,width)==owner.PRIMARY[:3]
                for role in (old.P['roles'] if primary else ['both']):
                    w = old.kernel(d, c, role, width)
                    estimate = w@columns[True]
                    if role=='both':
                        sensitivity.append(dict(**values, proxy=source, memory=lag, width=width,
                                            **flatten(decomposition(obs['primary'],estimate))))
                    if not primary:
                        continue
                    preds = {True:estimate, False:w@columns[False]}
                    for name in MODEL:
                        is_loss = DESIGN[name][2]
                        for group, mask in selected.items():
                            if int(mask.sum())<2:
                                continue
                            metrics = decomposition(obs[name][mask], preds[is_loss][mask])
                            scores.append(dict(**values, role=role, comparison=name, group=group, **flatten(metrics)))
                    if role!='both':
                        continue
                    reference = np.array([[float(z['lag_U']), float(z['lag_I'])+float(z['lag_H']),
                                           float(z['now_U']), float(z['now_I'])+float(z['now_H'])]
                                          for z in compare])
                    bridge_error = max(bridge_error, owner.peak(reference-np.column_stack(
                        [obs['primary'][:,3], estimate[:,3], obs['primary'][:,3]/(1.+obs['primary'][:,0]),
                         w@((now['stock']-now['opening'])/now['q'])])))
                    q = w@now['q']
                    dispatch = w@now['shipment']
                    due, flex, secured, ahead = (w@now[k] for k in ['due','flexible','protected','matured'])
                    billed = w@now['invoice']
                    loss_error = max(loss_error, owner.peak(dispatch-due-flex, dispatch-billed-ahead+secured,
                                      q-dispatch-w@now['loss']-w@(now['stock']-now['opening'])))
                    for j, month in enumerate(owner.END):
                        calendar.append(dict(**values, month=month, q=q[j], due=due[j], flexible=flex[j],
                            physical=dispatch[j], invoice=billed[j], reserve=secured[j], matured=ahead[j],
                            pooled=dispatch[j]/q[j], due_share=due[j]/dispatch[j],
                            **{'level_'+k:estimate[j,l] for l,k in enumerate(KEYS)},
                            **{'simple_'+k:preds[False][j,l] for l,k in enumerate(KEYS)}))
    require(len(calendar)==168 and len(sensitivity)==288 and
            max(loss_error,bridge_error)<=T['ledger'], 'Scope and receipt closure')
    core = {name:{g:distribution([r for r in scores if r['role']=='both' and
                            r['comparison']==name and r['group']==g]) for g,mask in selected.items()
                            if int(mask.sum())>=2} for name in MODEL}
    role = {k:distribution([r for r in scores if r['role']==k and r['comparison']=='primary'
                            and r['group']=='all']) for k in old.P['roles']}
    model = {}
    for g,mask in selected.items():
        if int(mask.sum())>=2:
            values = np.array([[r['level_ratio']-r['pooled'], r['due_share'],
                              (r['physical']-r['invoice'])/r['q']] for r in calendar]).reshape(12,14,3)
            means = values[:, mask].mean(1)
            model[g] = dict(ratio_gap=owner.peak(values[:, mask, 0]),
                            due=[float(means[:,1].min()), float(means[:,1].max())],
                            billed_gap=[float(means[:,2].min()), float(means[:,2].max())])
    audit = dict(plan=P, sha256_lf=fingerprints(FILES), survival=survival, prior=threshold,
                 period=scan(links,books), paired=scan(links[2:],limited), comparisons=core, roles=role,
                 alternative=distribution(sensitivity), decomposition=model,
                 lags=sorted(set(r['gap_days'] for r in books['primary'])),
                 editions=sum(z['worksheet']!=z['total'] for z in levels),
                 precision=sum(z['sum_gap']!=0 for z in levels), original_error=bridge_error,
                 receipts_error=loss_error, score_rows=len(scores))
    return finish(dest, audit, {'levels.csv':levels, 'boundaries.csv':[r for b in books.values() for r in b],
                            'links.csv':links, 'predictions.csv':calendar, 'scores.csv':scores,
                            'weights.csv':sensitivity})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--label', choices=('A','B'), default='A')
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--public', action='store_true')
    arguments = vars(p.parse_args())
    save = arguments.pop('public')
    answer = run(**arguments)
    if save:
        write_json(OUT, answer)
    print(answer['paired']['spells'], answer['receipts_error'], answer['score_rows'])
