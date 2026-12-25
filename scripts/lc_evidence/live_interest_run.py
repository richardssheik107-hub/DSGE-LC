"""#377. Reconstruct one-sided LC quantity comparisons from archived inputs. No solver calls."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import (live_interest as li, live_interest_data as extra, live_curve_data as curve,
               live_continuation as tree, live_scale_score as score, position_bars as hf)
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

ev = curve.src.ev
sc = score.sc
P = li.P
TREE = li.DOC.with_name('lc_evidence_live_interest_tree_20261225.json')
PLAN = read(TREE)
ROUTES = VERIFY/'lc_evidence_emp_routes_20261225.json'
BARS = VERIFY/'lc_evidence_position_bars_20261223.json'
CFA = VERIFY/'lc_evidence_position_capacity_20261223.json'
FILES = list(dict.fromkeys([*li.FILES, li.REG, TREE, ROUTES, BARS, CFA, hf.RULES, *tree.FILES, *score.FILES,
                            score.OUT, *curve.FILES, curve.OUT, Path(hf.__file__).resolve(),
                            Path(extra.__file__).resolve(), Path(__file__).resolve()]))
DATES = li.START+months(*P['windows']['all26'])
LOTS = ['near', 'strip']
WINDOWS = {k: months(*v) for k, v in P['windows'].items()}


def checked(folder):
    registry = read(li.REG)
    require(registry == read(folder/'manifest.json') and registry.keys() == extra.URLS.keys(), 'Manifest')
    for key, u in extra.URLS.items():
        z = registry[key]
        require(z['ok'] and z['status'] == 200 and z['url'] == u and
                z['sha256'] == digest(folder/key) and z['nbytes'] == (folder/key).stat().st_size,
                'Private supplemental file '+key)


def lots(x):
    value = float(x)
    require(value >= 0 and value.is_integer(), 'Negative or fractional lot count')
    return int(value)


def cfa(study, folder):
    from openpyxl import load_workbook
    index = read(CFA)['qa']['sources']
    out = {}
    for edition in ['202312', '202412', '202512', '202606', '202607']:
        n = edition+'.xlsx'
        book = folder/n
        if n in index:
            book = study/'夜间推进_20261223/持仓口径'/n
            require(index[n]['sha256'] == digest(book), 'Original CFA')
        wb = load_workbook(book, read_only=True, data_only=True)
        try:
            jan = 8 if edition == '202312' else 1
            for j in range(jan, int(edition[-2:])+1):
                records = list(wb[f'{j}月'].values)
                h = [re.sub(r'[()（）\s]', '', str(records[2][k])) for k in (1, 22, 24)]
                require(h == ['品种名称', '本月月末持仓量手', '上月月末持仓量手'], 'CFA headings')
                [r] = [row for row in records if row[1] == '碳酸锂期货']
                t = edition[:4]+f'-{j:02}'
                v = (lots(r[22]), lots(r[24]))
                require(out.setdefault(t, v) == v, 'CFA edition change '+t)
        finally:
            wb.close()
    return out


def histories(study, run, folder):
    checked(folder)
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    paths, urls = ev.archives(run/'后段核对来源A')
    _, data, _ = ev.market(home, paths, urls)
    # #361 calendar is immutable. Additional contracts cannot create trading dates.
    calendar = sorted(set.union(*(set(data[k]) for k in ev.OLD+ev.ADDED)))
    for code in extra.CODES:
        data[code] = ev.bars(folder/(code+'.txt'), code, extra.URLS[code+'.txt'])
    require(set(data) == {curve.name(t, 0) for t in months('2024-01', '2027-06')}, '42 futures')
    def sessions(t):
        return [d for d in calendar if d[:7] == t]
    contract = {}
    for code, db in data.items():
        require(re.fullmatch('LC[0-9]{4}', code), 'LC future only')
        month = '20'+code[2:4]+'-'+code[4:]
        start = '2023-07-21' if code <= 'LC2407' else sessions(curve.src.shift(month, -12))[10]
        stop = sessions(month)[9] if month <= DATES[-1] else None
        require(min(db) >= start and (not stop or max(db) <= stop), 'Outside listing calendar')
        require(all(d in calendar for d in db if d[:7] <= DATES[-1]), 'Trading date')
        contract[code] = dict(contract=code, month=month, expected_start=start, first_bar=min(db),
                              checked_expiry=stop, last_bar=max(db), late_start=min(db) > start,
                              early_end=bool(stop and max(db) < stop))
    return data, contract, sessions


def leg(code, day, data, contract):
    listed = code in contract and contract[code]['expected_start'] <= day
    if not listed:
        return dict(contract=code, listed=False, state='not_listed', oi=None, volume=None)
    stop = contract[code]['checked_expiry']
    require(not stop or day <= stop, 'Expired code')
    z = data[code].get(day)
    if z is None:
        return dict(contract=code, listed=True, state='absent', oi=None, volume=None)
    return dict(contract=code, listed=True, state='seen', oi=lots(z['p']), volume=lots(z['v']))


def board(t, day, data, contract, end=False):
    n = 12 if end else 11
    cols = []
    for k in range(n+1):
        c = curve.name(t, k)
        if not (end and k == 0):
            cols.append(dict(month=t, date=day, lead=k, **leg(c, day, data, contract)))
    require({k for k in data if day in data[k]} == {z['contract'] for z in cols if z['oi'] is not None},
            'Unexpected daily contract on '+day)
    return cols


def source(folder, result, key):
    return rows(folder/key, read(result)['local_sha256'][key])


def observe(study, run, live, folder):
    data, contract, sessions = histories(study, run, folder)
    raw = mapped(source(run/'工艺A', ROUTES, 'routes.csv'), 'month')
    later = mapped(source(run/'市场A', ev.PRIOR, 'monthly.csv'), 'month')
    strips = mapped([r for r in source(live/'曲线B', curve.OUT, 'strip.csv') if r['rank'] == '10'], 'month')
    high = source(study/'夜间推进_20261223/持仓交叉B', BARS, 'window.csv')
    tick = {(r['month'], int(r['lead'])): r for r in high if r['session'] == '10' and int(r['lead']) > 0}
    rules = hf.rules(study)
    require(rules == read(BARS)['rules'] and P['unit_t_per_lot'] == 1, 'Contract units')
    monthly = cfa(study, folder)
    panel, legs, ends = {}, [], []
    matched = 0
    for t in DATES:
        calendar = sessions(t)
        day = calendar[9]
        r = raw[t]
        v = [float(r[k+'_t']) for k in ['sc', 'mica', 'salt', 'recycle']]
        q, total = sum(v[:3]), sum(v)
        require(min(v) > 0 and q == float(r['primary_t']) and total == float(r['total_t']), 'Tonnes')
        cols = board(t, day, data, contract)
        legs.extend(cols)
        if t in WINDOWS['all26']:
            m, s = later[t], strips[t]
            require(m['day'] == s['day'] == day and m['contract'] == cols[1]['contract'] and
                    q == float(m['q']) and v == [float(m[k]) for k in ['sc', 'mica', 'salt', 'recycle']],
                    'Monthly anchor')
            for y in cols[:5]:
                k = str(y['lead'])
                require(s['code'+k] == y['contract'] and
                        (lots(s['interest'+k]) if s['interest'+k] else None) == y['oi'], 'Prior strip')
        if t in WINDOWS['prior15']:
            for k, y in enumerate(cols[1:], 1):
                z = tick[t, k]
                require(z['contract'] == y['contract'] and z['date'] == day and z['matched'] == 'True'
                        and lots(z['tick_total']) == lots(z['bar_total']) == lots(z['oi']) == y['oi'],
                        'Tick and five-minute replication')
                matched += 1
        hold = li.combine([z['oi'] for z in cols[1:]], [z['listed'] for z in cols[1:]])
        panel[t] = dict(month=t, day=day, primary=q, including_recycled=total, **hold)
        other = board(t, calendar[-1], data, contract, True)
        gaps = [z['contract'] for z in other if z['state'] == 'absent']
        whole = None if gaps else sum(z['oi'] for z in other if z['listed'])
        a, b = monthly[t][0], monthly[curve.src.shift(t, 1)][1]
        ends.append(dict(month=t, day=calendar[-1], missing=' '.join(gaps), oi=whole, cfa=a, next_cfa=b,
                         matches=whole == a if whole is not None else None,
                         next_matches=whole == b if whole is not None else None))
    require(matched == len(tick) == 165, 'Overlapping contracts')
    eligible = [r for r in legs if r['lead'] > 0 and r['oi'] is not None]
    qa = dict(books=len(data), units=rules, late_first=[c for c, r in contract.items() if r['late_start']],
              early_final=[c for c, r in contract.items() if r['early_end']], tick=matched,
              observed=len(eligible), odd=sum(x['oi'] % 2 for x in eligible),
              zero=sum(x['oi'] == 0 for x in eligible), no_trade=sum(x['volume'] == 0 for x in eligible),
              holes=[[x['month'], x['contract']] for x in legs if x['lead'] and x['state'] == 'absent'],
              delivery_zero=sum(x['lead'] == 0 and x['oi'] == 0 for x in legs),
              delivery_absent=[x['month'] for x in legs if x['lead'] == 0 and x['state'] == 'absent'],
              end_holes=[x['month'] for x in ends if x['missing']],
              cfa_mismatch=[x['month'] for x in ends if x['matches'] is False],
              cfa_next_mismatch=[x['month'] for x in ends if x['next_matches'] is False])
    return panel, qa, {'market.csv': panel.values(), 'legs.csv': legs, 'expiries.csv': contract.values(),
                       'cfa.csv': ends}


def anchors(run, live):
    version = fingerprints(sc.FILES)
    review = score.verify(read(score.OUT))
    config = sc.settings(run)
    prior = read(score.ST.OUT)
    entries = []
    for i, case in enumerate(sc.CASES):
        r, z = score.paired(live/'双标尺A', live/'双标尺B', i, version)
        require(r['ok'] and review['cases'][i]['artifact'] == r['artifact'], 'Paired #370')
        h = z['h']
        m = sc.model(case, config)
        x = sc.s.center(m, h)[None]
        a = m.recover(x, m.positive_anchor[None], h[None])
        q = float(a['q'][0])
        require(abs(q-m.c0.q) < 1.e-12 and
                abs(sum(a['q_'+k][0] for k in ('sc', 'mica', 'salt'))-q) < 1.e-12,
                'Same-month production includes toll only once')
        nxt = m.successors(x, a)[0]
        require(np.max(np.abs(nxt[:, m.hslice]-h[:2])) < 1.e-12 and
                np.max(np.abs(nxt[:, m.findex]-a['forward'][0])) < 1.e-12, 'Next period inherits h')
        need = li.ratio(h, q)
        baseline = case[-2:] == ('original', 'original')
        if baseline:
            if case[1] == 'none':
                path, tag = run/'局部B'/f'p{case[0]:02}.npz', 'base'+str(case[0])
            else:
                n = next(t['chosen'] for t in prior['ranking'] if (t['index'], t['scale']) == case[:2])
                path, tag = live/'备货A'/str(PARENT.index(case[0]))/f'b{n:02}.npz', str(n)
            require(digest(path) == prior['scenarios'][tag]['artifact'], 'Baseline archive')
            with np.load(path, allow_pickle=False) as parent:
                require(np.max(np.abs(h-parent['h'])) < 1.e-10, 'Baseline portfolio')
        entries.append(dict(case=i, baseline=baseline, need=need, net=(h/q).tolist()))
    return entries


PARENT = sc.P['controls']


def dynamic(run, live):
    pieces, paths = [], []
    audit_sha = fingerprints(tree.FILES)
    for closure in PLAN['conditions']:
        case = PLAN['case']
        t = tree.Continuation(run, live/'双标尺A', 5, case, closure)
        direct = live/'上限树A'/f'c{case:03}'/closure
        for depth in PLAN['depth']:
            f = direct/f'd{depth}'
            meta, x, v = tree.root.load(t, f, depth, full=True)
            ok = meta['solved']
            valid = ok and all(r['bad'] == 0 for r in tree.accounts(t, x, v))
            row = dict(engine=372, depth=depth, closure=closure, solved=ok, eligible=valid,
                       digest=digest(f/'audit.json'), levels=[])
            if valid:
                row['levels'] = tree_positions(t, x, v, 372, depth, paths)
            pieces.append(row)
        attempts = sorted((live/'延续树A'/f'c{case:03}'/closure/'d4').glob('t*/audit.json'))
        require(attempts, 'Missing continuation record')
        success, trial = [], []
        for i, p in enumerate(attempts):
            info = read(p)
            require(info['policy'] == t.artifact and info['sha256_lf'] == audit_sha and
                    (info['case'], info['depth'], info['closure'], info['attempt']) == (case, 4, closure, i),
                    'Continuation witness')
            require(info['target_passed'] == (info['lam'] == 1 and info['accounts_ok'] and info['nominal']),
                    'Full-scale condition')
            if 'artifact' in info:
                require(digest(p.with_name('solution.npz')) == info['artifact'], 'Continuation hash')
            trial.append(dict(loading=info['lam'], nominal=info['nominal'], budget=info['accounts_ok'],
                              digest=digest(p)))
            if info['target_passed']:
                success.append(p)
        require(len(success) <= 1, 'Multiple terminal witnesses')
        row = dict(engine=373, depth=4, closure=closure, eligible=bool(success), attempts=trial, levels=[])
        if success:
            with np.load(success[0].with_name('solution.npz'), allow_pickle=False) as z:
                x, v = [[z[k+str(j)] for j in range(5)] for k in ('x', 'v')]
            require(all(not r['bad'] for r in tree.accounts(t, x, v)), 'Full-scale bookkeeping')
            row['levels'] = tree_positions(t, x, v, 373, 4, paths)
        pieces.append(row)
    return pieces, paths


def tree_positions(t, x, v, engine, depth, paths):
    levels = []
    for i in range(depth):  # no terminal continuation treated as a new traded claim
        a = t.allocation(x[i], v[i])
        z = li.ratio(a['h'], a['q'])
        nxt = x[i+1].reshape(len(z), 8, -1)
        require(len(z) == 8**i and
                np.max(abs(nxt[:, :, t.m.hslice]-a['h'][:, None, :2])) < 1.e-10 and
                np.max(abs(nxt[:, :, t.m.findex]-a['forward'][:, None])) < 1.e-10, 'Node and mark')
        levels.append(dict(date=i, n=len(z), min=float(z.min()), median=float(np.median(z)),
                           max=float(z.max())))
        paths.extend(dict(engine=engine, closure=t.closure, depth=depth, date=i, node=j,
                          q=a['q'][j], h_I=a['h'][j, 0], h_D=a['h'][j, 1], h_F=a['h'][j, 2], ratio=w)
                     for j, w in enumerate(z))
    return levels


def summary(panel, entries):
    comparison, cases = [], []
    for name, dates in WINDOWS.items():
        for field in LOTS:
            for unit in P['denominators']:
                xi = li.describe(panel, dates, field, unit)
                ratio = [panel[t][field]/panel[t][unit] for t in dates if t not in xi['missing']]
                need = np.asarray([r['need'] for r in entries])
                fit = (need[:, None] <= np.asarray(ratio)[None, :]).sum(1)
                cases.extend(dict(window=name, measure=field, unit=unit, case=i, n=len(ratio),
                                  fits=int(y), need=need[i]) for i, y in enumerate(fit))
                comparison.append(dict(window=name, measure=field, unit=unit, **xi,
                                       some=int(sum(fit > 0)), every_observed=int(sum(fit == len(ratio))),
                                       parent=int(fit[P['parent']]), focus=int(fit[P['selection']])))
    return comparison, cases


def check(result):
    check_hashes(result, FILES)
    require(result['early'] == li.prior() and result['plan'] == P and result['paired'] == 160 and
            result['tree_plan'] == PLAN and [r['case'] for r in result['models']] == list(range(160)),
            'Prewindow and policy list')
    for r in result['models']:
        require(abs(li.ratio(r['net'], 1.)-r['need']) < 1.e-12, 'Normalized position')
    for row in result['windows']:
        require(row['n']+len(row['missing']) == row['available'] == len(WINDOWS[row['window']]) and
                row['min'] <= row['median'] <= row['max'] and
                0 <= row['parent'] <= row['n'] and 0 <= row['focus'] <= row['n'] and
                0 <= row['every_observed'] <= row['some'] <= 160, 'Windows')
        a = [z['need'] for z in result['models']]
        require(sum(v <= row['max'] for v in a) == row['some'] and
                sum(v <= row['min'] for v in a) == row['every_observed'], 'Size ordering')
    require(len(result['windows']) == 16 and sum(r['baseline'] for r in result['models']) == 16,
            'Completeness')
    for r in result['trees']:
        require(len(r['levels']) == (r['depth'] if r['eligible'] else 0), 'No failed or leaf node')
    return result


def run_all(study, source_dir, out):
    dest = private_directory(out)
    run, live = study/'真实校准_20261225', study/'实据校核_20261225'
    panel, qa, tables = observe(study, run, live, source_dir)
    early = li.before(panel)
    models = anchors(run, live)
    windows, cases = summary(panel, models)
    trees, paths = dynamic(run, live)
    tables.update({'checks.csv': cases, 'nodes.csv': paths})
    cert = dict(plan=P, tree_plan=PLAN, early=early, qa=qa, models=models, windows=windows,
                paired=len(models), trees=trees, sha256_lf=fingerprints(FILES))
    return check(finish(dest, cert, tables))


def main():
    parser = argparse.ArgumentParser()
    for key in ['study', 'source', 'out']:
        parser.add_argument('--'+key, type=Path)
    parser.add_argument('--publish', action='store_true')
    arg = parser.parse_args()
    if not any(vars(arg).values()):
        v = check(read(li.OUT))
    else:
        require(arg.study and arg.source and arg.out, 'Local inputs')
        v = run_all(arg.study, arg.source, arg.out)
        if arg.publish:
            write_json(li.OUT, v)
        elif li.OUT.exists():
            require(v == read(li.OUT), 'Independent score')
    print(v['qa']['observed'], v['paired'], v['models'][16]['need'],
          [(r['engine'], r['closure'], r['depth']) for r in v['trees'] if r['eligible']])


if __name__ == '__main__':
    main()
