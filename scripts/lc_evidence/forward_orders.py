"""Dated SMM materials outlooks and realized misses versus future lithium carbonate outcomes."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import order_language as language, schedule_clock as sc
from .record import (HERE, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     mapped, measurement, private_directory, read, require, rows, write_json)


SPEC = HERE / 'forward_orders_scope.json'
PLAN = read(SPEC)
OUT = VERIFY / 'lc_evidence_forward_orders_20261220.json'
FILES = list(dict.fromkeys([SPEC, Path(__file__).resolve(), doc('measurement'), *language.FILES, language.OUT]))
SIGNALS = {'plan': (['lfp_previous'], 'lfp_plan'),
           'surprise': (['prior_plan'], 'miss'),
           'joint': (['lfp_previous', 'prior_plan'], 'lfp_plan'),
           'published': ([], 'lfp_previous')}
BASE = [*sc.PLAN['features'], 'lc_plan', 'spot', 'ore']
MODES = ('expanding', 'rolling', 'locked', 'delayed', 'small', 'large', 'original', 'summer')
MAIN = ('now', 'next', 'spot5', 'spot10')


def extra_projection(text, month):
    # Two explicit material forecasts outside the contiguous 44c analysis.
    patterns = {
        '2024-11': ('11月的预期', r'较10月磷酸铁锂产量继续环增(\d+(?:\.\d+)?)%', 1),
        '2025-01': ('预计明年1月', r'磷酸铁锂产量环比下降幅度较为明显，预计下降约(\d+(?:\.\d+)?)%', -1),
    }
    marker, pattern, sign = patterns[month]
    require(text.count(marker) == 1, 'Unique outlook')
    values = re.findall(pattern, text.partition(marker)[2])
    require(len(values) == 1, 'Only a numeric growth rate of material output')
    return sign * float(values[0])


def sources(base):
    from bs4 import BeautifulSoup
    sc.validate(read(sc.OUT))
    language.validate(read(language.OUT))
    lab = base / '生产决策_20261220'
    home = base / '第一阶段_产业依据与方程检验/研究复核'
    surveys, targets, common = sc.origins(base, lab)
    surveys = mapped(surveys['smm'], 'month')
    # Independently reparse the early record and dates before adding the two later plans.
    raw = sc.smm.archive(base, lab / '产量预期/原件')
    for r in raw:
        if r['low'] is not None:
            s = surveys[r['month']]
            require((s['issue'], s['low'], s['high'], s['lfp_plan'], s['sha']) ==
                    (r['reported'], r['low'], r['high'], r['lfp_pct'], r['sha256']), 'Survey vintage')
    name = '产量版本.csv'
    meta = mapped(rows(home / '第一阶段交付_20261217' / name,
                       read(sc.smm.PHASE1)['local_sha256'][name]), 'month')
    for m, ref in PLAN['extended'].items():
        v, s = meta[sc.lag_month(m)], surveys[m]
        path = home / '来源原件' / (v['source_key'] + '.html')
        require(digest(path) == s['sha'] == ref['sha256'] and s['issue'] == ref['published']
                and v['source_url'] == ref['url'] and s['lfp_plan'] is None, 'Later forecast')
        soup = BeautifulSoup(path.read_bytes(), 'lxml', from_encoding='utf8')
        p = [a.get_text(strip=True) for a in soup.find_all('p')]
        start = p.index('磷酸铁锂') + 1
        s['lfp_plan'] = extra_projection(''.join(p[start:start + (3 if m == '2025-01' else 1)]), m)
    spot = [(t['date'], float(t['P'])) for t in measurement(home, 'daily_local.csv', '计算结果') if t['P']]
    require(all(v > 0 for _, v in spot) and [t for t, _ in spot] == sorted({t for t, _ in spot}),
            'Daily quote calendar')
    return surveys, {k: mapped(targets[k], 'month') for k in ('lc', 'lfp', 'local', 'original')}, common, spot


def material_info(surveys, history, m):
    prior = sc.lag_month(m)
    first = history.get(prior)
    prior_report = surveys.get(prior)
    forecast = prior_report['lfp_plan'] if prior_report else None
    issue = surveys[m]['issue']
    if first:
        require(first['month'] == prior and first['release'] == issue and
                first['sha'] == surveys[m]['sha'], 'LFP same issue')
    if forecast is not None:
        require(prior_report['issue'][:10] < issue[:10], 'Previous LFP plan')
    return dict(lfp_plan=surveys[m]['lfp_plan'], lfp_previous=first['value'] if first else None,
                prior_plan=forecast, prior_issue=prior_report['issue'] if forecast is not None else '',
                miss=first['value'] - forecast if first and forecast is not None else None)


def panel(surveys, targets, common, spot):
    records = []
    for m, r in surveys.items():
        issue = r['issue']
        prior = sc.lag_month(m)
        lag = targets['lc'][prior]
        require(lag['value'] == r['previous'] and lag['release'] == issue and
                lag['sha'] == r['sha'] and issue[:7] <= m, 'Issue date')
        info = material_info(surveys, targets['lfp'], m)
        early = sc.quote_features(common, issue, sc.PLAN['quote_delay'])
        d = dict(month=m, issue=issue, sha=r['sha'], previous=lag['value'],
                 lc_plan=.5 * (r['low'] + r['high']), **info, **sc.quote_features(common, issue),
                 early_end=early['quote_end'], spot_old=early['spot'], ore_old=early['ore'])
        require(d['early_end'] < d['quote_end'] < issue[:10], 'Quotes strictly before issue')
        for target in PLAN['targets']:
            t = language.advance(m) if target == 'next' else m
            require(target != 'next' or issue[:7] < t, 'Full future month')
            if target.startswith('spot'):
                n = int(target[4:])
                y, dates = language.endpoints(spot, issue, n)[1]
                require(y is not None, 'Complete post-release quotes')
                start, release = dates.split('|')
                require(issue[:10] < start < release, 'No quote from the issue day')
                complete = True
            else:
                obs = targets['lfp' if target == 'lfp' else 'lc'].get(t)
                if not obs:
                    require(target == 'lfp' and t == '2024-08', 'Only missing LFP initial release')
                    continue
                y, release, start = obs['value'], obs['release'], ''
                complete = release[:10] > sc.stamp(t)
            require(issue[:10] < release[:10], 'Not yet available')
            winter = any(q[5:7] in PLAN['winter'] for q in (prior, m, issue, t))
            records.append(dict(**d, target=target, target_month=t, start=start, release=release,
                                complete=complete, winter=winter, y=y, **sc.calendar_features(t)))
    return records


def available(data, signal, target, mode):
    controls, variable = SIGNALS[signal]
    result = []
    for r in data:
        if r['target'] != target or any(r[k] is None for k in controls + [variable]):
            continue
        if mode == 'summer' and r['winter']:
            continue
        if mode == 'original':
            uses = []
            if signal in ('plan', 'joint'):
                uses.append(r['month'])
            if signal in ('joint', 'surprise'):
                uses.append(sc.lag_month(r['month']))
            if any(q in PLAN['extended'] for q in uses):
                continue
        result.append(r)
    require([r['issue'] for r in result] == sorted({r['issue'] for r in result}), 'Unique dates')
    return result


def fit(train, test, fields, penalty):
    """Ridge via centered normal equations and an independent augmented least squares solution."""
    x = np.array([[r[k] for k in fields] for r in train], float)
    w = np.array([test[k] for k in fields], float)
    offset = 'lc_plan' if test['target'] == 'now' else None
    y = np.array([r['y'] - (r[offset] if offset else 0.) for r in train], float)
    avg, sd = x.mean(0), x.std(0)
    mask = sd > 1e-12
    z = ((x - avg)[:, mask] / sd[mask])
    p = (w - avg)[mask] / sd[mask]
    k = penalty * len(train)
    require(k > 0 and all(np.isfinite(v).all() for v in (x, w, y)), 'Fit inputs')
    beta = np.linalg.solve(z.T @ z + k * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    answer = float(y.mean() + p @ beta)
    mat = np.column_stack((np.ones(len(train)), z))
    reg = np.diag([0.] + [k ** .5] * z.shape[1])
    second = np.linalg.lstsq(np.vstack((mat, reg)), np.r_[y, np.zeros(reg.shape[0])], rcond=None)[0]
    delta = abs(answer - float(np.r_[1., p] @ second))
    require(delta < 1e-9, 'Independent fit')
    return answer + (test[offset] if offset else 0.), delta


def forecast(data, signal, target, mode='expanding', extras=()):
    sample = available(data, signal, target, mode)
    def past(at):
        return [r for r in sample if r['release'][:10] < at[:10]]
    tests = [r for r in sample if len(past(r['issue'])) >= PLAN['minimum']]
    if mode == 'locked':
        tests = tests[-PLAN['tail']:]
    penalty = dict(small=.25, large=4.).get(mode, PLAN['penalty'])
    fields, variable = SIGNALS[signal]
    base = BASE + fields + list(extras)
    if mode == 'delayed':
        base = [k + '_old' if k in ('spot', 'ore') else k for k in base]
    out = []
    for r in tests:
        cutoff = tests[0]['issue'] if mode == 'locked' else r['issue']
        train = past(cutoff)
        if mode == 'rolling':
            train = train[-PLAN['minimum']:]
        require(len(train) >= PLAN['minimum'] and all(t['issue'] < t['release'] and
                t['release'][:10] < cutoff[:10] and t['month'] < r['month'] for t in train), 'Training')
        naive = (r['lc_plan'] if target == 'now' else r['lfp_plan'] if target == 'lfp' and
                 signal in ('plan', 'joint') else 0.)
        ref, a = fit(train, r, base, penalty)
        aug, b = fit(train, r, base + [variable], penalty)
        alt, c = fit(train, r, base + ['lfp_previous'], penalty) if signal == 'surprise' else (None, 0.)
        out.append(dict(signal=signal, target=target, mode=mode, month=r['month'], issue=r['issue'],
                        cutoff=cutoff, trained=len(train), training='|'.join(x['month'] for x in train),
                        last=max(t['release'] for t in train), release=r['release'],
                        complete=r['complete'], winter=r['winter'], y=r['y'], reference=ref,
                        augmented=aug, direct=naive, raw=alt, fit_delta=max(a, b, c)))
    return out


def score(sel, compare='augmented'):
    if len(sel) < 4:
        return {'n': len(sel)}
    y = np.array([v['y'] for v in sel])
    def error(name):
        return np.abs(y - np.array([r[name] for r in sel]))
    a, b, c = map(error, ('reference', compare, 'direct'))
    gain = a - b
    return dict(n=len(sel), mae=float(a.mean()), with_mae=float(b.mean()), direct=float(c.mean()),
                gain=float(gain.mean()), wins=int((gain > 1e-12).sum()),
                rmse=float(np.mean(a**2)**.5), with_rmse=float(np.mean(b**2)**.5),
                direct_rmse=float(np.mean(c**2)**.5))


def summarize(runs, common, signal):
    main = runs['expanding']
    result = {mode: score(pred) for mode, pred in runs.items()}
    result['off_winter'] = score([r for r in main if not r['winter']])
    result['completed'] = score([r for r in main if r['complete']])
    result['shared'] = score([r for r in main if r['month'] in common])
    if signal == 'surprise':
        result['raw'] = score(main, 'raw')
    omissions = [score(main[:i] + main[i+1:])['gain'] for i in range(len(main))]
    return dict(scores=result, leave=[min(omissions), max(omissions)],
                dates=[r['month'] for r in main])


def metadata(d):
    dates = []
    for row in d:
        item = {k:row[k] for k in ('month', 'issue', 'prior_issue', 'quote_end', 'early_end', 'target',
                                   'target_month', 'start', 'release', 'complete', 'winter')}
        for k in ('lfp_previous', 'lfp_plan', 'prior_plan', 'miss'):
            item[k] = row[k] is not None
        dates.append(item)
    return dates



def extension(data, targets, common):
    """Later SMM dates have usable first releases but no numerical LC projection."""
    early = [x for x in data if x['target'] == 'next' and x['lfp_previous'] is not None]
    all_rows = []
    for m in sc.smm.DATES[:-1]:
        lag, future = sc.lag_month(m), language.advance(m)
        if lag not in targets['lfp']:
            require(lag == '2024-08', 'Missing growth')
            continue
        a, b, c = targets['lc'][lag], targets['lfp'][lag], targets['lc'][future]
        issue = a['release']
        require(issue == b['release'] and issue[:7] < future and issue < c['release'], 'Source clock')
        all_rows.append(dict(target='next', month=m, issue=issue, release=c['release'], y=c['value'],
                             previous=a['value'], lfp_previous=b['value'],
                             **sc.calendar_features(future), **sc.quote_features(common, issue)))
    require([t['month'] for t in early] == [t['month'] for t in all_rows if t['month'] in sc.smm.ACTIVE],
            'Early period coverage')
    for original, fresh in zip(early, all_rows[:len(early)], strict=True):
        require(all(original[k] == fresh[k] for k in fresh), 'Same inputs')
    return early, all_rows


def daily(r):
    lag = sc.lag_month(r['month'])
    ratio = int(sc.stamp(sc.lag_month(lag))[-2:]) / int(sc.stamp(lag)[-2:])
    return dict(r, **{f: 100 * ((1 + r[f] / 100) * ratio - 1) for f in ('previous', 'lfp_previous')})


def material_test(series, fields, freeze=None, omit=None):
    result = []
    for r in series:
        if r['month'] == omit or (freeze and r['issue'] < freeze):
            continue
        cutoff = freeze or r['issue']
        train = [t for t in series if t['release'][:10] < cutoff[:10] and t['month'] != omit]
        if len(train) < PLAN['minimum']:
            continue
        ref, d1 = fit(train, r, fields, PLAN['penalty'])
        more = fields + ['lfp_previous']
        aug, d2 = fit(train, r, more, PLAN['penalty'])
        moved, d3 = fit(train, dict(r, lfp_previous=r['lfp_previous']+1), more, PLAN['penalty'])
        require(all(t['month'] < r['month'] for t in train), 'Chronology')
        result.append(dict(month=r['month'], target=language.advance(r['month']),
                           issue=r['issue'], cutoff=cutoff, release=r['release'],
                           training='|'.join(t['month'] for t in train), y=r['y'],
                           reference=ref, augmented=aug, direct=0., slope=moved-aug,
                           fit_delta=max(d1, d2, d3)))
    return result


def slope_test(pred):
    slopes = np.array([r['slope'] for r in pred])
    require(np.isfinite(slopes).all(), 'Finite slopes')
    return dict(summary=score(pred), slope=[float(slopes.min()), float(np.median(slopes)), float(slopes.max())],
                positive=int((slopes > 1e-12).sum()), dates=[r['month'] for r in pred])


def source_test(pred, targets, raw):
    lookup = mapped(raw, 'month')
    compared = []
    for p in pred:
        m = p['target']
        if m < '2024-05' or m not in targets['local'] or m not in targets['original']:
            continue
        a, b = targets['local'][m], targets['original'][m]
        require(p['issue'][:7] < m and p['issue'] < a['release'] == b['release'], 'Transfer label')
        compared.append(dict(**p, book=float(100*np.expm1(float(lookup[m]['book']))),
                             steel=a['value'], original=b['value'], steel_release=a['release']))
    return dict(months=[q['target'] for q in compared], scores={
        k: score([dict(r, y=r[k]) for r in compared]) for k in ('y', 'book', 'steel', 'original')
    }), compared



def signal_split(data, logs):
    """Compare already public and newly published components on identical dates."""
    fields = dict(base=[], plan=['prior_plan'], actual=['lfp_previous'], gap=['miss'],
                  both=['prior_plan', 'miss'], equivalent=['prior_plan', 'lfp_previous'])
    table, estimates = {}, []
    for target in MAIN:
        sample = available(data, 'surprise', target, 'expanding')
        primary = mapped([r for r in logs if r['signal']=='surprise' and r['mode']=='expanding'
                          and r['target']==target], 'month')
        trial = []
        for r in sample:
            train = [t for t in sample if t['release'][:10] < r['issue'][:10]]
            if len(train) < PLAN['minimum']:
                continue
            require(r['prior_issue'][:10] < r['issue'][:10], 'Issued earlier')
            close(r['miss'] + r['prior_plan'], r['lfp_previous'])
            values = {k:fit(train, r, BASE + extras, PLAN['penalty'])[0] for k,extras in fields.items()}
            z = primary[r['month']]
            for pred, orig in [('plan','reference'),('both','augmented'),('equivalent','raw')]:
                close(values[pred], z[orig], 1e-11)
            trial.append(dict(month=r['month'], issue=r['issue'], prior_issue=r['prior_issue'],
                              target=target, training=z['training'], y=r['y'],
                              direct=z['direct'], reference=values['base'], **values))
        require([r['month'] for r in trial] == list(primary), 'Joint timing')
        table[target] = {k: score(trial, k) for k in fields if k != 'base'}
        estimates.extend(trial)
    return table, estimates



def horizon(data, targets, logs):
    """Move origin back to the actual m forecast, not the m+1 release."""
    results, predictions = {}, []
    for h in range(1, 4):
        table = []
        for r in available(data, 'plan', 'next', 'expanding'):
            m = r['month']
            t = m
            for _ in range(h):
                t = language.advance(t)
            label = targets['lc'][t]
            months = (sc.lag_month(m), m, r['issue'][:7], t)
            require(r['issue'][:7] < t and label['release'][:7] >= t, 'Whole future month')
            known = sc.calendar_features(m)
            table.append(dict(r, target_month=t, y=label['value'], release=label['release'],
                              complete=label['release'][:10] > sc.stamp(t),
                              winter=any(q[5:7] in PLAN['winter'] for q in months),
                              source_spring=known['spring'], source_return=known['return_month'],
                              **sc.calendar_features(t)))
        sets = {}
        for mode in ('expanding', 'season', 'rolling', 'locked', 'delayed', 'original'):
            add = ['source_spring', 'source_return'] if mode == 'season' else []
            runs = forecast(table, 'plan', 'next', mode, add)
            predictions.extend(dict(h=h, **r) for r in runs)
            sets[mode] = runs
        if h == 1:
            prior = [r for r in logs if r['target'] == 'next' and r['signal'] == 'plan'
                     and r['mode'] == 'expanding']
            require(sets['expanding'] == prior, 'One-month reproduction')
        results[str(h)] = sets
    same = sorted(set.intersection(*(set(r['month'] for r in w['expanding']) for w in results.values())))
    return dict(common=same, results={k:summarize(w, same, 'plan') for k,w in results.items()}), predictions


def supplement(base, data, inputs, logs):
    _, targets, common, _ = inputs
    raw = rows(base / '生产决策_20261220/产量预期/核算/clock.csv',
               read(sc.smm.OUT)['local_sha256']['clock.csv'])
    early, series = extension(data, targets, common)
    original = material_test(early, BASE)
    primary = [r for r in logs if r['signal'] == 'published' and r['target'] == 'next'
               and r['mode'] == 'expanding']
    require(all(all(a[k] == b[k] for k in ('month', 'reference', 'augmented', 'y', 'training'))
                for a, b in zip(primary, original, strict=True)), 'Exact rerun')
    # Compare refits on dates still eligible after deletion, not the original average.
    common_dates = {r['month'] for r in primary if r['trained'] > PLAN['minimum']}
    omissions = []
    for t in early:
        m = t['month']
        changed = [r for r in material_test(early, BASE, omit=m) if r['month'] in common_dates]
        kept = [r for r in original if r['month'] in common_dates and r['month'] != m]
        require([r['month'] for r in changed] == [r['month'] for r in kept], 'Refit coverage')
        omissions.append(dict(omitted=m, n=len(kept), refit=score(changed)['gain'],
                              kept=score(kept)['gain']))
    block = [score(original[:i]+original[i+3:])['gain'] for i in range(len(original)-2)]
    freeze = mapped(series, 'month')[PLAN['additional']['freeze_from']]['issue']
    fields = [k for k in BASE if k != 'lc_plan']
    trials = dict(early=original, daily=material_test(list(map(daily, early)), BASE),
                  no_plan=material_test(series, fields), frozen=material_test(series, fields, freeze))
    report, local = {}, []
    for tag, forecasts in trials.items():
        cross, details = source_test(forecasts, targets, raw)
        report[tag] = dict(**slope_test(forecasts), cross=cross)
        # Keep all scores, including rows without a transfer observation.
        rows_by_date = mapped(details, 'month')
        for f in forecasts:
            q = rows_by_date.get(f['month'], {})
            local.append(dict(trial=tag, **f, **{k:q.get(k) for k in
                              ('book', 'steel', 'original', 'steel_release')}))
    split, news = signal_split(data, logs)
    ahead, horizons = horizon(data, targets, logs)
    pair = paired_timing(horizons, news)
    return dict(paired=pair, horizon=ahead, split=split, trials=report, omit_three=[min(block), max(block)],
                refit=[min(r['refit'] for r in omissions), max(r['refit'] for r in omissions)],
                dropped=len(omissions)), {'transport.csv': local, 'refit.csv': omissions, 'components.csv': news, 'horizons.csv': horizons, 'extension.csv': series}



def paired_timing(horizons, components):
    past = mapped([t for t in horizons if t['mode'] == 'expanding' and t['h'] == 2], 'month')
    later = mapped([t for t in components if t['target'] == 'next'], 'month')
    a, b, dates = [], [], []
    for month, y in later.items():
        if sc.lag_month(month) not in past:
            continue
        x = past[sc.lag_month(month)]
        require(x['issue'] == y['prior_issue'] < y['issue'] and x['y'] == y['y'], 'Matched origins')
        dates.append(language.advance(month))
        a.append(x)
        b.append(y)
    return dict(targets=dates, early=score(a), late=score(b, 'plan'))


def valid_score(row, size):
    require(row['n'] == size, 'Evaluation length')
    if size < 4:
        require(row == {'n': size}, 'Small cell')
        return
    close(row['mae'] - row['with_mae'], row['gain'], 1e-11)
    for a, b in [('mae', 'rmse'), ('with_mae', 'with_rmse'), ('direct', 'direct_rmse')]:
        require(0 <= row[a] <= row[b] + 1e-10 and np.isfinite(row[b]), 'Loss')
    require(0 <= row['wins'] <= size, 'Score count')


def validate_extra(rec):
    extra = rec['supplemental']
    focus = rec['results']['published']['targets']['next']
    trials = extra['trials']
    require(trials['early']['summary'] == focus['scores']['expanding'] and
            trials['early']['dates'] == trials['daily']['dates'] == focus['dates'], 'Material benchmark')
    require(extra['dropped'] == 28 and trials['no_plan']['dates'] ==
            focus['dates'] + trials['frozen']['dates'], 'Transport dates')
    for k in ('omit_three', 'refit'):
        lo, hi = extra[k]
        require(np.isfinite([lo, hi]).all() and lo <= hi, 'Omissions')
    for name, trial in trials.items():
        n = {'early':18, 'daily':18, 'no_plan':23, 'frozen':5}[name]
        valid_score(trial['summary'], n)
        require(trial['slope'] == sorted(trial['slope']) and 0 <= trial['positive'] <= n and
                len(set(trial['dates'])) == n, 'Slope')
        dates = [language.advance(x) for x in trial['dates'] if language.advance(x) >= '2024-05']
        require(dates == trial['cross']['months'], 'Common sources')
        for key in ('y', 'book', 'steel', 'original'):
            valid_score(trial['cross']['scores'][key], len(dates))
    for target in MAIN:
        base = rec['results']['surprise']['targets'][target]
        split = extra['split'][target]
        for key in ('plan', 'actual', 'gap', 'both', 'equivalent'):
            s = split[key]
            valid_score(s, len(base['dates']))
            close(s['mae'], split['plan']['mae'])
        for key, mode in (('both', 'expanding'), ('equivalent', 'raw')):
            close(split[key]['with_mae'], base['scores'][mode]['with_mae'])
            close(split['plan']['with_mae'], base['scores'][mode]['mae'])
    h = extra['horizon']
    first = rec['results']['plan']['targets']['next']
    require(h['results']['1']['scores']['expanding'] == first['scores']['expanding'], 'Original timing')
    for key, v in h['results'].items():
        n = 15 - int(key)
        require(len(v['dates']) == n and set(h['common']).issubset(v['dates']), 'Horizon')
        calendar = {t['month']: t for t in rec['clock'] if t['target'] == 'now'}
        completed = {t['target_month']: t['complete'] for t in rec['clock'] if t['target'] in ('now', 'next')}
        normal = fully_observed = 0
        for m in v['dates']:
            goal = m
            for _ in range(int(key)):
                goal = language.advance(goal)
            normal += int(not calendar[m]['winter'] and goal[5:7] not in PLAN['winter'])
            fully_observed += int(completed[goal])
        for mode in ('expanding', 'season', 'rolling', 'locked', 'delayed', 'original',
                     'off_winter', 'completed', 'shared'):
            q = v['scores'][mode]
            require(0 <= q['n'] <= n, 'Horizon support')
            valid_score(q, dict(locked=6, shared=len(h['common']), original=n-2,
                                completed=fully_observed, off_winter=normal).get(mode, n))
    earlier = {language.advance(m) for m in h['results']['2']['dates']}
    later = set(rec['results']['surprise']['targets']['next']['dates'])
    matched = sorted(language.advance(t) for t in earlier & later)
    require(matched == extra['paired']['targets'] and len(matched) == 12, 'Timing support')
    for k in ('early', 'late'):
        valid_score(extra['paired'][k], len(matched))


def validate(rec):
    check_hashes(rec, FILES)
    require(rec['plan'] == PLAN and 0 <= rec['max_fit_delta'] < 1e-9, 'Run settings')
    sc.validate(read(sc.OUT))
    language.validate(read(language.OUT))
    dates = rec['clock']
    expected = sc.smm.ACTIVE
    require(list(rec['results']) == list(SIGNALS), 'Signal list')
    reference = mapped(read(sc.OUT)['experiments']['smm_lc']['audit'], 'month')
    for name in PLAN['targets']:
        tab = [q for q in dates if q['target'] == name]
        require([r['month'] for r in tab] == [m for m in expected if not (name=='lfp' and m=='2024-08')],
                'Complete calendar')
        for t in tab:
            day, m = t['issue'][:10], t['month']
            require(t['issue'] == reference[m]['origin'] and t['quote_end'] == reference[m]['quote_end'],
                    'Original outlook calendar')
            if name in ('now', 'next') and t['target_month'] in reference:
                require(t['release'] == reference[t['target_month']]['release'], 'Same target edition')
            require(t['early_end'] < t['quote_end'] < day < t['release'][:10]
                    and t['issue'][:7] <= m, 'Issue order')
            require(t['target_month'] == (language.advance(m) if name == 'next' else m), 'Target')
            if name.startswith('spot'):
                require(day < t['start'] < t['release'], 'Post-event quotes')
            else:
                require(not t['start'] and t['complete'] == (t['release'][:10] > sc.stamp(t['target_month'])),
                        'Quality flag')
            require(t['lfp_plan'] == (m in sc.smm.LFP or m in PLAN['extended']) and
                    t['lfp_previous'] == (sc.lag_month(m) != '2024-08') and
                    t['prior_plan'] == (sc.lag_month(m) in sc.smm.LFP or sc.lag_month(m) in PLAN['extended'])
                    and (not t['prior_plan'] or t['prior_issue'][:10] < day)
                    and t['miss'] == (t['prior_plan'] and t['lfp_previous']), 'Forecast support')
            require(t['winter'] == any(q[5:7] in PLAN['winter'] for q in
                    (sc.lag_month(m), m, day, t['target_month'])), 'Off-winter dates')
    for signal, result in rec['results'].items():
        require(list(result['targets']) == list(PLAN['targets']), 'Target list')
        shared = sorted(set.intersection(*(set(result['targets'][t]['dates']) for t in MAIN)))
        require(result['shared'] == shared, 'Shared dates')
        for target, v in result['targets'].items():
            scores = v['scores']
            need = [*MODES, 'off_winter', 'completed', 'shared']
            if signal == 'surprise':
                need.append('raw')
            require(list(scores) == need, 'Checks')
            panel_rows = [{k: (None if x is False and k in ('lfp_plan', 'lfp_previous', 'prior_plan', 'miss')
                               else x) for k, x in t.items()} for t in dates]
            def eligible(mode):
                sample = available(panel_rows, signal, target, mode)
                return [r for r in sample if sum(t['release'][:10] < r['issue'][:10] for t in sample)
                        >= PLAN['minimum']]
            main = eligible('expanding')
            require([r['month'] for r in main] == v['dates'], 'All eligible predictions')
            for mode, row in scores.items():
                n = len(main)
                if mode == 'locked':
                    n = min(n, PLAN['tail'])
                elif mode in ('original', 'summer'):
                    n = len(eligible(mode))
                elif mode == 'off_winter':
                    n = sum(not r['winter'] for r in main)
                elif mode == 'completed':
                    n = sum(r['complete'] for r in main)
                elif mode == 'shared':
                    n = sum(r['month'] in shared for r in main)
                valid_score(row, n)
            require(v['leave'][0] - 1e-10 <= scores['expanding']['gain'] <= v['leave'][1] + 1e-10,
                    'Leave-one-out range')
    validate_extra(rec)
    return rec


def run(base, out):
    sig = fingerprints(FILES)
    inputs = sources(base)
    data = panel(*inputs)
    logs, results = [], {}
    for signal in SIGNALS:
        runs = {}
        for t in PLAN['targets']:
            runs[t] = {}
            for mode in MODES:
                runs[t][mode] = forecast(data, signal, t, mode)
                logs.extend(runs[t][mode])
        common = sorted(set.intersection(*(set(r['month'] for r in runs[t]['expanding']) for t in MAIN)))
        results[signal] = dict(shared=common, targets={t: summarize(table, common, signal)
                                                       for t, table in runs.items()})
    extra, files = supplement(base, data, inputs, logs)
    rec = validate(dict(plan=PLAN, supplemental=extra, sha256_lf=sig, clock=metadata(data), results=results,
                        max_fit_delta=max(r['fit_delta'] for r in logs)))
    return finish(private_directory(out), rec, {'inputs.csv': data, 'predictions.csv': logs, **files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ('base', 'out'):
        parser.add_argument('--' + opt, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if args.base or args.out:
        require(args.base and args.out, 'Both input and fresh output needed')
        record = run(args.base, args.out)
        if args.publish:
            write_json(OUT, record)
    else:
        require(not args.publish, 'Publish only from local inputs')
        record = validate(read(OUT))
    for key, items in record['results'].items():
        for name, values in items['targets'].items():
            x = values['scores']['expanding']
            print(key, name, x['n'], 'MAE improvement', round(x['gain'], 4))
