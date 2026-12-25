"""#367. Pre-comparison downstream benchmarks; no policy fitting or structural calibration."""
import argparse
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime
from math import log, isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from model.dsge.parameters import Parameters
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)


HERE = Path(__file__).resolve().parent
DESIGN = ROOT / 'references/lc_evidence_live_demand_20261225.json'
FIXED = 'b7f6e2bfa2f644be130067f0111c58d21ec17906133b97e2e4891ec721405d58'
OUT = VERIFY / DESIGN.name
PLAN = read(DESIGN)
SRC = PLAN['sources']
CORE_META = ROOT / 'references/core_panel_verification_20261210.json'
FILES = [Path(__file__).resolve(), DESIGN, CORE_META, ROOT/SRC['core'], ROOT/SRC['screens'],
         ROOT/SRC['terms'], ROOT/'model/dsge/parameters.py', HERE/'plant_queue.py',
         HERE/'emp_supply.py', ROOT/'tests/test_lc_live_demand.py']
PRE, CELL, ALT, REVIEW = (months(*PLAN[k]) for k in ('pre', 'cell_pre', 'cell_alt', 'review'))
CAL = PRE + REVIEW
MAIN = tuple(PLAN['main'])
RHO = PLAN['policy']['rho']
WEIGHTS = np.asarray(PLAN['policy']['weights'])


def scales():
    """Return primitive-innovation scenarios (not the first payment and not estimates)."""
    cert = read(OUT)
    verify(cert)
    return dict(cert['scales'])


def kernels(folder):
    p = Parameters()
    require(p.shock_names[0] == 'z_omega' and p.shock_persistence[0] == RHO and
            p.epsilon == PLAN['policy']['epsilon'] and p.shock_scales[0] == PLAN['policy']['primitive'],
            'Default demand position, persistence, elasticity and scale')
    data = read(ROOT/SRC['screens'])['records']
    require([r['index'] for r in data] == list(range(37)), 'Candidate registry')
    peak = 0.
    for meta in data:
        path = folder/f"p{meta['index']:02d}.npz"
        require(digest(path) == meta['artifact'], 'Missing or changed transition')
        with np.load(path, allow_pickle=False) as a:
            t, w = a['T'], a['W']
        # Coordinate 0 is realized, 23 known, 24 carried into next month.
        # No other state or contemporaneous draw may leak into these coordinates.
        slots = [0, 23, 24]
        target = np.zeros_like(t[slots])
        target[:, slots] = [[RHO+2, -2, 1], [RHO+2, -2, 1], [1, -1, 0]]
        input_target = np.zeros_like(w[slots])
        input_target[0, 0] = WEIGHTS[0]
        v = w[:, 0]
        impulse = []
        for _ in range(5):
            impulse.append(v[0])
            v = t @ v
        error = np.asarray(impulse) - RHO*np.r_[0., impulse[:-1]] - np.r_[WEIGHTS, 0., 0.]
        peak = max(peak, float(abs(t[slots]-target).max()), float(abs(input_target-w[slots]).max()),
                   float(abs(error).max()))
    require(peak < 1.e-11, 'Archived demand dynamics')
    return len(data)


def stamp(value):
    if isinstance(value, datetime):
        return value.date()
    if type(value) is str:
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def cells(sheet, header, labels, start, end, date_col, columns, calendar):
    data = defaultdict(list)
    title = next(sheet.iter_rows(min_row=header, max_row=header, values_only=True))
    require(all(title[i] == name for i, name in labels.items()), 'Workbook series header')
    seen = set()
    for line in sheet.iter_rows(min_row=start, max_row=end, values_only=True):
        day = stamp(line[date_col])
        if day is None or day.isoformat()[:7] not in calendar:
            continue
        values = [line[j] for j in columns]
        require(day not in seen and all(type(v) in (int, float) and isfinite(v) and v > 0 for v in values),
                'Duplicate date, formula or missing quote')
        seen.add(day)
        data[day.isoformat()[:7]].append((day, values))
    require(sorted(data) == calendar, 'Incomplete support')
    return data


def source_data(folder):
    from openpyxl import load_workbook
    original = read(CORE_META)
    require(digest(ROOT/SRC['core'], True) == original['core_sha256'] and
            SRC['smm']['sha256'] == original['sources']['smm']['sha256'], 'Source tie')
    core = rows(ROOT/SRC['core'])
    require([r['month'] for r in core] == CAL, 'Core months')
    books = {}
    for k in ('smm', 'dw'):
        file = folder/SRC[k]['file']
        require(digest(file) == SRC[k]['sha256'], 'Historical quote workbook ' + k)
        book = load_workbook(file, read_only=True, data_only=False)
        try:
            sheet = book[SRC[k]['price_sheet']]
            if k == 'smm':
                labels = {1: '日期', 2: '碳酸锂（99.5%电池级/国产,元/吨）', 14: '三元材料（523/动力,元/吨）',
                          15: '三元材料（622/动力,元/吨）', 16: '磷酸铁锂（动力型,元/吨）'}
                books[k] = cells(sheet, 3, labels, 4, 2139, 1, [2, 14, 15, 16], CAL)
                labels = {1: '日期', 12: '磷酸铁锂（吨）', 15: '三元材料523（吨）', 16: '三元材料622（吨）'}
                books['m'] = cells(book[SRC[k]['output_sheet']], 4, labels, 8, 94, 1, [12, 15, 16], CAL)
            else:
                # The date-like cell A1223 heads the changes summary.
                require(sheet['B1223'].value == '方形三元', 'Cell quote footer')
                labels = {1: '523方形（元/wh）', 3: '方形铁锂（元/wh）'}
                books[k] = cells(sheet, 1, labels, 2, 1222, 0, [1, 3], ALT+REVIEW)
        finally:
            book.close()
    panel, days = [], []
    for row in core:
        t = row['month']
        require(len(books['m'][t]) == 1, 'One production month')
        q = books['m'][t][0][1]
        p = books['smm'][t]
        cell = books['dw'].get(t, [])
        lc, price523, price622, price_lfp = map(fmean, zip(*(v for _, v in p)))
        require(len(p) == int(row['lc_spot_quote_days']) and abs(lc-float(row['lc_spot_cny_t'])) < .0001,
                'Match daily LC used by the reviewed panel')
        for k, records in [('material', p), ('cell', cell)]:
            days.extend(dict(series=k, date=day.isoformat()) for day, _ in sorted(records))
        installations = [float(row['battery_install_'+n+'gwh']) for n in ('', 'lfp_', 'ncm_')]
        require(min(installations) > 0, 'Installations')
        b = list(map(fmean, zip(*(v for _, v in cell)))) if cell else [None, None]
        panel.append(dict(month=t, days=monthrange(*map(int, t.split('-')))[1], smm_days=len(p),
                          cell_days=len(cell), lfp=q[0], n523=q[1], n622=q[2], lc=lc, p523=price523,
                          p622=price622, plfp=price_lfp, bncm=b[0], blfp=b[1], total=installations[0],
                          lfpgwh=installations[1], ncmgwh=installations[2]))
    return panel, days


def measures(row):
    price, salt = row['plfp'], row['lc']
    coeff = read(ROOT/SRC['terms'])['SMM_MET_direct']
    a, b = coeff['LFP'], coeff['ordinary']
    require((a, b) == (.25, .43), 'No coefficient for 622')
    eps = PLAN['policy']['epsilon']

    def ratio(q_b, q_o, p_b, p_o):
        require(min(q_b, q_o, p_b, p_o) > 0, 'Nonpositive net price; no dropping dates')
        return log(q_b/q_o)+eps*log(p_b/p_o)

    return dict(month=row['month'], log_lc=log(salt), share=a*salt/price,
                material_622=ratio(row['lfp'], row['n622'], price, row['p622']),
                material_523=ratio(row['lfp'], row['n523'], price, row['p523']),
                net_523=ratio(row['lfp'], row['n523'], price-a*salt, row['p523']-b*salt),
                total_install=log(row['total']/row['days']), month_total=log(row['total']),
                battery=ratio(row['lfpgwh'], row['ncmgwh'], row['blfp'], row['bncm'])
                if row['cell_days'] else None)


def design(data, mode):
    level = np.ones((len(data), 1))
    if mode != 'constant':
        level = np.column_stack((level, np.arange(len(data))))
    if mode in ('calendar', 'condition'):
        season = np.array([int(r['month'][5:]) for r in data])
        level = np.column_stack((level, season[:, None] == np.arange(2, 13)))
    if mode == 'condition':
        level = np.column_stack((level, [r['log_lc'] for r in data]))
    return level[1:] - RHO*level[:-1]


def kernel(n):
    k = np.zeros((n, n+2))
    for i, w in enumerate(WEIGHTS):
        k[:, 2-i:2-i+n] += w*np.eye(n)
    return k


def moment(y, z, k):
    coef, _, rank, _ = np.linalg.lstsq(z, y, rcond=None)
    require(rank == z.shape[1] and len(y) > rank, 'Projection not identified')
    error = y-z@coef
    projected = k-z@np.linalg.lstsq(z, k, rcond=None)[0]
    df = np.sum(projected**2)
    require(df > 0 and error@error > 0, 'Zero remaining variation')
    return np.sqrt(error@error/df), error, projected, coef


def profile(panel, name, train, mode):
    data = [r for r in panel if r['month'] >= train[0]]
    require([r['month'] for r in data] == train+REVIEW, 'Pre and review chronology')
    y = np.asarray([r[name] for r in data], float)
    require(np.isfinite(y).all(), 'No dropped levels')
    filtered, z, n = y[1:]-RHO*y[:-1], design(data, mode), len(train)-1
    k = kernel(n)
    sigma, err, proj, coef = moment(filtered[:n], z[:n], k)
    late = filtered[n:]-z[n:]@coef
    r = dict(name=name, start=train[0], mode=mode, increments=n, rank=z.shape[1], sigma=float(sigma),
             residual_sd=float(np.sqrt(err@err/(n-len(coef)))), kernel_trace=float(np.sum(proj**2)),
             review_rms=float(np.sqrt(np.mean(late**2))))
    for lag in (1, 2):
        r[f'lag{lag}'] = float((err[lag:]@err[:-lag])/(err@err))
        r[f'kernel_lag{lag}'] = float(np.sum(proj[lag:]*proj[:-lag])/np.sum(proj**2))
    path = [dict(name=name, start=train[0], mode=mode, month=a['month'], pre=int(i<n),
                 residual=float(value)) for i, (a, value) in enumerate(zip(data[1:], np.r_[err, late]))]
    return r, path


def leave_out(panel, name, train):
    use = [r for r in panel if r['month'] in train]
    y = np.asarray([r[name] for r in use])
    u = y[1:]-RHO*y[:-1]
    z = design(use, 'calendar')
    k = kernel(len(u))
    result = []
    for j, t in enumerate(train):
        # Keep adjacencies and the underlying shock time axis fixed.
        active = ~np.isin(np.arange(len(u)), [j-1, j])
        rate = moment(u[active], z[active], k[active])[0]
        result.append(dict(name=name, omitted=t, increments=int(active.sum()), sigma=float(rate)))
    return result


def totals(panel):
    """Unscaled month-on-month log growth, in addition to the persistence-filtered series."""
    result = {}
    for field in ['total_install', 'month_total']:
        x = np.array([r[field] for r in panel[:len(PRE)]])
        growth = np.diff(x)
        month = np.array([int(t[5:]) for t in PRE[1:]])
        mean = np.array([growth[month == m].mean() for m in month])
        result[field] = dict(growth_sd=float(growth.std(ddof=1)),
                             seasonal_growth_sd=float(np.linalg.norm(growth-mean)/np.sqrt(len(growth)-12)))
    return result


def summary(values):
    return dict(min=float(min(values)), median=float(np.median(values)), max=float(max(values)))


def analyze(source, local):
    candidates = kernels(local)
    panel, days = source_data(source)
    signals = [measures(r) for r in panel]
    scales_out = dict(original=PLAN['policy']['primitive'])
    profiles, omitted, residuals = [], [], []
    for name in (*MAIN, 'month_total', 'net_523'):
        main = CELL if name == 'battery' else PRE
        for t in ([CELL, ALT] if name == 'battery' else [PRE, ALT, CELL]):
            for mode in ('constant', 'trend', 'calendar', 'condition'):
                result, raw = profile(signals, name, t, mode)
                profiles.append(result)
                residuals.extend(raw)
                if mode == 'calendar' and t == main and name in MAIN:
                    scales_out[name] = result['sigma']
                    omitted.extend(leave_out(signals, name, t))
    coverage = {}
    for field, use in [('cell', CELL), ('cell_early', ALT), ('smm', PRE)]:
        levels = [r['cell_days' if field.startswith('cell') else 'smm_days'] for r in panel if r['month'] in use]
        coverage[field] = dict(months=len(use), days=sum(levels), low=min(levels), high=max(levels))
    info = dict(section=367, sources=len(panel), candidate_matrices=candidates, scales=scales_out,
                coverage=coverage, comparisons=profiles, growth=totals(signals),
                omitted={k: summary([r['sigma'] for r in omitted if r['name'] == k]) for k in MAIN},
                input_share={k: summary([r['share'] for r in signals if r['month'] in use])
                             for k, use in [('pre', PRE), ('review', REVIEW)]},
                structural_estimation=False, changed_policy=False, sha256_lf=fingerprints(FILES))
    tables = {'months.csv': panel, 'matched.csv': days, 'signals.csv': signals, 'residuals.csv': residuals,
              'omitted.csv': omitted, 'profiles.csv': profiles}
    return info, tables


def verify(record):
    require(digest(DESIGN, True) == FIXED, 'Predeclared comparison changed')
    check_hashes(record, FILES)
    require(record['candidate_matrices'] == 37 and record['sources'] == 69 and
            not record['changed_policy'] and not record['structural_estimation'], 'Descriptive only')
    require(set(record['scales']) == {'original', *MAIN} and record['scales']['original'] == .01,
            'Scale keys')
    require(len(record['comparisons']) == 68, 'All predeclared contrasts')
    for key in MAIN:
        start = CELL[0] if key == 'battery' else PRE[0]
        values = [r['sigma'] for r in record['comparisons'] if r['name'] == key and r['mode'] == 'calendar'
                  and r['start'] == start]
        require(values == [record['scales'][key]] and np.isfinite(values[0]) and values[0] > 0, 'Scale')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--books', type=Path)
    parser.add_argument('--policies', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not any(vars(args).values()):
        print('Portable validation only. Primitive stress scenarios:', scales())
        return
    require(args.books and args.policies and args.out, 'Use --books, --policies and --out')
    info, tables = analyze(args.books, args.policies)
    verify(info)
    finish(private_directory(args.out), info, tables)
    if args.publish:
        write_json(OUT, info)
    elif OUT.exists():
        require(read(OUT) == info, 'Independent process changed results')
    print('Aggregate scenarios:', info['scales'])


if __name__ == '__main__':
    main()
