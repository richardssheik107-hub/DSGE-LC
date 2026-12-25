"""Independent XLSX/XML and covariance reconstruction for #367, plus portable checks."""
import argparse
from calendar import monthrange
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import fmean
import unittest
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from scripts.lc_evidence import live_demand as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints, read,
                                       require, rows, write_json)


OUT = VERIFY/'lc_evidence_live_demand_audit_20261225.json'
FILES = [m.OUT, *m.FILES]
BASE = date(1899, 12, 30)


def sheet(folder, spec, title, columns):
    """Shared strings and numeric source cells only. No workbook library or saved formula value."""
    path = folder/spec.get('file', spec.get('file_name'))
    require(digest(path) == spec['sha256'], 'Spreadsheet')
    with ZipFile(path) as z:
        sst = [''.join(x.text or '' for x in si.findall('.//{*}t'))
               for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        sh = next(e for e in wb.findall('.//{*}sheet') if e.attrib['name'] == title)
        rid = next(val for k, val in sh.attrib.items() if k.endswith('}id'))
        rel = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        name = next(e.get('Target') for e in rel if e.get('Id') == rid)
        data = ET.fromstring(z.read('xl/'+name))
        result = {}
        for line in data.findall('.//{*}row'):
            row = {}
            for c in line.findall('{*}c'):
                col = c.get('r').rstrip('0123456789')
                value = c.findtext('{*}v')
                if col not in columns or not value or c.find('{*}f') is not None:
                    continue
                typ = c.get('t', 'n')
                if typ == 's':
                    row[col] = sst[int(value)]
                elif typ == 'n':
                    row[col] = Decimal(value)
            result[int(line.get('r'))] = row
    return result


def monthly(table, col_date, values, first, last, start):
    series = defaultdict(dict)
    for i, r in table.items():
        if i < first or i > last or col_date not in r:
            continue
        d = r[col_date]
        dt = date.fromisoformat(d) if isinstance(d, str) else BASE+timedelta(days=int(d))
        key = dt.isoformat()[:7]
        if start <= key <= '2025-09':
            require(dt not in series[key] and all(r[c] > 0 for c in values), 'Dated cells')
            series[key][dt] = tuple(r[c] for c in values)
    return {k: [float(sum(v)/len(v)) for v in zip(*a.values())] for k, a in series.items()}, series


def xml(folder):
    plan = read(m.DESIGN)['sources']
    a, b = plan['smm'], plan['dw']
    raw_p = sheet(folder, a, a['price_sheet'], 'BCOPQ')
    raw_q = sheet(folder, a, a['output_sheet'], 'BMPQ')
    raw_b = sheet(folder, b, b['price_sheet'], 'ABD')
    prices, pday = monthly(raw_p, 'B', 'CQOP', 4, 2139, '2020-01')
    q, production = monthly(raw_q, 'B', 'MPQ', 8, 94, '2020-01')
    prices_cell, bday = monthly(raw_b, 'A', 'DB', 2, 1222, '2021-01')
    require(len(prices) == len(q) == 69 and len(prices_cell) == 57 and
            all(len(x) == 1 for x in production.values()), 'Coverage')
    v = read(m.CORE_META)
    inst = {}
    for name in ['battery_old', 'battery_new']:
        records = sheet(folder, v['sources'][name], v['battery_workbooks'][name]['sheet'], 'BCDEFGHIJKLMN')
        for t in sorted(q):
            year, month = map(int, t.split('-'))
            cells = [records[r+year-2020] for r in (15, 41, 28)]
            require(all(row['B'] == year for row in cells), 'Installation year')
            original = [float(row[chr(66+month)]) for row in cells]
            np.testing.assert_allclose(inst.setdefault(t, original), original, atol=1e-8, rtol=0)
    vectors, signals = {}, {}
    for t in sorted(q):
        lc, l, p, u = prices[t]
        lf, n5, n6 = q[t]
        total, i, j = inst[t]
        days = monthrange(*map(int, t.split('-')))[1]
        # Use nominal spending, then add (epsilon-1) times the log price ratio.
        def composite(num, den, price, base):
            return np.log((num*price)/(den*base)) + .5*np.log(price/base)
        x = dict(log_lc=np.log(lc), share=lc/(4*l), material_622=composite(lf, n6, l, u),
                 material_523=composite(lf, n5, l, p), month_total=np.log(total),
                 net_523=composite(lf, n5, l-lc/4, p-.43*lc),
                 total_install=np.log(total)-np.log(days))
        if t in prices_cell:
            x['battery'] = composite(i, j, *prices_cell[t])
        vectors[t] = [lf, n5, n6, lc, p, u, l, total, i, j] + prices_cell.get(t, [])
        signals[t] = x
    tagged = {(k, day.isoformat()) for k, book in [('material', pday), ('cell', bday)]
              for records in book.values() for day in records}
    return vectors, signals, tagged


def projection(data, name, first, mode, omit=None):
    dates = [t for t in sorted(data) if t >= first]
    series = np.array([data[t][name] for t in dates])
    n = dates.index('2024-04')
    y = series[1:]-.8*series[:-1]
    keep = np.array([i for i in range(n) if omit not in dates[i:i+2]])
    month = np.array([int(t[5:]) for t in dates])
    if mode in ('calendar', 'condition'):
        basis = np.eye(12)[month-1]
    else:
        basis = np.ones((len(dates), 1))
    if mode != 'constant':
        basis = np.column_stack((basis, np.linspace(-1., 1., len(dates))))
    if mode == 'condition':
        basis = np.column_stack((basis, [data[t]['log_lc'] for t in dates]))
    x = basis[1:]-.8*basis[:-1]
    q, r = np.linalg.qr(x[keep])
    mtx = np.eye(len(keep))-q@q.T
    resid = mtx@y[keep]
    coef = np.linalg.solve(r, q.T@y[keep])
    late = y[n:]-x[n:]@coef
    lag = np.abs(keep[:, None]-keep[None, :])
    # Covariances by distance, without the source routine's filtered impulse matrix.
    cov = mtx @ np.choose(np.minimum(lag, 3), [6/16, 4/16, 1/16, 0.]) @ mtx
    result = dict(sigma=np.linalg.norm(resid)/np.sqrt(np.trace(cov)), kernel_trace=np.trace(cov),
                  residual_sd=np.linalg.norm(resid)/np.sqrt(len(keep)-x.shape[1]),
                  review_rms=np.sqrt(fmean(late**2)))
    for k in [1, 2]:
        result['lag'+str(k)] = np.trace(np.outer(resid, resid), k)/np.sum(resid**2)
        result['kernel_lag'+str(k)] = np.trace(cov, k)/np.trace(cov)
    return result


def independent(folder, output, policies):
    official = read(m.OUT)
    require(read(output/'audit.json') == official, 'Local record')
    tables = {file: rows(output/file, sha) for file, sha in official['local_sha256'].items()}
    vectors, signals, dates = xml(folder)
    require(dates == {(r['series'], r['date']) for r in tables['matched.csv']}, 'Exact dates')
    for row in tables['months.csv']:
        cols = 'lfp n523 n622 lc p523 p622 plfp total lfpgwh ncmgwh blfp bncm'.split()
        np.testing.assert_allclose([float(row[k]) for k in cols if row[k]], vectors[row['month']], rtol=1e-10)
    for row in tables['signals.csv']:
        values = signals[row['month']]
        np.testing.assert_allclose([float(row[k]) for k in values], list(values.values()), atol=1e-10, rtol=0)
    for rec in official['comparisons']:
        v = projection(signals, rec['name'], rec['start'], rec['mode'])
        np.testing.assert_allclose([rec[k] for k in v], list(v.values()), atol=1e-10, rtol=0)
    for rec in tables['omitted.csv']:
        first = '2022-04' if rec['name'] == 'battery' else '2020-01'
        v = projection(signals, rec['name'], first, 'calendar', rec['omitted'])
        require(abs(v['sigma']-float(rec['sigma'])) < 1e-10, 'Deleted month')
    for name in ('month_total', 'total_install'):
        raw = np.diff([signals[t][name] for t in sorted(signals) if t <= '2024-04'])
        ss = sum((len(raw[i::12])-1)*np.var(raw[i::12], ddof=1) for i in range(12))
        v = official['growth'][name]
        np.testing.assert_allclose([v['growth_sd'], v['seasonal_growth_sd']],
                                   [np.std(raw, ddof=1), np.sqrt(ss/(len(raw)-12))], atol=1e-12)
    for row in read(m.ROOT/m.SRC['screens'])['records']:
        path = policies/f"p{row['index']:02d}.npz"
        require(digest(path) == row['artifact'], 'Frozen artifacts')
        with np.load(path, allow_pickle=False) as z:
            t, w = z['T'], z['W']
        rho = t[0, 0]+t[0, 23]
        response = [np.linalg.matrix_power(t, j)[0]@w[:, 0] for j in range(5)]
        np.testing.assert_allclose([rho, *response], [.8, .25, .70, .81, .648, .5184], atol=1e-10)
    return dict(books=4, matrices=37, physical_days=len(dates), levels=len(vectors),
                profiles=len(official['comparisons']), deletions=len(tables['omitted.csv']),
                sha256_lf=fingerprints(FILES))


def check(v):
    check_hashes(v, FILES)
    require([v[k] for k in ('books', 'matrices', 'physical_days', 'levels', 'profiles', 'deletions')]
            == [4, 37, 2446, 69, 68, 181], 'Independent scope')


class LiveDemand(unittest.TestCase):
    def test_certificates(self):
        self.assertEqual(set(m.scales()), {'original', 'material_622', 'material_523', 'battery', 'total_install'})
        check(read(OUT))

    def test_three_payments(self):
        g = m.kernel(8)
        np.testing.assert_allclose((g@g.T)[0], [3/8, 1/4, 1/16, 0, 0, 0, 0, 0])

    def test_followup_is_not_training(self):
        data = [dict(month=t, x=np.sin(i), log_lc=i%7) for i, t in enumerate(m.CAL)]
        before = m.profile(data, 'x', m.PRE, 'calendar')[0]
        for r in data:
            if r['month'] in m.REVIEW:
                r['x'] = 1.e4
        after = m.profile(data, 'x', m.PRE, 'calendar')[0]
        self.assertEqual(before['sigma'], after['sigma'])
        self.assertNotEqual(before['review_rms'], after['review_rms'])

    def test_overlap_and_rank(self):
        y = np.arange(6)
        with self.assertRaises(ValueError):
            m.moment(y, np.ones((6, 2)), m.kernel(6))
        with self.assertRaises(ValueError):
            m.moment(np.zeros(6), np.ones((6, 1)), m.kernel(6))
        self.assertEqual(m.stamp('2020-01-10'), date(2020, 1, 10))
        self.assertIsNone(m.stamp('2025年9月均价'))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--local', type=Path, nargs=3, required=True)
    args.add_argument('--publish', action='store_true')
    opts = args.parse_args()
    audit = independent(*opts.local)
    check(audit)
    if opts.publish:
        write_json(OUT, audit)
    elif OUT.exists():
        require(audit == read(OUT), 'Repeat audit differs')
    print({k: v for k, v in audit.items() if k != 'sha256_lf'})
