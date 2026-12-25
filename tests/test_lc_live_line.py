"""Section 360. Independent pdfplumber transcription, rational arithmetic and corner tests."""
import argparse
from decimal import Decimal as D
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest

from scripts.lc_evidence import live_line as m
from scripts.lc_evidence.record import (VERIFY, check_hashes, digest, fingerprints,
                                       read, require, rows, write_json)


CERT = VERIFY / 'lc_evidence_live_line_audit_20261225.json'
DEPS = [m.OUT, *m.FILES]
ERR = F(1, 200)


def close(x, y):
    require(abs(float(x) - float(y)) < 1e-7, f'Mismatch: {x} vs {y}')


def ratio_bounds(values, a, b, stocks=False):
    """Exhaustive perturbation of primitive cells. The same sale or stock keeps its sign."""
    def change(data):
        if stocks:
            sale1, salefy, start, middle, end = data
            q1 = sale1 + middle - start
            q2 = salefy - sale1 + end - middle
        else:
            q1, fy = data
            q2 = fy - q1
        return b*(q2/b-q1/a)

    points = []
    for sign in product([-1, 1], repeat=len(values)):
        x = [v+s*ERR for v, s in zip(values, sign)]
        c = change(x[:len(x)//2])
        h = change(x[len(x)//2:])
        points.append((h/-c, h+c, h+2*c, c, h))
    return points


def verify_audit(v):
    check_hashes(v, DEPS)
    require(v['pdf_count'] == 8 and v['ledger_residuals_checked'] == 6 and
            v['direct_corners'] == 32 and v['sales_inventory_corners'] == 2048,
            'Incomplete independent audit')


def local(sources, directory):
    import pdfplumber
    manifest = read(m.REG)['sources']
    cert = read(m.OUT)
    require(read(directory/'audit.json') == cert, 'Output certificate')
    tables = {k: rows(directory/k, sha) for k, sha in cert['local_sha256'].items()}
    docs = {}
    for k, spec in manifest.items():
        path = sources/(k+'.pdf')
        require(digest(path) == spec['sha256'], 'Raw ' + k)
        with pdfplumber.open(path, pages=spec['physical_pages']) as pdf:
            docs[k] = {p.page_number: p.extract_text().splitlines() for p in pdf.pages}
        require(set(docs[k]) == set(spec['physical_pages']), 'Pages')
    require({(r['key'], int(r['pdf_page'])) for r in tables['pages.csv']} ==
            {(k, i) for k, group in docs.items() for i in group}, 'Page register')

    def columns(key, page, starts, pos):
        found = [r.split() for r in docs[key][page] if r.startswith(starts)]
        require(found, 'Missing ' + key + str(page) + starts)
        return [F(found[0][i].replace(',', '')) for i in pos]

    def plant(page, key):
        c = columns(key, page, '碳酸锂 ', [1])[0]
        h = columns(key, page, '氢氧化锂 ', [1])[0]
        y = columns(key, page, '2020年度 氢氧化锂 ', [3])[0]
        return c, h, y
    c, h, y = plant(42, 'rh3')
    c0, h0, y0 = plant(41, 'rh1')
    require(c0 == c and h0 == h and y-y0 == 2*ERR, 'Pair')
    first = cert['site_and_group']
    close(100*(c+ERR)/(y0-h-2*ERR), first['equal_tonne_max_share_pct'])
    close(y0-h-c-3*ERR, first['equal_tonne_min_extra_t'])
    close(y-h, first['site_H_growth_t'])
    plant_table = {r['period']: r for r in tables['plant.csv']}
    require(not plant_table['2020']['site_C_t'] and not plant_table['2021H1']['site_C_t']
            and not any(r['site_actual_hours'] or r['site_arrivals_t'] for r in plant_table.values()),
            'No inferred volumes')
    transfers = [F(r.split('锂精矿 ')[1].split()[0].replace(',', ''))
                 for p in [31, 32] for r in docs['rh3'][p] if '锂精矿 ' in r and '市场价' in r]
    use = columns('rh3', 441, '锂精矿投入量 ', [2, 3, 4])
    grouped = columns('rh3', 565, '产量 ', [1, 2, 3, 4, 5])
    require(grouped[1]+grouped[2] == grouped[3], 'Quarter')
    close(grouped[2]*3/grouped[1], first['group_monthly_ratio_q4_to_9m'])
    close(grouped[0]-h, first['H_outside_site_2019_t'])
    close(transfers[1]-transfers[2], first['parent_ore_sales_change_t'])
    for i, t in enumerate(['2021H1', '2020', '2019']):
        close(transfers[i], plant_table[t]['to_site_parent_ore_sales_t'])
        close(use[i], plant_table[t]['group_ore_for_H_t'])
    for tag, field in [('生产耗用电量', 'power'), ('生产耗用蒸汽', 'steam')]:
        after, before = columns('rh3', 321, tag, [2, 3])
        close(100*(after-before)/before, first['group_'+field+'_growth_pct'])

    direct, recon, gaps = [], [], []
    details = {(r['period'], r['product']): r for r in tables['battery.csv']}
    for label, page, prefix in [('碳酸锂', 117, 'C'), ('氢氧化锂', 118, 'H')]:
        tag = '电池级'+label+' '
        h1 = columns('rh202209', 24, tag, [1, 2, 3])
        fy = columns('rh202303', 25, tag, [1, 2, 3])
        require(h1 == columns('rh202209pros', page, tag, [1, 2, 3]) and
                fy == columns('rh202306', 119, tag, [1, 2, 3]), 'Parallel product reports')
        stock = '库存商品 '+tag
        end, opening = columns('rong23', 118, stock, [2, 4])
        june, dec21 = columns('ronghui', 123, stock, [2, 4])
        require(dec21 == opening, 'Opening')
        direct.extend((h1[1], fy[1]))
        recon.extend((h1[2], fy[2], opening, june, end))
        for t, delta, q, s in [('2022H1', june-opening, h1[1], h1[2]),
                                ('2022H2', end-june, fy[1]-h1[1], fy[2]-h1[2]),
                                ('2022', end-opening, fy[1], fy[2])]:
            close(q, details[t, label]['output_t'])
            close(s, details[t, label]['sales_t'])
            gaps.append(s+delta-q)
            close(gaps[-1], cert['inventory'][prefix+'_'+t+'_gap_t'])
    ore = columns('rh202306', 122, '锂精矿 ', [1])[0]
    end, start = columns('rong23', 118, '原材料 锂精矿 ', [2, 4])
    close(ore+start-end, cert['inventory']['purchase_based_disappearance_t'])
    n1 = n2 = 0
    for clock, a, b in [('equal_halves', 1, 1), ('per_day', 181, 184)]:
        result = cert['contrast'][clock]
        corners = ratio_bounds(direct, a, b)
        n1 += len(corners)
        ratios, eq, double, _, _ = zip(*corners)
        close(min(ratios), result['break_even_min'])
        close(max(ratios), result['break_even_max'])
        close(min(eq), result['extra_H_equiv_1_min'])
        close(min(double), result['extra_H_equiv_2_min'])
        fixed = [i*x+j*z for _, _, _, x, z in corners for i, j in product((7, 8), repeat=2)]
        vary = []
        for signs in product((-1, 1), repeat=4):
            c1, cf, h1, hf = [t+ERR*s for t, s in zip(direct, signs)]
            vary.extend(i*(cf+hf-c1-h1)-j*(c1+h1)*b/a for i, j in product((7, 8), repeat=2))
        for field, vals in [('ore_fixed', fixed), ('ore_vary', vary)]:
            close(min(vals), result[field+'_min_t'])
            close(max(vals), result[field+'_max_t'])
        stock_corners = ratio_bounds(recon, a, b, True)
        n2 += len(stock_corners)
        close(min(r[0] for r in stock_corners), result['sales_stock_break_even_min'])
        close(min(r[2] for r in stock_corners), result['sales_stock_extra_H_equiv_2_min'])
    utilities = cert['utility']
    for name, prefix in [('电（万度）', 'power'), ('蒸汽（吨）', 'steam'), ('天然气（万m3）', 'gas')]:
        qty, cost = columns('rh202209pros', 125, name, [1, 2])
        total, amount = columns('rh202306', 126, name, [1, 2])
        close(100*((total-qty)/184-qty/181)/(qty/181), utilities[prefix+'_daily_pct'])
        if prefix == 'gas':
            close((amount-cost)/(total-qty), utilities['gas_H2_implied_yuan_m3'])
    return dict(pdf_count=len(docs), physical_pages=sum(map(len, docs.values())),
                ledger_residuals_checked=len(gaps), direct_corners=n1, sales_inventory_corners=n2,
                sha256_lf=fingerprints(DEPS))


class LiveLine(unittest.TestCase):
    def test_certified(self):
        m.verify(read(m.OUT))
        verify_audit(read(CERT))

    def test_shared_first_half(self):
        v = m.constraint(D(100), D(50), D(190), D(120), D(1))
        self.assertEqual(v['extra_H_equiv_2'], 0)
        self.assertEqual(v['delta_halfwidth'], D('.015'))
        self.assertEqual(v['break_even'], 2)
        self.assertLess(v['break_even_min'], 2)
        self.assertGreater(v['break_even_max'], 2)
        self.assertEqual(m.constraint(D(100), D(50), D(190), D(120), D(1),
                                      via_stock=True)['delta_halfwidth'], D('.035'))

    def test_unidentified_switch(self):
        for annual in ('99', '199.99', '200', '201'):
            with self.assertRaises(ValueError):
                m.constraint(D(100), D(50), D(annual), D(120), D(1))

    def test_document_integrity(self):
        with self.assertRaises(ValueError):
            m.locate('跨厂调拨', '同一产线')
        with self.assertRaises(ValueError):
            m.series('产量 50\n产量 60', '产量', 1)


if __name__ == '__main__':
    flags = argparse.ArgumentParser()
    flags.add_argument('--local', type=Path, nargs=2, required=True)
    flags.add_argument('--publish', action='store_true')
    args = flags.parse_args()
    audit = local(*args.local)
    verify_audit(audit)
    if args.publish:
        write_json(CERT, audit)
    elif CERT.exists():
        require(audit == read(CERT), 'Local independent check')
    print({k: v for k, v in audit.items() if k != 'sha256_lf'})
