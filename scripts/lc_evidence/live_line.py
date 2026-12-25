"""#360. Site switching and raw inputs: physical records only, no inferred monthly rows."""
import argparse
import re
import subprocess
from datetime import date
from decimal import Decimal as D
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)


REG = ROOT / 'references/lc_evidence_live_line_20261225.json'
OUT = VERIFY / REG.name
FILES = [Path(__file__).resolve(), REG, ROOT / 'tests/test_lc_live_line.py']
HALF = D('0.005')
K = D(10000)
C, H = '碳酸锂', '氢氧化锂'
DATES = ['2021H1', '2020', '2019']
UNITS = {'power': 'kWh', 'steam': 't', 'gas': 'm3'}
DEC = r'([\d,]+\.\d{2})'


def number(s):
    return D(s.replace(',', ''))


def extract(directory):
    """Filenames are local aliases. Resolve pages from the front cover, not printed labels."""
    book, checks = {}, []
    for key, spec in read(REG)['sources'].items():
        path = directory / (key + '.pdf')
        require(path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256'], 'Filing ' + key)
        text = subprocess.run(['pdftotext', '-layout', '-enc', 'UTF-8', str(path), '-'],
                              capture_output=True, check=True).stdout.decode('utf8').split('\f')
        require(len(text) == spec['pdf_pages'] + 1 and not text[-1].strip(), 'Page count ' + key)
        book[key] = {}
        for p in spec['physical_pages']:
            clean = [' '.join(line.split()) for line in text[p-1].splitlines() if line.strip()]
            require(len(clean) >= 3, 'Empty page')
            book[key][p] = '\n'.join(clean)
            checks.append(dict(key=key, pdf_page=p, sha256=spec['sha256'],
                               source=spec['url'] + '#page=' + str(p)))
    return book, checks


def locate(text, *markers):
    compact = re.sub(r'\s+', '', text)
    for marker in markers:
        require(marker in compact, 'Check scope: ' + marker)


def pattern(text, rx):
    matches = re.findall(rx, text, re.M)
    require(len(matches) == 1, 'Missing or ambiguous row ' + rx)
    return matches[0]


def series(text, label, n):
    block = pattern(text, '^' + re.escape(label) + r' (.+)$')
    values = [number(x) for x in block.split()]
    require(len(values) == n, label)
    return values


def site_data(book):
    newer = book['rh3']
    locate(newer[201], '至硫酸锂浸出部分完全共线')
    locate(newer[222], '2,000吨氢氧化锂产能可调配为2,000吨碳酸锂',
           '九江容汇碳酸锂和氢氧化锂共线生产，8,000吨氢氧化锂产能可调配为8,000吨碳酸锂')
    locate(newer[32], '碳酸锂半成品159.92', '9.82吨碳酸锂销售至江苏容汇', '2018年12月正式投产')
    locate(newer[31], '委托九江容汇加工成氢氧化锂')
    locate(newer[42], '1-2月基本处于停工状态')
    locate(newer[437], '海门工厂产线当期生产少量氢氧化锂')
    locate(newer[215], '2020年四季度，九江容汇氢氧化锂产能利用率已达到98.58%')
    vintages = {}
    for key, p in [('rh1', 41), ('rh3', 42)]:
        t = book[key][p]
        locate(t, '九江容汇报告期内产能产量', '2019年度8,00024.54%')
        c19 = number(pattern(t, '^碳酸锂 ' + DEC + '$'))
        h19 = number(pattern(t, '^氢氧化锂 ' + DEC + '$'))
        h20 = number(pattern(t, '^2020年度 氢氧化锂 8,000 ' + DEC + ' 38.38%$'))
        records = {'2019': (c19, h19), '2020': (None, h20)}
        if key == 'rh3':
            h21 = number(pattern(t, '^2021年1-6月 氢氧化锂 8,000 ' + DEC + ' 101.79%$'))
            records['2021H1'] = (None, h21)
        ore = re.findall(r'锂精矿 ' + DEC + ' ' + DEC, book[key][31] + '\n' + book[key].get(32, ''))
        require(len(ore) == len(records) + 1, 'Parent sales incl 2018')
        vintages[key] = {t: (*records[t], number(ore[i][0])) for i, t in enumerate(reversed(records))}
    old, site = vintages['rh1'], vintages['rh3']
    require(site['2019'] == old['2019'] and site['2020'][2] == old['2020'][2] and
            site['2020'][1] - old['2020'][1] == D('.01'), 'Site versions')
    gh = series(newer[441], '氢氧化锂产量 A', 4)
    feed = series(newer[441], '锂精矿投入量 C', 4)
    gc = re.findall(r'9,500 ' + DEC + r' [0-9.]+%', newer[211])
    require(len(gc) == 4, 'Group carbonate')
    prod = series(newer[321], '产量（吨）', 4)
    power = series(newer[321], '生产耗用电量（度）', 4)
    steam = series(newer[321], '生产耗用蒸汽（吨）', 4)
    locate(newer[321], '无水硫酸钠共同耗用', '耗电量为碳酸锂、氢氧化锂耗用')
    q = series(newer[565], '产量', 5)
    require(q[0] == gh[2] and q[1] + q[2] == q[3] == gh[1] and q[4] == gh[0],
            'Group subtotal does not agree')
    rows = []
    for i, t in enumerate(DATES):
        require(abs(prod[i] - gh[i] - number(gc[i])) <= 3*HALF, 'Check two-salt output')
        c, h, ore = site[t]
        rows.append(dict(period=t, site_C_t=c, site_H_t=h, early_site_H_t=old[t][1] if t in old else None,
                         to_site_parent_ore_sales_t=ore, group_H_t=gh[i], group_C_t=number(gc[i]),
                         group_ore_for_H_t=feed[i], group_salt_t=prod[i], salt_power_kWh=power[i],
                         steam_including_byproduct_t=steam[i], site_actual_hours=None, site_arrivals_t=None))
    # Do not count 9.82 t sold internally in 2020 as new 2020 output.
    c19, h19, _ = site['2019']
    change_min = min(old['2020'][1], site['2020'][1]) - h19 - 2*HALF
    require(change_min > 0 and c19 > 0, 'Expected positive comparison')
    summary = dict(
        site_H_growth_t=site['2020'][1] - h19, site_C_2019_t=c19,
        equal_tonne_max_share_pct=100*(c19+HALF)/change_min,
        equal_tonne_min_extra_t=change_min-c19-HALF,
        H_outside_site_2019_t=gh[2]-h19, site_vs_group_H_2020_t=site['2020'][1]-gh[1],
        site_H_2021H1_above_half_nameplate_t=site['2021H1'][1] - D(4000),
        group_2020_9m_t=q[1], group_2020_q4_t=q[2], group_monthly_ratio_q4_to_9m=q[2]*3/q[1],
        parent_ore_sales_change_t=site['2020'][2]-site['2019'][2],
        group_H_ore_use_change_t=feed[1]-feed[2],
        group_C_change_t=number(gc[1])-number(gc[2]), group_H_change_t=gh[1]-gh[2],
        group_power_growth_pct=100*(power[1]/power[2]-1), group_steam_growth_pct=100*(steam[1]/steam[2]-1))
    return rows[::-1], summary


def products(book):
    combined = {}
    for key, page, periods in [('rh202209pros', (117, 118), ('2022H1', '2021', '2020', '2019')),
                               ('rh202209', (24,), ('2022H1', '2021', '2020', '2019')),
                               ('rh202303', (25,), ('2022', '2021', '2020')),
                               ('rh202306', (119, 120), ('2022', '2021', '2020'))]:
        text = '\n'.join(book[key][p] for p in page)
        locate(text, '产量和销量均包括受托加工', '加权平均产能')
        for label in [C, H]:
            data = re.findall('^电池级' + label + r' ([\d,]+) ' + DEC + ' ' + DEC + ' ' +
                              DEC + '% ' + DEC + '%$', text, re.M)
            require(len(data) == len(periods), 'Product rows ' + key)
            for t, cells in zip(periods, data):
                vals = tuple(map(number, cells))
                cap, qty, sales, util, ratio = vals
                require(abs(qty*(200 if t.endswith('H1') else 100)/cap-util) <= HALF and
                        abs(sales*100/qty-ratio) <= HALF, 'Reported rates ' + key + t)
                require(combined.setdefault((t, label), vals) == vals, 'Product versions')
    locate(book['rh202306'][248], '产能数据为各期末时点值', '12,00012,0008,000',
           '8,0008,0008,000', '2021年，公司对现有电池级碳酸锂产线进行技改')
    for label in [C, H]:
        cap, y, s, _, _ = combined['2022', label]
        first = combined['2022H1', label]
        require(cap == first[0] and y > first[1] and s > first[2], 'Annual and H1')
        combined['2022H2', label] = (cap, y-first[1], s-first[2], None, None)
    table = []
    for t in ('2019', '2020', '2021', '2022H1', '2022H2', '2022'):
        for label in [C, H]:
            cap, y, s, util, ratio = combined[t, label]
            table.append(dict(period=t, product=label, method='FY-H1' if t == '2022H2' else 'reported',
                              annual_reference_t=cap, output_t=y, sales_t=s,
                              reported_util_pct=util, reported_sales_ratio_pct=ratio))
    return combined, table


def resources(book):
    """Keep the purchase amount and physical unit distinct, including 万度 and 万立方米."""
    data = {}
    for key, page, periods in [('rh202209pros', 125, ('2022H1', '2021', '2020', '2019')),
                               ('rh202306', 126, ('2022', '2021', '2020'))]:
        text = book[key][page]
        for kind, rx, factor in [('power', '电（万度）', K), ('steam', '蒸汽（吨）', D(1)),
                                 ('gas', r'天然气（万 m3? ?）', K)]:
            groups = re.findall(rx + ' ' + DEC + ' ' + DEC + ' ' + DEC + '$', text, re.M)
            require(len(groups) == len(periods), 'Inputs ' + key + kind)
            for t, cells in zip(periods, groups):
                qty, amount, price = map(number, cells)
                require((amount-HALF)*K/(qty+HALF)/factor <= price+HALF and
                        (amount+HALF)*K/(qty-HALF)/factor >= price-HALF, 'Amount ' + t + kind)
                vals = qty*factor, amount*K, price, HALF*factor
                require(data.setdefault((t, kind), vals) == vals, 'Energy comparability')
    result = {}
    table = []
    for kind, unit in UNITS.items():
        y, x = data['2022', kind], data['2022H1', kind]
        data['2022H2', kind] = (y[0]-x[0], y[1]-x[1], None, y[3]+x[3])
        require(y[0] > x[0] and y[1] > x[1], 'Energy year vs half')
        result[kind + '_daily_pct'] = 100*((y[0]/x[0]-1)*181/184-1)
        for t in ('2019', '2020', '2021', '2022H1', '2022H2', '2022'):
            qty, amount, price, uncertainty = data[t, kind]
            table.append(dict(period=t, energy=kind, unit=unit, method='FY-H1' if price is None else 'reported',
                              purchased=qty, qty_halfwidth=uncertainty, cny=amount, posted_cny_unit=price,
                              implied_cny_unit=(amount/qty).quantize(D('.000001'))))
    result['gas_H1_reported_yuan_m3'] = data['2022H1', 'gas'][2]
    result['gas_H2_implied_yuan_m3'] = data['2022H2', 'gas'][1]/data['2022H2', 'gas'][0]
    return table, result


def balances(book, supply):
    first, final, june, dec = (book[k] for k in ['rh202209pros', 'rh202306', 'ronghui', 'rong23'])
    locate(first[236], '九江容汇电池级氢氧化锂产能利用率受到一定影响')
    locate(final[210], '南通或镇江港口', '长江运输至九江港卸货码头')
    locate(final[215], '下半年以来，电池级氢氧化锂的生产逐步恢复')
    locate(final[242], '暂存于南通港且尚未运送至公司仓库的锂精矿')
    locate(dec[257], '2022年上半年', '锂精矿到港时间有所滞后')
    locate(june[70], '运时间一般在2-3个月左右', '费特森新能源有限公司采购了部分锂精矿作为补充')
    locate(june[71], '2022年5月', '33,688.79元/吨')
    for text in [first[347], final[317]]:
        locate(text, '四川费特森新能源', '2022.5.7履行完毕')
    locate(dec[68], '每吨产品需要7-8吨锂精矿的比例测算')
    locate(dec[118], '宜昌容汇年产6.8万吨单水氢氧化锂一期项目建设')
    locate(dec[198], '8,311.85吨')
    total = number(pattern(first[88], '^合计 ' + DEC + ' 100.00% .+$'))
    supplement = number(pattern(first[126], '四川费特森新能源有限公司 ' + DEC + ' 8.17% 锂精矿'))
    require(number(pattern(first[88], '^贸易商 ' + DEC + ' 9.11% .+$')) == supplement,
            'Ore purchased from traders')
    locate(final[122], '采购量（吨）')
    qty, amount, price = map(number, pattern(final[122], r'锂精矿 ' + DEC + ' ' + DEC + ' 92.33% ' + DEC))
    require(abs(amount*K/qty-price) <= HALF, 'Annual ore purchase units')
    stock = {}
    for t, text in [('2022H1', june[123]), ('2022', dec[118])]:
        for label, tag in [('raw', '原材料 锂精矿'), (C, '库存商品 电池级碳酸锂'), (H, '库存商品 电池级氢氧化锂')]:
            a, _, b, _ = map(number, pattern(text, '^' + tag + (' ' + DEC)*4 + '$'))
            stock[t, label] = a
            require(stock.setdefault(('2021', label), b) == b, 'Opening detail changed')
    table, result = [], {'trade_supplier_spend_share_H1_pct': 100*supplement/total}
    for t, start in [('2022H1', '2021'), ('2022H2', '2022H1'), ('2022', '2021')]:
        for label in (C, H, 'raw'):
            a, b = stock[start, label], stock['2022' if t == '2022H2' else t, label]
            raw = label == 'raw'
            y, s = (None, None) if raw else supply[t, label][1:3]
            residual = None if raw else b-a-y+s
            error = None if raw else HALF*(6 if t == '2022H2' else 4)
            table.append(dict(period=t, item=label, opening_t=a, closing_t=b, output_t=y, sales_t=s,
                              purchases_t=qty if raw and t == '2022' else None, arrivals_t=None,
                              stock_residual_t=residual, residual_halfwidth_t=error))
            if not raw:
                result[('C' if label == C else 'H') + '_' + t + '_gap_t'] = residual
    result['purchase_based_disappearance_t'] = stock['2021', 'raw']+qty-stock['2022', 'raw']
    volume = supply['2022', C][1] + supply['2022', H][1]
    result['apparent_ratio'] = result['purchase_based_disappearance_t']/volume
    # The narrative opening balance differs from the two tables by 20 t. Keep it as a sensitivity.
    result['opening_discrepancy_t'] = stock['2021', 'raw'] - D('8311.85')
    result['min_excess_vs_8_t'] = (result['purchase_based_disappearance_t']
                                   - result['opening_discrepancy_t'] - 3*HALF - 8*(volume+2*HALF))
    return table, result


def constraint(c1, h1, cy, hy, exposure, *, via_stock=False):
    """FY - (1 + days2/days1) * H1. Retain shared H1 rounding error once with its full weight."""
    require(exposure > 0 and cy > c1 > 0 and hy > h1 > 0, 'Positive periods')
    dc = cy-(1+exposure)*c1
    dh = hy-(1+exposure)*h1
    # If reconstructed from sales plus inventory, June and H1 sales enter twice,
    # the shared December 2021 opening has coefficient exposure, and FY sales
    # and the December 2022 close enter once.
    eps = HALF*((4+3*exposure) if via_stock else (2+exposure))
    require(dc + eps < 0 < dh - eps, 'Direction not established')
    out = dict(exposure=exposure, C_delta=dc, H_delta=dh, delta_halfwidth=eps,
                C_growth_pct=100*dc/(exposure*c1), H_growth_pct=100*dh/(exposure*h1),
                break_even=(dh/-dc), break_even_min=(dh-eps)/(-dc+eps),
                break_even_max=(dh+eps)/(-dc-eps),
                extra_H_equiv_1=dh+dc, extra_H_equiv_1_min=dh+dc-2*eps,
                extra_H_equiv_2=dh+2*dc, extra_H_equiv_2_min=dh+2*dc-3*eps,
                growth_equal_pct=100*(dh+dc)/((h1+c1)*exposure),
                ore_fixed_min_t=7*(dh-eps)+8*(dc-eps),
                ore_fixed_max_t=8*(dh+eps)+7*(dc+eps))
    if not via_stock:
        out.update(ore_vary_min_t=7*(cy+hy-2*HALF)-((7+8*exposure)*(c1+h1+2*HALF)),
                   ore_vary_max_t=8*(cy+hy+2*HALF)-((8+7*exposure)*(c1+h1-2*HALF)))
    return out


def numeric(x):
    if isinstance(x, dict):
        return {k: numeric(v) for k, v in x.items()}
    return round(float(x), 8) if isinstance(x, D) else x


def run(directory):
    book, checks = extract(directory)
    sites, first = site_data(book)
    supply, salts = products(book)
    purchases, energy = resources(book)
    ledger, balances_summary = balances(book, supply)
    mid = date(2022, 7, 1)
    days1, days2 = (mid-date(2022, 1, 1)).days, (date(2023, 1, 1)-mid).days
    require((days1, days2) == (181, 184), 'Calendar')
    change = {}
    inputs = [supply[t, label][1] for t in ('2022H1', '2022') for label in (C, H)]
    for kind, factor in [('equal_halves', D(1)), ('per_day', D(days2)/days1)]:
        change[kind] = constraint(*inputs, factor)
        reconciled = [supply[t, label][1] + balances_summary[tag+'_'+t+'_gap_t']
                      for t in ('2022H1', '2022') for label, tag in ((C, 'C'), (H, 'H'))]
        # Sensitivity only: retain the primary reported production above.
        revision = constraint(*reconciled, factor, via_stock=True)
        for value in ('break_even_min', 'extra_H_equiv_2_min', 'H_delta', 'delta_halfwidth'):
            change[kind]['sales_stock_' + value] = revision[value]
    tabs = {'pages.csv': checks, 'plant.csv': sites, 'battery.csv': salts,
            'energy.csv': purchases, 'balances.csv': ledger,
            'restrictions.csv': [dict(clock=k, **row) for k, row in change.items()]}
    summary = numeric(dict(section=360, sources=len(book), checked_pages=len(checks),
                           site_and_group=first, contrast=change, utility=energy, inventory=balances_summary,
                           observed_site_monthly_arrivals=False, observed_site_hours=False, model_changed=False,
                           sha256_lf=fingerprints(FILES)))
    return summary, tabs


def verify(cert):
    check_hashes(cert, FILES)
    inventory = cert['inventory']
    require(cert['site_and_group']['equal_tonne_max_share_pct'] < 1, 'Plant comparison')
    require(all(abs(inventory['C_'+t+'_gap_t']) < 0.0001 and abs(inventory['H_'+t+'_gap_t']) > .03
                for t in ('2022H1', '2022H2', '2022')), 'Grade ledger')
    for item in cert['contrast'].values():
        require(item['break_even_min'] > 2 and item['sales_stock_break_even_min'] > 2 and
                item['ore_fixed_min_t'] > 0 and
                item['ore_vary_min_t'] < 0 < item['ore_vary_max_t'], 'Check scope of conditional bound')
    require(not any(cert[k] for k in ('model_changed', 'observed_site_hours', 'observed_site_monthly_arrivals')),
            'No structural inference')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    if not args.sources and not args.out and not args.publish:
        cert = read(OUT)
        verify(cert)
        print('Portable summary and source fingerprints OK. No local PDF check in this mode.')
        return
    require(args.sources and args.out, 'Supply --sources and --out')
    cert, tables = run(args.sources)
    verify(cert)
    finish(private_directory(args.out), cert, tables)
    if args.publish:
        write_json(OUT, cert)
    elif OUT.exists():
        require(cert == read(OUT), 'Published audit mismatch')
    print('Local documents and tables verified:', cert['sources'], cert['checked_pages'])


if __name__ == '__main__':
    main()
