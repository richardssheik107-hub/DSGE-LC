"""Offline source checks or local re-extraction of firm disclosures (Poppler 24.04)."""
import argparse
import csv
from collections import defaultdict
from datetime import date
from decimal import Decimal as D
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
NAME = 'lc_phase1_firm_cost_extra_20261216.json'
MANIFEST = ROOT / 'references' / NAME
AUDIT = ROOT / 'docs' / 'validation' / NAME
NUM = r'\d[\d,]*(?:\.\d+)?'
TAX = '未明确，未换税基'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_sources():
    files = json.loads(MANIFEST.read_text(encoding='utf8'))['files']
    require(len(files) == len({x['sha256'] for x in files.values()}) == 34, 'source set')
    for k, row in files.items():
        url = urlparse(row['url'])
        require(re.fullmatch('[A-Z0-9]+', k) and url.scheme == 'https'
                and url.hostname in {'static.cninfo.com.cn', 'static.sse.com.cn'}
                and url.path.lower().endswith('.pdf') and row['http'] == 200, k)
        require(row['period'] and row['author'] and row['title'] and row['bytes'] > 0
                and re.fullmatch('[0-9a-f]{64}', row['sha256']), k)
        require(date.fromisoformat(row['archive_date']).strftime('%Y%m%d') in url.path.replace('-', ''), k)
        pages = row['pdf_pages']
        require(pages == sorted(set(pages)) and 1 <= min(pages) <= max(pages) <= row['pages'], k)
    return files


def read_pages(folder, files):
    pages = {}
    for k, row in files.items():
        pdf = folder / (k + '.pdf')
        data = pdf.read_bytes()
        require(len(data) == row['bytes'] and sha(data) == row['sha256'], k + ' fingerprint')
        result = subprocess.check_output(['pdftotext', '-enc', 'UTF-8', '-layout', str(pdf), '-'])
        texts = result.decode('utf8').split('\f')
        require(len(texts) - 1 == row['pages'], k + ' pages')
        for page in row['pdf_pages']:
            pages[k, page] = texts[page - 1]
    return pages


def numbers(row):
    return [None if s == '-' else D(s.replace(',', '')) for s in re.findall(NUM + r'|(?<!\S)-(?!\S)', row)]


def line(text, pattern):
    found = [s for s in text.splitlines() if re.match(r'\s*' + pattern, s)]
    require(len(found) == 1, pattern)
    return found[0]


def match(text, pattern):
    hit = re.search(pattern, re.sub(r'\s+', '', text))
    require(hit, pattern)
    return tuple(D(s.replace(',', '')) for s in hit.groups())


def jiuling(pages, tables):
    p = {i: v for (k, i), v in pages.items() if k == 'JL23'}
    times = ('2022H1', '2021', '2020')
    require('净额确认采购额' in p[126] and '仪表计量' in p[127], 'JL scope')
    energy = []
    for n in (200, 201):
        energy += [numbers(row)[-3:] for row in p[n].splitlines()
                   if re.search(r'20(?:20|21) 年度|2022 年 1-6 月', row)
                   and re.search(r'\d+\.\d{2}\s*$', row)]
    require(len(energy) == 12, 'JL energy')

    def add(t, item, scale, unit, q, price, amount, ref):
        if q is None:
            require(item == '含锂矿石' and t == '2020' and amount is None and price is None, 'JL dash')
            return  # source dashes are not zeros
        qty = q * scale
        gap = qty * price - amount * 10000
        bound = D('.005') * (qty + scale * (price + D('.005')) + 10000)
        require(abs(gap) <= bound, f'JL displayed precision: {t} {item}')
        tables['九岭采购与消耗'].append(dict(期间=t, 物料=item, 范围='采购' if scale == 1 else '消耗',
            数量=qty, 单位=unit, 单价元=price, 金额万元=amount, 金额复算单价元=round(amount*10000/qty, 6),
            量价积减金额元=gap, 是否落在显示精度内=abs(gap) <= bound, 税基=TAX, 来源='JL23', 页码=ref))

    for item in ('含锂矿石', '锂云母精矿', '纯碱'):
        costs = numbers(line(p[199], item + r'\s'))
        pairs = numbers(line(p[200], item + r'\s'))
        require(len(costs) == len(pairs) == 8, item)
        for i, t in enumerate(times):
            add(t, item, 1, '吨', *pairs[2*i:2*i+2], costs[2*i], '199-200')
    for j, (name, unit) in enumerate(zip(['电力', '水', '天然气', '蒸汽'], ['千瓦时', '吨', '立方米', '吨'])):
        for i, t in enumerate(reversed(times)):
            qty, amount, price = energy[3*j+i]
            add(t, name, 10000, unit, qty, price, amount, 200 + j//2)

    for grade, page in [('电池级碳酸锂', 182), ('工业级碳酸锂', 183)]:
        block = p[page].split('销量（吨）', 1)[1]
        sold = numbers(block.splitlines()[0])
        revenue = numbers(line(block, grade + r'\s+销售收入'))
        cost = numbers(line(p[317], grade + r'\s'))[::2]
        output = numbers(line(p[182], '(?:其中：)?' + grade + r'\s+\d'))
        for i, t in enumerate(times):
            tables['九岭分品级产销'].append(dict(期间=t, 品级=grade, 产量吨=output[i], 销量吨=sold[i],
                销售收入万元=revenue[i], 主营成本万元=cost[i], 已售单位成本元每吨=round(cost[i]*10000/sold[i], 4),
                税基=TAX, 来源='JL23', 页码='182-183,317'))
    for i, t in enumerate(times):
        parts = {x: numbers(line(p[318], x + r'\s'))[2*i] for x in
                 ('直接材料', '直接人工', '动力费用', '制造费用', '销售运费', '合计')}
        gap = sum(amount for name, amount in parts.items() if name != '合计') - parts['合计']
        require(abs(gap) <= D('.03'), 'JL breakdown')
        tables['九岭主营成本'].append(dict(期间=t, 范围='公司主营含共生矿等', 单位='万元',
            **parts, 细项和减合计=gap, 税基=TAX, 来源='JL23', 页码=318))


def ganfeng(pages, tables):
    for year, n in enumerate((31, 24, 26, 30, 36, 24), 2020):
        k = f'GF{year%100}'
        text = pages[k, n]
        require('协议包销' in text and '上半年平均价格' in text and '下半年平均价格' in text, k)
        share, h1, h2 = numbers(line(text, '锂辉石 '))
        if year == 2025:
            require('折氧化锂' not in text and '零单' in text, k)
            tables['赣锋分母待核'].append(dict(期间='2025H1', 均价元=h1, 分母='未明',
                模式='协议包销及零单', 税基=TAX, 来源=k, 页码=n))
            continue
        require('折氧化锂' in text, k)
        tables['赣锋辉石半年均价'].append(dict(年=year, 上半年=h1, 下半年=h2, 单位='元/折氧化锂吨',
            全年采购额占采购总额百分比=share, 模式='协议包销', 税基=TAX, 来源=k, 页码=n))

    previous = {}
    for i, n in enumerate((180, 241, 188, 249, 190, 253, 181, 249, 196, 267, 181)):
        year = 2020 + i//2
        suffix = '' if i % 2 else 'H1'
        k = 'GF' + str(year)[2:] + suffix
        text = pages[k, n]
        for item in ('锂辉石', '蒸汽'):
            if item == '蒸汽' and i < 5:
                continue  # GF22H1 shows an approved limit without a current amount
            row = line(text, '.*采购' + item)
            values = numbers(row)
            if k == 'GF23' and item == '锂辉石':
                # Three columns wrap to a continuation line. Rejoin by column.
                lines = text.splitlines()
                pos = lines.index(row)
                a, b = numbers(lines[pos-1]), re.findall(r'\d+', lines[pos+1])
                require(len(a) == len(b) == 3, 'GF23 wrapped cells')
                values = [D(str(a[j]) + b[j]) for j in (0, 2)]
            require(len(values) >= 2 and values[0] > 0, k + item)
            key = (suffix, item)
            if key in previous:
                require(values[-1] == previous[key], k + ' comparative ' + item)
            previous[key] = values[0]
            partner = ('RIM' if i <= 5 else 'Mt Marion Lithium') if item == '锂辉石' else (
                '江西锋源' if i <= 7 else '锋源热能' if i == 8 else '江西锋源及其子公司')
            tables['赣锋关联采购'].append(dict(期间=str(year)+suffix, 关联方=partner,
                标的=item + ('等' if item+'等' in row else ''), 本期发生额元=values[0], 税基=TAX, 来源=k, 页码=n))

    for k, n in [('GF23H1',119), ('GF23',178), ('GF24H1',122), ('GF24',196), ('GF25H1',115)]:
        text = pages[k,n] + (pages[k,197] if k == 'GF24' else '')
        (amount,) = match(text, rf'预付锂辉石采购已结算待收回款项人民币({NUM})元')
        require(match(text, rf'对于已经收货结算的部分，待收回款项为(?:人民币)?({NUM})元') == (amount,), k)
        flat = re.sub(r'\s+', '', text)
        require('签署日价格预付' in flat and '收货时实际价格据实结算' in flat, k)
        tables['赣锋临时定价'].append(dict(期末='20'+k[2:4]+('-06' if k.endswith('H1') else '-12'),
            预付计价='签署日', 结算计价='实际收货时', 已结算待收回余额元=amount, 税基=TAX,
            来源=k, 页码='196-197' if k == 'GF24' else str(n)))
    (floor,) = match(pages['GF22',256], rf'从2020年开始，每年至少({NUM})公吨')
    require('参照市场价出售' in pages['GF22',256], 'RIM pricing')
    tables['赣锋包销约定'].append(dict(采购方='赣锋国际', 对方='RIM', 标的='锂辉石精矿',
        起始年=2020, 最低约定公吨每年=floor, 价格参照='市场价', 口径='年度最低量，另有可选部分。未观察逐笔执行。', 来源='GF22', 页码=256))



def zangge(pages, tables):
    def value(k, n, before, after):
        return match(pages[k,n], before + '(' + NUM + ')' + after)[0]

    reported = {'ZG22': value('ZG23H1IR', 7, '2022年平均销售成本', '元/吨'),
                'ZG24Q1': value('ZG24Q1IR', 2, '一季度碳酸锂平均销售成本为', '元/吨')}
    for key, n in [('ZG23H1',14), ('ZG23',26), ('ZG24H1',17), ('ZG24',33), ('ZG25H1',23)]:
        reported[key] = value(key, n, '碳酸锂平均售价.{1,36}?销售成本', '万?元/吨') * (10000 if key == 'ZG24' else 1)
    require(abs(reported['ZG23H1'] - value('ZG23H1IR', 7, '2023年上半年平均销售成本', '元/吨')) <= D('.5'), 'H1 IR')
    production = value('ZG22IR', 2, '2022年度碳酸锂单吨生产成本', '万元') * 10000
    tables['藏格生产成本'].append(dict(期间=2022, 企业='藏格锂业', 产品='碳酸锂',
        单吨生产成本元=production, 税基=TAX, 来源='ZG22IR', 页码=2, 类型='投资者问答，构成未拆分'))

    # Year to date. Never count a six- or nine-month cumulative amount as one quarter.
    qty = {}
    inventory = {}
    for key, n in [('ZG20',13), ('ZG21',30), ('ZG22',31), ('ZG23',29), ('ZG24',36)]:
        # Keep column boundaries. Flattening whitespace here joins adjacent years.
        qty[key] = tuple(numbers(line(pages[key,n], r'.*' + label + r'\s+吨\s+'))[0]
                         for label in ('生产量', '销售量'))
        page = 14 if key == 'ZG20' else n
        close, opening = numbers(line(pages[key,page], r'库存量\s+吨\s+'))[:2]
        gap = opening + qty[key][0] - qty[key][1] - close
        if key == 'ZG21':
            require(gap == numbers(line(pages[key,n], r'委托加工等出库\s+吨'))[0], 'outflows')
        else:
            require(gap == 0, key + ' inventory')
        inventory[key] = close, gap
    for key, n in [('ZG22Q1',6), ('ZG22Q3',6), ('ZG23Q1',7), ('ZG24Q3',9), ('ZG25Q3',7)]:
        fields = numbers(line(pages[key,n], r'碳酸锂\s+'))
        qty[key] = tuple(fields[:2])
        if len(fields) >= 4:
            reported[key] = fields[3]
    for key, n in [('ZG22H1',11), ('ZG23H1',14), ('ZG23Q3',7), ('ZG24Q1',8),
                   ('ZG24H1',17), ('ZG25Q1',7), ('ZG25H1',22)]:
        qty[key] = match(pages[key,n], rf'碳酸锂产量({NUM})吨.{{0,48}}?销量({NUM})吨')
    qty['ZG21H1'] = match(pages['ZG22H1',11], rf'碳酸锂产量.{{1,30}}?上年同期({NUM})吨.{{1,30}}?上年同期({NUM})吨')
    reported['ZG23Q3'] = numbers(line(pages['ZG23Q3',7], r'碳酸锂\s+'))[1]
    accounts = {}
    for key, n in [('ZG20',13), ('ZG21H1',13), ('ZG21',29), ('ZG22H1',20), ('ZG22',31),
                   ('ZG23H1',24), ('ZG23',29), ('ZG24H1',23), ('ZG24',35), ('ZG25H1',28)]:
        accounts[key] = numbers(line(pages[key,n], r'碳酸锂\s+[\d,.]+\s+[\d,.]+\s+-?[\d.]+%'))[:2]
    for key, (output, sold) in qty.items():
        month = {'Q1':'03', 'H1':'06', 'Q3':'09', '':'12'}[key[4:]]
        revenue, cost = accounts.get(key, (None, None))
        unit = cost/sold if cost else None
        avg = reported.get(key)
        if avg and unit:
            tolerance = D(50) if key == 'ZG24' else D(5).scaleb(avg.as_tuple().exponent-1)
            require(abs(avg - unit) <= tolerance,
                    key + ' unit cost')
        notes = {'ZG21': '库存差额对应委托加工等出库，见p30', 'ZG22': 'ZG23H1IR p7 平均销售成本', 'ZG24Q1': 'ZG24Q1IR p2 平均销售成本',
                 'ZG21H1': '产销量为ZG22H1 p11同期比较数，非当时披露核验'}
        close, gap = inventory.get(key,(None,None))
        tables['藏格年初累计'].append(dict(截止月='20'+key[2:4]+'-'+month, 产量吨=output, 销量吨=sold,
            年末库存吨=close, 年初库存加产量减销量减年末库存吨=gap, 营业收入元=revenue, 营业成本元=cost, 披露平均销售成本元每吨=avg,
            营业成本除销量元每吨=round(unit, 4) if unit else None, 税基=TAX, 来源=key, 附加来源=notes.get(key,'')))
    tables['藏格年初累计'].sort(key=lambda row: row['截止月'])
    for year, key, n, column in [(2022,'ZG23',30,2), (2023,'ZG23',30,0), (2024,'ZG24',36,0)]:
        mat, energy = [numbers(line(pages[key,n], '碳酸锂产品\\s+' + label))[column] for label in ('直接材料','能源')]
        cost = accounts['ZG'+str(year)[2:]][1]
        for label, part in [('直接材料',mat), ('能源',energy)]:
            cells = numbers(line(pages[key,n], '碳酸锂产品\\s+' + label))
            require(abs(part*100/cost - cells[column+1]) <= D('.005'), label)
            if year == 2023:
                require(part == numbers(line(pages['ZG24',36], '碳酸锂产品\\s+' + label))[2], label)
        tables['藏格营业成本分项'].append(dict(年=year, 直接材料元=mat, 能源元=energy,
            营业成本元=cost, 未列明余项元=cost-mat-energy, 税基=TAX, 来源=key, 页码=n))
    rows = quarters(qty)
    require('先行停产' in pages['ZG25H1',24] and '正式复产' in pages['ZG25Q3',8], 'Q3 interruption')
    rows[-1]['备注'] = '本季发生停产，复产在样本期后。见ZG25H1 p24与ZG25Q3 p8。'
    tables['藏格单季产销'] = rows


def quarters(qty):
    rows = []
    for year in range(2022, 2026):
        prior = None
        for q, suffix in enumerate(('Q1','H1','Q3',''), 1):
            if (year, q) == (2025, 4):
                break
            key = 'ZG' + str(year)[2:] + suffix
            output, sold = qty[key]
            if prior:
                output -= qty[prior][0]
                sold -= qty[prior][1]
            require(min(output, sold) >= 0, 'negative difference ' + key)
            rows.append(dict(季度=f'{year}Q{q}', 产量吨=output, 销量吨=sold,
                             来源=key, 扣除累计来源=prior, 备注=''))
            prior = key
    return rows


def build(folder, files):
    pages = read_pages(folder, files)
    tables = defaultdict(list)
    for loader in (jiuling, ganfeng, zangge):
        loader(pages, tables)
    output = {}
    for name, rows in tables.items():
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        output[name+'.csv'] = (buffer.getvalue().encode('utf-8-sig'), len(rows))
    return output


def verify(files):
    audit = json.loads(AUDIT.read_text(encoding='utf8'))
    for path in (MANIFEST, Path(__file__)):
        normalized = path.read_bytes().replace(b'\r\n', b'\n')
        require(sha(normalized) == audit['sha256_lf'][path.name], path.name)
    require(audit['pdf_count'] == len(files) and len(audit['local_tables']) == 12
            and audit['pages_listed'] == sum(len(d['pdf_pages']) for d in files.values()), 'coverage')
    for name, summary in audit['local_tables'].items():
        require(name.endswith('.csv') and summary['rows'] > 0
                and re.fullmatch('[0-9a-f]{64}', summary['sha256']), name)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', type=Path, help='Private directory with <key>.pdf files; writes checked CSVs there')
    args = parser.parse_args()
    files = read_sources()
    audit = verify(files)
    if not args.local:
        print('Public metadata and fingerprints only. No source PDFs or values checked.')
        return
    output = build(args.local, files)
    require({k: dict(sha256=sha(v), rows=n) for k, (v,n) in output.items()} == audit['local_tables'],
            'table discrepancy; no tables written')
    for name, (data, _) in output.items():
        (args.local / name).write_bytes(data)
    print(f'Replayed {len(files)} PDFs and matched {len(output)} local tables.')


if __name__ == '__main__':
    main()
