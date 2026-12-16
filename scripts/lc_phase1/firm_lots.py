"""Check public lithium procurement, tolling, COGS and impairment records separately."""
import argparse
import csv
from datetime import date
from decimal import Decimal as D, ROUND_HALF_UP
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / 'references/lc_phase1_lots_20261216.json'
AUDIT = ROOT / 'docs/validation/lc_phase1_lots_20261216.json'
SSE = ['SSE23_ISSUER', 'SSE23_JUNE', 'SSE23_MARCH']
WAN = D(10000)


def check(value, issue):
    if not value:
        raise ValueError(issue)


def read():
    return json.loads(REG.read_text(encoding='utf8'))


def shift(start, end):
    a, b = (date.fromisoformat(x + '-01') for x in (start, end))
    return (b.year - a.year) * 12 + b.month - a.month


def rounded(x, step='0.01'):
    return D(x).quantize(D(step), rounding=ROUND_HALF_UP)


def review(r):
    files = r['files']
    check(set(files) == {*SSE, 'CNINFO20', 'CNINFO21'}, 'source set')
    for k, f in files.items():
        url = urlsplit(f['url'])
        host = 'static.sse.com.cn' if k in SSE else 'static.cninfo.com.cn'
        check(url.scheme == 'https' and url.netloc == host and url.path.lower().endswith('.pdf'), k)
        check(f['key'] == k and f['http'] == 200 and f['bytes'] > 0, k)
        check(re.fullmatch('[a-f0-9]{64}', f['sha256']), k)
        check(f['archive_date'].replace('-', '') in url.path.replace('-', ''), k)
        check(1 <= min(f['pdf_pages']) <= max(f['pdf_pages']) <= f['pages'], k)
        check(sorted(set(f['pdf_pages'])) == f['pdf_pages'], k)
    check(len({files[k]['case'] for k in SSE}) == 1, 'duplicate lot counted')
    s = r['svolt']
    check(s['ore_basis'] is None and s['grade_pct'] is None, 'other lot metadata leaked')
    check(s['ore_contract'] < s['processing_contract'] < s['ore_arrival_month']
          < s['other_lot']['contract'], 'batch sequence')
    check(s['processed_year'] == int(s['ore_arrival_month'][:4]), 'year of processing')
    tonnes, ore = D(s['product_t']), D(s['ore_t_approx'])
    exch = sum(s['swap_received_t_approx'])
    check(exch == s['swap_t'] < tonnes and s['later_delivery_includes_hydroxide'], 'swap scope')
    check(ore > tonnes > 0 and s['other_lot']['ore_t_approx'] != ore, 'separate contracts')
    fee = D(s['fee_wan_yuan']) * WAN
    per_kg = fee / (tonnes * 1000)
    check(rounded(per_kg) == D(s['fee_yuan_kg']), 'fee per kg vs total')
    check(rounded(fee / (tonnes * WAN)) == D(s['fee_wan_yuan_t']), 'fee per tonne vs total')
    diff = fee - D(s['fee_yuan_kg']) * tonnes * 1000
    cost = ore * s['ore_yuan_t_approx'] / tonnes
    orders = s['finished_product_orders']
    delays = []
    for order in orders:
        lag = [shift(order['quote'], m) for m in order['deliver']]
        check(0 < shift(order['quote'], order['order']) <= min(lag), 'future quote')
        delays.append(lag)
    check(delays == [[2, 3], [2]] and orders[0]['discount'] is None and
          D(orders[1]['discount']) == D('.88'), 'finished LC lag vs order date')
    check(shift(orders[0]['quote'], orders[0]['order']) == 2, 'order lag')
    j = {k: D(v) for k, v in r['jiangte_2019_wan_yuan'].items()}
    check(sum(j[k] for k in ('spodumene', 'mica', 'misc_materials', 'contract_loss')) ==
          j['direct_materials'], 'COGS subtotal')
    check(sum(j[k] for k in ('fuel', 'water_electricity', 'depreciation', 'other')) ==
          j['manufacturing'], 'factory overhead')
    gap = sum(j[k] for k in ('direct_materials', 'labor', 'manufacturing')) - j['cogs']
    check(abs(gap) <= D('.02'), 'rounding exceeds four half units of display precision')
    t = r['tinci']
    check(sum(map(D, t['ore_t'])) == D(t['total_t']), 'shipments')
    check(D(t['inventory_impairment_2019_wan']) + D(t['added_2020Q1_Q3_wan']) ==
          D(t['cumulative_wan']), 'inventory write-down')
    check(t['shipment_4_currency_consistency'] == 'unresolved', 'unverified FX')
    return dict(files=len(files), pages=sum(len(f['pdf_pages']) for f in files.values()),
                distinct_cases=len(set(f['case'] for f in files.values())), processed_lots=1,
                procurement_months_to_arrival=shift(s['ore_contract'][:7], s['ore_arrival_month']),
                gross_ore_ratio=str(rounded(ore / tonnes, '0.000001')),
                ore_arithmetic_yuan_t=str(rounded(cost)), fee_from_total_yuan_t=str(rounded(fee / tonnes)),
                fee_rounding_difference_yuan=int(diff), fee_half_step_yuan=int(tonnes * 5),
                sum_only_yuan_t=str(rounded(cost + fee / tonnes)),
                difference_from_swap_yuan_t=str(rounded(cost + fee / tonnes - s['swap_yuan_t'])),
                quote_to_delivery_months=delays, cogs_parts_less_total_wan=str(gap),
                cogs_ex_contract_loss_wan=str(j['cogs'] - j['contract_loss']),
                inbound_charges_wan=str(D(t['with_transport_testing_wan']) - D(t['purchase_wan'])),
                actual_unit_resource_cost=None, industry_calibration=False,
                direct_monthly_observations_added=0, commercial_series_published=False)


def page_pairs(folder, files):
    import pdfplumber
    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    audit = []
    pages = {}
    for key, f in files.items():
        pdf = folder / (key + '.pdf')
        check(pdf.stat().st_size == f['bytes'] and sha256(pdf.read_bytes()).hexdigest() == f['sha256'], key)
        out = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(pdf), '-'],
                                      stderr=subprocess.DEVNULL).decode('utf8').split('\f')
        check(len(out) - 1 == f['pages'], key)
        pages[key] = {}
        with pdfplumber.open(pdf, pages=f['pdf_pages']) as alternate:
            for page in alternate.pages:
                i = page.page_number
                left, right = [re.sub(r'\s+', '', s) for s in
                               (out[i-1], page.extract_text(x_tolerance=1))]
                check(left and left == right, (key, i, 'two parsers differ'))
                digest = sha256(left.encode('utf8')).hexdigest()
                audit.append(dict(文件=key, PDF页=i, 去空白字符数=len(left), 双引擎一致=True,
                                  去空白文本_SHA256=digest, 原件_SHA256=f['sha256'], 原址=f['url']+'#page='+str(i)))
                pages[key][i] = re.sub(r'8-[12]-\d+$', '', left)
        check(sorted(pages[key]) == f['pdf_pages'], key)
    return pages, audit


def matches(s, *chunks):
    for part in chunks:
        check(s.count(part) >= 1, 'missing context ' + part)


def extract(r, pages):
    s = r['svolt']
    quotes = []
    for name in SSE:
        blocks = list(pages[name].values())
        text = ''.join(blocks[:2])
        matches(text, '采购' + str(s['swap_t']) + '吨SQM碳酸锂，采购单价为13.19万元/吨',
                '2021年11月5日', '向Pilbara购买约9,626吨锂辉石，采购单价约为人民币1.01万元/吨',
                '2021年11月16日', '三方合作协议', '分别提供了约750吨和50吨SQM碳酸锂',
                '2022年2月，发行人从Pilbara采购的9,626吨锂辉石到达太仓港口',
                '部分碳酸锂按照一定比例折算成氢氧化锂', '2022年8月-2023年3月')
        if name == SSE[-1]:
            continue
        detail = ''.join(blocks[2:4])
        matches(detail, '预付人民币1.5亿元', '2022年10月和11月的供应量600吨', '37.08万元/吨',
                '签订采购订单前两个月（即2022年8月）', '2022年12月采购碳酸锂的数量为71吨',
                '采购价格为39.20万元/吨', '以交货月前两个月（即2022年10月）', '折扣系数0.88',
                '约9,626吨锂辉石加工为电池级碳酸锂', '该批锂辉石加工成1,019吨电池级碳酸锂，加工费为4.29万元/吨',
                '2022年9月', '约20,871吨锂辉石', '20,000吨锂辉石销售', '销售的锂辉石中氧化锂含量为5%')
        matches(blocks[4], '单位：万元', '湖南永杉锂业有限公司碳酸锂4,374.676.81%')
        matches(blocks[5], '碳酸锂湖南永杉锂业有限公司元/KG42.93')
        found = re.findall(r'2022年(8|10)月碳酸锂的不含税市场平均价格为(\d+\.\d+)万元/吨', detail)
        check([a for a, b in found] == ['8', '10'], 'quote month')
        rounded_reference = re.findall(r'乘以折扣系数后为(\d+\.\d+)万元/吨', detail)
        check(len(rounded_reference) == 1, 'reference display')
        quotes.append([D(b)*WAN for a, b in found] + [D(rounded_reference[0])*WAN])
    check(quotes[0] == quotes[1], 'two disclosures disagree')
    j = pages['CNINFO20']
    matches(j[23], '利用锂辉石、锂云母生产碳酸锂业务的营业成本构成', '单位：万元')
    names = ('直接材料', '锂云母', '锂辉石', '辅料', '合同损失', '直接人工', '制造费用', '燃料及动力', '水电费', '折旧', '其他', '合计')
    for label, key in zip(names, ('direct_materials','mica','spodumene','misc_materials','contract_loss',
                                 'labor','manufacturing','fuel','water_electricity','depreciation',
                                 'other','cogs'), strict=True):
        matches(j[23], label + format(D(r['jiangte_2019_wan_yuan'][key]), ',.2f'))
    matches(j[24], '包销锁价协议', '预计负债-合同损失')
    t = pages['CNINFO21']
    matches(t[21], '245,073.84吨', '125美元/吨', '93,672.00吨', '104元/吨', '338,745.84吨',
            '27,403.28万元', '检测费及运输费', '29,716.91万元')
    matches(t[22], '长期未用于生产或对外销售', '13,843.11')
    matches(t[23], '可变现净值', '10,595.82万元', '3,247.29万元', '13,843.11万元')
    return quotes[0]


def export(folder, r, stats, certificates, quotes):
    s = r['svolt']
    order1, order2 = s['finished_product_orders']
    price = D(order2['price_yuan_t'])
    calc = D(order2['discount']) * quotes[1]
    check(rounded(calc / WAN) * WAN == quotes[2], 'rounded reference price')
    discrepancy = price - calc
    check(abs(discrepancy) > 50 * (1 + D(order2['discount'])), 'revisit difference')
    rows = []
    def line(source, label, value, unit, scope):
        rows.append(dict(来源及PDF页=source, 核对项=label, 数值=value, 单位=unit, 口径=scope))
    lot = '蜂巢 353、363、451、453'
    line(lot, '购矿合同至到港', stats['procurement_months_to_arrival'], '月差', '合同至到港月份之差，未披露加工用时')
    line(lot, '矿石购入量', s['ore_t_approx'], '吨', '约数，未确认干湿基及品位')
    line(lot, '矿石合同单价', s['ore_yuan_t_approx'], '元/吨矿', '约数，2021年11月签约')
    line(lot, '当批电池级碳酸锂产出', s['product_t'], '吨', '2022年委托加工，非逐月数据')
    line(lot, '购矿量除以产出', stats['gross_ore_ratio'], '吨矿/吨产品', '批次比值，不替换干基单耗')
    line(lot, '购矿金额按产出摊分', stats['ore_arithmetic_yuan_t'], '元/吨产品', '按两项披露约数计算')
    line(lot, '委托加工单价', s['fee_yuan_kg'], '元/公斤产品', '受托方收取的服务费')
    line(lot, '委托加工总额', s['fee_wan_yuan'], '万元', '含受托方服务，费用结构未知')
    line(lot, '总额折合加工费', stats['fee_from_total_yuan_t'], '元/吨产品', '按披露产出量折算')
    line(lot, '披露总额减单价回算额', stats['fee_rounding_difference_yuan'], '元', '固定产出量，单价半档容许差为5095元')
    line(lot, '矿款和加工费简单合计', stats['sum_only_yuan_t'], '元/吨产品', '未拆工资折旧和服务利润，不用于校准')
    line('蜂巢 352–353', '收到用于置换的成品', s['swap_t'], '吨', '约750与50两批，不计入额外产出')
    line('蜂巢 352–353', '置换所涉采购价', s['swap_yuan_t'], '元/吨', '部分交付折成氢氧化锂')
    line(lot, '简单合计减置换价', stats['difference_from_swap_yuan_t'], '元/吨', '计价及数量口径待查，保留差额')
    line('蜂巢 363', '另批锂辉石采购量', s['other_lot']['ore_t_approx'], '吨', '2022年9月，转售批次不并入加工批次')
    line('江特 23–24', '两条路线合计营业成本', r['jiangte_2019_wan_yuan']['cogs'], '万元', '2019年销售口径')
    line('江特 23–24', '其中合同损失', r['jiangte_2019_wan_yuan']['contract_loss'], '万元', '尚未履行合同的预计损失')
    line('江特 23–24', '合计扣除合同损失', stats['cogs_ex_contract_loss_wan'], '万元', '仍含工资折旧和两条路线')
    line('江特 23–24', '分项加总减合计', stats['cogs_parts_less_total_wan'], '万元', '保留报表取整差')
    line('天赐 21–23', '原矿检测及运输差额', stats['inbound_charges_wan'], '万元', '原矿入库，第四船价格币种待核')
    line('天赐 21–23', '累计存货跌价准备', r['tinci']['cumulative_wan'], '万元', '2020年9月底，未按实际生产用量处理')
    orders = []
    for i, o in enumerate((order1, order2)):
        orders.append(dict(来源及PDF页='蜂巢 362–363',签约月=o['order'],交付月份='、'.join(o['deliver']),
            总量吨=o['quantity_t'],参考月份=o['quote'],月份依据=('签约月前两月','交货月前两月')[i],
            不含税参考均价元每吨=int(quotes[i]),披露采购价元每吨=o['price_yuan_t'],明示折扣=o['discount'],
            明示公式计算元每吨=calc if i else None,原文折后参考价元每吨=int(quotes[2]) if i else None,
            披露采购价减公式价元每吨=discrepancy if i else None,
            复核='保留差异，未识别原因' if i else '定金锁量锁价，未披露精确折扣系数'))
    folder.mkdir(parents=True, exist_ok=False)
    for file, table in [('披露原页核对', certificates), ('矿石加工及费用口径', rows), ('成品采购合同', orders)]:
        with (folder / (file + '.csv')).open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
    return dict(verified_pages=len(certificates), matched_quotes=True, reference_rounded_as_printed=True,
                purchase_differs_from_reference_beyond_unit_rounding=True,
                equivalent_ore_grade_available=False, actual_consumption_matched=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--originals', type=Path, help='Local PDF folder, requires pdftotext and pdfplumber')
    p.add_argument('--out', type=Path)
    opt = p.parse_args()
    check(bool(opt.originals) == bool(opt.out), 'provide both --originals and --out')
    r = read()
    stats = review(r)
    audit = json.loads(AUDIT.read_text(encoding='utf8'))
    check(stats == audit['arithmetic'], 'registry arithmetic')
    for name, h in audit['sha256_lf'].items():
        check(sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() == h, name)
    if opt.originals:
        pages, evidence = page_pairs(opt.originals, r['files'])
        local = export(opt.out, r, stats, evidence, extract(r, pages))
        check(local == audit['originals_check'], 'originals')
        for name, h in audit['local_output_sha256'].items():
            check(sha256((opt.out / name).read_bytes()).hexdigest() == h, name)
    print(json.dumps(dict(mode='originals' if opt.originals else 'registry_only', **stats)))


if __name__ == '__main__':
    main()
