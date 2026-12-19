"""Separate LC contract quantities, delivery, payment and use. Volumes are in tonnes."""
from datetime import date
import argparse
from pathlib import Path
import re


from . import price_clock as pc
from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     measurement, private_directory, read, require)

SCOPE = HERE / 'lot_terms_scope.json'
CAT = ROOT / 'references/lc_evidence_lot_terms_20261220.json'
OUT = VERIFY / 'lc_evidence_lot_terms_20261220.json'
OLD = ROOT / 'references/lc_evidence_feed_window_20261219.json'
FILES = [*pc.FILES, pc.OUT, SCOPE, CAT, OLD, ROOT / 'docs/06_equation_chain.md', Path(__file__).resolve()]
PLAN = read(SCOPE)


def archive(base, src):
    import pypdfium2 as pdf
    paths = {}
    for name, r in read(CAT)['sources'].items():
        folder = src
        if name == 'LFP_WANRUN_2022':
            folder = base / '联合检验_20261219/物量/原件'
            require(r['sha256'] in OLD.read_text('utf8'), 'Previously acquired filing')
        path = folder / r['file']
        require(path.stat().st_size == r['size'] and digest(path) == r['sha256'], name)
        paths[name] = path

    def text(name, *pages):
        results = []
        with pdf.PdfDocument(paths[name]) as doc:
            for n in pages:
                page = doc[n-1]
                t = page.get_textpage()
                results.append(re.sub(r'[\s,]', '', t.get_text_bounded()))
                t.close()
                page.close()
        return '|'.join(results)
    return text


def confirm(text, *items):
    for s in items:
        require(s in text, 'PDF mismatch at '+s)


def numbers(text, pattern):
    match = re.search(pattern, text)
    require(match, pattern)
    return [float(x) for x in match.groups()]


def wukuang(text):
    origin = text('wm_order', 2, 3)
    confirm(origin, '2024年1月1日至2024年12月31日', '每月供应数量以原告发出的订单为准',
            '用于冲抵原告每月的部分应付货款', '2024年1-8月按时按量', '9月-10月期间',
            '交货数量远低于订单约定数量')
    floor, order = numbers(origin, r'总量不低于(\d+)吨电池级.*8月，原告向被告发送《采购订单》要求被告9月交付(\d+)吨')
    claim = re.findall(r'返还预付款([\d.]+)元，并支付违约金([\d.]+)元', origin)
    require(len(claim) == 2, 'Two plaintiffs')
    requested = sum(float(x) for row in claim for x in row)
    close(requested, numbers(origin, r'上述费用合计([\d.]+)元')[0])
    confirm(text('wm_judge', 2), '一、解除湖南长远锂科新能源有限公司')
    confirm(text('wm_appeal', 1), '《民事上诉状》')
    verdict = text('wm_final', 2, 3)
    confirm(verdict, '维持湖南省长沙市中级人民法院（2025）湘01民初52号民事判决第一项')
    due = list(map(float, re.findall(r'返还预付款([\d.]+)元', verdict)))
    fees = list(map(float, re.findall(r'支付(?:未执行部分金额10%的)?违约金([\d.]+)元', verdict)))
    require(len(due) == 2 and len(fees) == 3, 'Judgment items')
    execution = text('wm_latest', 2, 3)
    confirm(execution, '受理案件通知书', '未执行部分金额10%的违约金')
    claims = list(map(float, re.findall(r'返还预付款([\d.]+)元', execution)))
    received = list(map(float, re.findall(r'已收到([\d.]+)元', execution)))
    require(len(claims) == len(received) == 2, 'Execution filing')
    for d, c, r in zip(due, claims, received):
        close(d, c+r)
    return dict(annual_min_t=floor, august_order_september_due_t=order, september_receipt_t=None,
                share_of_uniform_month=order/(floor/12), requested_yuan=round(requested, 2),
                principal_change=round(due[0]-float(claim[0][0]), 2), penalty_yuan=round(sum(fees), 2),
                awarded_ex_interest=round(sum(due)+sum(fees), 2),
                received_principal=sum(received), remaining_requested_principal=round(sum(claims), 2))


def monthly(base):
    m = pc.validate(read(pc.OUT))
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核', 'daily_local.csv', '计算结果')
    p = {r['date']: float(r['P']) for r in daily if r['P']}
    require(len(daily) == m['n'] and len(p) == m['nonempty'], 'Duplicate or missing quote')
    prices = {}
    for k, n in PLAN['quote_month_days'].items():
        vals = [v for d, v in p.items() if d[:7] == k]
        require(len(vals) == n and min(vals) > 0, 'Monthly coverage')
        prices[k] = dict(month=k, days=n, minimum=min(vals), mean=sum(vals)/n, maximum=max(vals))
    return prices, p


def exposure_limits(amount, price, scenario):
    require(amount > scenario['amount_halfstep_cny'] and price['minimum'] > 0, 'Positive scenario')
    out = []
    half = scenario['amount_halfstep_cny']
    for discount in scenario['discounts']:
        for factor in scenario['tax_scenarios']:
            out.append(dict(discount=discount, amount_factor=factor,
                            lower=(amount-half)*factor/(discount*price['maximum']),
                            center=amount*factor/(discount*price['mean']),
                            upper=(amount+half)*factor/(discount*price['minimum'])))
    return out


def tianli(text, base):
    prices, daily = monthly(base)
    case = text('ht_a', 27, 28, 29)
    check = text('ht_audit', 28, 29, 30)
    for p in [case, check]:
        confirm(p, '2022年10月27日', '含税单价57.00万元/吨，购买30吨电池级碳酸锂',
                '2022年11月12日前到货', '2023年4月20日前', '未在合同约定期限内发货', '2022年11月29日',
                '将交易数量变更为15吨', '交货时市场价格为基础协商确定',
                '2024年1月30日供货10吨电池级碳酸锂，含税金额83.42万元',
                '2024年4月13日供货5吨氢氧化锂，含税金额45.00万元', '726.58万元',
                '2023年10月17日', '2023年11月-2024年1月', '100±50吨/月', '均价乘以0.93',
                '2023年12月到货金额220.39万元', '2023年12月25日', '取消框架协议',
                '月均价9折结算', '387.98万元', '337.68万元')
    confirm(case, '1710.00万元', '预付855.00万元', '预付608.38万元', '2023年3月21日签订补充协议',
            '由16.40万元/吨快速下跌至9.90万元/吨', '已供货5吨，含税金额50.30万元')
    close(30*57, 1710)
    close(855-83.42-45, 726.58)
    close(387.98-50.30, 337.68)
    close(daily['2023-11-01'], 164000)
    close(daily['2023-12-25'], 99000)
    s = PLAN['stress']
    price_min_ratio = (570000-s['amount_halfstep_cny'])/prices['2022-11']['maximum']
    price_max_ratio = ((834200+s['amount_halfstep_cny'])/(10-s['quantity_halfstep_t'])
                       /prices['2024-01']['minimum'])
    amount_error = 6083800-2203900-3879800
    require(abs(amount_error) <= 3*s['amount_halfstep_cny'], 'Rounding allowance')
    limits = exposure_limits(2203900, prices['2023-12'], s)
    center = next(x['center'] for x in limits if x['discount'] == .93 and x['amount_factor'] == 1)
    hi = max(x['upper'] for x in limits)
    gap_days = (date(2024, 1, 30)-date(2022, 11, 12)).days
    return dict(original_order_t=30, revised_t=15, late_lc_t=10, separate_hydroxide_t=5,
                days_from_original_due_date=gap_days, common_multiplier_possible=price_min_ratio <= price_max_ratio,
                dec_under_initial_formula_t=round(center, 2), dec_stress_high_t=round(hi, 2),
                dec_conditional_shortfall_t=round(50-hi, 2), dec_disclosed_t=None,
                prepay_difference_yuan=amount_error), {
                    'quotes.csv': list(prices.values()), 'amount_scenarios.csv': limits,
                    'relative_price.csv': [dict(initial_min=price_min_ratio, delivered_max=price_max_ratio)]}


def fangyuan(text):
    initial = text('fr_sign', 1, 2, 4, 5)
    confirm(initial, '不低于1万吨', '1.5万吨（上下浮动10%）', '不作为正式业务合作承诺',
            '碳酸锂M合约', '结算单价格为准', '期货盘面价格+升贴水')
    confirm(text('frh1', 46, 47), '均为供货预计数量，实际执行以采销合同或采购订单为准')
    for data in [text('fr_a', 9, 10), text('fr_f', 10, 11)]:
        confirm(data, '碳酸锂6000.001233.5920.56%', '1.5万吨/年（±10%）以采购订单为准',
                '不低于10000吨以采购订单为准', '长协订单按每月实际下单为准',
                '截至2025年3月31日', '碳酸锂300.002188.50')
    q1, book = 1233.59, 300
    confirm(text('fr24', 33), '碳酸锂吨4654.364960.4356.00')
    annual = text('fr25', 31, 35)
    confirm(annual, '2.4万吨电池级碳酸锂', '产销量情况不包含加工部分')
    q, sales, stock = numbers(annual, r'碳酸锂吨(\d+\.\d{2})(\d+\.\d{2})(\d+\.\d{2})')
    total, = numbers(annual, r'碳酸锂（含加工）的产量为([\d.]+)吨')
    opening = 56
    planned = 10000+15000*.90
    supply_upper = q1+opening+(total-q)
    return dict(plan_low_t=planned, nominal_capacity_t=24000, uniform_q_t=planned/4,
                q1_output_t=q1, book_t=book, annual_ex_toll_sales_t=sales, total_output_t=total,
                q1_generous_upper_t=round(supply_upper, 2),
                q1_conditional_gap_t=round(planned/4-supply_upper, 2),
                sales_over_plan_pct=round(sales/planned*100, 2),
                unassigned_flow_t=round(opening+q-sales-stock, 2))


def zhongkuang(text):
    p = text('zk_contract', 182, 183)
    confirm(p, '合同12018.3-2018.9800770.67', '合同22018.10-2019.718001440.78',
            '合同32019.1-2019.1224002400.00120001415.14', '合同42019.8-2020.1600522.123150698.74',
            '产能逐渐爬坡', '合同3已执行完毕', '2020年1月按约交付', '698.43万元',
            '19879.56', '17712.82', '2113.88-52.86')
    close(1415.14+698.74, 2113.88)
    close(-52.86+19879.56-17712.82, 2113.88)
    panel = []
    for no, (qty, actual) in enumerate([(800, 770.67), (1800, 1440.78),
                                         (2400, 2400.), (600, 522.12)], start=1):
        panel.append(dict(contract=no, agreed_t=qty, actual_to_201912_t=actual,
                          censored=no == 4, pct=round(actual/qty*100, 3) if no < 4 else None))
    return panel, dict(full_volume_with_prepay_wan=1415.14,
                       text_vs_table_yuan=round((698.43-698.74)*10000),
                       final_amounts_not_inferred=True)


def events():
    # Only physically disclosed quantities. No allocation of annual tonnage or advances.
    def row(key, source, signed, due, kind, product='LC', order=None, floor=None,
            ceiling=None, delivered=None, timed=None, changed=None):
        return dict(key=key, source=source, agreed_or_disclosed=signed, date_or_window=due,
                    kind=kind, product=product, specified_t=order, floor_t=floor,
                    ceiling_t=ceiling, reported_supply_t=delivered, original_deadline_met=timed,
                    subsequent_change=changed, production_input_t=None)

    return [
        row('WM', 'wm_order:2', 'undated', '2024', 'annual_minimum', floor=24000),
        row('WM', 'wm_order:2', '2024-08', '2024-09', 'order', order=1500),
        row('TL', 'ht_a:27-28', '2022-10-27', 'before 2022-11-12', 'order',
            order=30, timed=False, changed='volume_price_due_date'),
        row('TL', 'ht_a:28', '2022-11-29', 'undated', 'revised', order=15,
            changed='2023-03-21 repriced and delivery rescheduled'),
        row('TL', 'ht_a:28', '2023-03-21', 'before 2023-04-20', 'renegotiated'),
        row('TL', 'ht_a:28', '2024-06-21', '2024-01-30', 'reported_supply', delivered=10),
        row('TL', 'ht_a:28', '2024-06-21', '2024-04-13', 'reported_supply', 'LiOH', delivered=5),
        row('HT', 'ht_a:29', '2023-10-17', '2023-11 to 2024-01', 'monthly_framework',
            floor=50, ceiling=150, changed='cancelled 2023-12-25'),
        row('HT', 'ht_a:29', '2024-06-21', '2023-12', 'arrival_value_only'),
        row('HT', 'ht_a:29', '2024-06-21', 'undated', 'later_supply', delivered=5),
        row('FY', 'fr_a:10', '2025-05-24', '2025-03-31', 'open_orders', order=300),
        row('JT', 'jt_intent:3', '2021-09-14', 'undated', 'monthly_conditional_intent', floor=500),
        row('WH', 'wh_letter:34', '2020-08-07', '2020-05 to 2021-04',
            'annual_adjustable_monthly', floor=1500),
    ]


def compute(base, src):
    text = archive(base, src)
    confirm(text('jt_intent', 2, 3), '在产能允许的情况下', '不低于500吨', '在正式合同中进一步')
    confirm(text('wh_letter', 33, 34), '不低于1500吨', '月度需求数量按丙方需求进行调整')
    p = text('LFP_WANRUN_2022', 97, 98)
    confirm(p, '实际入库数量（吨）//', '部分依据市场价格单独定价', '实际到货时间晚于合同签订时间')
    shares = list(map(float, re.findall(r'([\d.]+)%', p.split('本期碳酸锂入库总数量比例')[1])[:6]))
    wu = wukuang(text)
    tl, tables = tianli(text, base)
    fr = fangyuan(text)
    panel, note = zhongkuang(text)
    tables['contract_cutoff.csv'] = panel
    tables['order_events.csv'] = events()
    tables['locked.csv'] = [dict(period=k, receipt_share_pct=v) for k, v in zip(
        ['2020-09', '2020Q4', '2021Q1', '2021Q2', '2021Q3', '2021Q4'], shares)]
    return dict(wukuang=wu, tianli=tl, fangyuan=fr, procurement=panel, balances=note,
                locked_receipt_pct=shares, direct_monthly_model_observations=0), tables


def validate(r):
    check_hashes(r, FILES)
    require(r['design'] == PLAN, 'Study scope')
    m = r['summary']
    src = read(CAT)['sources']
    require(len(src) == 23 and len({v['sha256'] for v in src.values()}) == 23 and
            sum(v['used'] for v in src.values()) == 17 and all(
                v['status'] == 200 and v['pdf_pages'] and v['unit'] and v['period_frequency']
                and len(v['sha256']) == 64 for v in src.values()), 'Source audit')
    a, b, c = m['wukuang'], m['tianli'], m['fangyuan']
    close(a['annual_min_t'], 24000)
    close(a['august_order_september_due_t'], 1500)
    close(a['share_of_uniform_month'], .75)
    close(a['awarded_ex_interest'], 180560894.43)
    close(a['principal_change'], -240)
    close(a['awarded_ex_interest']-a['penalty_yuan'],
          a['received_principal']+a['remaining_requested_principal'])
    require(a['september_receipt_t'] is None and b['dec_disclosed_t'] is None
            and m['direct_monthly_model_observations'] == 0, 'Do not impute monthly consumption')
    close(b['days_from_original_due_date'], 444)
    require(b['late_lc_t'] == 10 and b['separate_hydroxide_t'] == 5 and
            b['dec_under_initial_formula_t'] < b['dec_stress_high_t'] < 50 and
            not b['common_multiplier_possible'], 'Revisions and products')
    close(c['q1_conditional_gap_t'], 3569.66)
    close(c['q1_conditional_gap_t'], c['plan_low_t']/4-c['q1_generous_upper_t'])
    close(b['dec_conditional_shortfall_t'], 50-b['dec_stress_high_t'])
    close(c['unassigned_flow_t'], 48.07)
    require([x['censored'] for x in m['procurement']] == [False]*3+[True]
            and m['procurement'][-1]['pct'] is None, 'Last contract still open at cutoff')
    for item in m['procurement'][:-1]:
        close(item['pct'], item['actual_to_201912_t']/item['agreed_t']*100, .0005)
    close(m['balances']['text_vs_table_yuan'], -3100)
    require(m['locked_receipt_pct'] == [39.59, 97.08, 76.40, 36.41, 32.03, 16.53], 'Lock ratios')
    return m


def run(base, src, out):
    sig = fingerprints(FILES)
    summary, tables = compute(base, src)
    r = dict(design=PLAN, sha256_lf=sig, summary=summary)
    validate(r)
    return finish(private_directory(out), r, tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'src', 'out'):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    require(bool(args.base) == bool(args.src) == bool(args.out), 'Supply all paths or none')
    r = run(args.base, args.src, args.out) if args.base else read(OUT)
    print(validate(r)['tianli'])
