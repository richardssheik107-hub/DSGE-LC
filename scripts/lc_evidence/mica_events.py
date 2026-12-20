"""Read back the dated mica-chain evidence in the five months selected by 65c."""
import argparse
from datetime import datetime
from decimal import Decimal
from pathlib import Path
import re

from . import route_calendar as calendar
from .record import (ROOT, VERIFY, check_hashes, digest, finish, fingerprints,
                     private_directory, read, require, write_json)


REF = ROOT/'references/lc_evidence_mica_events_20261220.json'
OUT = VERIFY/'lc_evidence_mica_events_20261220.json'
EARLY = ROOT/'references/lc_evidence_restart_event_20261220.json'
SMM = VERIFY/'lc_evidence_order_language_20261220.json'
FILES = [Path(__file__).resolve(), REF, calendar.OUT, EARLY, SMM]
MONTHS = ('2023-04', '2023-05', '2023-06', '2024-03', '2024-04')
PLAN = dict(selection='65c average price × three-route monthly total, top signed months',
            purpose='Retrospective named evidence, not a sample of monthly plant outcomes',
            cutoff='Release by end of anchor month, not availability when production was set',
            unavailable=['monthly matched orders, receipts and output', 'free carbonate stocks',
                         'restart day and line tonnage for the interviewed firms'])

# Each row anchors a dated disclosure to a question. The reference period can be broader.
# Keep proposed actions, reported operations and retrospective balances distinct.
EVENTS = [
    ('2023-04', '永兴材料', 'yx230321.pdf', '2022年报', 'rule', '全年计划分为月度计划，销售长短单并用'),
    ('2023-04', '永兴材料', 'yc0406.html', '04-06', 'statement', '受访者称生产正常'),
    ('2023-04', '江特电机', 'yc0406.html', '04-06', 'statement', '部分停线，提及需求和库存，未指明工艺'),
    ('2023-04', '江特电机', 'jt0715.pdf', '2023H1', 'review', '消化前期外购资源，自有矿阶段性减供'),
    ('2023-04', '江特电机', 'jt0830.pdf', '2023H1', 'review', '半年报亦提及前期外购资源消化'),
    ('2023-04', '江西领辉', 'wlcorp0822.pdf', '01–04', 'balance', '锂云母上交、自销和月末库存'),
    ('2023-04', '江西领辉', 'wl0822.pdf', '04-30', 'contract', '多数销售单已履行，代加工合同仍在履行'),
    ('2023-05', '江特电机', 'yc0519.html', '05-19', 'plan', '云母提锂线拟继续生产，未披露复产日'),
    ('2023-05', '江特电机', 'jt0519.pdf', '05-19', 'statement', '自采与外购并存，品位影响产能'),
    ('2023-05', '金德锂', 'mica0523.pdf', '05-23', 'plan', '中试线取得订单，新线量产为预期'),
    ('2023-05', '江西领辉', 'wl0822.pdf', '05–06', 'review', '跨两月择机销售，未拆分逐月数量'),
    ('2023-06', '永兴材料', 'yx230829.pdf', '2023H1', 'rule', '长单和零单定价不同，原料、产能和订单共同排产'),
    ('2023-06', '江西领辉', 'wlcorp0822.pdf', '06-30', 'balance', '六月末锂云母存量'),
    ('2023-06', '金德锂', 'mica0630.pdf', '06-30', 'progress', '新线待验收和许可，储备原料'),
    ('2023-06', '宜丰金丰', 'kly0629.pdf', '06-29', 'progress', '一期安装调试，预计七月生产'),
    ('2023-06', '宜丰金丰', 'kly0829.pdf', '07-28', 'follow_up', '后续披露爬坡，不能回填六月'),
    ('2023-06', '宜丰金丰', 'jh1001.pdf', '2023Q2–Q4', 'follow_up', '二季度建设延迟，十月始产出碳酸锂'),
    ('2024-03', '永兴材料', 'yx0119.pdf', '01-19', 'contract', '框架锁量不锁价，参照现货平台'),
    ('2024-03', '志存锂业', 'st0325.html', '03-25报道', 'visit', '厂外走访，未证实停产'),
    ('2024-03', '宜丰金丰', 'jh1001.pdf', '2024Q1', 'review', '库存云母和自有矿供料，三月完成焙烧设备改造'),
    ('2024-03', '江西金岭', 'js0423.pdf', '2024Q1', 'balance', '季度精矿产销和期末存量'),
    ('2024-03', '永兴材料', 'yx0430.pdf', '2024Q1', 'review', '季度碳酸锂销量，未分月'),
    ('2024-04', '宜春银锂', 'cs0416.html', '04-16报道', 'visit', '现场有作业，员工称二期部分部门缩时'),
    ('2024-04', '永兴材料', 'yx0430.pdf', '04-30', 'contract', '回顾年初约定月交货量，未披露履约量'),
    ('2024-04', '永兴材料', 'yx240430.pdf', '2023年报', 'rule', '上年同类生产安排和实物产销存'),
    ('2024-04', '永兴材料', 'yx0830.pdf', '2024H1', 'rule', '重述生产协调和长短单差异'),
    ('2024-04', '永兴材料', 'yx250325.pdf', '2024年报', 'follow_up', '年度销售方针与实物表，未披露自由库存'),
    ('2024-04', '宜丰金丰', 'jh1001.pdf', '2024Q2', 'plan', '预计二季度恢复，未确认四月复产或到货'),
]


def selection(info):
    top = info['cases']['average']['top']['monthly']
    ranks = {clock: top[clock]['months'] for clock in ('now', 'lag')}
    require(ranks == {'now': ['2023-04', '2024-03', '2023-05'],
                      'lag': ['2023-06', '2024-04', '2023-04']}, '65c selection changed')
    return ranks


def timeline(src):
    rows = []
    for month, firm, key, period, kind, finding in EVENTS:
        r = src[key]
        require(r['category'] != 'industry', 'Cannot name a firm from an industry release')
        release = datetime.fromisoformat(r['date_bjt']).date().isoformat()
        if key.endswith('.pdf'):
            require('/'+release+'/' in r['url'], 'Disclosure date')
        rows.append(dict(month=month, firm=firm, scope=period, kind=kind, finding=finding,
                         source=key, release=release, by_end=release[:7] <= month))
    require({r['month'] for r in rows} == set(MONTHS), 'Coverage')
    return rows


def industry(src):
    old = {r['month']: r for r in read(SMM)['source']}
    result = []
    for month in MONTHS:
        key = 'SMM'+month[2:].replace('-', '')+'.html'
        r, v = src[key], old[month]
        require(r['category'] == 'industry' and r['date_bjt'] == v['issue']
                and r['date_bjt'][:7] > month and r['sha256'] == v['sha256']
                and r['url'] == v['url'], 'SMM vintage')
        result.append(dict(month=month, source=key, release=r['date_bjt']))
    return result


def originals(base, e, src):
    import pypdfium2 as pdf
    from bs4 import BeautifulSoup

    roots = dict(new=e/'云母企业核查/原件', restart=e/'复产事件/原件',
                 smm=base/'第一阶段_产业依据与方程检验/研究复核/来源原件')
    data = {}
    for name, r in src.items():
        p = roots[r['collection']]/name
        require(p.stat().st_size == r['bytes'] and digest(p) == r['sha256'], name)
        if p.suffix == '.html':
            data[name, '0'] = BeautifulSoup(p.read_bytes(), 'html.parser').get_text()
        else:
            with pdf.PdfDocument(p) as doc:
                for num in r['markers']:
                    page = doc[int(num)-1]
                    tx = page.get_textpage()
                    try:
                        data[name, num] = tx.get_text_bounded()
                    finally:
                        tx.close()
                        page.close()
        for num, markers in r['markers'].items():
            text = re.sub(r'\s+', '', data[name, num])
            require(markers and all(w in text for w in markers), f'{name} p{num}')
    return data


VALUE = r'((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2})'


def number(text, prefix, suffix=''):
    hits = re.findall(re.escape(prefix)+VALUE+re.escape(suffix), text)
    require(len(hits) == 1, 'Missing or ambiguous '+prefix)
    return Decimal(hits[0].replace(',', ''))


def stock(table, note):
    """First column of the Jan–Apr ore table. Only the June balance is observed later."""
    require('2023年1-4月' in table and '截至6月30日' in note, 'Ore reference periods')
    initial = number(table, '期初库存（1）')
    produced = number(table, '产量（2）')
    released = number(table, '上交及销量合计（3）')
    returned = number(table, '上交量（代加工）')
    own = number(table, '销量（自产自销）')
    apr = number(table, '期末库存（4）=（1）+（2）-（3）')
    jun = number(note, '锂云母库存量为', '吨')
    require(initial+produced-released == apr and returned+own == released > 0
            and apr > 0, 'Ore quantity balance')
    share = round(100*returned/released, 2)
    change = round(100*(jun-apr)/apr, 2)
    require(share == number(table, '上交量（代加工）占比', '%')
            and change == -number(note, '较4月末下降', '%'), 'Ore denominators')
    return dict(unit='t mica', start_t=float(initial), jan_apr_output_t=float(produced),
                jan_apr_delivery_t=float(released), returned_to_principals_t=float(returned),
                own_sales_t=float(own), return_share_of_deliveries_pct=float(share),
                apr_end_t=float(apr), jun_end_t=float(jun), may_jun_change_t=float(jun-apr),
                may_jun_change_pct=float(change))


def advances(text):
    def balance(period):
        head = period+'预付账款前五名'
        require(text.count(head) == 1, 'Advance date')
        return number(text.split(head)[1].split('合计')[0], '江西兴锂科技有限公司', '锂云母货款')

    dec, mar = balance('2023年12月'), balance('2024年03月')
    return dict(unit='CNY 10000', counterparty='江西兴锂科技有限公司',
                dec_2023=float(dec), mar_2024=float(mar), change=float(mar-dec))


ANNUAL = [
    (2022, 'yx230321.pdf', '20', '锂盐制造业'),
    (2023, 'yx240430.pdf', '22', '锂矿采选及锂盐制造业'),
    (2024, 'yx250325.pdf', '21', '锂电新能源业务'),
]


def annual(raw):
    """Use actual column spacing. A reporting segment is not a free-stock series."""
    series, previous = [], None
    for year, name, page, segment in ANNUAL:
        text = raw[name, page]
        # The 2023 label is split before 制造业, and the preceding rows are for steel.
        label = r'\s*'.join(segment)
        starts = re.split(label+r'\s*(?=销售量\s+吨)', text)
        require(len(starts) == 2, 'Annual reporting segment')
        pattern = r'(销售量|生产量|库存量)\s+吨\s+([\d,.]+)\s+([\d,.]+)\s+'
        fields = re.findall(pattern, starts[1].split('相关数据')[0])
        require([row[0] for row in fields] == ['销售量', '生产量', '库存量'], 'Annual columns')
        current, prior = [[Decimal(row[j].replace(',', '')) for row in fields] for j in (1, 2)]
        sold, made, end = current
        require(prior[2]+made-sold == end, 'Annual stock bridge')
        if previous is not None:
            require([round(x) for x in previous] == prior, 'Comparative columns')
        series.append(dict(year=year, segment=segment, opening_t=float(prior[2]),
                           production_t=float(made), sales_t=float(sold), ending_t=float(end)))
        previous = current
    return series


def extract(raw):
    data = {key: re.sub(r'\s+', '', txt) for key, txt in raw.items()}
    ore = stock(data['wlcorp0822.pdf', '87'], data['wlcorp0822.pdf', '88'])
    require(ore == stock(data['wl0822.pdf', '8'], data['wl0822.pdf', '9']), 'Cross-filing balance')
    line = data['js0423.pdf', '6']
    produce = number(line, '江西金岭生产锂云母精矿', '万吨')
    sales = number(line, '销售锂云母精矿', '万吨')
    end = number(line, '期末锂云母精矿库存', '万吨')
    yx = data['yx0430.pdf', '2'].split('2024年第一季度')[-1]
    q1 = number(yx, '碳酸锂销量', '万吨')
    # The April tolling sentence belongs to the spodumene section above the mica section.
    text = data['SMM2404.html', '0']
    require(0 <= text.find('代工量') < text.find('锂辉石冶炼厂产量有所上升')
            < text.find('云母冶炼厂方面') < text.find('某头部一体化企业'),
            'April SMM route attribution')
    return dict(yongxing_annual=annual(raw), linghui_2023=ore, keliyuan=advances(data['jh1001.pdf', '43']),
                jinling_2024q1=dict(unit='10000 t mica concentrate', output=float(produce),
                                    sales=float(sales), end=float(end), gap=float(produce-sales)),
                yongxing_2024q1=dict(unit='10000 t carbonate', sales=float(q1)))


def metadata(src):
    ranks = selection(calendar.validate(read(calendar.OUT)))
    events = timeline(src)
    monthly = industry(src)
    require(set(src) == {r['source'] for r in events+monthly}, 'Unmatched references')
    old = read(EARLY)['sources']
    for name, r in src.items():
        if r['collection'] == 'restart':
            require(all(r[k] == old[name][k] for k in ('date_bjt', 'url', 'sha256', 'bytes')),
                    'Reused disclosure')
    return dict(ranks=ranks, events=events, context=monthly, sources=len(src))


def validate(result):
    check_hashes(result, FILES)
    require(result['plan'] == PLAN and result['evidence'] == metadata(read(REF)['sources']),
            'Calendar or evidence drift')
    # Pin the visible entries independently of the parser.
    require(result['amounts'] == dict(
        yongxing_annual=[
            dict(year=2022, segment='锂盐制造业', opening_t=197.6, production_t=19742.23,
                 sales_t=19714.83, ending_t=225.0),
            dict(year=2023, segment='锂矿采选及锂盐制造业', opening_t=225.0, production_t=27106.0,
                 sales_t=26898.0, ending_t=433.0),
            dict(year=2024, segment='锂电新能源业务', opening_t=433.0, production_t=26048.0,
                 sales_t=26028.0, ending_t=453.0)],
        linghui_2023=dict(unit='t mica', start_t=607.23, jan_apr_output_t=27170.36,
                          jan_apr_delivery_t=21655.52, returned_to_principals_t=12882.27,
                          own_sales_t=8773.25, return_share_of_deliveries_pct=59.49,
                          apr_end_t=6122.07, jun_end_t=2202.90, may_jun_change_t=-3919.17,
                          may_jun_change_pct=-64.02),
        keliyuan=dict(unit='CNY 10000', counterparty='江西兴锂科技有限公司', dec_2023=5088.44,
                      mar_2024=15088.44, change=10000.0),
        jinling_2024q1=dict(unit='10000 t mica concentrate', output=.95, sales=.56,
                           end=3.27, gap=.39),
        yongxing_2024q1=dict(unit='10000 t carbonate', sales=.69)), 'Published amounts')
    return result


def run(base, e, out):
    private_directory(out)
    src = read(REF)['sources']
    evidence = metadata(src)
    data = originals(base, e, src)
    result = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, evidence=evidence,
                           amounts=extract(data)))
    return finish(out, result, {'dated_evidence.csv': evidence['events'],
                                'industry_releases.csv': evidence['context']})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'e', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    audit = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, audit)
    print(audit['evidence']['ranks'], audit['amounts'])
