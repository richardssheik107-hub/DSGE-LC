"""Chinese metadata and authorized coverage audit of the 266-column LC calendar.

Only definitions, nonempty counts and monthly coverage boundaries may be rendered.
Nothing in this module changes the source archive or the published receipt files.
"""
import argparse
import csv
from decimal import Decimal as D
from hashlib import sha256
import io
import json
from math import isclose, log
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT/'data/catalog'
PRICES = ROOT/'references/lc_evidence_emp216_20261225.json'
PAIRING = ROOT/'references/lc_evidence_emp216_join_20261225.json'
VINTAGE = '20261225.1'
SECTIONS = [
    (1,32,'月份与投入'),
    (33,52,'分工艺调查'),
    (53,94,'期现市场与厂库'),
    (95,98,'样本与版本'),
    (99,218,'216 商品报价'),
    (219,235,'216 同日报价配对'),
    (236,266,'钢联排产与补充月表'),
]
DEFS = ['position','field','label','section','unit','source','timing','definition']
COVER = ['nonempty','first_month','last_month','internal_empty','coverage_rule',
         'covered','covered_first','covered_last']
PRICE = '元/吨'
TON = '碳酸锂实物吨'
LG = '自然对数'
DAY = '日期'
STAMP = '日期和时分'
MONTH = '年月'
FLAG = '0或1'
BOOL = 'True或False'
ID = '文本'
MASTER = '月历月份'
AFTER = '统计月，事后口径'
DAYS = '月内有效报价日'
OPEN = '严格早于当月首日'
TRADE = '当月第十个交易日'
PRIOR = '严格早于当月第十个交易日'
Q = '通惠月度调查 · 320'
P = '钢联冶炼厂库存 · 321'
M = '钢联产量与排产 · 257、348'
FX = '新浪次月合约日线 · 321'
D1 = '东吴原簿 SMM · 321'
SALT = '钢联冶炼厂库存 · 321、330、348'


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def sha(path,lf=False):
    s = path.read_bytes()
    return sha256(s.replace(b'\r\n',b'\n') if lf else s).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as file:
        r = csv.DictReader(file)
        keys = r.fieldnames
        require(keys and len(keys)==len(set(keys)),'Missing or duplicate column')
        data = list(r)
        require(all(None not in z and None not in z.values() for z in data),'Nonrectangular CSV')
    return data


def key_month(t):
    require(re.fullmatch(r'20\d{2}-(?:0[1-9]|1[0-2])',t),'Invalid month')
    return int(t[:4])*12+int(t[-2:])-1


def month(i):
    return f'{i//12:04}-{i%12+1:02}'


def catalogue():
    definitions = []

    def add(field,label,unit,source,timing,definition):
        i = len(definitions)+1
        group = next(section for a,b,section in SECTIONS if a<=i<=b)
        definitions.append(dict(zip(DEFS,map(str,[i,field,label,group,unit,source,timing,definition]),strict=True)))

    def availability(key,title):
        add('has_'+key,title+'覆盖标记',FLAG,'联合月历 · 319',MASTER,
            '原月历内有该层记录为1，无记录为0。原月历以外留空。')

    add('month','统计月份',MONTH,'联合月历 · 319、339、348',MASTER,
        '按自然月顺排。计划按目标月排放。各项信息的实际可见时间须另查。')
    availability('inputs','投入表')
    src = 'SMM 原始月度资料 · 17、322'

    def item(k,name,unit,ts,note,ref=src):
        add('inputs_'+k,name,unit,ref,ts,note)

    item('lc_spot_cny_t','电池级碳酸锂现货月均价',PRICE,DAYS,'国产99.5%电池级，日度有效报价算术平均。')
    item('lc_spot_quote_days','电池级现货报价天数','天',DAYS,'参加现货月均价计算的日数。')
    item('sc6_cif_usd_t','锂辉石精矿中国到岸月均价','美元/吨精矿',DAYS,'SC6 到岸报价按日等权，未换成人民币。')
    item('sc6_quote_days','SC6 报价天数','天',DAYS,'统计有美元报价的日数，未限制同日汇率。')
    for key,title,category in [('total','全国总','总量'),('battery_grade','电池级','品级'),
                               ('industrial_grade','工业级','品级'),('brine','盐湖路线','工艺'),
                               ('lepidolite','锂云母路线','工艺'),('spodumene','锂辉石路线','工艺')]:
        item('lc_output_'+key+'_t','碳酸锂'+title+'产量',TON,AFTER,
             '原调查'+category+'口径。品级与工艺是两种划分，不交叉加总。')
    for key,name in [('', '合计'),('_ncm','三元'),('_lfp','磷酸铁锂')]:
        item('battery_install'+key+'_gwh','动力电池装车量（'+name+'）','GWh',AFTER,
             '统计国内动力电池装车电量，不折算材料吨数。','动力电池联盟 · 17、322')
    item('usd_cny_fred_exchus_monthly_avg','美元兑人民币汇率月均值','人民币元/美元',AFTER,
         '按 FRED 月度 EXCHUS 原列保留，与中间价分列。','FRED · 17、322')
    item('days','投入表自然日数','天',MASTER,'统计月包含的自然日。','公历 · 322')
    item('primary_t','投入表原生产量',TON,AFTER,'同表锂辉石、锂云母及盐湖三项之和，不加回收。')
    item('lfp_t','磷酸铁锂正极材料产量','正极材料实物吨',AFTER,'按产品实物吨计，不代作碳酸锂耗用量。')
    item('cpi','投入表居民消费价格链式指数','指数',AFTER,'2020年1月为1，按月环比连乘。','国家统计局 · 322')
    item('cfets','美元兑人民币中间价月均值','人民币元/美元',AFTER,
         '当月中间价均值，未限制同期矿价是否有记录。','中国外汇交易中心 · 322')
    item('sc6_cny_t','SC6 同日换汇后月均价','人民币元/吨精矿',DAYS,
         '先将美元价乘同日中间价，再对共同日取均值。','SMM 与中国外汇交易中心 · 322')
    item('sc6_matched_days','SC6 同日汇率匹配数','天',DAYS,
         '美元报价和中间价均有值的日数。','SMM 与中国外汇交易中心 · 322')
    item('mica_cny_t','锂云母精矿月均价','人民币元/吨精矿',DAYS,'Li₂O 2.0%至2.5%，成本观察期内按日等权。')
    for key,ore in [('spodumene','锂辉石'),('lepidolite','锂云母')]:
        for suffix,name,unit,clock,desc in [
                ('_cny_t','月均值',PRICE,DAYS,'外购精矿路线名义成本代理，按有效日平均。'),
                ('_last_cny_t','月内末值',PRICE,'当月最后有效日','当月末次有效名义成本报价。'),
                ('_days','报价天数','天',DAYS,'参加成本统计的日数。'),
                ('_last_date','末次报价日',DAY,'当月最后有效日','对应成本末值的原始报价日。')]:
            item('cost_'+key+suffix,ore+'路线成本'+name,unit,clock,
                 desc+'仅保留完整成本月份。','SMM 锂冶炼利润 · 21、322')

    availability('routes','分工艺表')

    def route(k,label,unit,note,when=AFTER):
        add('routes_'+k,label,unit,Q,when,note)

    ores = [('sc','锂辉石'),('mica','锂云母'),('salt','盐湖'),('recycle','回收')]
    for key,ore in ores:
        route(key+'_t',ore+'路线碳酸锂产量',TON,'后出报告列示的分工艺月产量，报告版本另列。')
    route('total_t','分工艺表对照总产量',TON,'取报告总量或品级加总，按 total_type 区分。')
    for key,ore in ores[:3]:
        route(key+'_pct',ore+'路线开工率','%', '原报告百分数，未转换为比例或产能利用率。')
    route('primary_t','分工艺表原生产量',TON,'锂辉石、锂云母和盐湖三项之和。')
    route('sum_gap_t','四工艺加总差',TON,'原生产量加回收产量减对照总产量，保留舍入差。')
    route('recycle_pct','回收路线开工率','%', '来源未列回收开工率，整列为空。')
    route('days','分工艺表自然日数','天','统计月包含的自然日。',MASTER)
    for key,name,unit,note in [
            ('report','工艺调查报告编号',ID,'所选历史版本的代码。'),
            ('report_date','工艺调查报告日期',DAY,'PDF 落款日期，不能确认首次对外发布时间。'),
            ('q_page','产量表页码','页','原报告产量表页码。'),
            ('rate_page','开工率表页码','页','原报告开工率表页码。'),
            ('total_type','对照总产量来源类型',ID,'total 取总量，grades 取电池级及工业级合计。'),
            ('source_url','工艺报告来源链接',ID,'指向被采用的报告版本。'),
            ('sha256','工艺报告文件指纹','SHA256','该版报告原文件的校验摘要。')]:
        route(key,name,unit,note,'报告版本')

    availability('market','市场表')

    def market(k,label,unit,src,timing,note):
        add('market_'+k,label,unit,src,timing,note)

    market('block','市场观察分段',ID,'研究月历 · 321',MASTER,
           'prior 为既有窗口，followup 为已检查的后续四个月。')
    market('day','主报价日',DAY,FX,TRADE,'以 LC 合约日线日期并集确定月内交易序号。')
    market('contract','主报价合约',ID,FX,TRADE,'下一个自然月到期的 LC 合约，非主力连续。')
    market('spot','主口径电池级现货报价',PRICE,D1,TRADE,'报价日现货，与投入表月均价及216报价分列。')
    market('close','次月期货收盘价',PRICE,FX,TRADE,'主报价日次月合约收盘。')
    market('settle','次月期货结算价',PRICE,FX,TRADE,'同日同合约结算，保留二手来源标识。')
    market('cpi','市场表居民消费价格链式指数','指数','国家统计局 · 321',AFTER,'2020年1月为1，仅用于事后平减。')
    for k,name in ores:
        market(k,'市场表'+name+'路线产量',TON,'历史工艺调查 · 321',AFTER,'月度品种为碳酸锂，版本见 q_source。')
    market('q','市场表原生产量',TON,'历史工艺调查 · 321',AFTER,'当月三条原生路线合计，不加回收。')
    market('mysteel','钢联冶炼厂库存',TON,P,AFTER,'当月调查厂库水平，不推断可用或可售数量。')
    market('published','钢联厂库页面刊载时点',STAMP,P,'库存调查公告','本月库存报告的页面标示时间。')
    market('smm','SMM 冶炼厂库存',TON,'SMM 周度调查 · 321','月内最后一个周标签','仅在原有周报覆盖期列示。')
    market('smm_label','SMM 冶炼厂库存周标签',DAY,'SMM 周度调查 · 321','月内最后一个周标签','调查日期标签，首次可见时点未确认。')
    market('dp','实际现货对数变化',LG,'SMM 与国家统计局 · 321',AFTER,'相邻月相同交易序号的现货对数差减 CPI 对数差。')
    market('dq','原生产量对数变化',LG,'历史工艺调查 · 321',AFTER,'相邻自然月原生产量的对数差。')
    market('di','当月厂库对数变化',LG,P,AFTER,'钢联当月厂库与上月厂库的对数差。')
    for key,quote in [('basis','收盘'),('basis_settle','结算')]:
        market(key,quote+'口径期货升贴水',LG,'新浪与 SMM · 321',TRADE,
               '次月'+quote+'价除以同日现货价后取自然对数，不作风险溢价。')
    market('rank','月内交易日序号','交易日序号',FX,TRADE,'联合月表固定为第十个交易日。')
    market('dp_nominal','名义现货对数变化',LG,D1,TRADE,'相邻月份相同交易序号的名义现货对数差。')
    market('lag_di','上月厂库对数变化',LG,P,'上个自然月','上月相对前月变化，可见性另查 lag_before_day。')
    market('lag_published','上月变化可计算时点',STAMP,P,'上个自然月','构造该变化的两份公告中较晚的刊载时点。')
    market('lag_before_day','报价日前可知上月变化',BOOL,P,PRIOR,'两份公告均早于报价日才为 True。')
    for key,label,timing in [('open','月初前',OPEN),('pre_day','报价日前',PRIOR)]:
        for x,name,unit,note in [
                ('month','最新可核厂库所属月',MONTH,'两期连续厂库均可见时，取最新调查月。'),
                ('published','厂库变化可计算时点',STAMP,'该最新调查月和相邻前月的两份公告中较晚的时间。'),
                ('mysteel','最新可核厂库水平',TON,'截至指定时点可计算连续变化的最新月份库存。'),
                ('di','最新可核厂库对数变化',LG,'截至指定时点可见的最新连续两个调查月的对数差。')]:
            market(key+'_'+x,label+name,unit,P,timing,note)
    market('pre_day_change','两次报价间公开厂库对数变化',LG,P,PRIOR,
           '两次月度报价日前最新可核水平之对数差，可能跨月或没有更新。')
    market('smm_di','SMM 厂库对数变化',LG,'SMM 周度调查 · 321',AFTER,
           '本月最后周标签与上月最后周标签的厂库对数差。')
    market('settle_in_range','结算价区间核验',BOOL,FX,TRADE,'当日结算价是否落在当日最低至最高成交价内。')
    market('link_in_range','同一合约跨月区间核验',BOOL,FX,TRADE,'固定本月选中的次月合约，检查上月及本月同序号两天结算价是否均在各自高低区间内。')
    market('q_source','市场表工艺产量来源',ID,'历史工艺调查 · 321','报告版本',
           'phase1 为首阶段资料，TH2603、TH2607 为通惠后出版本。')
    market('stock_url','钢联库存报告来源链接',ID,P,'库存调查公告','对应当月厂库页面。')
    market('stock_sha256','钢联库存页面文件指纹','SHA256',P,'库存调查公告','对应库存页面存档的校验摘要。')
    availability('cost','双成本代理')
    add('vintage_gap','工艺产量版本差异标记',FLAG,'投入与工艺两表 · 319',MASTER,
        '两表重合且至少一条原生路线数量有差异为1。0也可能表示没有共同观测。')
    add('role','原研究分段',ID,'月历 · 319、339',MASTER,
        'background 背景，weight 权重，historical 历史，review 复核，supplement_only 仅扩展月历。')
    add('has_base_calendar','原月历成员标记',FLAG,'联合月历 · 339',MASTER,
        '在第319节月历内为1。216扩展月历以外留空。')

    for key,s in read(PRICES)['series'].items():
        if key=='L':
            continue
        label = s['name'].removeprefix('中国:').replace('新疆:','新疆').replace('价格:','').replace('正极材料:','')
        for tag in ('平均价','最低价','最高价'):
            if label.startswith(tag+':'):
                label = label.removeprefix(tag+':')+tag
        label = label.replace('(','（').replace(')','）').replace(',','，')
        origin = f"216 {key}列，{s['source']} · 339"
        for spec,display,unit,when,detail in [
                ('mean','月均值',PRICE,DAYS,'按非空报价日等权平均，原万元报价先换算为元。'),
                ('last','月内末值',PRICE,'最后有效日','取月内最后一个有效报价，未向自然月末填充。'),
                ('count','报价日数','天',MASTER,'当月有效日期数。0表示该月没有报价。'),
                ('last_day','末次报价日',DAY,'最后有效日','对应月内末值的实际报价日期。'),
                ('partial','首尾月标记',FLAG,MASTER,'该序列首个或最后一个有报价的月份为1，不按天数判断完整性。'),
                ('thin','低覆盖标记',FLAG,MASTER,'少于10个报价日为1，包含零报价的月份。使用前核对报价日数。')]:
            add('p216_'+s['series']+'_'+spec,label+'·'+display,unit,origin,when,detail)

    pairs = dict(battery_industrial_atk='安泰科电池级与工业级碳酸锂均价',
                 hydroxide_battery_wind='Wind 国产氢氧化锂与电池级碳酸锂',
                 hydroxide_xj_lc_xj_wind='Wind 新疆氢氧化锂与新疆碳酸锂',
                 battery_cross_source='Wind 与安泰科电池级碳酸锂',
                 fine_standard_lioh_atk='安泰科微粉级与普通氢氧化锂均价')
    for name,(x,y) in read(PAIRING)['pairs'].items():
        source = f'216 {x}列与{y}列 · 339'
        for key,desc,unit,note in [
                ('days','匹配天数','天','仅保留同一天两列都有正报价的日期。'),
                ('difference','平均价差',PRICE,f'先算每日{x}列减{y}列，再按共同日平均。'),
                ('log_ratio','平均对数比',LG,f'先算每日{x}列与{y}列价格比的自然对数，再取均值。')]:
            add('p216_'+name+'_'+key,pairs[name]+'·'+desc,unit,source,'月内共同报价日',note)
        if name=='battery_industrial_atk':
            for suffix,label,terms,meaning in [('low','下界','H、Q','电池级最低报价减工业级最高报价'),
                                              ('high','上界','P、K','电池级最高报价减工业级最低报价')]:
                add('p216_'+name+'_'+suffix,'安泰科碳酸锂品级价差月均'+label,PRICE,
                    f'216 E、I及{terms}列 · 339','月内共同报价日',
                    meaning+'，按日取差后平均。共同日中任一所需边界缺失则整月留空。')

    target = '按计划生产月归属'
    actual = '按调查生产月归属'
    for field,name,event,clock in [('actual','调研产量','产量报告',actual),('plan','计划产量','预告',target)]:
        if field=='actual':
            add('supp_q_t','钢联碳酸锂调研总产量',TON,M,clock,'钢联调研合计，口径包含非原生工艺。')
        else:
            add('supp_plan_t','钢联碳酸锂排产计划量',TON,M,clock,'按预告针对的生产月登记，不能等同已签订单。')
        for suffix,label,unit,definition in [
                ('time',event+'刊载时点',STAMP,'页面显示时间，保留日期和时分。'),
                ('src',event+'来源链接',ID,'当次发布所用的具体页面。'),
                ('basis',name+'证据类型',ID,'257 表示原有配对，更新部分区分网页正文与登录页人工核对。')]:
            add(f'supp_{field}_{suffix}',label,unit,M,clock,definition)
    for name,label,unit,rule in [
            ('i_t','钢联厂库正文数量',TON,'仅存可复核的原文数量，后出旁证另列。'),
            ('i_time','钢联厂库页面刊载时点',STAMP,'页面存在而数量未核时仍保留刊载时间。'),
            ('i_src','钢联厂库调查来源链接',ID,'按库存调查月份索引页面。'),
            ('i_basis','钢联厂库证据编号',ID,'321 与330分别表示前期和后段记录，330_missing 表示原文量未核。')]:
        add('supp_'+name,label,unit,SALT,'库存调查月',rule)
    add('supp_primary_t','补充月表原生产量',TON,'三工艺调查 · 321、326',AFTER,'锂辉石、锂云母和盐湖之和。后期仅接续完整三工艺。')
    add('supp_stock_record','原市场表厂库来源链接',ID,P,'库存调查月','保留第321节厂库网址指针，不是产量凭证。')
    for key,label,unit,dt,definition in [
            ('pre_month','目标月开始前发布',FLAG,target,'预告刊载月份早于计划生产月为1。'),
            ('same_sample_warning','调查范围变化提示',FLAG,actual,'2026年11月回收样本变化单列，其他月份未标记不保证样本不变。'),
            ('previous_flag','既有核验疑点',ID,actual,'growth 为增速，plan_and_text 为计划与文字差，text_sign 为变化方向。'),
            ('gap_t','调研产量减计划量',TON,actual,'同一生产月的调研量与计划量之差，用于事后核查。'),
            ('in_month_actual','生产月内发布调研量',FLAG,actual,'调研产量发布时间落在生产月内为1。'),
            ('strict_open_pair','计划和实产均无登录依赖',FLAG,actual,'两个字段均无需人工登录核对为1，不代表提前发布或真实订单。'),
            ('last_printed_stock_at_plan','预告前最近可见库存月',MONTH,'严格早于预告时点','早于生产月且已刊载并有原文量的最近钢联厂库月份。'),
            ('month_lag','预告时可见库存滞后月数','月','严格早于预告时点','生产月减最近已披露库存所属月，按日历月份计算。'),
            ('opening_stock_visible','预告时上月厂库可见',FLAG,'严格早于预告时点','库存滞后恰好一个月为1。仅表示公开调查的可见性。')]:
        add('supp_'+key,label,unit,M if key not in ('last_printed_stock_at_plan','month_lag',
                                             'opening_stock_visible') else SALT,dt,definition)
    for key,label,unit,definition in [
            ('day','补充报价日',DAY,'补充期货窗口中的第十个交易日。'),
            ('contract','补充报价合约',ID,'下个自然月到期的 LC 合约。'),
            ('f_close','补充期货收盘价',PRICE,'新浪次月合约收盘价，延长月份未必有配套现货。'),
            ('f_settle','补充期货结算价',PRICE,'新浪次月合约结算价，与收盘价分列。'),
            ('before_quote','计划早于补充报价日',FLAG,'按日期比较，预告在报价日前披露为1，同日不算。')]:
        add('supp_'+key,label,unit,'新浪日线与钢联预告 · 330、348',TRADE,definition)
    for key,label,unit,definition in [
            ('i_later_t','钢联厂库后出旁证数量',TON,'摘要与年报转引相符，不能回填当期正文。'),
            ('i_later_src','厂库后出旁证来源链接',ID,'对应年报转载的具体页面。'),
            ('i_later_check','厂库后出旁证刊载日',DAY,'旁证可追溯的发布日期，与库存月和原调查页时点分开。')]:
        add('supp_'+key,label,unit,'华安期货年报转引 · 348','后出资料按库存月对照',definition)
    require(len(definitions)==len({z['field'] for z in definitions})==266,'Field count')
    return definitions


def files_checked():
    receipt = read(CAT/'receipts.json')
    require(receipt['version']==VINTAGE,'Catalogue version')
    for key,h in receipt['sha256_lf'].items():
        require(key in ('listed_files.csv','month_coverage.csv','private_tables.csv')
                and sha(CAT/key,True)==h,'Published catalogue changed')
    private = rows(CAT/'private_tables.csv')
    require(len({t['asset'] for t in private})==len(private)==receipt['private_tables']==51,
            'Private ledger')
    return private


def validated_file(directory,item,key,hash_key):
    p = (directory/item[key]).resolve()
    require(p.is_relative_to(directory.resolve()) and p.suffix=='.csv' and
            sha(p,hash_key=='sha256_lf')==item[hash_key],'Archived digest or location')
    with p.open(encoding='utf-8-sig',newline='') as f:
        g = csv.reader(f)
        header = next(g)
        n = len(header)
        require(n==int(item['columns']),'Archived width')
        dates = []
        field = item['date_field']
        count = 0
        for z in g:
            require(len(z)==n,'Row length')
            if field and z[header.index(field)]:
                dates.append(z[header.index(field)])
            count += 1
        require(count==int(item['records']) and min(dates,default='')==item['first'] and
                max(dates,default='')==item['last'],'Archived coverage')
    return p


def validated_archive(folder):
    assets = files_checked()
    for name in ('receipts.json','listed_files.csv','month_coverage.csv','private_tables.csv'):
        require(sha(folder/name,True)==sha(CAT/name,True),'Local ledger differs')
    files = {}
    for item in assets:
        p = validated_file(folder,item,'asset','sha256')
        pair = item['source'],item['file']
        require(pair not in files,'Nonunique tagged record')
        files[pair] = p
    return files


def unique_month(data):
    lookup = {v['month']:v for v in data}
    require(len(lookup)==len(data) and all(key_month(b)-key_month(a)==1
            for a,b in zip(list(lookup),list(lookup)[1:])),'Duplicate month or calendar gap')
    return lookup


def compare_prefix(current,source,prefix):
    ref = unique_month(source)
    keys = [v for v in source[0] if v!='month']
    require({prefix+v for v in keys}=={k for k in current[0] if k.startswith(prefix)},
            'Imported column set')
    lookup = unique_month(current)
    require(set(ref)<=set(lookup),'Month lost during join')
    for t,record in lookup.items():
        require(all(record[prefix+k]==ref.get(t,{}).get(k,'') for k in keys),
                'Source column differs or filled outside its window')


def verify_prices(files,calendar):
    basic = read(PRICES)['series']
    matrix = {}
    for z in rows(files['emp216','daily.csv']):
        if z['column']=='L':
            continue
        require(z['unit']=='元/吨' and z['series']==basic[z['column']]['series'],'Price units')
        bucket = matrix.setdefault(z['day'][:7],{}).setdefault(z['column'],{})
        require(z['day'] not in bucket,'Repeated price on one day')
        bucket[z['day']] = D(z['value'])
    panel = rows(files['emp216','monthly.csv'])
    require(len({(z['column'],z['month']) for z in panel})==len(panel)==21*259,'Monthly slots')
    for z in panel:
        key,t = z['column'],z['month']
        if key=='L':
            continue
        stem = 'p216_'+basic[key]['series']+'_'
        rec = calendar[t]
        require(z['unit']=='元/吨' and all(z[k]==rec[stem+k] for k in
                ('mean','last','count','last_day','partial','thin')),'Monthly product copy')
        g = matrix.get(t,{}).get(key,{})
        require(int(z['count'])==len(g) and bool(z['mean'])==bool(g)
                and z['thin']==str(int(len(g)<10)),'Number of quotes')
        if g:
            require(z['last_day']==max(g) and D(z['last'])==g[max(g)] and
                    isclose(float(z['mean']),float(sum(g.values())/len(g)),rel_tol=1e-12),
                    'Monthly mean or last price')
    for key,meta in basic.items():
        if key=='L':
            continue
        stem = 'p216_'+meta['series']+'_'
        edges = [t for t in calendar if calendar[t][stem+'mean']]
        require([t for t in calendar if calendar[t][stem+'partial']=='1']==[edges[0],edges[-1]],
                'Boundary-month indicator')
    pairs = read(PAIRING)['pairs']
    for t,r in calendar.items():
        if not r['has_base_calendar']:
            require(all(not v for k,v in r.items() if k.startswith('p216_')),'Uncovered extension')
            continue
        g = matrix.get(t,{})
        for pair,(left,right) in pairs.items():
            stem = 'p216_'+pair+'_'
            days = sorted(set(g.get(left,{})) & set(g.get(right,{})))
            require(len(days)==int(r[stem+'days']),'Same-date pairs')
            diffs = [g[left][d]-g[right][d] for d in days]
            ratios = [log(float(g[left][d]/g[right][d])) for d in days]
            stats = dict(difference=diffs,log_ratio=ratios)
            if pair=='battery_industrial_atk':
                for k,a,b in [('low','H','Q'),('high','P','K')]:
                    full = all(d in g.get(j,{}) for j in ('H','Q','P','K') for d in days)
                    stats[k] = [g[a][d]-g[b][d] for d in days] if full else []
            for k,v in stats.items():
                actual = r[stem+k]
                require(bool(v)==bool(actual) and (not v or isclose(float(actual),
                        float(sum(v)/len(v)),rel_tol=1e-12,abs_tol=1e-12)),'Average after matching')


def verify_market(calendar):
    observations = [r for r in calendar.values() if r['has_market']=='1']
    require(len(observations)==26,'Original market support')
    for ix,r in enumerate(observations):
        dt = r['month']
        require(r['market_day'][:7]==dt and r['market_rank']=='10' and
                r['market_contract']=='LC'+month(key_month(dt)+1)[2:].replace('-',''),'Market clock')
        for quote,basis in [('close','basis'),('settle','basis_settle')]:
            val = log(float(r['market_'+quote])/float(r['market_spot']))
            require(isclose(val,float(r['market_'+basis]),abs_tol=1e-12),'Basis definition')
        for key,cutoff in [('open',dt+'-01'),('pre_day',r['market_day'])]:
            require(r['market_'+key+'_published'][:10]<cutoff,'Availability condition')
        require(r['market_lag_before_day']==str(r['market_lag_published'][:10]<r['market_day']),
                'Lag direction')
        if ix:
            prev = observations[ix-1]
            def growth(key):
                return log(float(r['market_'+key])/float(prev['market_'+key]))
            for k,value in [('dp',growth('spot')-growth('cpi')),('dq',growth('q')),
                            ('di',growth('mysteel')),('dp_nominal',growth('spot')),
                            ('pre_day_change',growth('pre_day_mysteel'))]:
                require(isclose(value,float(r['market_'+k]),abs_tol=1e-12),'Market transformation')
    survey = [r for r in calendar.values() if r['supp_plan_t']]
    for r in survey:
        require(r['supp_pre_month']==str(int(r['supp_plan_time'][:7]<r['month'])) and
                int(r['supp_month_lag'])==key_month(r['month'])-key_month(r['supp_last_printed_stock_at_plan'])
                and r['supp_opening_stock_visible']==str(int(r['supp_month_lag']=='1')),'Plan clock')
        if r['supp_day']:
            require(r['supp_before_quote']==str(int(r['supp_plan_time'][:10]<r['supp_day'])),
                    'Plan vs date')
        if r['supp_q_t']:
            require(D(r['supp_q_t'])-D(r['supp_plan_t'])==D(r['supp_gap_t']) and
                    r['supp_strict_open_pair']==str(int('登录页正文核对' not in
                    (r['supp_actual_basis'],r['supp_plan_basis']))),'Plan vs survey')
        if r['supp_i_later_t']:
            require(not r['supp_i_t'] and r['supp_i_later_check']>r['supp_i_time'][:10],
                    'Later check must not overwrite original')


def full_calendar(folder):
    files = validated_archive(folder)
    result = rows(files['emp_steel','calendar.csv'])
    keys = [z['field'] for z in catalogue()]
    require(list(result[0])==keys and len(result)==264,'266-field calendar')
    months = unique_month(result)
    require(list(months)[0]=='2005-01' and list(months)[-1]=='2026-12','Calendar extent')
    for tag,n,width in [('emp_calendar',78,97),('emp216_join',259,235)]:
        prior = rows(files[tag,'calendar.csv'])
        require(len(prior)==n and list(prior[0])==keys[:width],'Prior calendar shape')
        for t,z in unique_month(prior).items():
            require(all(months[t][k]==v for k,v in z.items()),'Prior calendar overwritten')
    for prefix,tag,name in [('inputs','emp_inputs','inputs'),('routes','emp_routes','routes'),
                            ('market','emp_market','monthly'),('supp','emp_steel','survey')]:
        compare_prefix(result,rows(files[tag,name+'.csv']),prefix+'_')
    for r in result:
        t = r['month']
        inside = '2020-01'<=t<='2026-06'
        require(r['has_base_calendar']==(str(int(inside)) if t<='2026-07' else ''),'Base visibility')
        for label,key in [('cost','inputs_cost_lepidolite_cny_t'),('inputs','inputs_lc_spot_cny_t'),
                          ('market','market_spot'),('routes','routes_sc_t')]:
            require(r['has_'+label]==(str(int(bool(r[key]))) if inside else ''),'Availability marker')
        require(bool(r['inputs_cost_spodumene_cny_t'])==bool(r['inputs_cost_lepidolite_cny_t']),
                'Two cost streams')
        if r['routes_sc_t']:
            q = sum(D(r['routes_'+key+'_t']) for key in ('sc','mica','salt'))
            require(q==D(r['routes_primary_t']) and q+D(r['routes_recycle_t'])-
                    D(r['routes_total_t'])==D(r['routes_sum_gap_t']),'Route quantity identity')
        if r['inputs_days']:
            require(D(r['inputs_primary_t'])==sum(D(r['inputs_lc_output_'+k+'_t'])
                    for k in ('spodumene','lepidolite','brine')),'Core quantities')
        if r['supp_f_close'] and r['market_close']:
            require(r['supp_day']==r['market_day'] and r['supp_contract']==r['market_contract'] and
                    all(D(r['supp_f_'+k])==D(r['market_'+k]) for k in ('close','settle')),
                    'Calendar quote overlaps')
    verify_prices(files,months)
    verify_market(months)
    return result


def rule(field):
    if field.startswith('has_'):
        return '标记为1',field
    if field.startswith('p216_'):
        if field.endswith('_days'):
            return '共同报价日大于零',field
        for suffix in ('_partial','_thin','_count'):
            if field.endswith(suffix):
                return '报价日大于零',field[:-len(suffix)]+'_count'
    return '本列非空',field


def describe(spec,calendar):
    field = spec['field']
    label,source = rule(field)
    filled = [r['month'] for r in calendar if r[field]!='']
    if label=='本列非空':
        active = filled
    else:
        active = [r['month'] for r in calendar if r[source] and int(r[source])>0]
    require(set(active)<=set(filled),'Covered months outside field scope')
    def ends(d):
        return (d[0],d[-1]) if d else ('','')
    first,last = ends(filled)
    start,end = ends(active)
    gap = key_month(last)-key_month(first)+1-len(filled) if filled else 0
    return dict({k:spec[k] for k in DEFS},nonempty=str(len(filled)),first_month=first,last_month=last,
                internal_empty=str(gap),coverage_rule=label,covered=str(len(active)),
                covered_first=start,covered_last=end)


def summarize(folder):
    data = full_calendar(folder)
    return [describe(z,data) for z in catalogue()]


def encoded(info):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=DEFS+COVER,lineterminator='\n')
    writer.writeheader()
    writer.writerows(info)
    return stream.getvalue().encode('utf-8-sig')


# LF-normalized public metadata only. Change the version deliberately when inputs change.
EXPECTED = 'a65270a169dcae5b359ae54d215ecade27a9f3e7cfb10e2ba9875dc9fcbe7fad'
RECEIPT = '42482b5164a0c16ca4172bce65c9b2c8ae6477e17b37ec83e578fe86cc31de22'


def render(info):
    """A readable index. Never accept unverified private columns as presentation text."""
    key = {x['field']:x for x in info}
    first = key['month']['first_month']
    last = key['month']['last_month']
    tabs = [
        '# 碳酸锂联合月表字段字典',
        '',
        f'归档版本 {VINTAGE}，按自然月从 {first} 排到 {last}。'
        '每行对应一个月份，266 列沿用联合月表原始顺序。'
        '下载 [完整中文字段字典](fields.csv) 可按列名、数据来源和统计口径筛选。'
        '本页只列字段说明和覆盖，不包含逐月观测。',
        '',
        '## 先确认需要的时点',
        '',
        '|需求|字段入口|适用范围|',
        '|---|---|---|',
        '|同期月度背景|'+bt('inputs_lc_spot_cny_t')+'、'+bt('inputs_primary_t')+
        '|月均价和月总量。成本只在两条路线都具备报价的完整月份比较。|',
        '|分工艺调查|'+bt('routes_primary_t')+'、'+bt('routes_report_date')+
        '|调查月与报告落款日分开。回收产量单列，回收开工率没有观测。|',
        '|同日的期现价格|'+bt('market_day')+'、'+bt('market_spot')+'、'+bt('market_basis')+
        '|当月第十个交易日，次月合约收盘价与同日现货之比取自然对数。|',
        '|报价前可见库存|'+bt('market_pre_day_month')+'、'+bt('market_pre_day_di')+
        '|连续两份厂库报告必须均早于报价日。上月库存不一定在此之前公布。|',
        '|比较商品价格|'+bt('p216_lc_battery_wind_mean')+'、'+bt('p216_battery_industrial_atk_difference')+
        '|前者为单一产品月均，后者只在两个品级都有报价的日期先作差再平均。|',
        '|计划和实产|'+bt('supp_plan_time')+'、'+bt('supp_actual_time')+'、'+bt('supp_gap_t')+
        '|按计划生产月对齐。调研量、排产计划和原生量分别保留。|',
        '',
        '## 覆盖列的含义',
        '',
        '- '+bt('nonempty')+' 为非空月数，包括数值零和否定标记。'+bt('first_month')+
        ' 和 '+bt('last_month')+' 是非空首末月。'+bt('internal_empty')+
        ' 只统计其间空格，整列空白时首末月留空。新疆碳酸锂与新疆氢氧化锂均价两列分别有 '
        f"{key['p216_lc_xj_wind_mean']['internal_empty']} 和 {key['p216_lioh_xj_wind_mean']['internal_empty']} 个内部空月。",
        '- '+bt('covered')+' 按 '+bt('coverage_rule')+' 统计覆盖月数，首末月另见 '+
        bt('covered_first')+' 和 '+bt('covered_last')+'。'+bt('has_')+' 开头的列只计标记为 1 的月份。'
        '216 报价日数、首尾月和低覆盖标记只计有报价的月份，配对天数只计有共同日的月份。'
        '其余列按非空计，二元状态列的覆盖月数不等于成立次数。',
        '- 216 的 '+bt('partial')+' 标记序列首尾月，'+bt('thin')+
        ' 在报价不足 10 天时取 1，包含没有报价的月份。'
        '商品报价统一为元/吨，股票未并入联合月表。来源标签对应原表列，产品名中的平均、最低和最高均指原始日报价类型。',
        '- '+bt('supp_i_time')+' 有刊载日期不保证正文数量可核。'+bt('supp_i_later_t')+
        ' 仅供事后对照。'+bt('role')+' 和 '+bt('has_base_calendar')+
        ' 继承自第二版月历，2026 年 8—12 月留空不表示该月所有层都缺失。',
        '',
        '## 版本和证据',
        '',
        '第 319 节联合 97 列基础月历，第 339 节保留原列并增加 138 列，'
        '第 348 节再加 31 列。来源一栏的数字指相应研究记录编号。'
        '前期与增补列可能引用同一调查，不累计为独立样本。'
        '月历中可以同时看到投入、双路线成本、分工艺和市场数据的窗口只有 17 个月。'
        '2024 年 6 月有原生路线版本差异，保留原值和标记。',
        '',
        '下表按字段位置列出中文名称、单位和覆盖窗口。起止区间内可能有缺月。'
        '完整统计口径、信息时点、来源与非空边界见 [字段明细](fields.csv)。',
        '',
    ]
    for lo,hi,section in SECTIONS:
        tabs.extend([f'## {section}（{lo}—{hi}）','','|序号|字段|中文名称|单位|非空月数|覆盖月数|覆盖首末月|',
                     '|---:|---|---|---|---:|---:|---|'])
        for z in info[lo-1:hi]:
            span = (z['covered_first']+' 至 '+z['covered_last']) if z['covered_first'] else '无观测'
            tabs.append('|'+ '|'.join([z['position'],bt(z['field']),z['label'],z['unit'],
                        z['nonempty'],z['covered'],span])+'|')
        tabs.append('')
    tabs.extend(['## 验证和重建','',
                 '在仓库根目录使用 Python 标准库。下列两条命令核对已发布的字段次序、释义、覆盖统计和原归档清单。'
                 '公开验证不读取授权观测。','',
                 '~~~text','python -B -X utf8 -m scripts.archive_lc_fields',
                 'python -B -X utf8 -m unittest tests.test_lc_archive_fields','~~~','',
                 '本机持有原授权归档时，将以下两个占位符替换为相应目录。第一条命令从归档重算并比较公开文件。'
                 '第二条按原始列位置独立核对全部覆盖边界。第三条只在全新目录生成同一版本的字段字典，不改源表或已发布文件。','',
                 '~~~text','python -B -X utf8 -m scripts.archive_lc_fields --archive "<归档目录>"',
                 'python -B -X utf8 -m tests.test_lc_archive_fields --archive "<归档目录>"',
                 'python -B -X utf8 -m scripts.archive_lc_fields --archive "<归档目录>" --build "<新输出目录>"',
                 '~~~','',
                 '本机复核逐表比较公开清单与原归档，检查三版月历相同月份的继承关系、市场报价时点、厂库可见性和排产差。'
                 '216 按日度档案重新计算单品月均、末次报价及五组同日配对统计。'
                 '只有聚合后的覆盖信息进入字典。',''])
    return '\n'.join(tabs).encode('utf8')


def bt(value):
    return chr(96)+value+chr(96)


def validate(info):
    definitions = catalogue()
    require(len(info)==len(definitions)==266,'Published field count')
    for spec,z in zip(definitions,info,strict=True):
        require(list(z)==DEFS+COVER and all(z[k]==spec[k] for k in DEFS)
                and z['coverage_rule']==rule(z['field'])[0],'Public metadata differs')
        total,active = int(z['nonempty']),int(z['covered'])
        require(0<=active<=total<=264,'Coverage bounds')
        if total:
            require(key_month(z['last_month'])-key_month(z['first_month'])+1==
                    total+int(z['internal_empty']) and int(z['internal_empty'])>=0,'Calendar interval')
        else:
            require(not z['first_month'] and not z['last_month'] and z['internal_empty']=='0',
                    'Unobserved field')
        if active:
            require(z['first_month']<=z['covered_first']<=z['covered_last']<=z['last_month']
                    and key_month(z['covered_last'])-key_month(z['covered_first'])+1>=active,
                    'Covered interval')
        else:
            require(not z['covered_first'] and not z['covered_last'],'No support')
    require(sha256(encoded(info)).hexdigest()==EXPECTED,'Frozen description or coverage changed')
    return info


def public_tables():
    files_checked()
    require(sha(CAT/'receipts.json',True)==RECEIPT,'Unexpected source ledger version')
    records = rows(CAT/'listed_files.csv')
    require(len({r['path'] for r in records})==len(records)==44,'Published list')
    for item in records:
        validated_file(ROOT,item,'path','sha256_lf')


def outputs(info):
    validate(info)
    return {'fields.csv':encoded(info),'fields.md':render(info)}


def verify(folder=None):
    public_tables()
    info = summarize(folder) if folder is not None else rows(CAT/'fields.csv')
    for name,contents in outputs(info).items():
        require((CAT/name).read_bytes().replace(b'\r\n',b'\n')==contents,'Mismatch '+name)
    return info


def build(archive,destination):
    public_tables()
    target = destination.resolve()
    require(not target.exists() and not target.is_relative_to(archive.resolve())
            and not target.is_relative_to(CAT.resolve()),'Use a fresh output outside the archive and catalogue')
    data = outputs(summarize(archive))
    target.mkdir(parents=True,exist_ok=False)
    for key,content in data.items():
        with (target/key).open('xb') as f:
            f.write(content)
    require(all((target/name).read_bytes()==b for name,b in data.items()),'Written metadata differs')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    p.add_argument('--build',type=Path)
    opts = p.parse_args()
    if opts.build is not None:
        if opts.archive is None:
            p.error('Supply the authorized archive for rebuilding.')
        build(opts.archive,opts.build)
        print('Built 266 field descriptions from the verified archive.')
    else:
        v = verify(opts.archive)
        print('Public and local' if opts.archive else 'Public', 'field dictionary OK',len(v))
