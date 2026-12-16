from book_core import *
def firms(d):
    s=d.page(9,'企业披露的产能与成本边界','企业分部的原料来源、合并范围和产品结构不同。成本份额由分项金额除以同表分母，保留运费单列和未披露项。',[15,12,19,16,14,12.8,12.8,13.5,12.5,14,15],32,(5,1),85,9)
    d.bar(4,'01    分部成本构成    /    点击最右列查看年报或招股书')
    d.hd(5,['企业','年度','范围','成本分母\n万元','材料','人工','能源','制造费用','运费','分母来源','原件页码'],31)
    for r,x in enumerate(take('企业成本结构').itertuples(),6):
        d.row(r,[x.firm,int(x.year),x.scope,x.denominator/10000,x.material_share,x.labor_share,x.energy_share,x.overhead_share,
                 x.freight_share,x.total_type,x.ref_pages],['','','','i','p2','p2','p2','p2','p2','',''],bold=(1,),sz=9.6)
        d.url(r,11,x.ref_pages,d.source.at[x.source,'url']+'#page='+str(x.ref_pages).split('—')[0],r%2,sz=10)
    d.hint(15,'永杉 2024 年分行业成本按金额重算后材料占 75.77%，另一处表列 36.64%。两者保留，未将后者用于成本分解。','warm',sz=9.8)
    d.blank(16);d.bar(17,'02    九岭锂业    /    年度产量应与年度产能匹配')
    d.hd(18,['年度','年度产能\n吨 / 年','年末时点能力\n吨 / 年','年产量\n吨','年销量\n吨','产量减销量\n吨','披露利用率','按年度产能','按年末能力','差值\n百分点','电池级销货\n成本 元/吨'],34,sz=9.2)
    for r,x in enumerate(take('九岭生产与销售').itertuples(),19):
        d.row(r,[x.year,x.annual_capacity,x.year_end_capacity,x.output,x.sold,x.q_minus_sales,p(x.util_pct),p(x.util_calc),
                 p(x.util_using_end),x.difference_pp,x.unit_cost_sold],['','i','i','n','n','sgn','p2','p2','p2','sgn','n'],
                 highlight={8:'soft',9:'warm' if r==21 else r%2,10:'warm' if r==21 else r%2},sz=9.4,bold=(1,8))
        d.formula(r,8,f'D{r}/B{r}',p(x.util_calc),'soft','p2',bold=True,sz=9.8)
        if not empty(x.year_end_capacity):
            d.formula(r,9,f'D{r}/C{r}',p(x.util_using_end),'warm','p2',sz=9.8)
            d.formula(r,10,f'(H{r}-I{r})*100',x.difference_pp,'warm','sgn',sz=9.8)
    d.blank(22);d.bar(23,'03    九岭锂业    /    年度采购与能源价格，按原披露单位')
    d.hd(24,['年度','纯碱\n元 / 吨','电力\n元 / 千瓦时','天然气\n元 / 立方米','蒸汽\n元 / 吨','水\n元 / 吨','精矿 · 云母\n元 / 吨','精矿 · 辉石\n元 / 吨','固定篮子\n2022=100','当期支出\n万元','按基价支出\n万元'],35,sz=9.1)
    a=take('九岭投入与单价').pivot(index='year',columns='item',values='unit_price')
    for r,x in enumerate(take('九岭固定篮子').query("basket=='动力水及纯碱'").itertuples(),25):
        d.row(r,[x.year,*a.loc[x.year,['纯碱','电力','天然气','蒸汽','水','锂云母精矿','锂辉石精矿']].tolist(),x.L_price,x.current_10k,x.constant_price_10k],['']+['n']*10,
              sz=9.4,highlight={9:'soft'},bold=(1,9))
    d.blank(28)
    d.hint(29,'固定篮子只含电、天然气、蒸汽、水和纯碱，按 2022 年数量加权。各项单价由原金额和数量复算，矿石另列。',sz=9.5)
    d.hint(30,'九岭用量包含多类锂原料和加工活动，单价保留年度频率，未与安居项目单耗拼接。',sz=9.5)
    d.blank(31)
    d.local(32,1,'投入原表核对','经营成本核对/九岭投入与单价.csv',3)
    d.local(32,4,'采购量价分解','经营成本核对/九岭量价分解.csv',3)
    d.local(32,7,'企业口径差异','经营成本核对/企业口径差异.csv',3)
    d.url(32,10,'上交所原件',d.source.at['SSE_MICA','url']+'#page=209','teal',2)
def panel(d):
    s=d.page(10,'可共同使用的月份','前四项为相邻月对数差。现货和投入用 CPI 环比链平减。产量、开工率来自同一份报告。未用跨缺口的变化替代月变化。',[12,11.9,11.7,11.7,11.9,10.9,12.6,12.6,12,12.3,13.8,12,12.7,11.5],44,(5,1),80)
    d.bar(4,'01    联合样本    /    表观耗用按产量核对版 + 净进口 − 库存增加计算，基差按 F − P 计算')
    d.hd(5,['月份','现货\nΔln P','产量\nΔln Q','开工率\nΔln U','三项投入\nΔln M','四项齐全','净进口\n吨','库存增加\n吨','表观耗用\n吨','配对合约','取价日','距到期\n天','基差\n元 / 吨','五项齐全'],35,sz=9.4)
    for r,z in enumerate(d.mo.itertuples(),6):
        s.set_row(r-1,17.7)
        d.row(r,[z.month,z.dlog_P,z.dlog_Q_same,z.dlog_U_same,z.dlog_basket,'是' if z.PQUM else '缺项',
                 z.N,z.dI,z.D_case,z.contract,z.basis_date,z.days_to_expiry,z.basis_yuan,'是' if z.PQUMB else '缺项'],
             ['','pc','pc','pc','pc','','n','signed','n','','','i','signed',''],sz=9.3,highlight={6:'soft' if z.PQUM else r%2,14:'soft' if z.PQUMB else r%2},bold=(1,))
        d.formula(r,6,f'IF(COUNT(B{r}:E{r})=4,"是","缺项")','是' if z.PQUM else '缺项','soft' if z.PQUM else r%2,'',sz=9.4)
        d.formula(r,14,f'IF(AND(F{r}="是",ISNUMBER(M{r})),"是","缺项")','是' if z.PQUMB else '缺项','soft' if z.PQUMB else r%2,'',sz=9.4)
    d.filter(5,40);d.blank(41)
    d.hint(42,'四项齐全 27 个月，最长连续 11 个月。加到期条件后 17 个月，最长连续 9 个月。表观耗用仅作物量对照。','soft')
    d.hint(43,'取价日为每月第 10 个交易日，剩余期限按实记。基差与风险溢价 E[P′] − F 分开。2025 年 9 月净进口未并入主表。')
    d.local(44,1,'联合观察月表','经营成本核对/联合观察月表.csv',4)
    d.local(44,5,'各窗口覆盖与断点','经营成本核对/联合可见性.csv',4)
    d.local(44,9,'配对合约逐笔依据','计算结果/tenor_stock.csv',3)
    d.local(44,12,'库存时点','计算结果/stock_timing.csv',3)
def equation(d):
    s=d.page(11,'生产一阶条件的五项分解','E09    ΔP = 工资变化 + 单位投入变化 + 负荷变化 + 当期调产项 + 预期下期调产项。合成、月度、内点分支，计价单位为最终品。',[13.2,13.2,13.2,13.2,13.2,13.2,13.2,13.2,13.2,13.2,13.2,13.2],33,(5,1),88,9)
    d.bar(4,'01    确定性锚    /    L = 3 个月，爬坡权重 0.45、0.80')
    e=result('观测接入核对')['anchor']
    for i,(k,value,fmt) in enumerate([('现货价 P',e['P'],'t'),('产量 Q',e['Q'],'t'),('有效能力',e['Ke'],'t'),('工资占价',e['wage_ratio'],'p2'),('投入占价',e['m_ratio'],'p2'),('负荷占价',e['load_ratio'],'p2')]):
        d.block(5,2*i+1,2,k,'head',bold=True)
        d.block(6,2*i+1,2,value,'soft',fmt,align='center',bold=True,sz=13)
    s.set_row(5,26);d.blank(7)
    d.bar(8,'02    单位经营投入正创新    /    t = 0 为首次决策，σₘ = 0.001，ρₘ = 0.75')
    d.hd(9,['冲击后\n月数','工资','单位投入','负荷','当期调产','未来调产','五项合计','政策 ΔP','差额绝对值','产量变化\n相对锚','新开工变化\n相对锚','有效能力\n相对锚'],34,sz=9.2)
    f=take('原式成本五项').query("L==3 and shock=='z_m'").set_index('month')
    z=read('irf_mean').query("id=='L3_base_75_C40_s1000' and shock=='z_m'").set_index('month')
    for r,t in enumerate([0,1,2,3,4,5,6,9,12,18,24,34],10):
        v=f.loc[t];q=z.loc[t]
        five=[v.wage,v.input,v.load,v.adjust_now,v.adjust_future]
        d.row(r,[t,*[x*1.e6 for x in five],1.e6*sum(five),1.e6*v.price,abs(v.price-sum(five)),
            p(q.Q_percent),p(q.J_percent),p(q.K_effective_percent)],['']+['sgn']*7+['s']+['+0.0000%;[Red]-0.0000%;0.0000%']*3,
            bold=(1,7),highlight={7:'soft'},sz=9.3)
        d.formula(r,7,f'SUM(B{r}:F{r})',1.e6*sum(five),'soft','sgn',sz=9.4,bold=True)
        d.formula(r,9,f'ABS(H{r}-G{r})/1000000',abs(1.e6*v.price-1.e6*sum(five))/1.e6,r%2,'s',sz=9.3)
    d.hint(22,'表中 B 至 H 列乘以 1,000,000 以展示微小变动。I 列用未放大单位。t = 0 时新增开工，t = 3 时这批项目首次影响有效能力。','pale',sz=9.4)
    d.blank(23)
    d.bar(24,'03    用同一比例换算产量与产能    /    价格、投入按 CPI 平减，行业数量用三项报价与开工率均可见的月份')
    d.hd(25,['期间','月数','月均产量\n吨','月均价格\n元 / 吨','实际报告\n平均开工率','锚负荷率','两率差值\n百分点','原料篮子\n与均价比','锚投入\n与锚价比','锚隐含能力\n吨 / 月','反算分母均值\n吨 / 月','产量尺度\n吨 / 单位'],35,sz=9)
    h=take('稳态量纲比较').query("scope=='同报全行业'")
    for r,t in enumerate(h.itertuples(),26):
        d.row(r,[t.period.replace('年前9月','前9月'),t.n,t.Q_avg,t.P_cpi_avg,t.report_U_avg,t.model_U,t.U_gap_pp,t.basket_to_price_ratio,
                t.anchor_m_ratio,t.matched_Q_implied_K,t.report_q_over_u_mean,t.model_Q_scale],
               ['','i','i','i','p2','p2','sgn','p2','p2','i','i','i'],sz=9.2,bold=(1,5,6),highlight={7:'warm'})
    d.hint(30,'价格和数量单位可以换算，投入占价与负荷率不随同一比例换算而变。辉石原料价格与全行业产量只作量级对照。','warm',sz=9.5)
    d.blank(31)
    d.local(32,1,'四类冲击逐月核对','经营成本核对/原式成本五项.csv',3)
    d.local(32,4,'合成单位','经营成本核对/合成单位核对.csv',3)
    d.local(32,7,'量纲比较','经营成本核对/稳态量纲比较.csv',3)
    d.local(32,10,'参数账本','经营成本核对/参数对应.csv',3)
    d.blank(33)
