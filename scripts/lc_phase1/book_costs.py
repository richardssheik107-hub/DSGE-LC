from book_core import *
def costs(d):
    u=take('安居投入')
    s=d.page(3,'安居项目的设计物耗','遂宁安居 · 年产 20,000 吨电池级碳酸锂   |   单耗按设计年用量除以设计产量计算。两种矿重对应同一批矿。',[19,25,13,18,17,17,12,39],26,(5,1),90,9)
    d.bar(4,'01    物量与计量基准')
    d.hd(5,['投入','规格','投入单位','年用量','设计产量\n吨 / 年','单位产品用量','PDF 页','计价范围'])
    for r,item in enumerate(u.itertuples(),6):
        t='soft' if r in [7,8,10] else 'warm' if r==6 else r%2
        d.row(r,[item.item,item.spec,item.unit,item.annual_qty,item.annual_product_t,item.qty_per_t,item.page,item.usage],
              ['','','','i','i','qty','i',''],tone=t,bold=(1,6),left=(1,2,8))
        d.formula(r,6,'D%d/E%d'%(r,r),item.qty_per_t,t,'qty',bold=True,sz=10.5)
        d.url(r,7,str(item.page),d.source.loc['TQ_EIA','url']+'#page='+str(item.page),t,sz=10)
    d.blank(18);d.bar(19,'02    水分、生产日与人员')
    a=result('单耗换算')
    for r,k,ref,num,fmt,desc in [(20,'含水率','1-D7/D6',a['water_share'],'p2','两张原料表按干重与湿重相除。'),
           (21,'矿费差幅','F6/F7-1',a['wet_cost_markup'],'p2','若把干吨单价乘以湿吨数量，矿费会多算的比例。'),
           (22,'设计日产量','E7/330',a['design_daily'],'n','吨 / 生产日，按 330 天生产计算。'),
           (23,'设计定员',None,a['design_staff'],'i','人。项目定员与生产工时的口径不同。'),
           (24,'每吨年产能投资','1153210000/E7',a['designed_investment_cny_per_t_y'],'n','元 /（吨 / 年）。项目总投资口径，未用于替换开工参数。')]:
        d.block(r,1,2,k,r%2,align='left',bold=True)
        if ref:d.formula(r,3,ref,num,'soft',fmt,bold=True,sz=10)
        else:d.cell(r,3,num,'soft',fmt,bold=True)
        d.block(r,4,5,desc,r%2,align='left',sz=10)
    d.blank(25)
    d.local(26,1,'环评原件','来源原件/TQ_EIA.pdf',2)
    d.url(26,3,'现行干吨说明',d.source.loc['SCINDEX','url'],'input',2)
    d.url(26,5,'按单耗试算','单耗试算','teal',2)
    d.block(26,7,2,'历史报价代码同一性待核','warm',sz=10)
    s=d.page(4,'外购锂辉石路线的月度投入','矿价按每日美元报价 × 当日中间价，再求月均。硫酸和烧碱按三旬等权均价 × 设计单耗。F 至 L 列均为人民币元 / 吨碳酸锂。',[12.5,9,12.6,12.4,13.7,14.2,12.2,11.7,14,14,14.2,14.1,8.7,15.8],43,(5,1),80)
    d.bar(4,'01    日度配对与月度汇总    /    绿色列为可计价的三项合计，缺旬月份留空')
    d.hd(5,['月份','报价\n天数','矿价均值\n美元/干吨','汇率均值\n元/美元','人民币矿价\n元/干吨','精矿投入\n干基','硫酸投入\n98%','烧碱投入\n32%','三项合计','冶炼成本\n原表代理','原表减\n三项合计','现货价格','旬数','末旬发布日期'],35,sz=9.5)
    for r,z in enumerate(d.mo.itertuples(),6):
        s.set_row(r-1,17.5)
        d.row(r,[z.month,z.quote_days,z.sc6_usd,z.mean_fx,z.sc6_cny,z.ore_dry,z.acid,z.naoh,z.basket,z.sc_cost,z.unmatched,z.P,z.n_dekads,z.last_aux_date],
            ['','i','n','fx','n','n','n','n','n','n','n','n','i',''],bold=(1,),sz=9.5,
            highlight={9:'soft' if z.n_dekads==3 else 'warm',13:'warm' if z.n_dekads!=3 else r%2})
        d.formula(r,6,f"E{r}*'安居物耗'!$F$7",z.ore_dry,r%2,'n',sz=9.5)
        d.formula(r,9,f'IF(COUNT(F{r}:H{r})=3,SUM(F{r}:H{r}),"")',z.basket,'soft' if z.n_dekads==3 else 'warm','n',sz=9.5,bold=True)
        d.formula(r,11,f'IF(ISNUMBER(I{r}),J{r}-I{r},"")',z.unmatched,r%2,'n',sz=9.5)
    d.filter(5,40)
    d.blank(41)
    d.hint(42,'三项合计未含纯碱、水电气、人工、折旧及其他费用。矿料和流通市场报价的税费、运输边界仍有差异。','warm')
    d.hint(43,'2023 年 1 月、2024 年 2 月、2025 年 1 月各缺一旬。原表减三项合计仅作差额核对，不作独立成本项。')
    d.b.define_name('LC_Months',"='投入月价'!$A$6:$A$40")
def calc(d):
    s=d.page(2,'一吨碳酸锂的投入变化','蓝底为可编辑项。选择基准月后，输入单价变动。按安居设计物耗试算，未计入产量、采购合同与价格的均衡反馈。',[13.4]*12,28,(5,0),90,9)
    z=d.mo.iloc[-1]
    b=result('单耗换算')
    u=take('安居投入').set_index('item')
    def two(r,c,x,tone=0,fmt='',**kw):d.block(r,c,2,x,tone,fmt,**kw)
    def f2(r,c,expr,value,fmt='n',tone='soft',sz=11):
        two(r,c,'',tone,fmt,sz=sz,bold=True)
        d.formula(r,c,expr,value,tone,fmt,bold=True,sz=sz,align='right' if fmt else 'center')
    for i,k in enumerate(['试算月份 ▾','配对天数','美元 / 干吨','元 / 美元','元 / 干吨','当月可见旬数']):
        two(4,1+2*i,k,'head',bold=True)
    two(5,1,z.month,'input','@',align='center',bold=True,sz=13)
    s.data_validation('A5',{'validate':'list','source':'=LC_Months','input_title':'基准月','input_message':'选择2022-11至2025-09中的一个月份。','error_message':'请选择已有月份。','ignore_blank':False})
    s.set_row(4,29)
    idx="MATCH($A$5,LC_Months,0)"
    at=lambda c:f"INDEX('投入月价'!$"+c+"$6:$"+c+"$40,"+idx+")"
    for j,(c,v,fmt) in enumerate([('B',z.quote_days,'i'),('C',z.sc6_usd,'n'),('D',z.mean_fx,'fx'),('E',z.sc6_cny,'n'),('M',z.n_dekads,'i')]):
        f2(5,3+j*2,at(c),v,fmt,1,12)
    d.blank(6);d.bar(7,'01    改动单价    /    以基准月每个配对日发生相同增量计算')
    for i,h in enumerate(['投入','单价变动','变动单位','吨产品用量','金额变动 · 元','计量说明']):
        two(8,i*2+1,h,'head',bold=True)
    specs=[
      ('锂辉石报价',100,'美元 / 干吨','矿石干重',7,'C9*G9*G5',b['dry_d100'],'干基 SC6'),
      ('汇率',0,'元 / 美元','矿石干重',7,'C10*G10*E5',0,'美元均价固定'),
      ('浓硫酸',0,'元 / 吨','浓硫酸',8,'C11*G11',0,'98%'),
      ('烧碱',0,'元 / 吨','烧碱',10,'C12*G12',0,'32% NaOH'),
      ('纯碱',0,'元 / 吨','纯碱',9,'C13*G13',0,'99% Na₂CO₃'),
      ('电力',0,'元 / 千瓦时','电',16,'C14*G14',0,'园区购电'),
      ('天然气',0,'元 / 立方米','天然气',17,'C15*G15',0,'园区管网')]
    for r,(k,v,unit,it,page,f,expect,caption) in enumerate(specs,9):
        s.set_row(r-1,22.5);tone=r%2
        two(r,1,k,tone,align='left',bold=True)
        two(r,3,v,'input','t' if r in [10,14,15] else 'n',align='right',bold=True,sz=11)
        two(r,5,unit,tone,sz=10)
        f2(r,7,f"'安居物耗'!F{page}",float(u.at[it,'qty_per_t']),'qty',tone,10.5)
        f2(r,9,f,expect,'sgn','soft')
        two(r,11,caption,tone,sz=10)
        s.data_validation('C'+str(r),{'validate':'custom','value':f'=ISNUMBER(C{r})','input_title':'输入带符号的单价增量','input_message':unit+'，上涨为正，下降为负。','error_message':'只接受数字。'})
    d.block(16,1,8,'矿价与汇率交叉项    Δ美元报价 × Δ汇率 × 干矿单耗','pale',align='left')
    f2(16,9,'C9*C10*G9',0,'sgn')
    two(16,11,'同时变动时计入','pale',sz=9.5)
    d.blank(17);d.bar(18,'02    单位金额对照    /    人民币元每吨碳酸锂')
    layouts=[
     ('精矿、硫酸和烧碱的基准合计',f'IF(K5=3,{at("I")},"")',z.basket,'n','仅三旬齐全时显示'),
     ('上述三项变动，含汇率交叉项','SUM(I9:I12)+I16',b['dry_d100'],'sgn','不含纯碱、电、气'),
     ('变动后的三项合计','IF(ISNUMBER(G19),G19+G20,"")',z.basket+b['dry_d100'],'n','可与基准合计比较'),
     ('全部所列投入的金额增量','SUM(I9:I16)',b['dry_d100'],'sgn','只比较增量，未计算全成本'),
     ('原表冶炼成本代理',at('J'),z.sc_cost,'n','独立列示，不随输入项改变')]
    for r,(k,expr,val,fmt,note) in enumerate(layouts,19):
        s.set_row(r-1,24)
        d.block(r,1,6,k,'navy' if r==22 else r%2,align='left',bold=True)
        f2(r,7,expr,val,fmt,'teal' if r==22 else 'soft',12)
        d.block(r,9,4,note,r%2,align='left',sz=10)
    d.blank(24)
    d.block(25,1,12,'','warm')
    d.formula(25,1,'IF(OR(E5+C9<=0,G5+C10<=0),"请检查矿价或汇率增量，变动后的均值应大于零。",IF(K5=3,"该月三旬齐全。纯碱、电力、天然气仅计入变动额。","该月缺一旬。保留增量试算，三项基准与变动后合计留空。"))',
       '该月三旬齐全。纯碱、电力、天然气仅计入变动额。','warm','',align='left',sz=10.5,bold=True)
    d.hint(26,'初始示例为矿价上涨 100 美元 / 干吨，其余增量为零。负值代表单价下降，输入值须符合实际计量和价格范围。')
    d.blank(27)
    for j,k in enumerate(['安居物耗','投入月价','报价关系','数据入口']):d.url(28,1+j*3,k,k,'teal' if j%2==0 else 'navy',3)
