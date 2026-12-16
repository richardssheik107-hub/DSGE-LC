from book_core import *
from august_check import augmented
def vintage(d):
    s=d.page(5,'全国碳酸锂产量的版本核对','单位为吨。34 份月报和 1 份单品快报共覆盖 35 个月。初发产量空白表示原页未报确切吨数，核对版只变更 2024 年 6 月。',[13,16,12,12,13,12,12,11.5,12,12,13.5,13.5,16],45,(5,1),80)
    d.bar(4,'01    按披露顺序对照    /    点击月份可查看当期 SMM 产量公告')
    d.hd(5,['所属月份','月报发布日期','初发产量','初发环比','通惠后报','五矿后报','原表','核对版','版本差额','原表增减','核对增减','核对环比','通惠来源'],32,sz=9.8)
    for r,x in enumerate(augmented().itertuples(),6):
        s.set_row(r-1,17.4)
        y=d.mo.iloc[r-6]
        d.row(r,[x.month,str(x.date)[:10] if not empty(x.date) else '原页未取得',x.origin_t,p(x.origin_change_pct),
            x.th_total,x.wk_total,x.book_Q,x.case_Q,x.case_minus_book_t,y.Q_book_diff,y.Q_case_diff,p(x.case_change_pct),x.th_key],
            ['','','i','pc','i','i','i','i','signed','signed','signed','pc',''],sz=9.5,bold=(8,),
            highlight={2:'warm' if empty(x.date) else r%2,8:'soft',9:'warm' if x.case_minus_book_t!=0 else r%2,
                        11:'warm' if x.month=='2024-07' else r%2})
        if not empty(x.url):d.url(r,1,x.month,x.url,r%2,sz=9.5)
        d.url(r,13,x.th_key,d.source.at[x.th_key,'url'],r%2,sz=9.5)
        d.formula(r,9,f'H{r}-G{r}',x.case_minus_book_t,'warm' if x.case_minus_book_t!=0 else r%2,'signed',sz=9.5)
        if r>6:
            d.formula(r,10,f'G{r}-G{r-1}',y.Q_book_diff,r%2,'signed',sz=9.5)
            d.formula(r,11,f'H{r}-H{r-1}',y.Q_case_diff,'warm' if x.month=='2024-07' else r%2,'signed',sz=9.5)
            d.formula(r,12,f'H{r}/H{r-1}-1',p(x.case_change_pct),r%2,'pc',sz=9.5)
    d.filter(5,40);d.blank(41)
    d.hint(42,'2024 年 6 月    1—6 月累计 298,464 吨 − 1—5 月累计 232,221 吨 = 66,243 吨。早期预估为 64,868 吨。','soft')
    d.hint(43,'2024 年 7 月    当月产量 64,960 吨。6 月分母调整后，增减额由 +92 吨变为 −1,283 吨。','warm')
    d.hint(44,'2024 年 8 月    9 月 6 日快报只列环比 −6%、同比 +36%。两份后报均列 61,330 吨，按后报重算的两个增速与快报取整值一致。')
    d.hint(45,'2023 年 3 月和 4 月的初发数与后报数存在差别，未覆盖原表。通惠与五矿的部分表格同引 SMM，只核版本。')
def util(d):
    s=d.page(6,'产量与开工率按同一份报告配对','产量单位为吨。开工率按报告原有整数精度记录。右侧为全国总量除以开工率的反算分母，未将它认定为 E12 有效产能。',[13,12.5,11,12.7,11.8,12,12,12,12,12,13,15,15,15],43,(5,1),80)
    d.bar(4,'01    分路线产量与开工率    /    前两个月缺少可配对的分路线开工率')
    d.hd(5,['月份','全国\n产量','全国\n开工率','辉石\n产量','辉石\n开工率','云母\n产量','云母\n开工率','盐湖\n产量','盐湖\n开工率','回收\n产量','分项合计\n减全国','反算分母\n吨 / 月','下界\n吨 / 月','上界\n吨 / 月'],33,sz=9.5)
    for r,x in enumerate(take('开工与产量').itertuples(),6):
        s.set_row(r-1,17.3)
        d.row(r,[x.month,x.total_t,p(x.util_pct),x.sc_t,p(x.sc_pct),x.mica_t,p(x.mica_pct),x.salt_t,
                 p(x.salt_pct),x.recycle_t,x.sum_minus_total_t,x.all_denom_t,x.all_lo_t,x.all_hi_t],
           ['','i','0%','i','0%','i','0%','i','0%','i','signed','i','i','i'],bold=(1,3),sz=9.5,
           highlight={3:'soft',5:'soft',7:'soft',11:'warm' if abs(x.sum_minus_total_t)>0 else r%2})
        if not empty(x.total_t):
            d.formula(r,11,f'D{r}+F{r}+H{r}+J{r}-B{r}',x.sum_minus_total_t,'warm' if abs(x.sum_minus_total_t)>0 else r%2,'signed',sz=9.5)
            for j,den,n in [(12,f'C{r}',x.all_denom_t),(13,f'(C{r}+0.5%)',x.all_lo_t),(14,f'(C{r}-0.5%)',x.all_hi_t)]:
                d.formula(r,j,f'B{r}/{den}',n,r%2,'i',sz=9.5)
    d.filter(5,40);d.blank(41)
    d.hint(42,'如果开工率四舍五入到整数百分比，分母下界为产量 ÷（开工率 + 0.5 个百分点），上界同理取减。只有取整不确定性计入区间。')
    d.hint(43,'报告取样为 2023 年 1 月用 TH2310，2—9 月用 TH2310B，其余用 TH2603。只取所在月结束后、同报同时列示的产量和开工率。')
def timing(d):
    s=d.page(7,'负毛利后，产量是否下调','毛利直接取原表。产量与开工率采用同报告的 33 个月，次月比较可用 32 对。日均产量按当月自然日数折算。',[16,13,13,12,12,12,12,12,12,12,13,14],31,(5,2),88,9)
    d.bar(4,'01    按当月毛利分组    /    每组计数均保留未减产月份')
    d.hd(5,['生产路线','当月毛利','比较期\n月后','配对数','总产量\n下降','总产量\n增加','日均量\n下降','开工率\n下降','开工率\n持平','开工率\n上升','量增且负荷\n未升','负荷变化中位\n百分点'],36,sz=9.4)
    f=take('利润与排产计数')
    f=f[(f.source=='同报配对')].sort_values(['h','route','margin'],ascending=[True,False,True])
    for r,x in enumerate(f.itertuples(),6):
        d.row(r,['锂'+x.route,x.margin,x.h,x.n,x.q_cut,x.q_rise,x.day_cut,x.u_cut,x.u_flat,
                  x.u_rise,x.upQ_noUpU,x.u_median],['','','i','i','i','i','i','i','i','i','i','sgn'],
             tone=('soft' if x.margin=='负' else 'pale') if x.h==1 else r%2,bold=(1,4,5,8),sz=10)
        s.set_row(r-1,20)
    d.blank(18);d.bar(19,'02    毛利口径对照    /    在成本、毛利和现货报价同时有值的日子比较')
    for j,(a,w,k) in enumerate([(1,2,'路线'),(3,2,'可比报价日'),(5,2,'符号不同的天数'),(7,2,'日度不一致比例'),(9,2,'符号不同的月份'),(11,2,'可比月份')]):
        d.block(20,a,w,k,'head',sz=10,bold=True)
    for r,x in enumerate(take('利润指标差别').sort_values('route',ascending=False).itertuples(),21):
        for j,(k,fmt) in enumerate([('锂辉石' if x.route=='sc' else '锂云母',''),(x.n,'i'),(x.sign_reversed,'i'),
             (x.sign_reversed/x.n,'p2'),(x.month_reversed,'i'),(35,'i')]):
            d.block(r,j*2+1,2,k,'warm' if j in [2,4] else r%2,fmt,bold=j in [0,2,4],sz=10.5)
    d.blank(23);d.bar(24,'03    产量增长与开工率的区别    /    2023 年 1 月至 2025 年 9 月')
    d.hd(25,['路线','月数','期初产量','期末产量','期初\n开工率','期末\n开工率','最低值','最高值','分母区间\n上移','区间\n重叠','区间\n下移','量与开工率\n反向'],31,sz=9.5)
    for r,x in enumerate(take('开工范围').itertuples(),26):
        d.row(r,[{'sc':'锂辉石','mica':'锂云母','all':'全国','salt':'盐湖'}[x.route],x.n,x.start_Q,x.end_Q,p(x.start_U),p(x.end_U),p(x.pct_min),
                 p(x.pct_max),x.up,x.overlap,x.down,x.opposite],['','i','i','i','0%','0%','0%','0%','i','i','i','i'],bold=(1,),sz=10)
    d.blank(30)
    d.hint(31,'原表毛利与“现货价 − 冶炼成本”在部分月份符号相反。表内比较的是行业汇总指标，未观察同一家企业的停产决定。','warm',sz=10)
def links(d):
    s=d.page(8,'矿料报价与冶炼成本的同步变化','上表比较 CPI 平减后的相邻月对数变化，含常数项。下表保留季度间的差别和异常报价。斜率用于检查报价口径。',[21,11,12.5,12.5,12.8,12,13,13,13,13,14],34,(5,1),86,9)
    d.bar(4,'01    当月投入变化与外购辉石冶炼成本变化    /    同月比较列固定 25 对相邻月份')
    d.hd(5,['投入指标','有效月数','当月斜率','HAC(2)\n标准误','拟合 R²','删一最低','删一最高','共同月数','同月斜率','同月 R²','加盐价后\n投入斜率'],33,sz=9.5)
    f=take('投入同月比较').query("deflator=='cpi' and term=='item'").set_index(['input','basis','spec'])
    for r,(key,label) in enumerate([('干矿','干基精矿'),('三项齐全','三项齐全'),('按旬天数','三项 · 日数加权'),('仅可见旬','三项 · 仅可见旬'),
             ('后报反推','三项 · 后报反推'),('月末可用辅料','三项 · 月末辅料'),('仅辅料','仅两项辅料')],6):
        x=f.loc[key,'各自','直接'];y=f.loc[key,'同月','直接'];v=f.loc[key,'各自','盐价同列']
        d.row(r,[label,x.n,x.coef,x.se_HAC2,x.r2,x.loo_min,x.loo_max,y.n,y.coef,y.r2,v.coef],
          ['','i','t','t','t','t','t','i','t','t','t'],tone='soft' if r==7 else r%2,bold=(1,3,9),sz=9.6)
    d.blank(13);d.bar(14,'02    同月内相邻报价日    /    人民币矿价变动与冶炼成本变动，元 / 吨')
    d.hd(15,['季度','配对天数','稳健斜率','常数项','最小二乘\n斜率','误差绝对值\n中位数','误差在 1 元\n内的比例','最大误差\n绝对值','用上季关系\n核对天数','其中 1 元内\n天数','跨季核对\n中位误差'],36,sz=9)
    q=take('日度报价同步').query("span=='季度' and filter=='同月'")
    prev=take('逐季关系验证').query("same_month==True").set_index('quarter')
    for r,x in enumerate(q.itertuples(),16):
        extra=prev.loc[x.period,['n','near','median_absolute']].to_list() if x.period in prev.index else [None]*3
        d.row(r,[x.period,x.n,x.robust,x.intercept,x.ols,x.med_abs_err,x.near_1,x.worst,*extra],
            ['','i','t','t','t','n','p','n','i','i','n'],sz=9.5,bold=(1,3),highlight={3:'soft'})
    d.blank(28);d.bar(29,'03    交叉核对')
    a=result('日报价复核')
    d.hint(30,'稳健斜率取 Theil–Sen 两两斜率中位数，常数项取剩余差额中位数。跨季核对使用上季关系和本期矿价变化。',sz=9.5)
    d.hint(31,f'同月 {a["intra_n"]} 对变化中有 {a["intra_usd_same"]} 对美元矿价未变。按上季关系核对 {a["ncheck"]} 对，其中 {a["ncheck_near"]} 对误差在 1 元以内，{a["over_100"]} 对超 100 元。','soft',sz=9.5)
    d.hint(32,'同日定价会带来强相关，部分合同也参考碳酸锂价格。稳健斜率不能直接当作物耗，历史成本核算式仍待原始说明。','warm',sz=9.5)
    d.blank(33)
    d.local(34,1,'逐日变化','经营成本核对/报价与汇率逐日.csv',3)
    d.local(34,4,'跨季核对','经营成本核对/上季关系逐日核对.csv',3)
    d.url(34,7,'SMM 定价机制',d.source.at['SMM_LINK','url'],'teal',3)
    d.url(34,10,'投入月价','投入月价','navy',2)
