"""Independent accounting and gates. Tests are successful when known failures are exposed."""
from cost_store import *
def run():
    x=take('联合观察月表').set_index('month')
    q=take('开工与产量').set_index('month')
    raw=take('局部扰动原式复核')
    ret=result('目标矩复核')
    ld=result('来源与版本')
    cost=take('安居投入').set_index('item')
    y=take('统计局旬价')
    a=get('audit')
    g=take('原式成本五项')
    cv=take('累计校验')
    j=take('九岭生产与销售')
    m=monthly()
    obs=result('观测接入核对')
    rr=take('利润与排产计数').query("h==1 and source=='同报配对'")
    arr=[]
    def check(label,v,unit,limit,ok,kind='完整性',expected=None):
        passed=bool(ok)
        if expected is not None:assert passed==expected,(label,v)
        elif not passed:raise ValueError((label,v))
        arr.append(dict(group=kind,item=label,observed=v,unit=unit,target=limit,status='满足' if passed else '未满足'))
    check('核心历史窗口',len(read('months_local')),'月','69',len(read('months_local'))==69)
    check('经营样本日历',len(x),'月','连续35',x.index.equals(m.index))
    check('同日美元与汇率',x.quote_days.sum(),'日','711',x.quote_days.sum()==711)
    check('来源文件复核',ld['counts']['sha_checked'],'项','逐件SHA256相符',ld['counts']['sha_checked']==sum(take('来源索引').sha256.notna()))
    check('项目单耗的干基一致性',abs(cost.loc['矿石干重','qty_per_t']-7.7299),'干吨/吨','<1e-10',abs(cost.loc['矿石干重','qty_per_t']-7.7299)<1e-10)
    check('浓硫酸及烧碱原页',y.verified_page.sum(),'旬','105',y.verified_page.sum()==105,'可见性',False)
    check('缺旬主列留空',x.basket.isna().sum(),'月','3',x.basket.isna().equals(x.n_dekads.lt(3)) and x.basket.isna().sum()==3)
    check('可比旬价格逆推',result('经营复核')['input_timing']['n_reverse_checks'],'项','196',len(take('前旬逆向核对'))==196)
    check('后报反推并入主列',int(x.loc[x.n_dekads<3,'basket'].notna().sum()),'项','0',x.loc[x.n_dekads<3,'basket'].isna().all())
    check('三项投入同月差分',x.dlog_basket.count(),'月','28',x.dlog_basket.count()==28)
    check('现价、产量、开工率、三项投入变化齐全',x.PQUM.sum(),'月','27',x.PQUM.sum()==obs['joint']==27)
    check('再有可配对基差',x.PQUMB.sum(),'月','17',x.PQUMB.sum()==obs['joint_basis']==17)
    check('同一份报告的产量开工率配对',x.Q_same.count(),'月','33',x.Q_same.notna().equals(x.U_same.notna()) and x.U_same.count()==33)
    check('三笔累计产量核对',(cv.actual-cv['case']).abs().max(),'吨','0',max(abs(cv.actual-cv['case']))==0 and cv.actual.diff().iloc[1]==66243)
    check('核对稿变化月数',(x.Q_case!=x.Q_book).sum(),'月','只涉及2024年6月',x.index[x.Q_case!=x.Q_book].tolist()==['2024-06'])
    check('2024年7月产量增减额',x.at['2024-07','Q_case_diff'],'吨','原表+92，核对−1283',x.at['2024-07','Q_case_diff']==-1283 and x.at['2024-07','Q_book_diff']==92)
    check('保存的原表产量误差',(x.Q_book-m.Q).abs().max(),'吨','0',(x.Q_book-m.Q).abs().max()==0)
    check('物量恒等式',(x.D_case-x.Q_case-x.N+x.dI).abs().max(),'吨','小于1e-6',(x.D_case-x.Q_case-x.N+x.dI).abs().max()<1.e-6 and x.D_case.count()==26)
    check('2025年9月主列净进口',x.tail(1).N.count(),'个数','缺失，未填零',x.tail(1).N.count()==0 and x.tail(1).D_case.count()==0)
    check('企业生产与销售范围',(j.util_calc-j.util_pct).abs().max(),'百分点','<0.005',(j.util_calc-j.util_pct).abs().max()<.005)
    for route,key in [('辉石','sc'),('云母','mica')]:
        g1=rr[rr.route==route]
        for marker,v in [('负',True),('非负',False)]:
            sub=g1[g1.margin==marker].iloc[0]
            idx=(m[key+'_profit']<0)==v
            q1=q[key+'_t'].diff().shift(-1)[idx].dropna()
            u1=q[key+'_pct'].diff().shift(-1)[idx].dropna()
            days=pd.PeriodIndex(q.index,freq='M').days_in_month
            daily=(q[key+'_t']/days).diff().shift(-1)[idx].dropna()
            check(route+'毛利'+marker+'，逐月复核',len(q1),'月','总量日均与负荷逐项一致',len(q1)==len(u1)==sub.n and
               (q1<0).sum()==sub.q_cut and (u1<0).sum()==sub.u_cut and (daily<0).sum()==sub.day_cut)
    check('局部一阶均衡条件',ret['max_linear'],'最大残差','<1e-9',ret['max_linear']<1e-9,'模型检验')
    check('组合选择条件',ret['max_portfolio'],'最大残差','<1e-7',ret['max_portfolio']<1e-7,'模型检验')
    check('两步长导数核对',ret['max_step_gap'],'最大相对差异','<0.001',ret['max_step_gap']<.001,'模型检验')
    check('成本五项分解',g.gap.abs().max(),'合成单位','<1e-12',len(g)==280 and g.gap.abs().max()<1.e-12,'模型检验')
    check('线性投影正交性',result('分离核对')['max_orth'],'最大误差','<1e-8',result('分离核对')['max_orth']<1.e-8,'模型检验')
    check('有限样本模拟核对',result('分离核对')['max_mc_z'],'模拟标准误','<7',result('分离核对')['max_mc_z']<7,'模型检验')
    check('可行域错误',ret['domain_errors'],'次','0',ret['domain_errors']==0,'模型检验')
    assert len(raw)==8120 and raw.passed.astype(bool).sum()==0 and (raw.max_abs_residual>1e-8).all()
    check('辨识实验原始非线性条件',raw.max_abs_residual.max(),'最大残差','≤1e-8',raw.max_abs_residual.max()<=1.e-8,'模型检验',False)
    check('前序情景原始非线性条件',a['raw_max'],'最大残差','≤1e-8',a['raw_max']<=1.e-8,'模型检验',False)
    check('L=3 整数开工率可区分波动',take('开工率显示精度').query("L==3 and interval_pp==1").changed_paths.iloc[0],
      '变化路径','至少1条',not bool(take('开工率显示精度').query("L==3 and interval_pp==1").guaranteed_flat.iloc[0]),'观测精度',False)
    check('参数账本与代码',ld['defaults']['n_code'],'个字段','33项一致',ld['defaults']['n_code']==33 and ld['defaults']['changed']==0)
    t=emit(arr,'质量核对')
    print(t[t.status=='未满足'].to_string(index=False))
    save(dict(commit=CFG['git'],rows=len(t),exposed_failures=len(t[t.status=='未满足']),
         independent_source_files=ld['counts']['sha_checked'],primary_unmodified=(x.Q_book-m.Q).abs().max()==0,
         base_raw_points=a['raw_points'],base_raw_failed=a['raw_failed'],extra_raw_points=len(raw),
         extra_raw_failed=int((~raw.passed).sum()),original_tolerance=CFG['design']['original_tol'],
         independent_of_base=False,can_estimate_here=False),'验算记录')
if __name__=='__main__':run()
