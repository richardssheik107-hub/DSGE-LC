"""Single aligned E31 observation matrix. Preserve source versions, units and missingness."""
from cost_store import *
from model.dsge import Parameters
def combined():
    df=monthly()
    n=take('干矿和两项辅料').set_index('month')
    s=take('开工与产量').set_index('month')
    v=take('月报版本核对').set_index('month')
    b=take('矿料干湿基').set_index('month')
    a=take('替代核对序列').set_index('month')
    t=take('辅料发布时点').set_index('month')
    pair=read('tenor_stock').query("method=='10th'").copy()
    pair.index=pair.t.str[:7]
    assert len(pair)==pair.index.nunique()==21
    z=df[['P','P_n','sc6_usd','sc6_cny','cpi','ppi','Q','sc_cost','sc_profit','mica_cost','mica_profit','N','dI','D_apparent']].copy()
    z=z.rename(columns={'Q':'Q_book','D_apparent':'D_book'})
    z['Q_case']=a.Q;z['D_case']=a.D_apparent
    z['Q_case_diff']=a.Q.diff();z['Q_book_diff']=z.Q_book.diff()
    z['Q_same']=s.total_t;z['U_same']=s.util_pct*.01
    z['U_lower']=z.U_same-.005;z['U_upper']=z.U_same+.005
    z['Q_SC']=s.sc_t;z['U_SC']=s.sc_pct*.01
    z['Q_LM']=s.mica_t;z['U_LM']=s.mica_pct*.01
    z['Q_brine']=s.salt_t;z['Q_recycling']=s.recycle_t
    z['Q_grade_gap']=s.sum_minus_total_t
    z['K_implied']=s.all_denom_t;z['K_implied_min']=s.all_lo_t;z['K_implied_max']=s.all_hi_t
    z['report_key']=s.key;z['report_vintage']=s.report
    z['first_announcement']=v.date;z['first_t']=v.origin_t;z['first_mom_pct']=v.origin_change_pct
    z['SMM_key']=v.key
    z['quote_days']=b.days;z['mean_fx']=b.mean_fx;z['ore_dry']=b.dry_ore
    z['n_dekads']=n.dekads;z['acid']=n.acid_input_complete;z['naoh']=n.base_input_complete
    z['basket']=n.partial_complete;z['unmatched']=n.unmatched_complete
    z['last_aux_date']=n.release_latest.where(n.dekads==3)
    z['last_aux_delay']=n.release_delay_days.where(n.dekads==3)
    z['basket_visible_aux']=t.visible_basket
    z['basis_date']=pair.t;z['contract']=pair.code;z['days_to_expiry']=pair.days
    z['spot_paired']=pair.P;z['futures_paired']=pair.F;z['basis_yuan']=pair.F-pair.P
    z['basis_log']=np.log(pair.F/pair.P)
    for k in ['P','sc_cost','mica_cost','ore_dry','basket','basket_visible_aux','Q_book','Q_case','Q_same','Q_SC','Q_LM','U_same','U_SC','U_LM']:
        u=z[k] if k.startswith(('Q_','U_')) else z[k]/z.cpi
        z['dlog_'+k]=np.log(u).diff()
    z['growth_case_vs_book_flip']=(z.Q_case_diff*z.Q_book_diff<0).where(z.Q_case_diff.notna())
    z['PQUM']=z[['dlog_P','dlog_Q_case','dlog_U_same','dlog_basket']].notna().all(axis=1)
    z['PQUM_same_report']=z[['dlog_P','dlog_Q_same','dlog_U_same','dlog_basket']].notna().all(axis=1)
    z['PQUMB']=z.PQUM & z.basis_log.notna()
    z['PQUM_visible_aux']=z[['dlog_P','dlog_Q_same','dlog_U_same','dlog_basket_visible_aux']].notna().all(axis=1)
    assert (z.PQUM==z.PQUM_same_report).all()
    assert (z.ore_dry+z.acid+z.naoh-z.basket).abs().max()<1.e-7
    assert (z.D_case-z.Q_case-z.N+z.dI).abs().max()<1.e-7
    assert (z.Q_same/z.U_same-z.K_implied).abs().max()<1.e-7
    assert (z.dlog_basket-n.partial_complete_dlog).abs().max()<1.e-11
    assert (z.Q_case-z.Q_book).abs().gt(0).sum()==1
    assert (z.Q_case-z.Q_book).sum()==1375
    assert z['growth_case_vs_book_flip'].sum()==1
    emit(z.reset_index(),'联合观察月表')
    out=[]
    for keys,need in [
        ('现货价',('P',)),('产量核对版',('Q_case',)),('同报产量与负荷',('Q_same','U_same')),
        ('外购辉石成本',('sc_cost',)),('干矿加酸碱',('basket',)),('月末可用辅料',('basket_visible_aux',)),
        ('可核表观耗用',('D_case',)),('配对基差',('basis_log',)),
        ('现价与产量变化',('dlog_P','dlog_Q_case')),
        ('现价产量负荷变化',('dlog_P','dlog_Q_same','dlog_U_same')),
        ('再加冶炼成本',('dlog_P','dlog_Q_same','dlog_U_same','dlog_sc_cost')),
        ('再加三项投入',('dlog_P','dlog_Q_same','dlog_U_same','dlog_basket')),
        ('再加月末辅料组',('dlog_P','dlog_Q_same','dlog_U_same','dlog_basket_visible_aux')),
        ('三项与配对基差',('dlog_P','dlog_Q_same','dlog_U_same','dlog_basket','basis_log'))]:
        m=z[list(need)].notna().all(axis=1)
        rec=dict(label=keys,columns=' '.join(need),actual=m.sum(),first=m[m].index[0],last=m[m].index[-1],
              gaps=' '.join(z.index[~m].tolist()),contiguous_pairs=(m&m.shift(fill_value=False)).sum(),
              longest=int(m.groupby((~m).cumsum()).sum().max()))
        for lag in (1,3,6):rec['overlap_lag'+str(lag)]=(m&m.shift(lag,fill_value=False)).sum()
        out.append(rec)
    c=emit(out,'联合可见性')
    print(c[['label','actual','first','last','longest']].to_string(index=False))
    return z
def scale(z):
    p=Parameters()
    s=read('model_check').query("id=='L3_base_75_C40_s1000'").iloc[0]
    anchor=dict(wage_ratio=s.anchor_w/p.al/s.anchor_P,m_ratio=p.m_bar/s.anchor_P,
                load_ratio=p.alpha_q*s.util**p.nu_q/s.anchor_P,util=s.util,P=s.anchor_P,Q=s.anchor_Q,Ke=s.anchor_K_effective)
    assert abs(sum(anchor[k] for k in ('wage_ratio','m_ratio','load_ratio'))-1)<1.e-13
    rows=[]
    for key,lo,hi in [('样本','2022-11','2025-09'),('2023年','2023-01','2023-12'),('2024年','2024-01','2024-12'),
                       ('2025年前9月','2025-01','2025-09')]:
        part=z.loc[lo:hi]
        for lab,price,q in [('同报全行业','P','Q_same'),('同报辉石','P','Q_SC')]:
            v=part.dropna(subset=[q,'basket','U_same']).copy()
            u=v.U_SC if q=='Q_SC' else v.U_same
            # Two independent normalizations. Scaling Q and K by the same factor cannot change utilization.
            qbar=v[q].mean();pbar=(v[price]/v.cpi).mean()
            s_Q=qbar/s.anchor_Q;s_P=pbar/s.anchor_P
            kfit=s_Q*s.anchor_K_effective;kobs=(v[q]/u).mean()
            ratio=(v.basket/v.cpi).mean()/pbar
            rows.append(dict(period=key,scope=lab,n=len(v),first=v.index.min(),last=v.index.max(),Q_avg=qbar,
                P_cpi_avg=pbar,model_Q_scale=s_Q,model_P_scale=s_P,matched_Q_implied_K=kfit,
                report_q_over_u_mean=kobs,report_U_avg=u.mean(),model_U=s.util,
                U_gap_pp=100*(u.mean()-s.util),anchor_m_converted=p.m_bar*s_P,
                basket_cpi_avg=(v.basket/v.cpi).mean(),anchor_m_ratio=anchor['m_ratio'],basket_to_price_ratio=ratio,
                sc_to_price_ratio=(v.sc_cost/v.cpi).mean()/pbar,
                decision='仅尺度比较，矿料口径限辉石路线，税费未统一'))
    emit(rows,'稳态量纲比较')
    print(anchor)
    save(dict(anchor=anchor,usable_levels=int(z.basket.count()),changes=int(z.dlog_basket.count()),
         joint=int(z.PQUM.sum()),joint_basis=int(z.PQUMB.sum()),joint_visible=int(z.PQUM_visible_aux.sum()),
         paired_basis=int(z.basis_log.count()),note='P、Q 的共同比例缩放保留 m/P 与 Q/K，未据此设参。'),'观测接入核对')
if __name__=='__main__':scale(combined())
