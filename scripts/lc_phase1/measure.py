"""Descriptive associations, not causal impulse estimation. Missing periods are retained on the calendar."""
from common import *
from inputs import COMPANY,PUBLIC
def hac(mat,q):
    frame=mat.replace([np.inf,-np.inf],np.nan).dropna()
    y=frame.iloc[:,0].to_numpy();x=np.c_[np.ones(len(y)),frame.iloc[:,1:].to_numpy()]
    n,k=x.shape
    if n<=k+3 or np.linalg.matrix_rank(x)<k:return []
    b=np.linalg.lstsq(x,y,rcond=None)[0];e=y-x@b
    w=x*e[:,None];s=w.T@w
    dates=pd.PeriodIndex(frame.index,freq='M').asi8
    for r in range(1,q+1):
        a,i,j=np.intersect1d(dates+r,dates,return_indices=True)
        v=w[i].T@w[j];s+=(1-r/(q+1))*(v+v.T)
    inv=np.linalg.inv(x.T@x);cov=inv@s@inv*(n/(n-k))
    se=np.sqrt(np.diag(cov))
    r2=1-e@e/((y-y.mean())@(y-y.mean()))
    loo=np.vstack([np.linalg.lstsq(np.delete(x,i,axis=0),np.delete(y,i),rcond=None)[0] for i in range(n)])
    return [dict(term=key,coef=b[j],se_HAC2=se[j],loo_min=loo[:,j].min(),loo_max=loo[:,j].max(),
                 n=n,k=k,start=frame.index[0],end=frame.index[-1],r2=r2,rmse=np.sqrt(e@e/n),
                 condition=np.linalg.cond(x)) for j,key in enumerate(['const']+frame.columns[1:].tolist())]
def bivar(x,f,label,lag):
    ab=pd.concat([x,f.shift(-lag)],axis=1).dropna()
    return dict(pair=label,second_delay=lag,n=len(ab),start=ab.index[0],end=ab.index[-1],
                pearson=ab.iloc[:,0].corr(ab.iloc[:,1]),spearman=ab.iloc[:,0].corr(ab.iloc[:,1],method='spearman'))
def month_stats(df):
    x=df.loc[slice(*CFG['data']['cost'])];fits=[];cors=[];timing=[]
    for route,ore,cost in [('SC6','sc6_cny','sc_cost'),('mica','mica_cny','mica_cost')]:
        for price in ['nominal','cpi','ppi']:
            den=x[price] if price!='nominal' else pd.Series(1.,index=x.index)
            dl=lambda s:np.log(s/den).diff()
            y=dl(x[cost]);o=dl(x[ore]);lc=dl(x.P)
            if price=='nominal':
                for i,j,k in [(o,y,'ore_cost'),(lc,o,'LC_ore'),(lc,y,'LC_cost')]:
                    for h in [-2,-1,0,1,2]:cors.append(bivar(i,j,route+'_'+k,h))
            specs={'direct':dict(y=y,ore=o),'distributed':dict(y=y,ore=o,ore_l1=o.shift(1)),
                   'feedback':dict(y=y,ore=o,ore_l1=o.shift(1),LC=lc,LC_l1=lc.shift(1)),
                   'future_placebo':dict(y=y,ore=o,ore_l1=o.shift(1),ore_f1=o.shift(-1)),
                   'reverse':dict(y=o,LC=lc,LC_l1=lc.shift(1)),
                   'salt_only':dict(y=y,LC=lc),'reverse_lag':dict(y=o,ore_l1=o.shift(1),LC_l1=lc.shift(1)),
                   'LC_lag':dict(y=lc,ore_l1=o.shift(1),LC_l1=lc.shift(1)),
                   'unit_slope':dict(y=(x[cost]/den).diff(),ore=(x[ore]/den).diff())}
            if route=='SC6':
                for k in ['mean_product','fred_product','ore_all_rmb','ore_aus_rmb']:
                    specs[k]=dict(y=y,ore=dl(x[k]))
                    specs[k+'_same']=dict(y=y.where(dl(x[k]).notna()),ore=o)
                specs['date_matched']=dict(y=dl(x.cost_same_days),ore=dl(x.sc6_same_days))
            for code,m in specs.items():
                for rec in hac(pd.DataFrame(m),CFG['data']['hac_lags']):
                    fits.append(dict(route=route,deflator=price,spec=code,**rec))
        # Actual production adjustment is descriptive by route. Expose common calendar/seasonality.
        q='lc_output_spodumene_t' if route=='SC6' else 'lc_output_lepidolite_t'
        m='sc_profit' if route=='SC6' else 'mica_profit'
        for h in [0,1,2,3]:
            qt=np.log(df[q]);outcome=(qt-qt.shift(1)).shift(-h) if h==0 else qt.shift(-h)-qt
            g=pd.DataFrame(dict(y=100*outcome,margin=x[m]/10000,neg=(x[m]<0).where(x[m].notna()))).reindex(x.index).dropna()
            A=g.loc[g.neg==True,'y'];B=g.loc[g.neg==False,'y']
            timing.append(dict(route=route,h=h,n=len(g),n_negative=len(A),n_nonnegative=len(B),
                avg_negative=A.mean(),median_negative=A.median(),avg_nonnegative=B.mean(),median_nonnegative=B.median(),
                corr=g.y.corr(g.margin),share_drop_if_negative=(A<0).mean(),share_drop_if_positive=(B<0).mean(),
                start=g.index.min(),end=g.index.max()))
    write(fits,'cost_fits');write(timing,'margin_volume');write(cors,'timing_cost')
def evidence(df,dz):
    x=df.loc[slice(*CFG['data']['cost'])].copy()
    rows=[]
    Li=6.94;O=15.999;C=12.011
    coef=(2*Li+O)/(2*Li+C+3*O)/.06
    # Legacy sensitivities only. The dry-basis project comparison is in cost_store.material().
    for name,intensity in [('Yongan',8.2233),('Xinhu',8.76)]+[(f'recovery_{v}',coef/v) for v in (.8,.85,.9,1.)]:
        a=x.sc6_cny*intensity;d=x.sc_cost-a
        rows.append(dict(design=name,tons_SC6=intensity,implied_equivalent_recovery=coef/intensity,median_ore_yuan=a.median(),
                         median_ratio=(a/x.sc_cost).median(),min_ratio=(a/x.sc_cost).min(),max_ratio=(a/x.sc_cost).max(),
                         months_purchase_above_proxy=(d<0).sum(),median_unmatched_yuan=d.median(),
                         last_cny_t=a.iloc[-1],last_delta_100usd=intensity*100*dz.loc[(dz.month==x.index[-1])&dz.sc6_cny.notna(),'cny_per_usd'].mean()))
        x[name+'_ore']=a;x[name+'_unmatched']=d
    write(rows,'intensity')
    write(x[['sc6_cny','sc_cost','Yongan_ore','Xinhu_ore','Yongan_unmatched','Xinhu_unmatched','sc_profit','P','lc_output_spodumene_t']].reset_index(),'ore_cost')
    w=dz.copy();w=w[w.month.isin(x.index)]
    w['both']=w.sc_cost+w.sc_profit-w.mica_cost-w.mica_profit
    w['p_gap']=w.sc_cost+w.sc_profit-w.P
    z=w[['sc_cost','sc_profit','mica_cost','mica_profit','P','both','p_gap']].dropna()
    info=dict(n=len(z),route_value_agree_to_yuan=int((z.both.abs()<=1.0000001).sum()),
      same_as_spot_to_yuan=int((z.p_gap.abs()<=1.0000001).sum()),med_abs_price_diff=z.p_gap.abs().median(),
      max_abs_price_diff=z.p_gap.abs().max(),effective_n_price_fx=int(x.fxmatch_n.sum()),fx_mean_last=w.loc[w.month==x.index[-1],'cny_per_usd'].mean(),
      forex_daily_vs_monthly_max_pct=100*abs(x.mean_product/x.sc6_cny-1).max(),
      SMM_total_q_share_spodumene=x.lc_output_spodumene_t.sum()/x.Q.sum(),loss_months=int((x.sc_profit<0).sum()))
    put(info,'price_cost_proxy')
def annual():
    p=pd.read_csv(COMPANY);v=p[(p.source_id=='YX_AR25')&(p.period.astype(str)=='2025')].set_index('indicator').value
    # Prior-year comparative in annual report p.22. All comparisons within the same segment.
    costs={'direct_material':[741753755.26,v['direct_material_cost_lithium_business']],
         'direct_labor':[88575419.04,v['direct_labor_cost_lithium_business']],
         'fuel_power':[409401696.56,v['fuel_power_cost_lithium_business']],
         'overhead':[407783135.34,v['manufacturing_overhead_lithium_business']],
         'total':[1647514006.20,v['cost_lithium_business_segment']]}
    t=pd.DataFrame(costs,index=[2024,2025]);t.index.name='year'
    assert (abs(t.iloc[:,:4].sum(axis=1)-t.total)<1e-4).all()
    t['sales']=[26028,v.sales];t['output']=[26048,v.production];t['inventory']=[453,v.ending_inventory]
    t['reconciliation']=t.inventory.shift(1)+t.output-t.sales-t.inventory
    assert t.reconciliation.loc[2025]==0
    for k in costs:
        t[k+'_share']=t[k]/t.total
        t[k+'_per_sold']=t[k]/t.sales
    t['narrow_ratio']=(t.direct_material+t.fuel_power)/t.total
    write(t.reset_index(),'firm_segment')
def demand(x):
    pairs=[('lfp_t','lfp_gwh'),('lfp_t','battery_install_lfp_gwh'),('lfp_gwh','battery_install_lfp_gwh'),
           ('ncm_t','ncm_gwh'),('ncm_t','battery_install_ncm_gwh'),('ncm_gwh','battery_install_ncm_gwh'),
           ('D_apparent','lfp_t'),('D_apparent','lfp_gwh'),('D_apparent','battery_install_lfp_gwh')]
    rows=[]
    for a,b in pairs:
        for start in ['2020-01','2023-07','2024-01']:
            u=x.loc[start:,[a,b]];l=np.log(u.where(u>0)).diff()
            for h in [-2,-1,0,1,2]:rows.append({**bivar(l[a],l[b],a+'__'+b,h),'window':start})
    write(rows,'demand_timing')
    y=x[['lfp_t','lfp_gwh','battery_install_lfp_gwh','lfp_made_low_t','lfp_made_high_t','lfp_cells_low_lce','lfp_cells_high_lce',
         'lfp_installed_low_lce','lfp_installed_high_lce','cells_gwh','battery_install_gwh','ncm_t','ncm_gwh','ncm_cells_lce','Q']]
    z=y.groupby(y.index.str[:4]).sum(min_count=1)
    z['n']=y.groupby(y.index.str[:4]).size()
    z['t_per_GWh']=z.lfp_t/z.lfp_gwh
    z['cells_over_install_gwh']=z.lfp_gwh/z.battery_install_lfp_gwh
    write(z.rename_axis('year').reset_index(),'year_use')
    return z
def stock(x):
    a=x.loc[x.D_apparent.notna()].copy();b=x.loc[x.N.notna()].copy()
    alt=a[a.un_N.notna()].copy()
    def stats(d):
        return dict(start=d.index.min(),end=d.index.max(),n=len(d),N_share_sum=d.N.sum()/(d.Q+d.N).sum(),
               N_share_median=d.N_share.median(),median_import=d.N.median(),max_abs_d_net=d.d_N.abs().max())
    o={'long':stats(b),'main':stats(a),'un':stats(alt),'components':{}}
    for k in ['down','producer','other','total']:
        q=x.loc[x.total.notna()]
        o['components'][k]=dict(obs=q[k].count(),min_t=q[k].min(),max_t=q[k].max(),median_share=(q[k]/q.total).median(),positive=int((q[k]>0).sum()))
    o['main'].update(dict(apparent_sum=a.D_apparent.sum(),inv_releases=int((a.dI<0).sum()),median_days=a.inv_days.median(),
         median_abs_stock_share=(a.dI.abs()/(a.Q+a.N)).median(),max_abs_stock_share=(a.dI.abs()/(a.Q+a.N)).max(),
         max_abs_stock_date_lag=x.days_from_end.max(),median_apparent_gap_Q=(a.D_apparent/a.Q-1).median(),
         lfp_low_fraction=a.lfp_made_low_t.sum()/a.D_apparent.sum(),lfp_high_fraction=a.lfp_made_high_t.sum()/a.D_apparent.sum(),
         lfp_low_exceed=int((a.lfp_made_low_t>a.D_apparent).sum()),lfp_high_exceed=int((a.lfp_made_high_t>a.D_apparent).sum()),
         max_loss_sensitivity=abs(a.D_apparent_99/a.D_apparent-1).max(),
         sign_disagree_producer_total=int((np.sign(a.dIp)!=np.sign(a.dI)).sum())))
    f=x.loc['2025-09'];net=19596.9-150.816
    o['secondary_only_2025_09']=dict(source='TRD25 p8',imports=19596.9,exports=150.816,net=net,dI=f.dI,Q=f.Q,D=f.Q+net-f.dI)
    put(o,'stock_use')
def real_futures(df):
    px=pd.read_csv(PAIRS)
    yields=pd.read_csv(PUBLIC/'chinabond_govt_yield_monthly.csv')
    # Contemporaneous retrospective stock check uses morning or earlier dates only, exact timestamps unknown.
    inv=read('stocks_local').sort_values('date')
    ok=px[px.P.notna()&px.F.notna()&px.P_next.notna()].copy()
    ok['basis']=ok.F-ok.P
    ok['expost']=ok.P_next-ok.F
    assert np.max(abs(ok.basis+ok.expost-(ok.P_next-ok.P)))<1e-9
    ok['hurdle_proxy']=ok.F/ok.P-1
    ok['prior_stock_date']=[inv[inv.date<t].date.max() for t in ok.t]
    ok=ok.join(inv[['date','producer','total','down']].set_index('date'),on='prior_stock_date')
    ok['days_prior']=(pd.to_datetime(ok.t)-pd.to_datetime(ok.prior_stock_date)).dt.days
    ok['prior_month']=(pd.PeriodIndex(ok.t,freq='M')-1).astype(str)
    y=yields[yields.tenor=='3M'].set_index('month')['last_observation']
    ok['prev_3m_annual_pct']=ok.prior_month.map(y)
    ok['carry_upper_yuan']=ok.F/(1+ok.prev_3m_annual_pct/100)**(ok.days/365)-ok.P
    ok['breakeven_day']=ok.carry_upper_yuan/ok.days
    write(ok,'tenor_stock')
    out={}
    for name,u in ok.groupby('method'):
        out[name]=dict(n=len(u),first=u.t.min(),last=u.t.max(),lt=(u.basis<0).sum(),gt=(u.basis>0).sum(),median=(100*u.hurdle_proxy).median(),
             max_r=100*u.hurdle_proxy.max(),min_r=100*u.hurdle_proxy.min(),negative_carry=(u.carry_upper_yuan<0).sum(),
             min_prior_stock=u.producer.min(),prior_lag_max=u.days_prior.max(),median_prior_lag=u.days_prior.median(),
             min_period=u.days.min(),max_period=u.days.max(),avg_expost=u.expost.mean(),positive_expost=(u.expost>0).sum())
    put(out,'basis_summary')
def run():
    x=read('months_local').set_index('month')
    month_stats(x);evidence(x,read('daily_local'));annual();demand(x);stock(x);real_futures(x)
    print('Measurement completed')
if __name__=='__main__':run()
