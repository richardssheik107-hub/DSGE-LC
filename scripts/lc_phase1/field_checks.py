"""Corporate observations, dimensional checks, and availability identities. Do not splice secondary trade reports."""
from common import *
from inputs import BOOKS
from openpyxl import load_workbook
def run():
    x=read('months_local').set_index('month')
    cyc=[]
    for name in list(BOOKS)[1:]:
        b=load_workbook(ORIG/name,read_only=True,data_only=True)
        try:
            tab=list(b.worksheets[-2].values)
            for year in range(2020,2025):
                for k,pos,annual in [('cells_gwh',13,4),('lfp_gwh',41,7),('ncm_gwh',27,6)]:
                    j=pos+year-2020
                    assert tab[j][1]==year
                    m=np.array(tab[j][2:14],dtype='float64');total=float(tab[j][14]);annual_v=float(tab[annual][year-2019+2])
                    assert np.allclose(m,x.loc[x.index.str.startswith(str(year)),k],atol=1e-6,rtol=0)
                    cyc.append(dict(workbook=name,year=year,key=k,n=len(m),monthly_sum=m.sum(),raw_total=total,
                        annual=annual_v,monthly_minus_annual=m.sum()-annual_v,total_minus_annual=total-annual_v))
        finally:b.close()
    write(cyc,'battery_annual')
    w=pd.DataFrame(dict(year=[2019,2020,2021],self_t=[13219.28,15625.43,30009.11],
        commissioned_t=[2437.45,2079.95,9711.07],lfp_t=[15656.73,17705.38,39720.18],
        other_lmo_t=[433.,1215.57,196.25],bought_lc_t=[4070.20,4697.13,9853.16],
        expenditure_10k=[22582.80,15413.72,99009.21],mean_cost_reported=[55483.27,32815.22,100484.73]))
    assert np.max(abs(w.self_t+w.commissioned_t-w.lfp_t))<1.e-6
    w['implied_cny_t']=1e4*w.expenditure_10k/w.bought_lc_t
    w['gap_cny_t']=w.implied_cny_t-w.mean_cost_reported
    w['purchase_per_lfp']=w.bought_lc_t/w.lfp_t
    w['purchase_per_self']=w.bought_lc_t/w.self_t
    w['source']='WRIPO, PDF 198-199, 201-202'
    write(w,'WR_purchase')
    y=read('firm_segment')
    y['ending_over_daily_sales']=y.inventory/y.sales*np.where(y.year==2024,366,365)
    shares=x[x.total.notna()]
    qp=shares.producer/shares.Q*pd.PeriodIndex(shares.index,freq='M').days_in_month
    dd=x[x.D_apparent.notna()]
    # Sensitivity to timing using prior and closest month-end stock releases without look-ahead in the main table.
    sk=read('stocks_local')
    d=pd.DatetimeIndex(pd.to_datetime(sk.date))
    alt=[]
    for t,b in shares.iterrows():
        e=pd.Period(t,freq='M').end_time.normalize()
        a=int(abs(d-e).argmin())
        alt.append(dict(month=t,selected=b.stock_date,nearest_date=sk.date.iloc[a],lookahead=(d[a]-e).days,
                         terminal=b.total,nearest=sk.total.iloc[a],q=b.Q,n=b.N))
    a=pd.DataFrame(alt)
    a['dI']=a.terminal.diff();a['dI_nearest']=a.nearest.diff()
    a['reported_D_proxy']=a.q+a.n-a.dI;a['nearest_D_proxy']=a.q+a.n-a.dI_nearest
    f=a.dropna(subset=['reported_D_proxy','nearest_D_proxy'])
    assert np.allclose(f.reported_D_proxy,dd.D_apparent)
    write(a,'stock_timing')
    b=read('model_check_mean').query("id=='L3_base_75_C40_s1000'").iloc[0]
    a0=read('model_check_mean').query('ramp=="base" and rho==.75 and sigma==.001 and L==3').sort_values('share')
    g=a0[a0.share>.3].copy()
    cols=['anchor_P','anchor_Q','anchor_K_effective','anchor_J','anchor_F','anchor_ND','anchor_w','anchor_Y','anchor_YB']
    body=dict(corporate_end_days=y.ending_over_daily_sales.tolist(),producer_days_median=qp.median(),
      monthly_timing_changed=int((f.selected!=f.nearest_date).sum()),stock_direction_changed=int((np.sign(f.dI)!=np.sign(f.dI_nearest)).sum()),
      timing_median_gap=abs(f.nearest_D_proxy/f.reported_D_proxy-1).median(),timing_max_gap=abs(f.nearest_D_proxy/f.reported_D_proxy-1).max(),
      median_abs_change_over_availability=abs(dd.dI/(dd.Q+dd.N)).median(),
      investment_fixed_per_t_y=496610000/20000,investment_fixed_per_t_m=496610000/(20000/12),
      investment_total_per_t_y=532160000/20000,
      effective_per_start=.45+.8*.97+.97**2/.03,
      delta_annual=1-.97**12,deterministic_annual_rate=1/.99**12-1,
      price_shares=[b.anchor_w/5/b.anchor_P,.2/b.anchor_P,.8*b.util**2/b.anchor_P],
      service_threshold=b.anchor_P+.02-.99**2*b.anchor_P,constant_carry_trigger=b.inventory_trigger,
      swap_40_60_aggregate_diff=np.max(abs(g[cols].values[0]-g[cols].values[1])),swap_40_60_anchors=cols,
      J_K_check=b.anchor_J*(.45+.8*.97+.97**2/.03)-b.anchor_K_effective)
    put(body,'unit_checks')
    cath=dd[['Q','N','total','dI','D_apparent','D_apparent_99','D_apparent_un','lfp_made_low_t','lfp_made_high_t','lfp_cells_low_lce','lfp_cells_high_lce',
       'lfp_installed_low_lce','lfp_installed_high_lce']].copy()
    assert (cath.D_apparent>0).all()
    write(cath.reset_index(),'availability')
    print(body)
if __name__=='__main__':run()
