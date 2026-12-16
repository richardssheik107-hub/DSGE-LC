"""Monthly economic measurement and on-date pairing. Commercial rows stay local."""
from common import *
from scripts.verify_core_workbooks import observation_date
from openpyxl import load_workbook
import re
BOOKS={'钴锂小金属行业周度数据库-20251016.xlsx':'bba3670d63e55cc89c5980f47d8ffcfcffc61c01d487b6165debf9ad86b37dad',
       '动力电池行业数据库-20260323.xlsx':'e5a5f9770721e2ac32c3fbbc1ed0e7847323dbc9d7f8ef2469db8e960785c325',
       '动力电池行业数据库-20260819.xlsx':'e00614c96c88d3426ffe89fe75de60124d3efcec8430de06ed8d011a62c7aff9'}
PUBLIC=REPO/'data'/'public_downloads'/'local_only'
CORE=REPO/'data'/'recovered'/'core_monthly_panel_2020-01_2025-09.csv'
NBS=REPO/'data'/'derived'/'nbs_monthly_chain_2020-01_2026-11.csv'
COMPANY=REPO/'data/public/company_observations_2025_2026H1.csv'
def sheet(wb,name,start,dcol,cols):
    rows=[]
    for r in wb[name].iter_rows(min_row=start,max_col=max(cols.values()),values_only=True):
        dt=observation_date(r[dcol-1])
        if dt is None:continue
        rows.append(dict(date=dt.strftime('%Y-%m-%d'),**{k:r[v-1] for k,v in cols.items()}))
    tab=pd.DataFrame(rows).sort_values('date').set_index('date')
    assert tab.index.is_unique,(name,'duplicate dates',tab[tab.index.duplicated()])
    return tab.apply(pd.to_numeric,errors='raise')
def month_df(frame):
    z=frame.reset_index().assign(month=frame.index.str[:7]).set_index('month')
    assert z.index.is_unique
    return z
def book_battery(path):
    wb=load_workbook(path,read_only=True,data_only=True)
    try:
        s=wb.worksheets[-2]
        assert s.title in ('中国锂电池产量规模','中国动力电池行业产量规模')
        rows=list(s.values);out=[]
        for year in range(2020,2026):
            pos=13+year-2020
            for mm in range(1,13):
                row={'month':f'{year}-{mm:02d}'}
                for k,offset in [('cells_gwh',0),('ncm_gwh',14),('lfp_gwh',28)]:
                    j=pos+offset
                    assert int(rows[j][1])==year and rows[11+offset][mm+1]==str(mm)+'月'
                    row[k]=rows[j][mm+1]
                out.append(row)
        return pd.DataFrame(out).set_index('month')
    finally:wb.close()
def load():
    for name,h in BOOKS.items():assert sha(ORIG/name)==h
    core=pd.read_csv(CORE,index_col='month')
    assert core.index.tolist()==pd.period_range(*CFG['data']['core'],freq='M').astype(str).tolist()
    mons=core.index
    wb=load_workbook(ORIG/next(iter(BOOKS)),read_only=True,data_only=True)
    try:
        quotes=sheet(wb,'SMM钴锂新能源价格',4,2,dict(P=3,industrial=4,hydroxide=5,sc6_usd=6,mica_cny=19))
        cost=sheet(wb,'SMM锂冶炼利润',2,1,dict(mica_cost=2,sc_cost=3,mica_profit=4,sc_profit=5))
        inv=sheet(wb,'SMM碳酸锂周度产量库存&天数',3,1,dict(down=2,producer=3,other=4,total=5))
        cath=sheet(wb,'SMM月度新能源金属材料产量',8,2,dict(Q=8,lfp_t=13,lco_t=14,n333=15,n523=16,n622=17,n811=18,lmo_t=19,ncm_t=20))
        trade=sheet(wb,'中国碳酸锂进出口数据',4,2,dict(X=3,M=6,N_report=9))
        ore=sheet(wb,'中国锂矿进口数据(分国别)',3,1,dict(ore_qty=2,unit_usd=3,aus_qty=4,aus_usd=5))
    finally:wb.close()
    assert (cost[['sc_cost','mica_cost']].count()==729).all()
    assert cost.index[cost.sc_cost.isna()].tolist()==['2023-12-02']
    bad=quotes.loc[quotes.index.str[:7].isin(mons)].le(0).sum().to_dict()
    quotes=quotes.where(quotes>0)
    rate=pd.read_csv(PUBLIC/'usd_cny_cfets_pbc_daily.csv',index_col='date')['cny_per_usd']
    assert rate.index.is_unique
    fx=pd.read_csv(PUBLIC/'usd_cny_cfets_pbc_monthly.csv',index_col='month')['mean']
    loc=quotes[quotes.index.str[:7].isin(mons)].join(rate)
    loc['sc6_cny']=loc.sc6_usd*loc.cny_per_usd
    dz=loc.join(cost,how='outer')
    dz=dz[dz.index.str[:7].isin(mons)]
    dz['month']=dz.index.str[:7]
    dz['cost_plus_profit']=dz.sc_cost+dz.sc_profit
    dz['implied_ratio']=dz.P/dz.cost_plus_profit
    g=dz.groupby('month')
    p=g[['P','hydroxide','sc6_usd','sc6_cny','mica_cny','sc_cost','mica_cost','sc_profit','mica_profit']].mean()
    p['P_last']=g.P.last();p['P_n']=g.P.count();p['sc_n']=g.sc6_usd.count();p['cost_n']=g.sc_cost.count()
    p['fxmatch_n']=g.sc6_cny.count();p['mica_n']=g.mica_cny.count()
    p['P_first']=g.P.first()
    assert np.max(abs(p.P-core.lc_spot_cny_t))<1e-6 and np.max(abs(p.sc6_usd-core.sc6_cif_usd_t))<1e-6
    assert (p.P_n==core.lc_spot_quote_days).all() and (p.sc_n==core.sc6_quote_days).all()
    p['mean_product']=p.sc6_usd*fx
    p['fred_product']=p.sc6_usd*core.usd_cny_fred_exchus_monthly_avg
    p['cost_same_days']=dz.sc_cost.where(dz.sc6_cny.notna()).groupby(dz.month).mean()
    p['sc6_same_days']=dz.sc6_cny.where(dz.sc_cost.notna()).groupby(dz.month).mean()
    p['cpi']=pd.read_csv(NBS,index_col='month').cpi_chain_2020_01
    p['ppi']=pd.read_csv(NBS,index_col='month').ppi_chain_2020_01
    c=month_df(cath).drop(columns='date').reindex(mons)
    assert np.max(abs(c.Q-core.lc_output_total_t))<1.e-6
    c['ncm_residual']=c.ncm_t-c[['n333','n523','n622','n811']].sum(axis=1,min_count=4)
    old,new=[book_battery(ORIG/n).reindex(mons) for n in list(BOOKS)[1:]]
    dif=(new-old).abs()
    write(pd.concat([new.add_suffix('_aug'),old.add_suffix('_mar'),dif.add_suffix('_absdiff')],axis=1).reset_index(),'battery_sources')
    c=c.join(new)
    c['cells_residual']=c.cells_gwh-c.ncm_gwh-c.lfp_gwh
    c['lfp_made_low_t']=c.lfp_t*.24;c['lfp_made_high_t']=c.lfp_t*.25
    c['lfp_cells_low_lce']=550*c.lfp_gwh;c['lfp_cells_high_lce']=625*c.lfp_gwh
    c['lfp_installed_low_lce']=550*core.battery_install_lfp_gwh
    c['lfp_installed_high_lce']=625*core.battery_install_lfp_gwh
    c['ncm_cells_lce']=684*c.ncm_gwh
    c['ncm_made_lce']=.38*c.ncm_t
    c['intensity_lfp_t_gwh']=c.lfp_t/c.lfp_gwh
    c['production_over_installation']=c.lfp_gwh/core.battery_install_lfp_gwh
    t=month_df(trade).drop(columns='date').reindex(mons)
    t['N']=t.M-t.X;t['N_mismatch']=t.N-t.N_report
    u=pd.read_csv(PUBLIC/'un_comtrade_china_hs283691_monthly.csv')
    assert (u.cmd_code==283691).all() and (u.partner_code==0).all() and (u.reporter_code==156).all()
    flows=u.pivot(index='month',columns='flow',values='net_weight_t')
    t['un_M']=flows.M;t['un_X']=flows.X;t['un_N']=t.un_M-t.un_X
    t['d_N']=t.N-t.un_N
    a=month_df(ore).drop(columns='date').reindex(mons)
    a['ore_all_rmb']=a.unit_usd*fx
    a['ore_aus_rmb']=a.aus_usd*fx
    inv['delta_components']=inv.down+inv.producer+inv.other-inv.total
    ii=inv.groupby(inv.index.str[:7]).tail(1)
    ii=month_df(ii).reindex(mons).rename(columns={'date':'stock_date'})
    ii['days_from_end']=(pd.to_datetime(ii.index,format='%Y-%m')+pd.offsets.MonthEnd(0)-pd.to_datetime(ii.stock_date)).dt.days
    ii['dI']=ii.total.diff();ii['dIp']=ii.producer.diff()
    ii['D_apparent']=c.Q+t.N-ii.dI
    ii['D_apparent_99']=c.Q+t.N+.99*ii.total.shift(1)-ii.total
    ii['D_apparent_un']=c.Q+t.un_N-ii.dI
    ii['N_share']=t.N/(t.N+c.Q)
    ii['inv_days']=ii.total/(t.N+c.Q)*pd.to_datetime(ii.index,format='%Y-%m').days_in_month
    ii['apparent_less_lfp']=ii.D_apparent-c.lfp_made_high_t
    df=core.join([p,c,t,ii,a],how='left')
    assert len(df)==69
    cwin=df.loc[slice(*CFG['data']['cost'])]
    assert cwin.sc_cost.count()==cwin.mica_cost.count()==35
    src=[ORIG/n for n in BOOKS]+[CORE,NBS,COMPANY,PAIRS]+[PUBLIC/(f+'.csv') for f in ['un_comtrade_china_hs283691_monthly','usd_cny_cfets_pbc_daily','usd_cny_cfets_pbc_monthly','chinabond_govt_yield_monthly']]
    facts=dict(sources={f.name:sha(f) for f in src},
      nonpositive=bad,raw_inventory_count=len(inv),stock_total_mismatches=int((inv.delta_components.abs()>1e-6).sum()),
      sc_fx_match=int(df.fxmatch_n.sum()),sc_quotes=int(df.sc_n.sum()),cwin_quote_match=int(cwin.fxmatch_n.sum()),cwin_sc_quotes=int(cwin.sc_n.sum()),
      battery_comparison_count=int(dif.count().sum()),battery_different=int((dif>1e-6).sum().sum()),
      battery_missing=int(new.isna().sum().sum()),battery_absdiff=float(dif.max().max()))
    write(df.reset_index(),'months_local');write(dz.reset_index(),'daily_local');write(inv.reset_index(),'stocks_local');put(facts,'source_check')
    print(facts|{'sources':'see source_check.json'})
    print(df[['lfp_t','lfp_gwh','N','un_N','total','D_apparent','sc6_cny','mica_cny','sc_cost','unit_usd']].count().to_dict())
    return df,dz,inv
if __name__=='__main__': load()
