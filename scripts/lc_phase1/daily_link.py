"""Exploratory accounting checks only, using the observed quote grid, not a new cost formula.
Quarter/date splits are shown in full. No reaction-function or structural estimation.
"""
from cost_store import *
from scipy.stats import theilslopes
def aligned():
    d=read('daily_local').query('month>="2022-11" and month<="2025-09"').copy()
    assert d.date.is_unique and d.date.is_monotonic_increasing
    z=d.dropna(subset=['sc6_usd','cny_per_usd','sc_cost','sc6_cny']).copy().reset_index(drop=True)
    z['year']=z.date.str[:4]
    z['quarter']=pd.PeriodIndex(z.month,freq='M').asfreq('Q').astype(str)
    z['previous']=z.date.shift()
    z['gap_days']=pd.to_datetime(z.date).diff().dt.days
    assert len(z)==711
    z['xchange']=z.sc6_cny.diff()
    z['ore_input']=z.sc6_usd.diff()*(z.cny_per_usd+z.cny_per_usd.shift())/2
    z['fx_input']=z.cny_per_usd.diff()*(z.sc6_usd+z.sc6_usd.shift())/2
    assert (z.xchange-z.ore_input-z.fx_input).abs().max()<1e-8
    z['same_month']=z.month==z.month.shift()
    z['usd_same']=z.sc6_usd.diff()==0
    z['d_cost']=z.sc_cost.diff()
    z['d_fx']=z.cny_per_usd.diff()
    z['d_spot']=z.P.diff()
    z['d_ore_usd']=z.sc6_usd.diff()
    z['slope_day']=z.d_cost/z.xchange.replace(0,np.nan)
    z['delta_reason']=np.select([z.d_cost.isna(),~z.same_month,z.usd_same],['起点','跨月','美元矿价不变'],default='美元矿价变动')
    z['sc_diff']=z.sc_cost+z.sc_profit-z.P
    z['mica_diff']=z.mica_cost+z.mica_profit-z.P
    z['sc_margin_obs']=np.sign(z.sc_profit)
    z['sc_margin_mech']=np.sign(z.P-z.sc_cost)
    z['mica_margin_obs']=np.sign(z.mica_profit)
    z['mica_margin_mech']=np.sign(z.P-z.mica_cost)
    # A change of cost is never imputed from a change of quotation.
    return z
def summary(a):
    x=a.xchange.to_numpy();y=a.d_cost.to_numpy()
    n=len(a)
    if n<3 or len(np.unique(x))<2:return dict(n=n)
    # Joint intercept is the median prediction residual. Keep the default convention alongside it.
    b=theilslopes(y,x,method='joint')
    alt=np.median(y)-b.slope*np.median(x)
    l=np.polyfit(x,y,1);h=np.linalg.lstsq(a[['ore_input','fx_input']].assign(intercept=1),y,rcond=None)[0]
    err=y-(b.slope*x+b.intercept)
    return dict(n=n,robust=b.slope,intercept=b.intercept,intercept_separate=alt,
        ols=l[0],fx_coef=h[1] if a.fx_input.std()>0 else None,usd_coef=h[0] if a.ore_input.std()>0 else None,
        med_abs_err=np.median(abs(err)),near_1=np.mean(abs(err)<=1),worst=max(abs(err)),
        sign_match=(np.sign(x)==np.sign(y)).mean(),median_abs_change=np.median(abs(y)))
def run():
    z=aligned()
    rows=[];qpred=[];loss=[]
    for cl in ['全期','年','季度','月']:
        group={'年':'year','季度':'quarter','月':'month'}.get(cl)
        for t,g in (z.groupby(group) if group else [('全部',z)]):
            for term,a in [('全部相邻',g),('同月',g[g.same_month]),('跨月',g[~g.same_month]),
                ('同月美元价不变',g[g.same_month&g.usd_same]),('同月美元价变动',g[g.same_month&~g.usd_same])]:
                row=summary(a.dropna(subset=['d_cost']))
                rows.append(dict(span=cl,period=t,filter=term,**row))
    a=emit(rows,'日度报价同步')
    # Forward sequence by quarter under the same pre-specified formula on all quarters, including large errors.
    old=None
    for q,g in z.groupby('quarter'):
        if old is not None:
            fit=summary(old[old.same_month])
            for i,r in g.iterrows():
                b=fit['robust'];u=fit['intercept']
                err=r.d_cost-b*r.xchange-u
                qpred.append(dict(date=r.date,month=r.month,quarter=q,prior=old.quarter.iloc[0],same_month=r.same_month,
                    usd_same=r.usd_same,prior_slope=b,shift=u,change=r.d_cost,forecast_using_current_input=b*r.xchange+u,
                    error=err,abs_error=abs(err),within_one=abs(err)<=1,separate_error=r.d_cost-b*r.xchange-fit['intercept_separate']))
        old=g
    pred=emit(qpred,'上季关系逐日核对')
    e=pred.groupby(['quarter','same_month']).agg(n=('abs_error','size'),prev=('prior','first'),slope=('prior_slope','first'),
        near=('within_one','sum'),median_absolute=('abs_error','median'),mean_absolute=('abs_error','mean'),
        maximum=('abs_error','max')).reset_index()
    emit(e,'逐季关系验证')
    assert len(pred)==len(z)-sum(z.quarter==z.quarter.iloc[0])
    # Gaps and counterexamples to the identity P - C = reported gross margin.
    for k in ['sc','mica']:
        for mt,g in z.groupby('month'):
            keep=g.dropna(subset=[k+'_profit',k+'_cost','P'])
            loss.append(dict(route=k,month=mt,n=len(keep),obs=keep[k+'_profit'].mean(),
                same_day_simple=(keep.P-keep[k+'_cost']).mean(),same_day_gap=keep[k+'_diff'].mean(),
                same_day_diff_sign=(keep[k+'_margin_obs']!=keep[k+'_margin_mech']).sum(),
                same_day_abs_median=keep[k+'_diff'].abs().median()))
    b=emit(loss,'同日报价和毛利')
    b['changed_sign']=np.sign(b.obs)!=np.sign(b.same_day_simple)
    c=b.groupby('route').agg(n=('n','sum'),sign_reversed=('same_day_diff_sign','sum'),month_reversed=('changed_sign','sum')).reset_index()
    emit(z,'报价与汇率逐日')
    emit(c,'利润指标差别')
    assert c.loc[c.route=='sc','n'].iloc[0]==709
    z0=z[z.same_month]
    f=pred[pred.same_month]
    o=dict(n=len(z),intra_n=len(z0),intra_usd_same=int(z0.usd_same.sum()),intra_usd_other=int((~z0.usd_same).sum()),
       cross_n=len(z)-1-len(z0),ncheck=len(f),ncheck_all=len(pred),ncheck_near=f.within_one.sum(),med_error=f.abs_error.median(),
       over_100=f.abs_error.gt(100).sum(),worst=f.abs_error.max(),sc_sign_mismatch=int(c[c.route=='sc'].sign_reversed.iloc[0]),
       sc_month_mismatch=int(c[c.route=='sc'].month_reversed.iloc[0]))
    print(a[(a.span=='季度')&(a['filter']=='同月')][['period','n','robust','ols','med_abs_err','near_1','worst']].round(4).to_string(index=False))
    print(c);print(o)
    save(o,'日报价复核')
if __name__=='__main__':run()
