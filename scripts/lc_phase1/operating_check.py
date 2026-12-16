"""Quantities, process rates and dated material quotes. Descriptive only."""
from cost_store import *
from vintage_checks import baseline
from measure import hac
def availability(x):
    q=take('统计局旬价')
    a=take('干矿和两项辅料').set_index('month')
    rates=take('安居投入').set_index('item').qty_per_t[['浓硫酸','烧碱']].to_numpy()
    assert len(q)==105 and np.all(q.verified_page==q.acid.notna())
    # Verify the prior-quote arithmetic first using ALL consecutive published pairs.
    logs=[];gaps=[]
    for k,ch in [('acid','硫酸'),('base','烧碱')]:
        observed=q.verified_page & q.verified_page.shift(1,fill_value=False)
        r=q[k]-q[k+'_change']
        for i in np.flatnonzero(observed):
            assert q.at[i,'origin_prior']==q.at[i-1,'ref']
            logs.append(dict(kind=ch,ref=q.at[i,'origin_prior'],lead=q.at[i,'ref'],quoted=q.at[i-1,k],
                             from_next=r[i],error=r[i]-q.at[i-1,k]))
        for i in q.index[~q.verified_page]:
            j=i+1
            assert q.at[j,'origin_prior']==q.at[i,'ref'] and q.verified_page[j]
            pc=q.at[j,k+'_change']/r[j]*100
            assert abs(pc-q.at[j,k+'_pct'])<.05000001
            gaps.append(dict(item=ch,ref=q.at[i,'ref'],next_ref=q.at[j,'ref'],next_release=q.at[j,'release'],
                next_price=q.at[j,k],delta=q.at[j,k+'_change'],implied_price=round(r[j],1),rounding_bound=.10,
                printed_pct=q.at[j,k+'_pct'],rechecked_pct=pc,url=q.at[j,'url'],classified='由后报反推，仅敏感性'))
    l=emit(logs,'前旬逆向核对')
    assert len(l)==196 and max(abs(l.error))<1e-8
    fill=emit(gaps,'未见原页的旬价')
    assert len(fill)==6
    rows=[]
    for m,t in q.groupby('mth'):
        k=t.index.min()
        last=pd.Period(m,freq='M').end_time.strftime('%Y-%m-%d')
        assert (t[t.verified_page & (t.ten_index==3)].release>last).all()
        z=t.set_index('ref')[['acid','base']].copy()
        stamps=t.release.dropna().tolist()
        qsum=0
        for j,typ in enumerate(['硫酸','烧碱']):
            for rec in fill[(fill.item==typ) & fill.ref.isin(z.index)].itertuples():
                z.at[rec.ref,['acid','base'][j]]=rec.implied_price
                stamps.append(rec.next_release)
                qsum+=1
        assert z.notna().all().all()
        # Non-leaking published component at month end: prior late, current early and middle.
        before=q.loc[max(0,k-1):k+1].copy()
        before=before[(before.release<=last)&before.verified_page]
        hist=a.at[m,'partial_complete']
        dry=a.at[m,'dry_ore']
        direct=dry+t[['acid','base']].mean()@rates
        diagnostic=dry+z.mean()@rates
        assert abs(a.at[m,'partial_seen']-direct)<1.e-7
        if qsum==0:assert abs(hist-diagnostic)<1.e-7
        known=dry+before[['acid','base']].mean()@rates if len(before)==3 else np.nan
        assert len(before)<=3
        rows.append(dict(month=m,last_day=last,n_reported=int(t.verified_page.sum()),n_reversed=qsum,
             complete=hist,seen=direct,implied_case=diagnostic,implied_available=max(stamps),
             change_implied_vs_seen=diagnostic-direct,rounding_bound_if_published_tenths=float(qsum>0)*.1*rates.sum()/3,
             n_prior_visible=len(before),last_dekad_at_end=before.release.max(),visible_aux_at_end=known-dry,
             visible_basket=known,visible_vs_complete=known-hist,keys=' '.join(before.ref.tolist())))
    b=emit(rows,'辅料发布时点').set_index('month')
    assert (b.visible_basket.notna()==(b.n_prior_visible==3)).all()
    assert (b.last_dekad_at_end<=b.last_day).all()
    # Control for price scale and common calendar. Do not impute a missing lag.
    regress=[];decomp=[]
    for d in ['nominal','cpi','ppi']:
        den=x[d] if d!='nominal' else pd.Series(1.,index=x.index)
        dl=lambda v:np.log(v/den).diff()
        cost=dl(x.sc_cost);price=dl(x.P);ore=dl(a.dry_ore)
        for item,val in [('干矿',a.dry_ore),('三项齐全',b.complete),('按旬天数',a.partial_weighted),
                         ('仅可见旬',b.seen),('后报反推',b.implied_case),('月末可用辅料',b.visible_basket),
                         ('仅辅料',a.aux_complete)]:
            v=dl(val)
            assert v.index.equals(x.index)
            for group,mask in [('各自',v.notna()),('同月',dl(b.complete).notna() & dl(b.visible_basket).notna())]:
                for spec,plan in [('直接',dict(cost=cost,item=v)),('盐价同列',dict(cost=cost,item=v,price=price)),
                                  ('滞后一期',dict(cost=cost,item=v.shift(1),price=price.shift(1))),
                                  ('先控盐价',dict(item=v,price=price))]:
                    w=pd.DataFrame(plan)
                    keep=mask.shift(1,fill_value=False) if spec=='滞后一期' else mask
                    for row in hac(w.where(keep),2):
                        regress.append(dict(deflator=d,input=item,basis=group,spec=spec,**row))
        per=pd.DataFrame(dict(delta_cost=(x.sc_cost/den).diff(),delta_ore=(a.dry_ore/den).diff(),
           delta_aux=(a.aux_complete/den).diff(),delta_uncovered=(a.unmatched_complete/den).diff())).dropna()
        assert len(per)==28
        assert max(abs(per.delta_cost-per.iloc[:,1:].sum(axis=1)))<1.e-7
        cv=per.cov()['delta_cost']/per.delta_cost.var()
        assert abs(cv[1:].sum()-1)<1.e-10
        for name,v in per.items():
            lv=[per.drop(i).cov().at[name,'delta_cost']/per.drop(i).delta_cost.var() for i in per.index]
            decomp.append(dict(deflator=d,term=name,n=len(per),sd=v.std(),arithmetic_covariance_share=cv[name],
                 same_direction=int((v*per.delta_cost>0).sum()),loo_min=min(lv),loo_max=max(lv)))
    fits=emit(regress,'投入同月比较')
    emit(decomp,'成本变动算术分解')
    p=fits.query("deflator=='cpi' and spec=='直接' and term=='item' and basis=='各自'")
    assert p.set_index('input').loc['三项齐全','n']==28
    print(p[['input','coef','n','se_HAC2','r2']].round(4).to_string(index=False))
    return dict(n_derived=len(fill),n_reverse_checks=len(l),max_back_error=max(abs(l.error)),
        n_at_end=b.visible_basket.count(),n_joint=b.visible_vs_complete.count(),
        max_midmonth_gap=max(abs(b.visible_vs_complete.dropna())),
        max_implied_gap=max(abs(b.change_implied_vs_seen)),max_implied_bound=max(b.rounding_bound_if_published_tenths))
def operations(x,alt,same):
    details=[];summary=[];fits=[]
    for name,k,volume in [('辉石','sc','lc_output_spodumene_t'),('云母','mica','lc_output_lepidolite_t')]:
        for source,q in [('原表',x[volume]),('六月核对',alt[volume]),('同报配对',same[k+'_t'])]:
            u=same[k+'_pct'].where(q.notna())
            if source=='同报配对':
                assert q.count()==33 and q.sub(alt[volume]).dropna().abs().max()<1e-7
            for h in (1,2,3):
                df=pd.DataFrame(dict(q=q,profit=x[k+'_profit'],cost=x[k+'_cost'],spot=x.P,
                    q_next=q.shift(-h),u=u,u_next=u.shift(-h)))
                df['dQ']=df.q_next-df.q;df['dU']=df.u_next-df.u
                df['qlog']=100*np.log(df.q_next/df.q)
                df['qdaylog']=df.qlog-100*np.log(pd.Series(pd.PeriodIndex(q.index,freq='M').days_in_month,index=q.index).shift(-h)/pd.PeriodIndex(q.index,freq='M').days_in_month)
                df['ulog']=100*np.log(df.u_next/df.u)
                df['denomlog']=df.qlog-df.ulog if source=='同报配对' else np.nan
                df['loss']=(df.profit<0).where(df.profit.notna())
                df['source']=source;df['route']=name;df['h']=h
                df['end_month']=pd.Series(q.index,index=q.index).shift(-h)
                details.append(df.reset_index())
                for grp,c in [('负',True),('非负',False)]:
                    z=df.dropna(subset=['loss','qlog'])
                    z=z[z.loss==c];s=z.dropna(subset=['dU'])
                    summary.append(dict(route=name,source=source,h=h,margin=grp,n=len(z),q_cut=int((z.dQ<0).sum()),
                        q_rise=int((z.dQ>0).sum()),q_flat=int((z.dQ==0).sum()),
                        day_cut=int((z.qdaylog<0).sum()),q_median=z.qlog.median(),day_median=z.qdaylog.median(),
                        matched=len(s),u_cut=int((s.dU<0).sum()),u_flat=int((s.dU==0).sum()),u_rise=int((s.dU>0).sum()),
                        u_median=s.dU.median(),upQ_noUpU=int(((s.dQ>0)&(s.dU<=0)).sum()),
                        opposite=int((s.dQ*s.dU<0).sum()),rate_robust_cut=int((s.dU<-1).sum()),
                        rate_robust_rise=int((s.dU>1).sum())))
                if h!=1:continue
                for outcome in ['qlog','qdaylog','dU']:
                    if source!='同报配对' and outcome=='dU':continue
                    for scale in ['nominal','cpi']:
                        den=x[scale] if scale=='cpi' else pd.Series(1.,index=x.index)
                        tm=df.profit/den/10000;dp=np.log(df.spot/den).diff()*100;dc=np.log(df.cost/den).diff()*100
                        for spec,v in [('利润代理',dict(margin=tm)),('价格及成本',dict(d_cost=dc,d_P=dp)),
                             ('加入滞后变化',dict(d_cost=dc,d_P=dp,lag_y=df[outcome].shift(1)))]:
                            w=pd.DataFrame(dict(y=df[outcome],**v))
                            for z in hac(w,2):
                                fits.append(dict(route=name,source=source,scale=scale,outcome=outcome,spec=spec,**z))
    t=emit(pd.concat(details,ignore_index=True),'利润与排产逐月')
    f=emit(summary,'利润与排产计数')
    emit(fits,'排产同月比较')
    print(f[(f.h==1)&(f.source=='同报配对')].round(1).to_string(index=False))
    h1=f[f.h==1]
    assert (h1.q_cut+h1.q_rise+h1.q_flat==h1.n).all()
    assert (h1.u_cut+h1.u_rise+h1.u_flat==h1.matched).all()
    return {r.route+'_'+r.margin:{kk:getattr(r,kk) for kk in ('n','q_cut','day_cut','u_cut','u_rise','upQ_noUpU','opposite')} for r in h1[h1.source=='同报配对'].itertuples()}
if __name__=='__main__':
    x,a,t,f=baseline()
    save(dict(input_timing=availability(x),decisions=operations(x,a,f)),'经营复核')
