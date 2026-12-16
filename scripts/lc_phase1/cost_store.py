"""独立的锂盐厂投入校核。输入采用冻结结果路径，绝不改写基础数据。"""
from common import *
import re,subprocess,bs4
SRC=locate('LC_ARCHIVE',HOME/'来源原件')
RES=locate('LC_COST_OUTPUT',HOME/'经营成本核对')
def emit(rows,key):
    RES.mkdir(exist_ok=True,parents=True)
    a=pd.DataFrame(rows)
    a.to_csv(RES/(key+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g',lineterminator='\n')
    return a
def take(key):return pd.read_csv(RES/(key+'.csv'))
def save(data,key):
    RES.mkdir(exist_ok=True,parents=True)
    (RES/(key+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda o:o.item() if isinstance(o,np.generic) else str(o))+'\n',encoding='utf8')
def result(key):return json.loads((RES/(key+'.json')).read_text(encoding='utf8'))
def source(key,ext='.pdf'):
    p=SRC/(key+ext)
    meta=json.loads((SRC/(key+'.json')).read_text(encoding='utf8'))
    assert sha(p)==meta['sha256'],p
    return p,meta
def pages(key):
    p,m=source(key)
    v=subprocess.check_output(['pdftotext','-layout','-enc','UTF-8',str(p),'-'],stderr=subprocess.DEVNULL).decode('utf8').split('\f')
    assert len(v)==m['n']+1
    return ['']+v[:-1]
def monthly():
    x=read('months_local').set_index('month').loc[slice(*CFG['data']['cost'])].copy()
    assert list(x.index)==list(pd.period_range('2022-11','2025-09',freq='M').astype(str))
    return x
def rates():
    # Only values printed in the tables. Never infer missing rates from plotted lines.
    # Select the newest post-month report with both production and all route rates.
    reports=[('TH2310','2023-10-11',13,14),('TH2310B','2023-10-23',13,14),('TH2406','2024-06-26',13,14),
             ('TH2509','2025-09-01',14,15),('TH2603','2026-03-12',14,15)]
    xs=monthly()
    r=[]
    for src,date,qpg,upg in reports:
        blob=pages(src)
        assert date.replace('-','') in re.sub(r'\D','',blob[1])
        assert '锂辉石' in blob[qpg] and '锂云母' in blob[upg] and '开工率' in blob[upg]
        temp={}
        for pg in [qpg,upg]:
            for line in blob[pg].splitlines():
                hit=re.search(r'(20\d\d)/(\d{1,2})/(\d{1,2})\s+(.*)$',line)
                if not hit:continue
                m=f'{hit[1]}-{int(hit[2]):02d}'
                if m not in xs.index:continue
                assert int(hit[3])==pd.Period(m,freq='M').days_in_month
                row=temp.setdefault(m,dict(month=m,key=src,report=date,q_page=qpg,util_page=upg,
                    final_period=bool(date[:7]>m)))
                vv=hit[4].strip().split()
                if pg==qpg:
                    if qpg==13:
                        assert len(vv)==6,(src,line)
                        total=int(vv[0])+int(vv[1]); vv=vv[2:]
                    else:
                        total=int(vv[0]);vv=vv[3:]
                    row['total_t']=total
                    if len(vv)==4:
                        row.update(zip(['sc_t','mica_t','salt_t','recycle_t'],map(int,vv),strict=True))
                        row['sum_minus_total_t']=sum(map(int,vv))-total
                    elif not vv:continue
                    else:raise ValueError((src,line))
                else:
                    row['util_pct']=float(vv[0])
                    if len(vv)==5:row['oh_pct']=float(vv[1])
                    if len(vv) in (4,5):
                        row.update(zip(['sc_pct','mica_pct','salt_pct'],map(float,vv[-3:]),strict=True))
                    else:assert len(vv)==2 and src=='TH2406'
        r.extend(temp.values())
    vintage=pd.DataFrame(r).sort_values(['month','report'])
    vintage['reliable_pair']=vintage.final_period & vintage.sc_pct.notna() & vintage.sc_t.notna()
    f=vintage[vintage.reliable_pair].groupby('month').tail(1).set_index('month')
    assert f.index.tolist()==list(xs.index[2:]),f.index.tolist()
    assert f.filter(regex='_pct$').min().min()>0 and f.filter(regex='_pct$').max().max()<=100
    for col in ['util_pct','sc_pct','mica_pct','salt_pct','total_t','sc_t','mica_t','salt_t','recycle_t']:
        vintage['later_diff_'+col]=vintage.month.map(f[col])-vintage[col]
    emit(vintage,'开工率版本')
    f=f.reindex(xs.index)
    cols={'all':('total_t','Q','util_pct'),'sc':('sc_t','lc_output_spodumene_t','sc_pct'),
          'mica':('mica_t','lc_output_lepidolite_t','mica_pct'),'salt':('salt_t','lc_output_brine_t','salt_pct')}
    for k,(q,own,u) in cols.items():
        f[k+'_book_t']=xs[own]
        f[k+'_diff_t']=f[q]-xs[own]
        # This is an implied denominator conditional on quantity / rate. No independent observation of K^e.
        f[k+'_denom_t']=f[q]*100/f[u]
        f[k+'_lo_t']=f[q]*100/(f[u]+.5)
        f[k+'_hi_t']=f[q]*100/(f[u]-.5)
        f[k+'_udiff_pp']=f[u].diff()
        f[k+'_q_log']=np.log(f[q]).diff()
        f[k+'_u_log']=np.log(f[u]).diff()
        f[k+'_denom_log']=np.log(f[k+'_denom_t']).diff()
        assert (f[k+'_q_log']-f[k+'_u_log']-f[k+'_denom_log']).abs().max()<1e-12
        f[k+'_gap_status']=np.select([f[k+'_lo_t']>f[k+'_hi_t'].shift(1),f[k+'_hi_t']<f[k+'_lo_t'].shift(1),f[k+'_udiff_pp'].notna()],['上移','下移','区间重叠'],default='')
    f['recycle_book_residual_t']=xs.Q-xs.lc_output_spodumene_t-xs.lc_output_lepidolite_t-xs.lc_output_brine_t
    f['recycle_diff_t']=f.recycle_t-f.recycle_book_residual_t
    f['qroute_identity']=f[['sc_diff_t','mica_diff_t','salt_diff_t','recycle_diff_t']].sum(axis=1,min_count=4)-f['all_diff_t']
    assert f.qroute_identity.sub(f.sum_minus_total_t).abs().max()<1.e-6
    emit(f.reset_index(),'开工与产量')
    z=[]
    for k,(q,own,u) in cols.items():
        f0=f.dropna(subset=[q,u]);a=f0.iloc[0];b=f0.iloc[-1]
        z.append(dict(route=k,first=f0.index[0],last=f0.index[-1],n=len(f0),equal=int((f0[k+'_diff_t'].abs()<1e-8).sum()),
          max_diff=f0[k+'_diff_t'].abs().max(),start_Q=a[q],end_Q=b[q],start_U=a[u],end_U=b[u],
          pct_min=f0[u].min(),pct_max=f0[u].max(),pct_median=f0[u].median(),
          start_D=a[k+'_denom_t'],end_D=b[k+'_denom_t'],start_low=a[k+'_lo_t'],start_high=a[k+'_hi_t'],
          end_low=b[k+'_lo_t'],end_high=b[k+'_hi_t'],q_growth=np.log(b[q]/a[q]),
          u_growth=np.log(b[u]/a[u]),denom_growth=np.log(b[k+'_denom_t']/a[k+'_denom_t']),
          up=(f0[k+'_gap_status']=='上移').sum(),down=(f0[k+'_gap_status']=='下移').sum(),
          overlap=(f0[k+'_gap_status']=='区间重叠').sum(),
          opposite=int((f0[k+'_udiff_pp']*f0[k+'_q_log']<0).sum()),
          output_rise_rate_flat=int(((f0[k+'_udiff_pp']<=0)&(f0[k+'_q_log']>0)).sum())))
    print(emit(z,'开工范围').round(4).to_string(index=False))
    print('route sum discrepancy',f.sum_minus_total_t.abs().max())
    return f
def material():
    t=pages('TQ_EIA')
    # 2019 report: independently match the physical quantity in table 2-13 against table 2-31.
    for p,tokens in {23:['99.5%','2万t/a'],26:['175人','330天','115321万元'],27:['含水率约6%'],
                     38:['164466','154598','6.00%','53600','47000','9600','14000','6000','3400','705'],
                     43:['59.36','5800','2829'],68:['20000t/a'],69:['154598t','7.73t/t']}.items():
        for v in tokens:assert v in re.sub(r'\s','',t[p]),(p,v)
    b=source('SCINDEX','.html')[0].read_text(encoding='utf8')
    assert 'Spodumene Concentrate Index, Li2O 6%, CIF China, USD/dry tonne' in b and 'SMM-Li-SC-001' in b
    r=[('矿石湿重','6% Li₂O，约含水6%','湿吨',164466,38,'湿重口径对照，不与干重相加'),
       ('矿石干重','干基6% Li₂O','干吨',154598,69,'CIF干吨口径情景'),('浓硫酸','98%','吨',53600,38,'全国旬报'),
       ('纯碱','99% Na₂CO₃','吨',47000,38,'与烧碱分列'),('烧碱','32% NaOH','吨',9600,38,'全国旬报'),
       ('碳酸钙','95%','吨',14000,38,'价格待同口径'),('二氧化碳','液态','吨',6000,38,'价格待同口径'),
       ('盐酸','31%','吨',3400,38,'价格待同口径'),('液氧','99%','吨',705,38,'价格待同口径'),
       ('新鲜水','市政','立方米',593600,43,'价格待同口径'),('电','园区','千瓦时',58000000,43,'企业购电价待核'),
       ('天然气','园区管网','立方米',28290000,43,'管输气价待核，不能直接乘LNG吨价')]
    items=pd.DataFrame(r,columns=['item','spec','unit','annual_qty','page','usage'])
    items['annual_product_t']=20000
    items['qty_per_t']=items.annual_qty/items.annual_product_t
    items['source']='TQ_EIA';items['object']='遂宁安居设计值'
    emit(items,'安居投入')
    dry=154598/20000;wet=164466/20000
    assert round(dry,2)==7.73 and abs(1-dry/wet-.06)<.00001
    ratio=(2*6.94+15.999)/(2*6.94+12.011+3*15.999)/.06
    obs=monthly()
    price=read('daily_local').dropna(subset=['sc6_usd','cny_per_usd'])
    price=price[price.month.isin(obs.index)]
    assert len(price)==711
    fx=price.groupby('month').cny_per_usd.mean()
    dg=(price.cny_per_usd*price.sc6_usd).groupby(price.month).mean()
    assert (dg-obs.sc6_cny).abs().max()<1e-6
    u=obs[['sc6_cny','sc_cost','P']].copy();u['days']=price.groupby('month').size()
    u['mean_fx']=fx;u['dry_qty']=dry;u['wet_qty']=wet
    u['dry_ore']=dry*dg;u['wet_scenario']=wet*dg;u['wet_minus_dry']=u.wet_scenario-u.dry_ore
    u['dry_d100']=dry*100*fx;u['wet_d100']=wet*100*fx
    u['fx_d01']=price.groupby('month').sc6_usd.mean()*.1*dry
    u['gap_dry']=u.sc_cost-u.dry_ore;u['gap_wet']=u.sc_cost-u.wet_scenario
    u['dry_ore_ratio']=u.dry_ore/u.sc_cost
    emit(u.reset_index(),'矿料干湿基')
    o=dict(wet_qty=wet,dry_qty=dry,water_share=1-dry/wet,wet_cost_markup=wet/dry-1,
           chemistry_dry_lower99_5=ratio*.995,chemistry_dry_lower100=ratio,
           implied_recovery_99_5=ratio*.995/dry,implied_recovery100=ratio/dry,
           design_staff=175,annual_effective_days=330,design_t_per_staff=20000/175,
           annual_staff_per_monthly_t=175*12/20000,design_daily=20000/330,design_month=20000/12,
           designed_investment_cny_per_t_y=1153210000/20000,designed_investment_cny_per_t_m=1153210000*12/20000,
           dry_d100=u.dry_d100.iloc[-1],wet_d100=u.wet_d100.iloc[-1],dry_cny_month=u.dry_ore.iloc[-1],
           n_negative_gap_dry=int((u.gap_dry<0).sum()),n_negative_gap_wet=int((u.gap_wet<0).sum()),
           median_dry_share=u.dry_ore_ratio.median(),cost_change_if_electricity_1fen=29.,cost_change_if_gas_1jiao=141.45)
    print(o)
    save(o,'单耗换算')
if __name__=='__main__':
    rates();material()
