"""核对统计局旬度流通报价。只取原页表格，不还原缺失旬。"""
from cost_store import *
ROOT=SRC/'国家统计局旬报'
import lxml.html as lh
from urllib.parse import urljoin
def label(yr,m,s):
    return f'issue_{int(yr):04d}-{int(m):02d}_{"上中下".index(s)+1}'
def getpage(f):
    meta=json.loads(f.with_suffix('.json').read_text(encoding='utf8'))
    assert sha(f)==meta['sha256'] and meta['status']==200 and meta['url'].startswith('https://www.stats.gov.cn/')
    return meta,lh.fromstring(f.read_text(encoding='utf8'))
def txt(el):return re.sub(r'[\s\u3000\xa0]','',el.text_content()).replace('％','%').replace('－','-')
def run():
    sources={}
    for f in sorted(ROOT.glob('index_*.html')):
        meta,tree=getpage(f)
        for e in tree.xpath('//li/a[@href]'):
            q=re.search(r'(20\d\d)年(\d+)月([上中下])旬流通领域重要生产资料市场价格变动情况',txt(e))
            if q:
                ref=label(*q.groups());a=e.getparent().xpath('./span')
                stamp=txt(a[0]) if a else ''
                sources[ref]=dict(index_ref=f.name,release_stamp=stamp,url=urljoin(meta['url'],e.attrib['href']))
    checks=pd.read_csv(ROOT/'交叉抄录.csv').set_index('ref')
    assert len(checks)==69 and checks.index.is_unique
    obs=[]
    for f in sorted(ROOT.glob('issue_*.html')):
        meta,tree=getpage(f)
        ref=f.stem
        title=txt(tree.xpath('//title')[0])
        q=re.search(r'(20\d\d)年(\d+)月([上中下])旬流通领域重要生产资料市场价格变动情况',title)
        assert label(*q.groups())==ref,(title,ref)
        entry=sources[ref]
        assert entry['url']==meta['url']
        text=txt(tree.xpath('//body')[0])
        when=re.findall(r'20\d\d[/\-]\d\d[/\-]\d\d',text)
        stamp=entry['release_stamp'].replace('/','-')
        rawdate=when[0].replace('/','-') if when else ''
        prev=re.search(r'上期为(20\d\d)年(\d+)月([上中下])旬',text)
        data=dict(ref=ref,month=ref[6:13],ten=int(ref[-1]),release=stamp,page_date=rawdate,
            origin_prior=label(*prev.groups()) if prev else '',url=meta['url'],sha256=sha(f),indexfile=entry['index_ref'],web_check=ref in checks.index)
        assert re.fullmatch(r'20\d\d-\d\d-\d\d',stamp)
        for r in tree.xpath('//tr'):
            ds=[txt(c) for c in r.xpath('./td|./th')]
            if len(ds)<3 or ds[1]!='吨':continue
            if ds[0].startswith('硫酸') and '98%' in ds[0]:key='acid'
            elif ds[0].startswith('烧碱') and '32%' in ds[0]:key='base'
            elif ds[0].startswith('液化天然气') and 'LNG' in ds[0]:key='LNG'
            elif ds[0].startswith('纯碱'):raise ValueError('当期含纯碱，先核对规格')
            else:continue
            assert len(ds)==5
            for k,v in zip((key,key+'_change',key+'_pct'),ds[2:],strict=True):
                val=float(v.replace(',','').replace('−','-'))
                if k in data:assert abs(data[k]-val)<1e-8
                if ref in checks.index and k in checks.columns:
                    assert abs(checks.at[ref,k]-val)<1e-8,(ref,k,val,checks.at[ref,k])
                data[k]=val
        for k in ('acid','base','LNG'):assert k in data and data[k]>0,(ref,k)
        obs.append(data)
    frame=pd.DataFrame(obs).set_index('ref')
    grid=pd.DataFrame([dict(ref='issue_'+str(m)+'_'+str(i),mth=str(m),ten_index=i)
           for m in pd.period_range(*CFG['data']['cost'],freq='M') for i in range(1,4)]).set_index('ref')
    missing=set(grid.index)-set(frame.index)
    assert missing=={'issue_2023-01_3','issue_2024-02_2','issue_2025-01_3'},missing
    grid=grid.join(frame)
    grid['verified_page']=grid.acid.notna()
    grid['expected_prior']=pd.Series(grid.index,index=grid.index).shift()
    grid['previous_match']=np.where(grid.origin_prior.isna(),'',np.where(grid.expected_prior==grid.origin_prior,'相符','待核'))
    grid.loc[grid.index[0],'previous_match']='样本起点'
    for k in ('acid','base','LNG'):
        val=grid[k]
        grid[k+'_delta_gap']=val-val.shift(1)-grid[k+'_change']
        grid[k+'_pct_gap']=100*(val/val.shift(1)-1)-grid[k+'_pct']
        grid[k+'_pct_base']=100*grid[k+'_change']/(val-grid[k+'_change'])
    grid['date_match']=grid.release==grid.page_date
    emit(grid.reset_index(),'统计局旬价')
    main=[]
    for m,v in grid.groupby('mth'):
        days=np.array([10,10,pd.Period(m,freq='M').days_in_month-20])
        n=int(v.acid.count())
        rec=dict(month=m,dekads=n,missing_dekad='、'.join('上中下'[row.ten_index-1] for row in v[~v.verified_page].itertuples()),
            release_latest=v.release.dropna().max(),days=int(days.sum()))
        for k in ('acid','base','LNG'):
            rec[k+'_seen']=v[k].mean();rec[k+'_complete']=v[k].mean() if n==3 else np.nan
            rec[k+'_weighted']=v[k]@days/sum(days) if n==3 else np.nan
        main.append(rec)
    x=emit(main,'统计局月价').set_index('month')
    assert len(x)==35 and x.dekads.sum()==102 and x.acid_complete.count()==32
    # Point-of-release and conventional end-of-period availability are different.
    ages=pd.DatetimeIndex(x.release_latest)-pd.PeriodIndex(x.index,freq='M').to_timestamp(how='end').normalize()
    s=take('矿料干湿基').set_index('month')
    cols=take('安居投入').set_index('item').qty_per_t
    y=s[['sc6_cny','dry_ore','sc_cost','P','mean_fx']].join(x)
    for tag in ('complete','seen','weighted'):
        y['acid_input_'+tag]=cols['浓硫酸']*y['acid_'+tag]
        y['base_input_'+tag]=cols['烧碱']*y['base_'+tag]
        y['aux_'+tag]=y['acid_input_'+tag]+y['base_input_'+tag]
        y['partial_'+tag]=y.dry_ore+y['aux_'+tag]
        y['unmatched_'+tag]=y.sc_cost-y['partial_'+tag]
    y['aux_ratio']=y.aux_complete/y.partial_complete
    y['ore_ratio']=y.dry_ore/y.partial_complete
    y['partial_ratio']=y.partial_complete/y.sc_cost
    y['release_delay_days']=ages.days
    y['coverage_flag']=np.where(y.dekads==3,'三旬原页','缺一旬，主列留空')
    defl=monthly().cpi
    for k in ('partial_complete','partial_seen','partial_weighted','sc_cost','dry_ore','aux_complete'):
        y[k+'_real'] = y[k]/defl
        y[k+'_dlog']=np.log(y[k]/defl).diff()
    assert y.partial_complete.notna().equals(y.dekads==3)
    emit(y.reset_index(),'干矿和两项辅料')
    c=y.dropna(subset=['partial_complete'])
    stats=dict(n=int(len(frame)),missing=sorted(missing),crosschecked=int(frame.web_check.sum()),n_complete=len(c),
      n_historical_changes=int(y.partial_complete_dlog.count()),largest_change_mismatch=grid[['acid_delta_gap','base_delta_gap']].abs().max().max(),
      price_pct_round_error=grid[['acid_pct_gap','base_pct_gap']].abs().max().max(),n_publish_diff=int((~grid.loc[grid.verified_page,'date_match']).sum()),
      prior_refs_mismatch=int((grid.previous_match.iloc[1:]=='待核').sum()),
      after_end_month=int((c.release_delay_days>0).sum()),delay_low=int(c.release_delay_days.min()),delay_high=int(c.release_delay_days.max()),
      n_full_month_before_close=int((c.release_delay_days<=0).sum()),last_available_after_close_including_partial=int((ages.days>0).sum()),
      latest_month=c.index[-1],latest_acid=c.acid_input_complete.iloc[-1],latest_base=c.base_input_complete.iloc[-1],
      latest_ore=c.dry_ore.iloc[-1],latest_partial=c.partial_complete.iloc[-1],latest_aux_share=c.aux_ratio.iloc[-1],
      nominal_median_gap=c.unmatched_complete.median(),median_share=c.partial_ratio.median(),positive_gap=int((c.unmatched_complete>0).sum()),
      mean_aux_share=c.aux_ratio.mean(),max_day_weight_gap=max(abs(c.partial_weighted-c.partial_complete)))
    save(stats,'旬价核对');print(stats)
    assert stats['largest_change_mismatch']<.11
if __name__=='__main__':run()
