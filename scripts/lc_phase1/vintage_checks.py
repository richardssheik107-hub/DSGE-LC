"""Historical releases and dated revisions. No forecast is counted as an actual observation."""
from cost_store import *
def content(k):
    f,d=source(k,'.html')
    xml=bs4.BeautifulSoup(f.read_text(encoding='utf8'),'lxml')
    txt=xml.get_text(' ',strip=True)
    clean=re.sub(r'\s|(?<=\d),(?=\d)','',txt)
    release=re.search(r'20\d\d-\d\d-\d\d \d\d:\d\d',txt)[0]
    return clean,release,d['url'],sha(f)
def parse():
    idx=pd.read_csv(SRC/'SMM月报索引.csv')
    assert len(idx)==34 and (idx.status=='原页已归档').all()
    rows=[]
    for rec in idx.itertuples():
        month=rec.month;key=rec.key;num=int(month[-2:])
        text,stamp,url,digest=content(key)
        assert url==rec.url and digest==rec.sha256
        marker=r'碳酸锂(?:据SMM.{2,4})?(?:20\d\d年)?'+str(num)+r'月'
        got=re.search(marker,text)
        assert got,(key,marker)
        line=text[got.start():got.start()+124]
        d=re.search(r'环比(上升|增长|增加|减少|下降|下滑|下跌|[+-])?(\d+(?:\.\d+)?)%',line)
        assert d,(key,line[:42])
        rate=float(d[2])*(-1 if d[1] in ('减少','下降','下滑','下跌','-') else 1)
        level=line[:d.start()]
        g=re.search(r'碳酸锂(?:总)?产量(?:（包含回收）)?(?:约|为)?(\d+(?:\.\d+)?)(万?吨)',level)
        raw=g[1] if g else None
        n=float(raw)*(10000 if g[2]=='万吨' else 1) if g else np.nan
        err=0.5*10**(-len(raw.partition('.')[2]))*(10000 if g[2]=='万吨' else 1) if g else np.nan
        unit=('约' if '约' in level else '')+g[2] if g else '仅环比或量级'
        note='按公开月报当时的披露精度留存'
        if month in ('2023-03','2023-04'):note='当时公布值与后期同源表不同，不覆盖历史'
        if month=='2024-06':note='SMM月报、1至6月累计差、后续行业表一致'
        if month=='2024-07':note='环比为负。以6月后报值为分母可复核'
        row=dict(month=month,key=key,date=stamp,unit_type=unit,origin_t=n,nominal_half_step_t=err,origin_change_pct=rate,
            pct_digits=len(d[2].partition('.')[2]),note=note,sha256=digest,url=url)
        rows.append(row)
    return pd.DataFrame(rows).set_index('month')
def wk():
    docs={'WK_2410':(6,'2023-08','2024-07'),'WK_2508':(5,'2024-08','2025-07')}
    keep=[]
    for key,(p,first,end) in docs.items():
        page=pages(key)[p]
        raw=next(line for line in page.splitlines() if re.search('碳酸锂产量总',line))
        values=[int(q) for q in re.findall(r'\d+',raw)]
        for j,t in enumerate(pd.period_range(first,end,freq='M')):
            keep.append(dict(month=str(t),wk_key=key,wk_page=p,wk_total=values[j]))
    return pd.DataFrame(keep).set_index('month')
def baseline():
    x=monthly()
    z=take('开工率版本')
    same=take('开工与产量').set_index('month')
    time=z[z.final_period & (z.sc_t.notna())].groupby('month').tail(1).set_index('month')
    assert x.index.tolist()==time.index.tolist()
    # The sole replacement in this sensitivity copy needs direct, cumulative and secondary evidence.
    # The archived workbook and all 69-month published snapshots remain unchanged.
    clean=x.copy()
    m='2024-06'
    labels=dict(Q='total_t',lc_output_spodumene_t='sc_t',lc_output_lepidolite_t='mica_t',lc_output_brine_t='salt_t')
    for k,j in labels.items():clean.loc[m,k]=time.loc[m,j]
    for k in ('D_apparent','D_apparent_99','D_apparent_un'):
        clean[k]=x[k]+clean.Q-x.Q
    clean['N_share']=clean.N/(clean.Q+clean.N)
    # Only fields explicitly selected downstream are usable. Full historical panel not published as corrected.
    return x,clean,time,same
def compare():
    ref=parse();wk_tab=wk()
    x,clean,latest,same=baseline()
    h=ref.reindex(x.index).join(wk_tab).join(latest[['key','report','total_t']].rename(columns={'key':'th_key','report':'th_date','total_t':'th_total'}))
    h.loc['2024-08','note']='当月综合公告原页未取得，通惠与五矿后期表分别核对'
    h.loc['2024-08','unit_type']='当期公告缺失'
    h['same_report_U_Q']=same.total_t
    h['book_Q']=x.Q;h['case_Q']=clean.Q
    h['book_change_pct']=x.Q.pct_change()*100
    h['case_change_pct']=clean.Q.pct_change()*100
    h['case_minus_book_t']=h.case_Q-h.book_Q
    h['book_minus_first']=h.book_Q-h.origin_t
    h['case_minus_th']=h.case_Q-h.th_total
    h['case_minus_wk']=h.case_Q-h.wk_total
    h['compare_mom_gap']=h.case_change_pct-h.origin_change_pct
    h['amount_within_precision']=np.where(h.origin_t.notna(),np.where(h.book_minus_first.abs()<=h.nominal_half_step_t,'相容','不同'),'无准确吨数')
    h['change_within_precision']=np.where(h.compare_mom_gap.isna(),'无比较',np.where(h.compare_mom_gap.abs()<=.5*10**(-h.pct_digits)+1e-8,'相容','不同'))
    assert h.loc['2024-06','origin_t']==h.loc['2024-06','th_total']==h.loc['2024-06','wk_total']==66243
    assert h.loc['2023-09','origin_t']==41724
    assert h.loc['2024-08','th_total']==h.loc['2024-08','wk_total']==h.loc['2024-08','case_Q']
    assert (h.case_minus_th.abs()<=1).all()
    cums=[]
    for key,m,expected in [('SMM2405','2024-05',232221),('SMM2406','2024-06',298464),('SMM2407','2024-07',363424)]:
        s,date,url,digest=content(key)
        assert '国内碳酸锂累计产量'+str(expected)+'吨' in s
        qa=clean.loc['2024-01':m].Q.sum();qb=x.loc['2024-01':m].Q.sum()
        cums.append(dict(month=m,key=key,published=date,actual=expected,case=qa,book=qb,case_gap=qa-expected,book_gap=qb-expected))
    assert cums[1]['actual']-cums[0]['actual']==66243
    prev=content('SMM2405')[0]
    assert '预期6月的中国碳酸锂产量为64868万吨' in prev
    assert '预计9月产量为42154吨' in content('SMM2308')[0]
    # Do not turn a "万吨" typo into a second numerical observation.
    flags=[
        dict(target='2023-09',published=content('SMM2308')[1],key='SMM2308',value_string='42,154 吨',valid_as_final=False,type='当月预测'),
        dict(target='2023-09',published='2023-10-11',key='TH2310',value_string='42,154 吨',valid_as_final=False,type='早期表'),
        dict(target='2023-09',published='2023-10-23',key='TH2310B',value_string='41,724 吨',valid_as_final=True,type='后报修订，吻合月报'),
        dict(target='2024-06',published=content('SMM2405')[1],key='SMM2405',value_string='64,868 万吨',valid_as_final=False,type='预测，原文单位异常'),
        dict(target='2024-06',published='2024-06-26',key='TH2406',value_string='64,868 吨',valid_as_final=False,type='当月尚未结束'),
        dict(target='2024-06',published=content('SMM2406')[1],key='SMM2406',value_string='66,243 吨',valid_as_final=True,type='当月发布值与累计差相符')]
    emit(flags,'发布时序')
    emit(cums,'累计校验')
    emit(h.reset_index(),'月报版本核对')
    cols=['Q','lc_output_spodumene_t','lc_output_lepidolite_t','lc_output_brine_t','D_apparent','N_share']
    rows=[]
    for k in cols:
        one=x[k];two=clean[k]
        m='2024-06';n='2024-07'
        for month in (m,n):
            rows.append(dict(month=month,var=k,workbook=one[month],checkcase=two[month],delta=two[month]-one[month],
                         change_book=one.diff()[month],change_case=two.diff()[month],growth_book=100*one.pct_change(fill_method=None)[month],
                         growth_case=100*two.pct_change(fill_method=None)[month],
                         changed_sign=np.sign(one.diff()[month])!=np.sign(two.diff()[month])))
    emit(rows,'版本敏感性')
    f=clean[['Q','lc_output_spodumene_t','lc_output_lepidolite_t','lc_output_brine_t','N','dI','D_apparent','N_share']].copy()
    f['other_t']=f.Q-f.lc_output_spodumene_t-f.lc_output_lepidolite_t-f.lc_output_brine_t
    f['source']=np.where(f.index=='2024-06','SMM2406 + TH2603 第14页','原工作簿')
    f['scope']='总量、矿源分组及相关物量派生项，不含品级'
    assert abs(f.loc['2024-06','other_t']-5700)<1e-8
    emit(f.reset_index(),'替代核对序列')
    result=dict(announcements=int(h.date.notna().sum()),level_reported=int(h.origin_t.notna().sum()),
        rate_reported=int(h.origin_change_pct.notna().sum()),later_equal=int((h.book_Q==h.th_total).sum()),
        later_within_1t=int((abs(h.book_Q-h.th_total)<=1).sum()),basis_exact=int((h.book_Q==h.same_report_U_Q).sum()),
        comparable_basis=int(h.same_report_U_Q.count()),n_months_changed=int((h.case_Q!=h.book_Q).sum()),
        july_q_diff_book=int(x.Q.diff().at['2024-07']),july_q_diff_case=int(clean.Q.diff().at['2024-07']),
        july_growth_book=h.loc['2024-07','book_change_pct'],july_growth_case=h.loc['2024-07','case_change_pct'],
        june_delta_t=h.loc['2024-06','case_minus_book_t'],case_apparent_sum=clean.D_apparent.sum(),
        n_same_as_wk=int((h.case_Q==h.wk_total).sum()),matched_wk=int(h.wk_total.count()),
        trade_fraction=clean.loc[clean.D_apparent.notna(),'N'].sum()/(clean.Q+clean.N)[clean.D_apparent.notna()].sum())
    save(result,'月报复核');print(result)
if __name__=='__main__':compare()
