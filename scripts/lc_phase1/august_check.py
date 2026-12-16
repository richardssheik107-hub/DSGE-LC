"""Supplement the 34 dated releases with one commodity brief. Keep baseline evidence frozen."""
from cost_store import *
import argparse
HOME_DIR=HOME
SUPP=HOME_DIR/'补充核验'
URL='https://news.metal.com/newscontent/102943820-domestic-lithium-carbonate-output-remains-strong-in-august-projected-to-rise-further-in-september'
ARCHIVE_SHA='aff11ab69b036f109e5e9e683fc0750dc699e31a7b2442b13630b9248ea14f0b'
STAMP='2024-09-06 16:28'
def augmented():
    v=take('月报版本核对').set_index('month')
    m='2024-08'
    assert len(v)==35 and v.origin_change_pct.isna().sum()==1 and pd.isna(v.at[m,'origin_change_pct'])
    # The product-specific bulletin reports rates only. Tonnage continues to come from the two later tables.
    v['release_type']='产量月报'
    v.loc[m,['date','url','origin_change_pct','pct_digits','unit_type','key','sha256','release_type']]=[
        STAMP,URL,-6.,0,'仅环比与同比','SMM_202408_brief',ARCHIVE_SHA,'单品快报']
    v['yoy_from_post_pct']=v.case_Q.pct_change(12,fill_method=None)*100
    v['origin_yoy_verified_pct']=np.nan
    v.at[m,'origin_yoy_verified_pct']=36.
    v.loc[m,'note']='单品快报仅报增速，通惠与五矿后报核对吨数。'
    v.loc[m,'compare_mom_gap']=v.at[m,'case_change_pct']+6
    v.loc[m,'change_within_precision']='相容' if abs(v.at[m,'compare_mom_gap'])<.5 else '不同'
    assert abs(v.at[m,'yoy_from_post_pct']-36)<.5 and abs(v.at[m,'compare_mom_gap'])<.5
    assert v.at[m,'th_total']==v.at[m,'wk_total']==v.at[m,'case_Q'] and pd.isna(v.at[m,'origin_t'])
    assert v.origin_change_pct.count()==35 and v.origin_t.count()==21
    return v.reset_index()
def verify(f):
    t=bs4.BeautifulSoup(f.read_text(encoding='utf8'),'lxml').get_text(' ',strip=True)
    assert 'Domestic Lithium Carbonate Output Remains Strong in August' in t
    assert re.search(r'Sep 06, 2024 16:28 \(GMT\+8\)',t)
    assert re.search(r'output of lithium carbonate in August.{0,60}decrease of 6% month-on-month and an increase of 36% year-on-year',t)
    return dict(official_public_url=URL,archived_sha256=ARCHIVE_SHA,
       same_as_frozen_html=sha(f)==ARCHIVE_SHA,release=STAMP,timezone='Asia/Shanghai',origin_t=None,
       origin_mom_pct=-6,origin_yoy_pct=36,scope='Single-product release. Absolute tonnage from later reports only.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--html',type=Path,default=SUPP/'SMM_202408_brief.html')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    check=verify(a.html)
    if a.out:
        z=augmented()
        with a.out.open('x',encoding='utf-8-sig',newline='') as fh:
            z.to_csv(fh,index=False,float_format='%.15g',lineterminator='\n')
    print(json.dumps(check,ensure_ascii=False))
if __name__=='__main__':main()
