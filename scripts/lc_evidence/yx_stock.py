"""Can an annual company inventory bridge coincide with E25 and assigned delivery stocks?"""
import argparse
from pathlib import Path
import numpy as np

from . import mica_events as events
from .record import (ROOT,VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,write_json)

REF = ROOT/'references/lc_evidence_yx_stock_20261220.json'
OUT = VERIFY/'lc_evidence_yx_stock_20261220.json'
GRID = VERIFY/'lc_evidence_reserved_grid_20261220.json'
FILES = [*events.FILES,events.OUT,REF,GRID,Path(__file__).resolve()]
PLAN = dict(years=[2021,2022,2023,2024,2025],monthly_survival=.99,advance=.25,
            shares=[0.,.25,.5,1.],uncertainty=[.05,.005,.5,.5,.5],
            first_opening=.5,final_ending=.5,all_rounding=.5,reference=26,
            note='Annual segment bridges only. Assume one stock, one scope, gross volume before '
                 'stock loss and customer shipments booked as sales to test joint compatibility. '
                 'Do not infer individual order volumes, free inventories or true losses.')


def sources(folder):
    import pypdfium2 as pdf
    files = read(REF)
    require([f['year'] for f in files.values()]==[2021,2025],'Reports')
    data = {}
    for name,entry in files.items():
        path = folder/name
        require(digest(path)==entry['sha256'] and path.stat().st_size==entry['bytes'],'File')
        with pdf.PdfDocument(path) as doc:
            for i in entry['pages']:
                page = doc[i-1]
                text = page.get_textpage()
                try:
                    data[entry['year'],i] = ''.join(text.get_text_bounded().split())
                finally:
                    text.close()
                    page.close()
    require('锁量不锁价' in data[2021,16] and '按月调整售价' in data[2021,16] and
            '原材料供应、产能及订单' in data[2025,12],'Operating evidence')
    require('锂盐制造业销售量吨11,235.29,612.3216.88%生产量吨11,386.88,741.8230.26%库存量吨197.646329.57%'
            in data[2021,19],'2021 bridge')
    require('锂电新能源业务销售量吨25,05126,028-3.75%生产量吨24,82326,048-4.70%库存量吨225453-50.33%'
            in data[2025,21] and '碳酸锂产品库存量基数较小' in data[2025,21],'2025 bridge')
    return files


def panel():
    amounts = events.validate(read(events.OUT))['amounts']
    first = dict(year=2021,segment='锂盐制造业',opening_t=46.,production_t=11386.8,
                 sales_t=11235.2,ending_t=197.6)
    last = dict(year=2025,segment='锂电新能源业务',opening_t=453.,production_t=24823.,
                sales_t=25051.,ending_t=225.)
    hist = [first,*amounts['yongxing_annual'],last]
    require([r['year'] for r in hist]==PLAN['years'] and
            all(x['ending_t']==y['opening_t'] for x,y in zip(hist,hist[1:])),'Carry')
    require([hist[-2][k] for k in ['sales_t','production_t','ending_t']]==[26028.,26048.,453.],
            'Comparative column')
    for r in hist:
        close(r['opening_t']+r['production_t']-r['sales_t'],r['ending_t'],1.e-8)
    return hist,amounts['yongxing_2024q1']['sales']*10000


def limits(data,errors,share):
    # Overlapping endpoints telescope, so only the very first and last rounding
    # errors enter the stock-flow discrepancy. Each opening enters the loss floor.
    require(len(data)==len(errors)>0 and 0<=share<=1. and min(errors)>=0.,'Dimensions')
    a,e = PLAN['monthly_survival'],PLAN['advance']
    initials = [PLAN['first_opening'],*errors[:-1]]
    opening = np.array([r['opening_t']-z for r,z in zip(data,initials,strict=True)])
    sales = np.array([r['sales_t']-z for r,z in zip(data,errors,strict=True)])
    require(min(opening)>0 and min(sales)>0,'Rounding')
    slack = PLAN['first_opening']+PLAN['final_ending']+2*sum(errors)
    # A single unit can be part of both opening inventory and January coverage.
    floor = float(np.maximum(opening,e*share*sales/a).sum())
    lost = float((1.-a)*floor)
    return dict(share=share,exposure_min=floor,loss_min=lost,rounding=slack,
                unexplained_min=max(0.,lost-slack))


def result(hist,q1):
    baseline = read(GRID)['cases'][PLAN['reference']]
    require(baseline['design']['advance']==PLAN['advance'],'Batch')
    z = baseline['anchor']
    close(z['reserved']+z['customer'],
          PLAN['advance']*z['order']/z['q']/PLAN['monthly_survival'],1.e-10)
    per = []
    for v,step in zip(hist,PLAN['uncertainty'],strict=True):
        s = v['opening_t']
        due = PLAN['monthly_survival']*s/PLAN['advance']
        per.append(dict(year=v['year'],opening=s,production=v['production_t'],sales=v['sales_t'],
                   ending=v['ending_t'],ratio=12*v['ending_t']/v['production_t'],
                   cap_january=due,relative=12*due/v['sales_t'],
                   broad_relative=12*PLAN['monthly_survival']*(s+.5)/PLAN['advance']/(v['sales_t']-step)))
    def sweep(e):
        return [limits(hist,e,k) for k in PLAN['shares']]
    return dict(years=per,headline=sweep(PLAN['uncertainty']),broad=sweep([PLAN['all_rounding']]*5),
                q1=dict(sales=q1,ratio=3*per[3]['cap_january']/q1,
                     broad=3*PLAN['monthly_survival']*(per[3]['opening']+.5)/PLAN['advance']/(q1-50.)))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['sources']==read(REF) and v['output']==result(*panel()),'Record')
    for k in ['headline','broad']:
        r = v['output'][k]
        require(all(x['unexplained_min']<=y['unexplained_min'] for x,y in zip(r,r[1:])),'Order')
    return v


def run(e,out):
    private_directory(out)
    files = sources(e/'永兴年末核查/原件')
    # Re-read the three intervening primary reports using their own archive signatures.
    src = read(events.REF)['sources']
    for k in ['yx230321.pdf','yx240430.pdf','yx250325.pdf','yx0430.pdf']:
        actual = e/'云母企业核查/原件'/k
        require(digest(actual)==src[k]['sha256'],'Prior report')
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sources=files,output=result(*panel()))
    return finish(out,validate(v),{'annual.csv':v['output']['years']})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    info = run(args.e,args.out)
    if args.publish:
        write_json(OUT,info)
