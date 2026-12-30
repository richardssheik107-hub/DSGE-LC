"""#950. Conditional price check at the full assembly endpoint. No solver."""
from argparse import ArgumentParser
from datetime import date
from decimal import Decimal
from math import fsum, isclose, isfinite, log
from pathlib import Path
from statistics import median

from . import dispatch_formula_quotes as quotes
from . import dispatch_nest_model as nest
from .record import ROOT, VERIFY, digest, fingerprints, months, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_nest_cell_20261230.json'
PUBLIC = VERIFY/REG.name
SCREEN = ROOT/'references/lc_evidence_dispatch_nest_screen_20261230.json'
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_nest_cell.py',
         SCREEN, Path(nest.__file__), quotes.PUBLIC, quotes.anchor.PUBLIC,
         quotes.anchor.prices.DESIGN, quotes.strip.REG, Path(quotes.strip.__file__),
         Path(quotes.__file__), Path(quotes.forecasts.__file__)]
LO, HI = 2.15517, 2.33627
CAL = months('2022-04','2025-09')
CASES = quotes.forecasts.DAYS
canonical = quotes.canonical


def target():
    spec = read(REG)
    quotes.verify(read(quotes.PUBLIC))
    s = spec['material']
    require(spec['id']==950 and read(SCREEN)['id']==946 and spec['split']=='2024-04'
            and list(CAL)==list(months(*spec['months'])) and spec['minimum_pairs']==15
            and spec['g_per_Wh']==[LO,HI] and len(CASES)==22 and s==.5848255649663064
            and s==read(SCREEN)['material']==read(quotes.anchor.PUBLIC)['anchor']['share'],
            'Prior share, dates and scenarios')
    a = nest.coefficients((1.,1.,1.,1.),s,1.)[0]
    require(a==.25/s,'Full processing endpoint')
    return a


def doses(lab,spec):
    p = lab/'结构续验_20261230/需求取舍/电芯投料/按层核对.json'
    require(digest(p)==spec['receipts']['engineering'],'Original engineering note')
    note = read(p)
    for tag in ('B01','B03'):
        key = spec['sources'][tag]
        src = note['local_sources'][tag]
        path = lab.parent.parent/src['file']
        require(src['url']==key['url'] and digest(path)==key['sha256'],'Manufacturer disclosure')
        page = quotes.report_page(path,key['p'])
        require('YN-5YN-7' in page and '比容量（全电）146mAh/g146mAh/g145mAh/g145mAh/g' in page,
                'Two full-cell capacities, no cell model match implied')
    require(note['parent_observations_not_locally_verified']['宁国']['url']==spec['sources']['project']['url']
            and round(1000/(145*3.2),5)==LO and round(28035.2/12000,5)==HI,
            'Separate conditional scenarios')


def prices(study):
    from openpyxl import load_workbook
    from openpyxl.utils.datetime import from_excel
    out = {}
    for tag,src in read(quotes.anchor.prices.DESIGN)['sources'].items():
        if tag not in ('dw','smm'):
            continue
        p = study.parents[1]/'IC-DSGE/data'/src['file']
        require(digest(p)==src['sha256'],'#367 quote file')
        with p.open('rb') as stream:
            b = load_workbook(stream,read_only=True,data_only=False,keep_links=False)
            try:
                if tag=='smm':
                    h = src['price_sheet']
                    require(b[h]['Q3'].value=='磷酸铁锂（动力型,元/吨）','Power grade')
                    tab = quotes.grid(b,h,4,1,[16])
                else:
                    h,w = '正极材料',b['电池']
                    require(b[h]['B1'].value=='正极材料SMM' and b[h]['B2'].value=='磷酸铁锂'
                            and w['D1'].value=='方形铁锂（元/wh）' and w['D1223'].value=='方形铁锂',
                            'Material and square battery, stop before summary rows')
                    tab = quotes.grid(b,h,3,0,[1])
                    cells = out['cell'] = {}
                    seen = set()
                    for t,_,_,c in w.iter_rows(min_row=2,max_row=1222,max_col=4,values_only=True):
                        if type(t) in (float,int) and 40000<=t<=47000:
                            t = from_excel(t,b.epoch)
                        require(isinstance(t,date) and t.isoformat()[:10] not in seen,'Unique battery dates')
                        day = t.isoformat()[:10]
                        seen.add(day)
                        if type(c) in (float,int) and isfinite(c) and c>0:
                            cells[day] = Decimal(str(c))
                out[tag] = {k:x*(10000 if tag=='dw' else 1) for k,(_,x) in tab.items() if x}
            finally:
                b.close()
    return out


def pair(material,cell,days,edition):
    """LFP CNY/t divided by cell CNY/Wh, converted to per g/Wh."""
    require(edition in ('A','B') and days and len(days)==len(set(days))
            and all(d in material and d in cell and min(material[d],cell[d])>0
                    and all(isfinite(x) for x in (material[d],cell[d])) for d in days),
            'Complete positive paired quotes')
    if edition=='A':
        return fsum(material[d] for d in days)/fsum(cell[d] for d in days)/1.e6
    def mean(book):
        return sum(Decimal(str(book[d])) for d in days)/len(days)
    return float(mean(material)/(mean(cell)*1000000))


def block(points,a):
    """One level per month. Closed scenario interval, not a confidence interval."""
    require(points and 0<a<1 and all(n>0 and isfinite(x) and x>0 for n,x in points),'Inputs')
    x = [z for _,z in points]
    below = sum(z*HI<a for z in x)
    above = sum(z*LO>a for z in x)
    gaps = [max(0.,log(a/(z*HI)),log(z*LO/a)) for z in x]
    def span(c):
        return [round(c*f(x),10) for f in (min,median,max)]
    return dict(n=len(x),days=sum(n for n,_ in points),low=span(LO),high=span(HI),
                below=below,above=above,inside=len(x)-below-above,
                required_g_Wh=[round(a/max(x),10),round(a/min(x),10)],
                nearest_log=round(min(gaps),10),worst_log=round(max(gaps),10),
                any_constant_log=round(max(0.,log(max(x)*LO/(min(x)*HI))/2),10))


def replay(lab,edition):
    spec,a = read(REG),target()
    doses(lab,spec)
    d = lab/'结构续验_20261230/嵌套/电芯'
    require(digest(d/'SHA256SUMS')==spec['receipts']['prior'],'Post hoc source receipt')
    prior = {(v['src'],v['clock'],v['month']):v for v in rows(d/'monthly.csv',spec['receipts']['monthly'])}
    study = lab.parent.parent
    books = prices(study)
    cells = books['cell']
    dates,_,_ = quotes.strip._sources(study,edition)
    core,_,_,_ = quotes.forecasts._market_rows(study,edition)
    tenth = {m:[t for t in dates if t[:7]==m][9] for m in CASES}
    require(all(core[m]['day']==t for m,t in tenth.items()),'Original 22 valuation dates')
    shared = set(cells)&set(books['dw'])&set(books['smm'])
    out,proof = {},{}
    for name in ('dw','smm','dw_shared'):
        src = name.split('_')[0]
        material = books[src]
        keys = shared if name=='dw_shared' else set(material)&set(cells)
        def one(m,clock):
            days = sorted(t for t in keys if t[:7]==m) if clock=='all' else [tenth[m]]
            require(clock!='all' or len(days)>=15,'Keep all 42 months')
            r = pair(material,cells,days,edition)
            if name!='dw_shared':
                old = prior[src,clock,m]
                require(len(days)==int(old['n']) and all(isclose(r*x,float(old[k]),rel_tol=1.e-12)
                        for x,k in [(LO,'share_lo'),(HI,'share_hi')]),'Same prior paired dates and values')
            proof[name+clock+m] = [(t,str(material[t]),str(cells[t])) for t in days]
            return len(days),r
        z = [one(m,'all') for m in CAL]
        out[name] = dict(pre=block(z[:25],a),post=block(z[25:],a),full=block(z,a))
        if name!='dw_shared':
            ok = [m for m,t in tenth.items() if t in keys]
            require(ok==list(CASES[:22 if name=='dw' else 13]),'Keep D10 gaps')
            out[name]['d10'] = block([one(m,'D10') for m in ok],a)
    require(all(proof['dw_sharedall'+m]==[(t,str(books['dw'][t]),c)
                for t,_,c in proof['smmall'+m]] for m in CAL),'Shared dates and denominator')
    return dict(required=a,inputs=canonical(proof),blocks=out)


def build(lab):
    x,y = (replay(lab.resolve(),e) for e in ('A','B'))
    require(x==y,'Dual market dates, sum and decimal mean cross-check')
    z = dict(id=950,sha256_lf=fingerprints(FILES),**x)
    return dict(z,hash=canonical(z))


def verify(z):
    a = target()
    require(z['id']==950 and z['required']==a and z['sha256_lf']==fingerprints(FILES)
            and len(bytes.fromhex(z['inputs']))==32 and set(z['blocks'])=={'dw','smm','dw_shared'}
            and z['hash']==canonical({k:v for k,v in z.items() if k!='hash'}),'Portable hashes')
    for key,blocks in z['blocks'].items():
        counts = (507,361) if key=='dw' else (504,346)
        totals = dict(pre=(25,counts[0]),post=(17,counts[1]),full=(42,sum(counts)))
        if key!='dw_shared':
            totals['d10'] = (22,22) if key=='dw' else (13,13)
        require(blocks.keys()==totals.keys(),'Registered windows')
        for k,r in blocks.items():
            lo,hi = r['low'],r['high']
            require((r['n'],r['days'])==totals[k] and sorted(lo)==lo and sorted(hi)==hi
                    and 0<lo[0] and all(abs(l*HI/LO-h)<2e-10 for l,h in zip(lo,hi,strict=True))
                    and len(lo)==3 and r['inside']+r['below']+r['above']==r['n']
                    and r['below']==r['n'] and r['inside']==r['above']==0 and hi[-1]<a,
                    'Observed disjoint intervals and aggregate supports')
            checks = [(r['required_g_Wh'][0],a*HI/hi[2]),(r['required_g_Wh'][1],a*LO/lo[0]),
                      (r['nearest_log'],log(a/hi[2])),(r['worst_log'],log(a/hi[0])),
                      (r['any_constant_log'],max(0.,log(lo[2]/hi[0])/2))]
            require(all(abs(x-y)<1e-8 for x,y in checks),'Share distances and dose units')
        for k in ('low','high'):
            require(blocks['full'][k][0]==min(blocks[i][k][0] for i in ('pre','post'))
                    and blocks['full'][k][2]==max(blocks[i][k][2] for i in ('pre','post')),
                    'Full range includes both segments')
    return {k:b['full']['inside'] for k,b in z['blocks'].items()}


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Dual replay before publication')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(read(PUBLIC)==result,'Exact private reproduction')
