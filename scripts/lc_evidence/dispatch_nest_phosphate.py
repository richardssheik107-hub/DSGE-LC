"""#948. Conditional gross-room accounting with matched dry feed coefficients."""
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from statistics import fmean, median
from xml.etree import ElementTree
from zipfile import ZipFile

from . import dispatch_formula_quotes as quotes
from . import dispatch_nest_conversion as conversion
from .record import ROOT, VERIFY, digest, fingerprints, mapped, months, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_nest_phosphate_20261230.json'
PUBLIC = VERIFY/REG.name
anchor = quotes.anchor
canonical = anchor.canonical
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_nest_phosphate.py',
         quotes.REG, quotes.PUBLIC, conversion.REG, conversion.PUBLIC, anchor.PUBLIC,
         anchor.archive.CORE, anchor.usage.CATALOG, anchor.prices.DESIGN,
         *(Path(m.__file__) for m in (quotes,conversion,anchor,anchor.archive,anchor.usage))]
KEYS = ('SMM','DW','DW_BC','News_Wind','News_Antaike')
YEARS = ('2019','2020','2021')
GROUPS = dict(train=anchor.TRAIN,full=anchor.prices.CAL,later=anchor.TARGETS)
MANIFEST = '7e358b90eb2ffe61b927151a1f278c7d50ecd69ea565935838ed61d72f17638c'


def intersection(values, cpi):
    """Outer interval for a common additive component, allowing monthly mixing."""
    require(values and set(cpi)==set(values),'No missing or additional CPI months')
    bounds = []
    for m,levels in values.items():
        z = cpi[m]
        require(isfinite(z) and z>0 and len(levels)==3 and all(map(isfinite,levels)),
                'Positive monthly deflator and all paired recipes')
        bounds.append((min(levels)/z,max(levels)/z))
    left = max(a for a,_ in bounds)
    right = min(b for _,b in bounds)
    return dict(max_lower=round(left,2),min_upper=round(right,2),empty=left>right)


def account(prices, doses):
    require(len(prices)==3 and all(isfinite(p) and p>0 for p in prices)
            and tuple(doses)==YEARS and all(len(d)==2 and all(0<x<1 for x in d)
                                            for d in doses.values()),'Triplet and paired annual doses')
    y,p,b = prices
    r = [y-a*p for a,h in doses.values()]
    n = [v-h*b for v,(a,h) in zip(r,doses.values(),strict=True)]
    return r,n


def aligned(original, available, allowed):
    """All original quote days, no substitution by other days in the same month."""
    return [m for m in allowed if (days:={d for d in original if d[:7]==m}) and days<=available]


def pattern(block):
    keys = sorted(block)
    pairs = [(t,u) for t,u in zip(keys,keys[1:]) if len(months(t,u))==2]
    opposite = flat = 0
    for t,u in pairs:
        change = block[u]['fp']-block[t]['fp']
        flat += abs(change)<1.e-8
        opposite += abs(change)>=1.e-8 and all(change*(block[u]['gross'][y]-block[t]['gross'][y])
                                                 < -1.e-8 for y in YEARS)
    return dict(adjacent=len(pairs),opposite=opposite,flat=flat)


def signed_prior(lab,spec):
    folder = lab/'结构续验_20261230/配方试验/非锂材料'
    receipt = folder/'SHA256SUMS'
    require(digest(receipt)==spec['private_manifest']==MANIFEST,'Prior private evidence')
    entries = receipt.read_text(encoding='utf8').splitlines()
    require(len(entries)==9 and all(digest(folder/x[66:])==x[:64] for x in entries),
            'Read-only signed prior files')
    panel,stamp = read(folder/'panel.json'),read(folder/'receipt.json')
    require(stamp['A']==stamp['B'] and canonical(panel)==stamp['A']['inputs']==spec['private_inputs'],
            'Original paired-day data')
    return panel,stamp['A'],read(folder/'quality.json'),read(folder/'线索.json')


def corroboration(study,quality,cues,reg):
    # The cue scan is a text-layer inventory only. Recheck originals without redistributing text.
    root = study/'产业研报'
    files = mapped(rows(root/'产业研报本地索引_20261227.csv',reg['reports_index_sha256']),'编号')
    official = study/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/30_耗用与采购原件'
    for k,v in cues.items():
        p = root/files[k]['本地相对路径'] if k.startswith('F') else official/(k+'.pdf')
        require(digest(p)==v['sha'],'Local report or issuer receipt')
    steel = study/'钢联补充_20261225'
    manifest = steel/'文件清单.sha256'
    info = quality['steel']
    require(digest(manifest)==info['manifest'] and digest(next(steel.glob('*.xlsx')))==info['table'],
            'Steel compilation')
    articles = [s for s in manifest.read_text(encoding='utf-8-sig').splitlines()
                if s[66:].startswith('原始资料/a_') and s.endswith('.html')]
    require(len(articles)==info['articles']==info['with_body'] and
            all(digest(steel/s[66:])==s[:64] for s in articles),'Signed steel article bodies')
    text = quality['text']
    dry = text['explicit_anhydrous_by_report']
    require(all(files[k]['索引日期']==v['report'] for k,v in dry.items()),'Publication, not pricing day')
    deltas = [r['reported_minus_dw'] for r in text['distinct_dates'].values()]
    return dict(reports=sum(k.startswith('F') for k in cues),issuers=sum(not k.startswith('F') for k in cues),
                text_pages=sum(c['pages'] for c in cues.values()),hits=sum(bool(c['hits']) for c in cues.values()),
                steel_articles=len(articles),steel_cues=len(info['seen']),dry_reports=len(dry),
                dry_publication_months=len({v['report'][:7] for v in dry.values()}),
                printed_checks=len(deltas),same_phosphate=sum(d[2]==0 for d in deltas),
                same_triplet=sum(not any(d) for d in deltas),source_hash=canonical([v['sha'] for v in cues.values()]))


def recipes(study):
    f = study/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/30_耗用与采购原件/YN_2022.pdf'
    lo,hi = anchor.engineering(study)
    t = quotes.report_page(f,111)
    require('无水磷酸铁耗用数①120,490.3529,975.5212,505.45' in t
            and '97.19%96.41%97.47%标准生产耗用比⑤95.60%' in t
            and t.count('磷酸铁锂产量②123,064.6831,025.5412,830.26')==2
            and t.count('试运行阶段当期对外销售数量③909.1064.58-')==2
            and '碳酸锂（磷酸铁锂产品使用）耗用数①30,751.637,541.473,143.58' in t,
            'Public engineering disclosure p111 common denominator')
    out = {}
    for v,x,pct in zip(anchor.usage.decode('lfp'),[12505.45,29975.52,120490.35],
                       [97.47,96.41,97.19],strict=True):
        den = v['lfp_output']+v['lfp_trials']
        a,b = v['lfp_used']/den,x/den
        require(lo<=a<=hi and round(100*b,2)==pct,'Reported usage and rounding')
        out[str(v['year'])] = [a,b]
    return out


def precursor(study):
    from openpyxl import load_workbook
    src = read(anchor.prices.DESIGN)['sources']['dw']
    f = study.parents[1]/'IC-DSGE'/'data'/src['file']
    require(digest(f)==src['sha256'],'#367 Dongwu vintage')
    with ZipFile(f) as z:
        root = ElementTree.fromstring(z.read('xl/drawings/drawing1.xml'))
        text = [''.join(c.text or '' for c in p.iter() if c.tag.endswith('}t'))
                for p in root.iter() if p.tag.endswith('}p')]
    with f.open('rb') as stream:
        wb = load_workbook(stream,read_only=True,data_only=False,keep_links=False)
        try:
            prior = list(wb['前驱体'].iter_rows(max_row=1076,max_col=4,values_only=True))
            require(prior[0][3]=='磷酸铁(百川)' and wb['锂']['B3'].value=='百川电池碳酸锂'
                    and [(i,v[0]) for i,v in enumerate(prior[1:],2) if v[3]]==[(501,'=A500+3')]
                    and prior[779][0]==prior[780][0],'Exclude orphan and duplicate blank dates')
            g = quotes.grid(wb,'前驱体',1077,0,[3])
            bc = quotes.grid(wb,'锂',4,0,[1])
        finally:
            wb.close()
    require(len(g)==1249 and list(g)==sorted(g) and min(g)=='2021-05-24' and max(g)=='2026-06-12'
            and all(i==j and v for j,(i,v) in enumerate(g.values(),1077))
            and any(t.startswith(f'磷酸铁：{g[max(g)][1]} 万/吨') for t in text),
            'Iron phosphate dates and final worksheet-to-unit correspondence')
    return g,bc


def recover(study,reg):
    data = quotes.books(study,reg)
    g,bc = precursor(study)
    daily = {k:{} for k in KEYS}
    for d,(_,fp) in g.items():
        def add(k,y,p):
            if y and p:
                daily[k][d] = list(map(float,[y,p,fp*10000]))
        if d in data['smm']:
            _,y,_,_,p = data['smm'][d]
            add('SMM',y,p)
        y = 10000*data['dw'][d][1]
        add('DW',y,10000*data['salt'][d][1])
        if d in bc and bc[d][1]:
            add('DW_BC',y,10000*bc[d][1])
        if d in data['news']:
            y,w,a = data['news'][d]
            if y:
                add('News_Wind',10000*y,w)
                if a:
                    add('News_Antaike',10000*y,10000*a)
    return daily,{d for d,v in data['smm'].items() if v[1] and v[4]}


def measures(raw,days,doses,old):
    prices = [fmean(raw[d][i] for d in days) for i in range(3)]
    r,n = account(prices,doses)
    require(old['days']==len(days) and prices==[old[k] for k in ('lfp','lc','fp')]
            and r==list(old['gross'].values()) and n==list(old['net_if_dry'].values()),
            'Same prices and gross and conditional room')
    return min(r)>0,min(n)>0


def channels(daily,dates,prior,doses):
    table = {}
    for key,raw in daily.items():
        daily_checks = [account(x,doses) for x in raw.values()]
        sums = dict(days=len(raw),gross_nonpositive=sum(min(r)<=0 for r,n in daily_checks),
                    net_nonpositive=sum(min(n)<=0 for r,n in daily_checks),
                    net_all_nonpositive=sum(max(n)<=0 for r,n in daily_checks),
                    months=0,training=0,complete_exchange=0,positive=0)
        for m in sorted({d[:7] for d in raw}):
            days = sorted(d for d in raw if d[:7]==m)
            ref = prior[m]['series'][key]
            sums['months'] += 1
            sums['training'] += m in anchor.TRAIN
            sums['positive'] += all(measures(raw,days,doses,ref['all']))
            cal = [d for d in dates if d[:7]==m] if '2023-08'<=m<='2026-05' else []
            if cal and set(cal)<=raw.keys():
                measures(raw,cal,doses,ref['sessions'])
                sums['complete_exchange'] += 1
        table[key] = sums
    return table


def replay(lab,edition,spec):
    study = lab.parents[1]
    reg = quotes.registration()
    old,stamp,quality,cues = signed_prior(lab,spec)
    extra = corroboration(study,quality,cues,reg)
    doses = recipes(study)
    daily,original = recover(study,reg)
    require(daily==old['daily'] and doses==old['annual_coeff'],'Every channel and common-denominator dose')
    dates,_,_ = quotes.strip._sources(study,edition)
    core,_,targets,stamps = quotes.forecasts._market_rows(study,edition)
    require(canonical(dates)==stamp['calendar'] and stamps==stamp['market'],'Pricing dates and archives')
    prior = old['monthly']
    coverage = channels(daily,dates,prior,doses)
    pilots = {}
    for tag,mm in [('pilots',quotes.CASES),('february',spec['chronology']['extra_february'])]:
        agg = dict(months=len(mm),days=0,d10_positive=0,monthly_positive=0)
        for m in mm:
            cal = [d for d in dates if d[:7]==m]
            raw = daily['DW']
            require(set(cal)<=raw.keys() and len(cal)>=10,'Complete secondary calendar')
            if tag=='pilots':
                require(cal[9]==targets[m]['price_day']==core[m]['day'] and
                        abs(float(core[m]['spot'])-raw[cal[9]][1])<1.e-6,'Unchanged #942 D10')
            rec = prior[m]['series']['DW']
            agg['days'] += len(cal)
            agg['monthly_positive'] += all(measures(raw,cal,doses,rec['sessions']))
            agg['d10_positive'] += all(measures(raw,[cal[9]],doses,rec['d10']))
        pilots[tag] = agg
    p,y,_,sha = conversion.series(lab,edition)
    archive,proof = anchor.archive.load(study,edition)
    require(sha==read(conversion.PUBLIC)['source']==canonical(proof['sha256']),
            'Same #945 calendar and original CPI')
    original_months = list(archive['month'])
    cpi = dict(zip(original_months,map(float,archive['cpi']),strict=True))
    full = aligned(original,set(daily['SMM']),original_months)
    require(full==[m for m,v in prior.items() if v['series'].get('SMM',{}).get('same_full_month')],
            'Retain every original SMM quote on every admitted month')
    groups = {}
    for key,window in GROUPS.items():
        block = {m:prior[m]['series']['SMM']['all'] for m in full if m in window}
        prior_check = quality['checks'][key]
        vals = {m:list(v['net_if_dry'].values()) for m,v in block.items()}
        for m,v in block.items():
            i = original_months.index(m)
            require(abs(v['lc']/cpi[m]-p[i])<1.e-6 and abs(v['lfp']/cpi[m]-y[i])<1.e-6,
                    'Deflated product and salt levels equal #945')
            _,net = account([float(y[i]),float(p[i]),v['fp']/cpi[m]],doses)
            require(all(abs(a/cpi[m]-b)<1.e-6 for a,b in zip(vals[m],net,strict=True)),
                    'Divide all three prices by the same deflator')
        nom = intersection(vals,{m:1. for m in vals})
        real = intersection(vals,{m:cpi[m] for m in vals})
        signs = pattern(block)
        ratios = [round(median(100*b*v['fp']/v['gross'][yr] for v in block.values()),3)
                  for yr,(_,b) in doses.items()]
        require(signs==dict(adjacent=prior_check['adjacent'],opposite=len(prior_check['opposite_all']),
                            flat=len(prior_check['unchanged_fp'])) and
                ratios==prior_check['fp_as_pct_of_gross'] and
                [nom['max_lower'],nom['min_upper']]==[round(x,2) for x in prior_check['nonlithium_bound']],
                'Nominal cross-check before deflation')
        groups[key]=dict(months=len(block),**signs,nominal=nom,real=real,median_pct=ratios)
    return dict(source=sha,prior=canonical(old),paired=canonical(doses),coverage=coverage,
                auxiliary=pilots,groups=groups,corroboration=extra)


def build(lab):
    root = Path(lab).resolve()
    require(not root.is_relative_to(ROOT),'Private archive only')
    a,b = [replay(root,e,read(REG)) for e in 'AB']
    require(a==b,'Two archive replays and shared quotes')
    body = dict(id=948,sha256_lf=fingerprints(FILES),**a)
    return dict(body,hash=canonical(body))


def verify(result):
    spec = read(REG)
    conversion.verify(read(conversion.PUBLIC))
    quotes.verify(read(quotes.PUBLIC))
    require(result['id']==spec['id']==948 and spec['private_manifest']==MANIFEST
            and result['prior']==spec['private_inputs'] and result['source']==read(conversion.PUBLIC)['source']
            and tuple(spec['chronology']['pilots'])==quotes.CASES
            and result['sha256_lf']==fingerprints(FILES)
            and result['hash']==canonical({k:v for k,v in result.items() if k!='hash'}),
            'Published evidence and registration')
    counts = [(1062,54,25,6,6),(1249,62,33,6,6),(1249,62,33,9,7),
              (1130,57,28,0,0),(405,57,0,0,0)]
    for k,(d,n,complete,any_bad,all_bad) in zip(KEYS,counts,strict=True):
        require(result['coverage'][k]==dict(days=d,months=n,training=36,complete_exchange=complete,
                gross_nonpositive=0,net_nonpositive=any_bad,net_all_nonpositive=all_bad,
                positive=n),'Separate quote clocks and signs')
    for k,d in [('pilots',37),('february',32)]:
        require(result['auxiliary'][k]==dict(months=2,days=d,d10_positive=2,monthly_positive=2),
                'Unchanged timing, auxiliary only')
    for key,n,changes,opp,flat in [('train',35,34,12,2),('full',51,49,12,7),('later',12,9,0,4)]:
        rec = result['groups'][key]
        require((rec['months'],rec['adjacent'],rec['opposite'],rec['flat'])==(n,changes,opp,flat)
                and len(rec['median_pct'])==3 and all(0<x<100 for x in rec['median_pct']),
                'No gap links and retain all recipes')
        for kind in ('nominal','real'):
            r = rec[kind]
            require(0<r['min_upper']<r['max_lower'] and r['empty'],'Strict separation of rounded bounds')
    o = result['corroboration']
    require([o[k] for k in ('reports','issuers','text_pages','hits','steel_articles','steel_cues',
            'dry_reports','dry_publication_months','printed_checks','same_phosphate','same_triplet')]
            ==[432,9,13628,95,182,2,36,7,3,2,0] and
            all(len(bytes.fromhex(x))==32 for x in (result['paired'],o['source_hash'])),
            'Signed supplementary inspection')
    return {k:v['real']['empty'] for k,v in result['groups'].items()}


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Cannot publish without dual private replay')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Dual archive equality')
