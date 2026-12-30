"""#935. Fixed LFP materials anchor and retrospective gross-valuation checks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np

from . import dispatch_industry_archive as archive, dispatch_recipe_identity as original
from . import live_demand as prices, usage
from .record import ROOT, VERIFY, digest, fingerprints, read, require, rows, write_json

REG = ROOT/'references/lc_evidence_dispatch_formula_anchor_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_formula_anchor.py',
         prices.OUT, prices.DESIGN, archive.CORE, original.PUBLIC, Path(original.__file__),
         Path(prices.__file__), Path(archive.__file__), Path(usage.__file__), usage.CATALOG]
TRAIN = tuple(prices.PRE)
LATER = tuple(m for m in prices.CAL if m>='2024-08')
TARGETS = tuple(m for m in LATER if m!='2025-04')
CASES = ('2026-01','2025-10')
ALPHA = .15
EPS = 1.e-10
PRIOR = 'fb89db4b2eab3edbf2764a25a0131441fcc0dafde57923da02148c0df881b499'


def canonical(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def registration():
    p = read(REG)
    require(p['id']==935 and p['train']==['2020-01','2024-04'] and
            p['assessment']==['2024-08','2025-09'] and tuple(p['cases'])==CASES and
            p['old']==[ALPHA,.1,.6,.15] and p['epsilon']==1.5 and p['nu']==.8 and
            p['margin']==.01 and p['raw']==p['scaled']==1.e-8 and
            (len(TRAIN),len(LATER),len(TARGETS))==(52,14,13) and
            prices.CAL==archive.DATES and not set(prices.CAL).intersection(CASES),
            'Frozen registration and original full months')
    prices.verify(read(prices.OUT))
    return p


def benchmark(lab):
    home = lab/'结构续验_20261230'/'需求取舍'/'结构份额'
    path = home/'签收.json'
    require(home.resolve()==home and not home.is_relative_to(ROOT) and digest(path)==PRIOR,
            'Original private check')
    b = read(path)
    require(digest(home/'check.py')==b['script'] and digest(home/'登记.md')==b['plan']
            and digest(original.PUBLIC)==b['src926'],'Same private specification and #926 readings')
    return b['report']


def engineering(study):
    folder = study/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216/30_耗用与采购原件'
    require(digest(folder/'YN_2022.pdf')==read(usage.CATALOG)['files']['YN_2022']['sha256'],
            'Registered engineering disclosure')
    lo,hi = usage.ranges(usage.firm_rows()[0])['LFP']
    data = usage.decode('lfp')
    values = [row['lfp_used']/(row['lfp_output']+row['lfp_trials']) for row in data]
    require([r['year'] for r in data]==[2019,2020,2021] and 0<lo==min(values)<max(values)==hi<1.,
            'Only LFP consumption and qualified plus trial output')
    return lo,hi


def monthly(a):
    require(len(a)>0 and all(len(v)==2 and all(0<x<math.inf for x in v) for v in a),
            'Positive paired quotes')
    salt,lfp = map(fmean,zip(*a,strict=True))
    require(abs(salt/lfp-math.fsum(v[0] for v in a)/math.fsum(v[1] for v in a))<EPS,
            'Ratio of source means')
    return salt,salt/lfp


def quotes(study,edition,prior):
    from openpyxl import load_workbook
    require(edition in ('A','B'),'Archived editions')
    daily = prices.SRC['smm']
    path = study.parent.parent/'IC-DSGE'/'data'/daily['file']
    require(digest(path)==daily['sha256']==read(archive.CORE)['sources']['smm']['sha256']
            ==prior['workbook'],'Signed SMM vintage')
    variables,certificate = archive.load(study,edition)
    require(certificate['sha256']==prior['archive'] and list(variables['month'])==prices.CAL,
            'Same #821 quote calendar')
    calendar = rows(ROOT/prices.SRC['core'])
    with path.open('rb') as stream:
        book = load_workbook(stream,read_only=True,data_only=False)
        try:
            panel = prices.cells(book[daily['price_sheet']],3,
                          {1:'日期',2:'碳酸锂（99.5%电池级/国产,元/吨）',16:'磷酸铁锂（动力型,元/吨）'},
                          4,2139,1,[2,16],prices.CAL)
        finally:
            book.close()
    ratios = {}
    for m,row,price in zip(prices.CAL,calendar,variables['p'],strict=True):
        salt,ratio = monthly([v for _,v in panel[m]])
        require(row['month']==m and len(panel[m])==int(row['lc_spot_quote_days']) and
                abs(salt-price)<1.e-6 and abs(salt-float(row['lc_spot_cny_t']))<.0001 and
                ratio==prior['observed'][m]['salt_to_LFP_price'],'Dates, monthly salt price and LFP ratio')
        ratios[m] = ratio
    return ratios


def anchor(ratio,lo,hi):
    require(tuple(ratio)==tuple(prices.CAL) and all(0<r<math.inf for r in ratio.values()) and
            0<lo<hi<1,'Positive monthly observations on the unextended calendar')
    r = median(ratio[m] for m in TRAIN)
    share = r*((lo+hi)/2)
    require(0<lo*r<share<hi*r<1,'Strict room at both calibration limits')
    return dict(share=share,lower=lo,upper=hi,share_lower=r*lo,share_upper=r*hi,
                ratio={m:ratio[m] for m in TARGETS})


def inputs(lab,edition):
    registration()
    study = lab.parent.parent
    prior = benchmark(lab)
    lo,hi = engineering(study)
    require([lo,hi]==prior['coef'],'Same two pre-existing input limits')
    ratio = quotes(study,edition,prior)
    for m,r in ratio.items():
        require([lo*r,hi*r]==prior['observed'][m]['value'],'All monthly cost endpoints')
    return anchor(ratio,lo,hi),ratio,prior


def load(lab,edition):
    """Private #935 interface. lower/upper are salt tonnes per LFP tonne, ratio has 13 dates."""
    data,_,_ = inputs(Path(lab).resolve(),edition)
    if PUBLIC.exists():
        require(canonical(data)==read(PUBLIC)['inputs'],'Matching calibration and target price ratios')
    return data


def span(values):
    seq = list(map(float,values))
    require(seq and all(map(math.isfinite,seq)),'Finite distribution')
    return [min(seq),float(median(seq)),max(seq)]


def costs(ratios,lo,hi):
    """Keep every monthly cost interval, including nonpositive value-added cases."""
    a = np.asarray(ratios,float)
    require(a.ndim==1 and len(a)>0 and np.isfinite(a).all() and a.min()>0 and 0<lo<hi,
            'Positive price ratios and separate engineering limits')
    sides = []
    for dose in (lo,(lo+hi)/2,hi):
        v = dose*a
        sides.append(dict(gross=span(v),room=span(1.-v),no_room=int((v>=1).sum()),
                          not_covering_old_labor=int((v+.60>=1).sum())))
    return dict(months=len(a),low=sides[0],mid=sides[1],high=sides[2],
                equal_shadow=int(((a*lo<=.25)&(.25<=a*hi)).sum()))


def addresses(panel):
    """Use each month's own first-layer addresses, falling back to the prior second only."""
    blocks,second = {},{}
    pairs = panel['month'].tolist()
    require(len(pairs)==20 and tuple(m for m,_ in pairs)==original.book.DAYS and
            panel['offset'][0]==0 and panel['offset'][-1]==len(panel['x'])==13824,
            'Signed #926 order and endpoints')
    for (m,n),a,b in zip(pairs,panel['offset'][:-1],panel['offset'][1:],strict=True):
        x = panel['x'][a:b]
        require(x.shape==(b-a,2,7) and b>a and (b-a)%8==0 and
                np.array_equal(x[::8,0].repeat(8,axis=0),x[:,0]),'Eight repeated first-month rows')
        blocks[m] = (x[::8,0],m,'first')
        second[n] = (x[:,1],m,'second')
    result = {m:blocks.get(m,second.get(m)) for m in TARGETS}
    require(all(result.values()) and [m for m,(_,_,k) in result.items() if k=='second']==['2025-03']
            and result['2025-03'][1]=='2025-02','No excluded April or fabricated history')
    return result


def valuation(x,lo,hi,share):
    """Reference valuations at unchanged quantities. No receipts or budgets are altered."""
    f,L,P,pi = x[:,:4].T
    require(np.isfinite(x).all() and min(f.min(),L.min(),P.min())>0 and
            np.all(pi>=P) and 0<lo<hi and 0<share<1,'Positive uses and nonnegative marginal service')
    total = f+L
    theta = f/total
    wedge = pi/P
    R = pi*f/ALPHA
    v = P*total/R
    pooled = pi*total/R
    neutral = theta*lo
    lower = neutral*wedge
    upper = theta*hi*wedge
    require(max(float(np.max(abs(v-ALPHA/(theta*wedge)))),
                float(np.max(abs(pooled-ALPHA/theta))))<EPS,'Reprice both channels once')
    def distance(q):
        return np.maximum(np.maximum(lo-q,q-hi),0.)
    # The reference amount pi*total/share is a normalization only.
    reference = P*total/(pi*total/share)
    miss = distance(v)
    return dict(n=len(x),theta=span(theta),wedge=span(wedge),old_spot=span(v),pooled=span(pooled),
                min_s=float(lower.min()),min_s_relaxed=float(neutral.min()),
                relaxed=int((neutral<=ALPHA+EPS).sum()),
                compatible=int(((lower<=ALPHA+EPS)&(upper>=ALPHA-EPS)).sum()),
                old_gap=span(miss),reference_gap=span(distance(reference)),
                closer=int((distance(reference)<miss).sum()),
                reference_support=int((distance(reference)<=EPS).sum()))


def compare(lab,edition,prior,data):
    panel = original.load(lab,edition)
    p = read(original.PUBLIC)['parameters']
    require([p['s'],p['n'],p['phi'],p['epsilon']]==[.15,.6,.15,1.5] and
            (next(original.book.load(lab,edition))[1]['alpha_c']==.1).all(),'Signed D coefficients')
    rows_ = {}
    for m,(x,day,phase) in addresses(panel).items():
        f,L,P,pi = x[:,:4].T
        require(np.max(abs(pi-P-p['k']*np.maximum(f-p['star'],0.)))<EPS,
                'Same conditional marginal quote')
        ratio = data['ratio'][m]
        z = valuation(x,ratio*data['lower'],ratio*data['upper'],data['share'])
        prev = prior['panel'][m]
        require((prev['n'],prev['window'],prev['phase'])==(len(x),day,phase) and
                np.allclose([z['theta'],z['wedge'],z['old_spot']],
                            [prev['theta'],prev['wedge'],prev['model_valued_salt']],rtol=0,atol=EPS)
                and abs(z['min_s']-prev['min_implied_s'])<EPS
                and abs(z['min_s_relaxed']-prev['min_implied_s_no_urgency'])<EPS
                and (z['compatible']>0)==prev['any_D_wedge']
                and (z['relaxed']>0)==prev['any_zero_urgency'],'Archived monthly address diagnostics')
        rows_[m] = z
    require(list(rows_)==list(prior['panel']) and sum(y['n'] for y in rows_.values())==1280,
            'Same thirteen matched targets and natural support')
    # Report extrema and range of monthly medians; never give March extra month weight.
    return dict(addresses=sum(y['n'] for y in rows_.values()),months=len(rows_),fallback=1,
                **{k:sum(y[k] for y in rows_.values()) for k in
                   ('compatible','relaxed','closer','reference_support')},
                **{k:min(y[k] for y in rows_.values()) for k in ('min_s','min_s_relaxed')},
                **{k:dict(extrema=[min(y[k][0] for y in rows_.values()),max(y[k][2] for y in rows_.values())],
                          month_medians=span(y[k][1] for y in rows_.values()))
                   for k in ('theta','old_spot','pooled','old_gap','reference_gap')})


def replay(lab,edition):
    data,ratios,prior = inputs(lab,edition)
    def group(days):
        return costs([ratios[m] for m in days],data['lower'],data['upper'])
    periods = dict(training=group(TRAIN),gap=group(prices.CAL[52:55]),
                   assessment=group(LATER),matched=group(TARGETS))
    r = dict(id=935,sha256_lf=fingerprints(FILES),prior=PRIOR,inputs=canonical(data),
             anchor={k:v for k,v in data.items() if k!='ratio'},periods=periods,
             original=compare(lab,edition,prior,data),unavailable=list(CASES))
    return r


def build(lab):
    a,b = [replay(lab.resolve(),ed) for ed in 'AB']
    require(a==b,'Identical #367 and #926 in two signed archive reads')
    return dict(a,hash=canonical(a))


def verify(body):
    registration()
    original.verify(read(original.PUBLIC))
    require(body['id']==935 and body['sha256_lf']==fingerprints(FILES) and body['prior']==PRIOR and
            len(bytes.fromhex(body['inputs']))==32 and body['unavailable']==list(CASES) and
            canonical({k:v for k,v in body.items() if k!='hash'})==body['hash'],'Portable receipt')
    a,p,d = body['anchor'],body['periods'],body['original']
    lo,hi = usage.ranges(usage.firm_rows()[0])['LFP']
    require((lo,hi)==(a['lower'],a['upper']) and 0<a['share_lower']<a['share']<a['share_upper']<1
            and abs(a['share']-(a['share_lower']+a['share_upper'])/2)<EPS and
            abs(a['share_lower']/lo-a['share_upper']/hi)<EPS,'Registered midpoint and room')
    for tag,n in [('training',52),('gap',3),('assessment',14),('matched',13)]:
        g = p[tag]
        require(g['months']==n and 0<=g['equal_shadow']<=n,'Separate monthly groups')
        for field in ('low','mid','high'):
            r = g[field]
            require(0<=r['no_room']<=r['not_covering_old_labor']<=n and
                    0<r['gross'][0]<=r['gross'][1]<=r['gross'][2] and
                    all(abs(y+x-1)<EPS for x,y in zip(r['gross'],r['room'][::-1],strict=True)),
                    'Preserved monthly material and remaining shares')
    require(all(abs(p['training'][key]['gross'][1]-a[name])<EPS for key,name in
                [('low','share_lower'),('mid','share'),('high','share_upper')]) and
            d['addresses']==1280 and d['months']==13 and d['fallback']==1 and
            d['compatible']==d['relaxed']==0 and d['min_s']>=d['min_s_relaxed']>ALPHA
            and d['theta']['extrema'][0]>0 and d['theta']['extrema'][1]<1
            and 0<=d['reference_support']<=d['closer']<=d['addresses'],'Signed D comparison')
    return a


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Private archives required to publish')
    result = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Archived repeat')

