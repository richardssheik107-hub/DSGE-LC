"""Compare LC production growth vintages with forecasts and outcomes in physical units."""
import argparse
from pathlib import Path
import re

import numpy as np

from . import outlook_endpoints as edge
from .record import (HERE, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, months, private_directory, read, require, rows, write_json)

SPEC = HERE/'outlook_levels_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_outlook_levels_20261220.json'
FILES = [*edge.FILES,edge.OUT,SPEC,Path(__file__).resolve()]
prior = edge.prior
PERIOD = months(*PLAN['support'])
WEIGHTED = ('real',*edge.LABELS)
RAW = ('post_full','post_2','post_4')
COLUMNS = ('published','expected','gap','first','forecast','quantity_gap','base_actual','base_forecast','base_gap')
GAPS = ('gap','quantity_gap','base_gap')


def quantity(prefix,allow_missing=False):
    """Only a quantity immediately before the targeted growth phrase."""
    match = re.search(r'(\d+(?:,\d{3})*(?:\.\d+)?)(万吨|吨)?，(?:较\d+月)?$',prefix)
    require(match and (match[2] or allow_missing),'Quantity without a unit')
    unit = match[2]
    scale = 10000 if unit=='万吨' else 1
    v = float(match[1].replace(',',''))*scale
    h = scale*.5*10.**(-len(match[1].partition('.')[2]))
    require(v>h,'Nonpositive quantity')
    return v,h,unit


def parse(path,r):
    from bs4 import BeautifulSoup
    require(digest(path)==r['sha256'],'Outlook document')
    soup = BeautifulSoup(path.read_bytes(),'lxml',from_encoding='utf8')
    pts = [p.get_text(strip=True) for p in soup.find_all('p')]
    ix = pts.index('碳酸锂')
    text = ' '.join(pts[ix+1:pts.index('氢氧化锂',ix)])
    require(r['reported'] in soup.get_text(' ',strip=True),'Publication clock')
    month = r['month']
    b = quantity(text[:prior.PATT.search(text).start()])
    rates,j = prior.rate(text,-2 if month=='2024-02' else -1)
    prior.assert_forecast(text,j,month)
    for x,k in zip(rates,['low','high','forecast_half_pp'],strict=True):
        close(x,float(r[k]),1e-12)
    f = quantity(text[:j],month==PLAN['omitted_unit'])
    require((f[2] is None)==(month==PLAN['omitted_unit']),'Unit flag')
    return b,f


def overlaps(base,actual,pct,half):
    lag,h = base[:2]
    end,g = actual[:2]
    require(lag>h>=0 and end>g>=0 and pct-half>-100 and half>=0,'Rounding domain')
    return bool((end-g)/(lag+h)<=1+(pct+half)/100 and (end+g)/(lag-h)>=1+(pct-half)/100)


def changes(b,a,f,printed,projected):
    require(b>0 and min(a[0]-a[1],f[0]-f[1])>0,'Levels')
    def logs(rate):
        value,width = rate
        require(value-width>-100 and width>=0,'Reported growth')
        return np.log1p(np.array([value,value-width,value+width])/100)
    y,lo,hi = logs(printed)
    p,u,v = logs(projected)
    q = np.log(a[0]/b)
    g = np.log(f[0]/b)
    diff = np.log(a[0]/f[0])
    low = np.log((a[0]-a[1])/(f[0]+f[1]))
    high = np.log((a[0]+a[1])/(f[0]-f[1]))
    z = (y-q)-(p-g)
    close(y-p,diff+z,1e-12)
    values = [y,p,y-p,q,g,diff,y-q,p-g,z]
    r = dict(zip(COLUMNS,map(float,values),strict=True))
    for k,l,h in zip(GAPS,[lo-v,low,lo-v-high],[hi-u,high,hi-u-low],strict=True):
        require(l-1e-12<=r[k]<=h+1e-12,'Growth bounds')
        r[k+'_lo'],r[k+'_hi'] = float(l),float(h)
    return r


def inputs(base,folder):
    def private(sub,name,ref):
        return rows(folder/sub/name,read(ref)['local_sha256'][name])
    history = private('核算','clock.csv',prior.OUT)
    legs = mapped(private('双端归属','legs.csv',edge.OUT),'month')
    returns = private('不重叠取价','returns.csv',edge.clock.OUT)
    quotes = {h:mapped([t for t in returns if t['h']==h],'month') for h in ('0','2','4')}
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    k = '产量版本.csv'
    first = rows(home/'第一阶段交付_20261217'/k,read(prior.PHASE1)['local_sha256'][k])
    require([r['month'] for r in history]==[r['month'] for r in first]==prior.DATES and
            [r['month'] for r in first if r['first_t'] and r['month'] in prior.ACTIVE]==PERIOD,
            'All comparable months')
    articles = []
    for i,r in enumerate(history[:len(PERIOD)+1]):
        src = (home/'来源原件'/(first[i-1]['source_key']+'.html') if i else folder/'原件/SMM2210.html')
        articles.append(parse(src,r))
    levels,register = [],[]
    for i,m in enumerate(PERIOD):
        r = history[i]
        b,f = articles[i]
        a = articles[i+1][0]
        outcome = first[i]
        require(r['split']=='True' and m==r['month'] and r['low']==r['high'] and
                r['actual_sha256']==history[i+1]['sha256']==outcome['source_sha256'] and
                r['release']==history[i+1]['reported']==outcome['published_at'],'Same vintage')
        close(a[0],float(outcome['first_t']))
        close(a[1],float(outcome['level_half_t']))
        y = float(r['actual_pct']),float(r['half_pp'])
        p = float(r['low']),float(r['forecast_half_pp'])
        close(y[0],float(outcome['first_mom_pct']))
        ambiguous = m==PLAN['omitted_unit']
        inconsistent = m==PLAN['contradictory_unit']
        require(overlaps(b,f,*p)!=inconsistent,'Forecast base check '+m)
        register.append(dict(month=m,status='conflict' if inconsistent else 'missing' if ambiguous else 'clear',
                             report=r['reported'],release=r['release'],forecast_sha256=r['sha256'],
                             actual_sha256=r['actual_sha256'],forecast_unit=f[2],forecast_raw_scaled=f[0]))
        if inconsistent:
            continue
        compatible = overlaps(b,a,*y)
        later = None
        if i:
            require(compatible==(outcome['implied_base_conflict']=='False'),'Earlier base')
            later = overlaps((float(first[i-1]['later_t']),.5),a,*y)
        row = dict(month=m,omitted=ambiguous,compatible=compatible,later_fits=later,
                   tonne_only=max(b[1],a[1],f[1])==.5 and not ambiguous,
                   lag=b[0],lag_half=b[1],actual_t=a[0],actual_half=a[1],
                   projected_t=f[0],forecast_half=f[1],printed_pct=y[0],projected_pct=p[0],
                   implied_lag_actual=a[0]/(1+y[0]/100),implied_lag_forecast=f[0]/(1+p[0]/100),
                   real=float(r['real']),**changes(b[0],a,f,y,p))
        row.update({k:float(legs[m][k]) for k in edge.LABELS})
        close(sum(row[k] for k in edge.LABELS),row['real'],1e-10)
        for field,h in zip(RAW,('0','2','4'),strict=True):
            row[field] = float(quotes[h][m]['post']) if h=='0' or m in quotes['4'] else None
        levels.append(row)
    full = []
    for r in history[:len(prior.ACTIVE)]:
        m = r['month']
        y = np.log1p(float(r['actual_pct'])/100)
        p = np.log1p((float(r['low'])+float(r['high']))/200)
        full.append(dict(month=m,real=float(r['real']),post=float(legs[m]['post']),
                         post_full=float(quotes['0'][m]['post']) if r['split']=='True' else None,
                         published=y,gap=y-p))
    return levels,register,full


def coverage(pool,panel,key):
    """Additive within and between terms on one pooled scale. Leave missing levels missing."""
    match = mapped(panel,'month')
    use = np.array([r['month'] in match for r in pool])
    require(len(panel)==use.sum() and 1<use.sum()<len(use)-1,'Subset')
    def center(a):
        return a-a.mean()
    def column(name):
        return np.array([r[name] for r in pool])
    x,g = column(key),column('gap')
    scale = np.linalg.norm(center(column('real') if key=='post' else x))*np.linalg.norm(center(column('published')))
    require(scale>0,'Common scale')
    members = [match[r['month']] for r in pool if r['month'] in match]
    for i,m in zip(np.flatnonzero(use),members,strict=True):
        close(x[i],m[key],1e-12)
        close(g[i],m['gap'],1e-12)
    def inner(u,v):
        return float(center(u)@center(v)/scale)
    between = (x[use].mean()-x[~use].mean())*(g[use].mean()-g[~use].mean())*use.sum()*(~use).sum()/len(use)
    return dict(n=len(pool),retained=len(panel),pooled=inner(x,g),inside=inner(x[use],g[use]),
                outside=inner(x[~use],g[~use]),between=float(between/scale),
                quantity=inner(x[use],np.array([m['quantity_gap'] for m in members])),
                base=inner(x[use],np.array([m['base_gap'] for m in members])))


def compute(items,key,bounds=True):
    def col(k):
        return np.array([r[k] for r in items],float)
    def center(z):
        return z-z.mean(axis=0)
    x = center(col(key))
    y = center(col('published'))
    scale = np.linalg.norm(center(col('real')) if key in WEIGHTED else x)*np.linalg.norm(y)
    require(scale>0 and len(items)>2,'Price or quantity variation')
    mat = center(np.column_stack([col(k) for k in COLUMNS]))
    scores = dict(zip(COLUMNS,map(float,x@mat/scale),strict=True))
    if not bounds:
        return scores
    ranges = {k:prior.linear_range(x/scale,col(k+'_lo'),col(k+'_hi')) for k in GAPS}
    def corr(k):
        z = center(col(k))
        return float((x@z)/(np.linalg.norm(x)*np.linalg.norm(z)))
    return dict(n=len(items),scores=scores,ranges=ranges,
                correlations={k:corr(k) for k in ('published','first','gap','quantity_gap')})


def summaries(panel):
    result = {}
    for k in (*WEIGHTED,*RAW):
        sample = [r for r in panel if r[k] is not None]
        stat = compute(sample,k)
        omit = [compute(sample[:i]+sample[i+1:],k,False) for i in range(len(sample))]
        stat['leave'] = {t:[min(s[t] for s in omit),max(s[t] for s in omit)] for t in GAPS}
        result[k] = stat
    return result


def validate(v):
    check_hashes(v,FILES)
    earlier = edge.validate(read(edge.OUT))
    require(list(v['studies'])==list(PLAN['panels']) and len(v['incompatible'])==2 and
            set(v['incompatible']).issubset(PERIOD) and 0<=v['later_fits']<=len(v['incompatible']),
            'Panels and lag compatibility')
    sizes = {'clear':19,'conditional':20,'compatible':18}
    for name,study in v['studies'].items():
        n = study['real']['n']
        require(list(study)==[*WEIGHTED,*RAW] and n==sizes.get(name,n) and 4<n<=20 and
                study['post_2']['n']==study['post_4']['n'],'Matched windows')
        for key,g in study.items():
            a = g['scores']
            require((g['n']==n if key not in RAW[1:] else 3<g['n']<=n) and list(a)==list(COLUMNS)
                    and all(-1<=r<=1 for r in g['correlations'].values()),'Support and scores')
            close(a['published'],a['expected']+a['gap'],1e-11)
            close(a['first'],a['forecast']+a['quantity_gap'],1e-11)
            close(a['published'],a['first']+a['base_actual'],1e-11)
            close(a['expected'],a['forecast']+a['base_forecast'],1e-11)
            close(a['gap'],a['quantity_gap']+a['base_gap'],1e-11)
            if key=='real' or key in RAW:
                close(a['published'],g['correlations']['published'],1e-11)
            for k in GAPS:
                low,high = g['ranges'][k]
                require(low-1e-11<=a[k]<=high+1e-11 and g['leave'][k][0]<=g['leave'][k][1],
                        'Rounding sensitivity')
        for k in COLUMNS:
            close(sum(study[j]['scores'][k] for j in edge.LABELS),study['real']['scores'][k],1e-10)
    for mode,size in [('all',29),('split',25)]:
        for case in ['clear','conditional']:
            parts = v['coverage'][mode][case]
            expected = ['real','post'] if mode=='all' else ['real','post','post_full']
            require(list(parts)==expected,'Coverage windows')
            for key,r in parts.items():
                require(r['n']==size and r['retained']==sizes[case],'Nested coverage')
                close(r['pooled'],r['inside']+r['outside']+r['between'],1e-11)
                close(r['inside'],r['quantity']+r['base'],1e-11)
                cells = np.array(earlier['panels'][mode]['cells'])
                if key!='post_full':
                    close(r['pooled'],float(cells[:,1].sum() if key=='real' else cells[2,1]),1e-11)
    return v


def build(base,folder):
    sig = fingerprints(FILES)
    levels,register,full = inputs(base,folder)
    clear = [r for r in levels if not r['omitted']]
    panels = dict(clear=clear,conditional=levels,compatible=[r for r in clear if r['compatible']],
                  tonnes=[r for r in clear if r['tonne_only']])
    conflicts = [r for r in levels if not r['compatible']]
    decomposition = {}
    for mode in ('all','split'):
        items = [r for r in full if mode=='all' or r['post_full'] is not None]
        keys = ['real','post'] if mode=='all' else ['real','post','post_full']
        decomposition[mode] = {p:{k:coverage(items,panels[p],k) for k in keys} for p in ('clear','conditional')}
    results = validate(dict(sha256_lf=sig,coverage=decomposition,incompatible=[r['month'] for r in conflicts],
                            later_fits=sum(r['later_fits'] is True for r in conflicts),
                            studies={k:summaries(p) for k,p in panels.items()}))
    return results,levels,register


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.folder or opt.out:
        require(all([opt.base,opt.folder,opt.out]),'Complete inputs')
        result,levels,register = build(opt.base,opt.folder)
        v = finish(private_directory(opt.out),result,{'levels.csv':levels,'coverage.csv':register})
        if opt.publish:
            write_json(OUT,v)
    else:
        require(not opt.publish,'Local inputs required')
        v = validate(read(OUT))
    print([(k,s['real']['n'],s['real']['scores']['quantity_gap']) for k,s in v['studies'].items()])
