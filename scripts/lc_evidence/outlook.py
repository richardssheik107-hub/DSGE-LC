"""Native-date LC production outlooks, reported changes and within-month spot price moves."""
import argparse
import calendar
from datetime import date
from pathlib import Path
import re

import numpy as np

from . import calendar_split as target, grade_match as grade
from .record import (HERE, VERIFY, check_hashes, close, digest, finish, fingerprints, measurement,
                     months, private_directory, read, require, rows, write_json)


SPEC = HERE/'outlook_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_outlook_20261220.json'
PHASE1 = grade.pc.po.sp.sc.em.PRIOR
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*target.FILES,target.OUT,PHASE1]))
DATES = months(*PLAN['target'])
ACTIVE = months(*PLAN['numeric'])
LFP = months(*PLAN['lfp_common'])
TERMS = ('previous','before','same_day','after','deflator')
PATT = re.compile(r'环比([^，。；%\d+\-]{0,10})([-+]?\d+(?:\.\d+)?)%(?:-(\d+(?:\.\d+)?)%)?')


def rate(s,entry=-1):
    matches = list(PATT.finditer(s))
    require(len(matches)>=abs(entry),'Missing outlook')
    m = matches[entry]
    tag,v,hi = m.groups()
    require(not ('-' in v and re.search('跌|减|降|下',tag)),'Double negative')
    a = float(v)*(-1 if re.search('跌|减|降|下',tag) else 1)
    b = float(hi) if hi is not None else a
    resolution = .5*10.**(-len(v.partition('.')[2])) if hi is None else 0.
    require(-100<a-resolution<=a<=b,'Signed growth range')
    return (a,b,resolution),m.start()


def section(path,month):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(),'lxml',from_encoding='utf8')
    if month=='2024-09':
        s = soup.get_text(' ',strip=True)
        m = re.search(r'In September,[^.]*lithium carbonate[^.]*increase of (\d+)%-(\d+)% month-on-month',s)
        require(m,'English LC outlook')
        return (float(m[1]),float(m[2]),0.),None
    pts = [p.get_text(strip=True) for p in soup.find_all('p')]
    lc = ' '.join(pts[pts.index('碳酸锂')+1:pts.index('氢氧化锂',pts.index('碳酸锂'))])
    if month=='2022-11':
        require(PLAN['source_2210']['time'] in soup.get_text(' ',strip=True),'First source date')
    if month not in ACTIVE:
        return None,None
    # The January 2024 report later discusses another rate for a narrower category.
    val,loc = rate(lc,-2 if month=='2024-02' else -1)
    assert_forecast(lc,loc,month)
    if month not in LFP:
        return val,None
    ix = pts.index('磷酸铁锂')
    phosphate = pts[ix+1]
    l,at = rate(phosphate)
    assert_forecast(phosphate,at,month)
    return val,l


def assert_forecast(s,loc,month):
    near = s[max(0,loc-190):loc]
    require(re.search('预期|预计',near) and str(int(month[-2:]))+'月' in near,
            'Verify forecast target '+month)


def archive(base,raw):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    key = '产量版本.csv'
    actual = rows(home/'第一阶段交付_20261217'/key,read(PHASE1)['local_sha256'][key])
    require([r['month'] for r in actual]==DATES,'All monthly releases')
    start = PLAN['source_2210']
    records = []
    for i,r in enumerate(actual):
        prev = actual[i-1]
        if i==0:
            src = raw/(start['key']+'.html')
            stamp,url,sha = start['time'],start['url'],start['sha256']
        else:
            src = home/('补充核验' if prev['month']=='2024-08' else '来源原件')/(prev['source_key']+'.html')
            stamp,url,sha = prev['published_at'],prev['source_url'],prev['source_sha256']
        require(digest(src)==sha and stamp<r['published_at'],'Dated source '+DATES[i])
        lc,lfp = section(src,DATES[i])
        if lc is None:
            status = 'unsigned' if DATES[i]=='2025-04' else ('qualitative' if DATES[i]>='2025-08' else 'not_numeric')
        else:
            status = 'range' if lc[0]!=lc[1] else 'point'
        records.append(dict(month=DATES[i],status=status,url=url,sha256=sha,reported=stamp,
            release=r['published_at'],actual_sha256=r['source_sha256'],actual_url=r['source_url'],
            actual_pct=float(r['first_mom_pct']),half_pp=float(r['rate_half_pp']),
            low=lc[0] if lc else None,high=lc[1] if lc else None,
            forecast_half_pp=lc[2] if lc else None,lfp_pct=lfp[0] if lfp else None,
            flags='contradictory_level_unit' if DATES[i]=='2024-06' else ''))
    return records


def price_parts(prev,now,relative_cpi,days,stamp):
    """All repricing stays in the same month. Never assign publication-day timing."""
    require(len(days)==len(now)>0 and len(prev)>0 and days==sorted(set(days)) and
            min(prev)>0 and min(now)>0 and relative_cpi>0,'Price clock')
    u,v = float(np.mean(prev)),float(np.mean(now))
    z = (v-u)/u
    lm = u*(z/np.log1p(z) if z else 1.)
    n = len(days)
    weights = np.arange(n,0,-1)/n
    moves = weights*np.diff([prev[-1],*now])
    x = np.array(days)
    terms = [(prev[-1]-u)/lm,*[moves[mask].sum()/lm for mask in (x<stamp,x==stamp,x>stamp)],
             -np.log(relative_cpi)]
    close(sum(terms),np.log(v/u/relative_cpi),1e-12)
    return list(map(float,terms))


def monthly(base,records):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    calendar_rows = measurement(home,'daily_local.csv','计算结果')
    def prices(m):
        t = [(x['date'],float(x['P'])) for x in calendar_rows if x['date'][:7]==m and x['P']]
        require([d for d,p in t]==sorted({d for d,p in t}),'Dates')
        return [d for d,p in t],[p for d,p in t]
    cpi = grade.pw.rates.cpi()
    logs,_ = target.market.inputs(base)
    x = np.diff(logs[33:],axis=0)
    require([r['month'] for r in records]==target.DATES[34:],'Position')
    for i,row in enumerate(records):
        e,prev = target.DATES[i+34],target.DATES[i+33]
        cutoff = row['reported'][:10]
        d,p = prices(e)
        days = calendar.monthrange(int(e[:4]),int(e[-2:]))[1]
        end = e+'-'+str(days)
        require(cutoff<=end and cutoff>=prev+'-01','Vintage date')
        pt = price_parts(prices(prev)[1],p,cpi[e][0]/cpi[prev][0],d,cutoff)
        close(sum(pt),x[i,0],1e-10)
        row.update(dict(zip(TERMS,pt,strict=True)))
        row.update(real=float(x[i,0]),book=float(x[i,1]),quotes=len(p),
                   early=sum(t<cutoff for t in d),late=sum(t>cutoff for t in d),
                   prior_month=cutoff<e+'-01',released_after=row['release'][:10]>end,
                   split=d[0]<cutoff<d[-1] and row['release'][:10]>end)
    return records

def demean(t,arr,month=False):
    labels = np.array([s[-2:] if month else 'all' for s in t])
    out = np.asarray(arr,dtype=float).copy()
    require(len(out)==len(labels) and np.isfinite(out).all(),'Time support')
    for value in np.unique(labels):
        k = labels==value
        out[k] -= out[k].mean(axis=0)
    return out


def linear_range(coeff,low,high):
    require(low.shape==high.shape==coeff.shape and np.all(low<=high),'Ordered intervals')
    return [float(np.minimum(coeff*low,coeff*high).sum()),float(np.maximum(coeff*low,coeff*high).sum())]


def score(records,season=False):
    t = [r['month'] for r in records]
    def col(key):
        return np.array([r[key] for r in records],float)
    def residual(v):
        return demean(t,v,season)
    def loggrowth(x):
        return np.log1p(x/100)
    x = residual(col('real'))
    parts = residual(np.column_stack([col(k) for k in TERMS]))
    y = residual(loggrowth(col('actual_pct')))
    q = residual(col('book'))
    f = residual(loggrowth(.5*(col('low')+col('high'))))
    diff = y-f
    nrm = np.linalg.norm
    norm = nrm(x)*nrm(y)
    require(norm>0 and min(nrm(f),nrm(q),nrm(diff))>0 and np.max(abs(x-parts.sum(axis=1)))<1e-10,'Components')
    def corr(a,b):
        return float(a@b/(nrm(a)*nrm(b)))
    flows = np.column_stack([f,diff])
    joint = parts.T@flows/norm
    plan,news = (x@flows/norm).tolist()
    total = corr(x,y)
    close(plan+news,total,1e-11)
    close(float(joint.sum()),total,1e-10)
    a,b = loggrowth(col('low')-col('forecast_half_pp')),loggrowth(col('high')+col('forecast_half_pp'))
    c,d = loggrowth(col('actual_pct')-col('half_pp')),loggrowth(col('actual_pct')+col('half_pp'))
    lohi = dict(plan=linear_range(x/norm,a,b),news=linear_range(x/norm,c-b,d-a),
                actual=linear_range(x/norm,c,d))
    for k,colp in [('up_to_previous',parts[:,0]),('until_day',parts[:,:2].sum(axis=1)),
                   ('same_day',parts[:,2]),('after',parts[:,3])]:
        lohi[k+'_news'] = linear_range(colp/norm,c-b,d-a)
        lohi[k+'_plan'] = linear_range(colp/norm,a,b)
    r = dict(n=len(t),actual=total,plan=plan,news=news,joint=joint.tolist(),intervals=lohi,
             forecast_release=corr(f,y),price_plan=corr(x,f),price_deviation=corr(x,diff),
             book=corr(x,q),revision=float(x@(q-y)/norm),scaled_book=float(x@q/norm),
             news_after=float(joint[3,1]),plan_after=float(joint[3,0]),
             until_day=float(joint[:2].sum()),after_day=float(joint[3].sum()),
             norm=float(norm),rms_error=float(np.mean((col('actual_pct')-.5*(col('low')+col('high')))**2)**.5),
             same_direction=int(np.sum(np.sign(col('actual_pct'))==np.sign(col('low')+col('high')))))
    if t==LFP:
        g = residual(loggrowth(col('lfp_pct')))
        r['lfp'] = dict(forecasts=corr(f,g),release=corr(y,g),deviation=corr(diff,g),price=corr(x,g))
    return r


STUDIES = ('all','split','joint','unit_check','calendar','first_block','last_block')
FOCUS = ('actual','plan','news','news_after','plan_after','until_day','after_day','book')


def experiments(data):
    active = [z for z in data if z['status'] in ('point','range')]
    require([v['month'] for v in active]==ACTIVE,'Outlook coverage')
    sets = dict(all=active,split=[r for r in active if r['split']],joint=[r for r in active if r['month'] in LFP],
                unit_check=[r for r in active if not r['flags']],calendar=active,
                first_block=active[:14],last_block=active[14:])
    stats,excluded = {},[]
    for key,group in sets.items():
        s = score(group,key=='calendar')
        scores = []
        for i,r in enumerate(group):
            u = score(group[:i]+group[i+1:],key=='calendar')
            scores.append(u)
            excluded.append(dict(panel=key,omitted=r['month'],**{k:u[k] for k in FOCUS}))
        s['leave'] = {k:[min(z[k] for z in scores),max(z[k] for z in scores)] for k in FOCUS}
        stats[key] = s
    return stats,excluded


def validate(v):
    check_hashes(v,FILES)
    z = v['summary']
    require(list(z['stats'])==list(STUDIES) and z['dates']==DATES and
            [x['month'] for x in z['sources']]==DATES and len(z['sources'])==35,'Design')
    require(z['sources'][0]['sha256']==PLAN['source_2210']['sha256'] and
            all(a['actual_sha256']==b['sha256'] and a['release']==b['reported']
                for a,b in zip(z['sources'],z['sources'][1:])),'Publication sequence')
    require([a['status'] for a in z['sources']]==['point']*22+['range']*4+['point']*3+
            ['unsigned']+['not_numeric']*3+['qualitative']*2,'Forecast modes')
    for item in z['sources']:
        require(item['url'].startswith('https://') and item['reported']<item['release']
                and len(item['sha256'])==len(item['actual_sha256'])==64,'Vintage links')
    for k,n in zip(STUDIES,[29,25,22,28,29,14,15],strict=True):
        s = z['stats'][k]
        m = np.array(s['joint'])
        require(s['n']==n and s['norm']>0 and m.shape==(5,2) and np.isfinite(m).all() and
                all(-1<=s[g]<=1 for g in ('actual','book','forecast_release','price_plan','price_deviation'))
                and 0<=s['same_direction']<=n and s['rms_error']>=0,'Correlations')
        close(s['actual'],s['plan']+s['news'],1e-11)
        close(s['scaled_book'],s['revision']+s['actual'],1e-11)
        for j,g in enumerate(('plan','news')):
            close(s[g],float(m[:,j].sum()),1e-10)
            close(s[g+'_after'],float(m[3,j]),1e-12)
        close(s['until_day'],float(m[:2].sum()),1e-12)
        close(s['after_day'],float(m[3].sum()),1e-12)
        for g in ('plan','news','actual','after_plan','after_news'):
            y = s[{'after_plan':'plan_after','after_news':'news_after'}.get(g,g)]
            a,b = s['intervals'][g]
            require(a-1e-10<=y<=b+1e-10,'Outside endpoints')
        require(set(s['leave'])==set(FOCUS) and all(a<=b for a,b in s['leave'].values()),'Sensitivity')
    return z


def run(base,raw,out):
    sig = fingerprints(FILES)
    data = monthly(base,archive(base,raw))
    stats,excluded = experiments(data)
    info = [{k:r[k] for k in ('month','reported','release','url','sha256','actual_url','actual_sha256','status',
                               'prior_month','released_after','split','flags')} for r in data]
    record = dict(sha256_lf=sig,summary=dict(stats=stats,dates=DATES,sources=info))
    validate(record)
    return finish(private_directory(out),record,{'clock.csv':data,'leave.csv':excluded})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','raw','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    opts = vars(cli.parse_args())
    publish = opts.pop('publish')
    if any(opts.values()):
        require(all(opts.values()),'Complete inputs')
        v = run(**opts)
        if publish:
            write_json(OUT,v)
    else:
        require(not publish,'Local inputs required')
        v = read(OUT)
    print([(k,x['n'],round(x['actual'],5)) for k,x in validate(v)['stats'].items()])
