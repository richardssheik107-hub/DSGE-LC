"""Cross-check primary refinery capacity using dated public vector charts.

No forecast substitution, market fit, equipment count or commercial series in the
public outputs. Local CSVs retain all chart vintages and the single-panel gaps.
"""
import argparse
from calendar import isleap, monthrange
from datetime import date
import json
from pathlib import Path
import re

import numpy as np

from . import line_denominator as ld, production_followup as pf, route_scale as rs
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_sc_denominator_20261225.json'
OUT = VERIFY/REG.name
FILES = list(dict.fromkeys([REG, *ld.FILES, ld.OUT, *rs.FILES, rs.OUT, *pf.FILES,
                            pf.OUT, Path(__file__).resolve()]))
DATES = months('2024-02','2026-06')
ISSUES = ['EA20261107','EA20261128','EA20261221']
PLAN = dict(period=[DATES[0],DATES[-1]],target=['2025-09','2026-06'],
            issues=ISSUES,primary_source='EA20261128',pages=[11,13],baseline='ZC20250710',
            table='th0723',unit='physical tonnes per month by product; rates in percentage points',
            point=[.12,.5],stack_point=.5,tonne=.5,pp=.5,
            notes='Use all 288 matched months. Hold out both spodumene volume and rate when '
                  'constraining its capacity from the total column less two other routes. '
                  'Neither the residual interval nor its midpoint is an observed SC series. '
                  'Keep disagreement. Months beyond June are for vintage diagnostics only.')
OUTPUTS = ['monthly.csv','charts.csv','stack.csv','scope.csv','pairs.csv']
ROUTES = ['sc','mica','salt']
COLORS = [(0.753,0.314,0.302),(0.608,0.733,0.349)]


def close(x,y,tol):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.,equal_nan=False)


def verify_sources(base,src,reg):
    from bs4 import BeautifulSoup
    log = src/'access.jsonl'
    require(digest(log)==reg['requests_sha256'],'Acquisition log')
    logs = mapped([json.loads(t) for t in log.read_text('utf8').splitlines()],'url')
    for m in reg['public_files'].values():
        path = src/'原件'/m['name']
        require(logs[m['url']]['status']==m['status']==200 and path.stat().st_size==m['bytes']
                and digest(path)==logs[m['url']]['sha256']==m['sha256'],'Source fingerprint')
    for m in reg['unavailable']:
        require(logs[m['url']]['status']==m['status'] in (403,404)
                and not logs[m['url']]['saved'],'No use of unavailable reports')
    for m in reg['prior_news']:
        file = base/'第一阶段_产业依据与方程检验/研究复核/来源原件'/m['name']
        require(digest(file)==m['sha256'] and read(file.with_suffix('.json'))['url']==m['url'],
                'Prior SMM release')
        text = BeautifulSoup(file.read_bytes(),'html.parser').get_text()
        require('柔性产线' in text and '碳酸锂' in text,'Switching context')
    require('碳酸锂月度冶炼总产能' in (src/'原件/smmdoc.html').read_text('utf8') and
            '2026H1碳酸锂' in (src/'原件/SMM202606.html').read_text('utf8'),'Public context only')


def centerline(points,centers):
    """The plotted line is an outline. Pair each long segment with its reverse.

    Reject discontinuity, missing nodes and label misalignment. Ignore all
    coordinates outside the printed frame, including left-clipped objects.
    """
    p = np.asarray(points)
    dx = np.diff(p[:,0])
    f,b = np.flatnonzero(dx>4.),np.flatnonzero(dx< -4.)[::-1]
    require(len(f)==len(b)>=len(centers)-1,'Two sides of the outlined line')
    start,stop = (p[f]+p[b+1])/2,(p[f+1]+p[b])/2
    close(start[1:],stop[:-1],.002)
    z = np.vstack([start,stop[-1]])
    z = z[(z[:,0]>centers[0]-1.)&(z[:,0]<centers[-1]+1.)]
    close(z[:,0],centers,.003)
    return z[:,1]


def east(page,dates,kind):
    title,maximum,low,high = [('中国碳酸锂月度产能及开工率',200000,-20,80),
                             ('中国氢氧化锂月度冶炼产能及开工率',60000,-40,100)][kind]
    words = [w['text'] for w in page.extract_words() if 485<w['x0']<748 and 306<w['top']<438]
    require(words[:5]==[title,'数据源：SMM','产能（吨）','同比','开工率'] and
            all(t in words for t in [f'{maximum:,}','0',f'{low}%',f'{high}%']),'Axis and units')
    labels = ''.join(w['text'] for w in page.chars if 485<w['x0']<748 and 436<w['top']<470)
    require(labels==''.join(dates[::2]),'Visible alternate months')
    ticks = [r for r in page.rects if 520<r['x0']<531 and 339<r['top']<433
             and 188<r['width']<191 and r['height']<1.]
    require(len(ticks)==[5,7][kind],'Horizontal grid')
    axis = sorted((r['bottom']+r['top'])/2 for r in ticks)
    close(axis,np.linspace(min(axis),max(axis),len(axis)),.001)
    bottom,H = axis[-1],axis[-1]-axis[0]
    front,end = ticks[0]['x0'],ticks[0]['x1']
    bars = [r for r in page.rects if front<r['x0']<end and r['x1']<end and
            r['non_stroking_color']==(.31,.506,.741) and abs(r['bottom']-bottom)<.002]
    require(len(bars)==len(dates),'Complete visible bars')
    centers = np.array([(r['x0']+r['x1'])/2 for r in bars])
    close(centers,front+(np.arange(len(dates))+.5)*(end-front)/len(dates),.002)
    capacity = (bottom-np.array([r['top'] for r in bars]))*maximum/H
    legend = sorted((r['x0'],r['non_stroking_color']) for r in page.curves
                    if r['x0']>490 and r['top']>315 and r['bottom']<343)
    require([c for _,c in legend]==COLORS,'Legend order')
    rates = []
    for color in COLORS:
        curve, = [c for c in page.curves if c['x0']>480 and c['top']>306 and len(c['pts'])>100
                  and c['non_stroking_color']==color]
        rates.append(low+(bottom-centerline(curve['pts'],centers))*(high-low)/H)
    growth,rate = rates
    close(rate,np.rint(rate),.005)
    # The annual change curve independently checks the monthly axis and bar units.
    yoy_error = growth[12:]-100*(capacity[12:]/capacity[:-12]-1)
    return capacity,rate,growth,maximum/H,float(np.max(abs(yoy_error)))


def editions(src,reg):
    import pdfplumber
    detail,scale,err = [],[],{}
    for key in ISSUES:
        m = reg['public_files'][key]
        p = src/'原件'/m['name']
        dates = months('2024-01',m['end'])
        require(date.fromisoformat(m['issue']).strftime('%Y年%m月%d日') in ld.page_text(p,1),
                'Dated cover')
        with pdfplumber.open(p,pages=PLAN['pages']) as pdf:
            data = [east(pg,dates,k) for k,pg in enumerate(pdf.pages)]
        scale.append([b[3] for b in data])
        err[key] = [b[4] for b in data]
        for j,day in enumerate(dates):
            r = dict(issue=m['issue'],month=day,url=m['url'],sha256=m['sha256'])
            for k,values in zip(('primary','hydroxide'),data,strict=True):
                r.update({k:float(values[0][j]),k+'_rate':float(values[1][j]),k+'_yoy':float(values[2][j])})
            detail.append(r)
    close(scale,np.tile(scale[0],(len(scale),1)),1.e-9)
    groups = [mapped([r for r in detail if r['issue']==reg['public_files'][k]['issue']],'month')
              for k in ISSUES]
    revisions = []
    for first,last in zip(groups,groups[1:]):
        for k in ('primary','hydroxide'):
            dates = sorted(first.keys()&last.keys())
            revisions.append(dict(commodity=k,old=first[dates[0]]['issue'],new=last[dates[0]]['issue'],
                overlaps=len(dates),different=[d for d in dates if abs(first[d][k]-last[d][k])>5],
                different_rate=[d for d in dates if round(first[d][k+'_rate'])!=round(last[d][k+'_rate'])]))
    return groups[ISSUES.index(PLAN['primary_source'])],detail,scale[0],err,revisions


def stack(src,reg):
    import pdfplumber
    m = reg['public_files'][PLAN['baseline']]
    p = src/'原件'/m['name']
    require('2025年7月10日' in ld.page_text(p,1) and '碳酸锂月度产能：分工艺' in ld.page_text(p,3),
            'Report and caption')
    dates = months(m['start'],m['end'])
    with pdfplumber.open(p,pages=[4]) as pdf:
        page = pdf.pages[0]
        words = [w['text'] for w in page.extract_words() if w['x0']<300 and 70<w['top']<246]
        require([t[:7] for t in words if re.fullmatch(r'20\d\d-\d\d-01',t)]==dates[::4] and
                '锂辉石冶炼碳酸锂产能' in words and '锂云母冶炼碳酸锂产能' in words and
                'SMM碳酸锂月度回收总产能' in words and '180000' in words,'Stacked-bar labels')
        y, = [r for r in page.lines if 86<r['x0']<87 and r['height']>130]
        x, = [r for r in page.lines if 86<r['x0']<87 and r['width']>200]
        legend = sorted((r['top'],r['non_stroking_color']) for r in page.curves
                        if 135<r['x0']<149 and 70<r['top']<115)
        colors = [(.675,.0824,0.),(.929,.49,.192),.647]
        require([c for _,c in legend]==colors,'Unlabelled last layer must remain separate')
        groups = []
        for color in [*colors,(1.,.753,0.)]:
            bars = [r for r in page.curves if 86<r['x0']<298 and 85<r['top']<220
                    and r['width']<4 and r['height']>5 and r['non_stroking_color']==color]
            centers = [(r['x0']+r['x1'])/2 for r in bars]
            close(centers,x['x0']+(np.arange(len(dates))+.5)*x['width']/len(dates),.45)
            if groups:
                close([b['bottom'] for b in bars],[b['top'] for b in groups[-1]],.001)
            groups.append(bars)
        h = np.array([[r['height'] for r in bars] for bars in groups]).T
        H = y['height']
    err = 2*PLAN['stack_point']
    center,lo,hi = 180000*h/H,180000*(h-err)/(H+err),180000*(h+err)/(H-err)
    result = []
    for i,d in enumerate(dates):
        row = dict(month=d,issue=m['issue'],source_url=m['url'],sha256=m['sha256'])
        for j,k in enumerate(['recycle','sc','mica','unlabelled']):
            row.update({k:center[i,j],k+'_low':lo[i,j],k+'_high':hi[i,j]})
        result.append(row)
    return result


def surveys(base):
    night = base/'改期与市场_20261225'
    src = night/'产量延续A'
    meta = read(pf.REG)['sources'][PLAN['table']]
    file = src/meta['file']
    check_hashes(read(pf.OUT),pf.FILES)
    require(digest(file)==meta['sha256'],'252 original July table')
    data = pf.report(file,meta)
    records = rows(src/'核验/vintages.csv',read(pf.OUT)['local_sha256']['vintages.csv'])
    match = [r for r in records if r['source']==PLAN['table']]
    require(sorted(data)==DATES and len(match)==len(DATES) and
            all(all(int(r[k])==v for k,v in data[r['month']].items()) for r in match),
            'Raw reported levels, rates and 252 ledger')
    lines = pf.pages(file)[meta['rate_page']-1]
    require('总开工率' in lines and '碳酸锂开工-原料分类' in lines,'Rate scope')
    for r in lines.splitlines():
        row = pf.DATE.search(r)
        if row:
            m = f'{int(row[1]):04}-{int(row[2]):02}'
            data[m]['reported'],data[m]['oh_rate'] = map(int,row[4].split()[:2])
    q = np.array([[data[m][k] for k in ROUTES] for m in DATES],float)
    u = np.array([[data[m][k+'_rate'] for k in ROUTES] for m in DATES],float)/100.
    ix = np.array([DATES.index(m) for m in rs.PLAN['early']])
    check_hashes(read(rs.OUT),rs.FILES)
    reference = rs.inputs(base,night)
    for actual,expected in zip((q[ix],q[ix+12],u[ix],u[ix+12]),reference,strict=True):
        close(actual,expected,1.e-14)
    close(rs.terms(*reference).sum(0),np.array(read(rs.OUT)['components']),1.e-13)
    august = [r for r in records if r['month']=='2025-08']
    require(len(august)==5 and len({tuple(r[k] for k in [*pf.COLS,*pf.RATES]) for r in august})==1,
            'Five vintages of the August transition')
    return data,q,u


def residual_capacity(total,half,other_q,other_rate):
    """Never inspect aggregate output, SC output or SC utilization here."""
    require(other_q.shape==other_rate.shape==(len(total),2) and
            np.all(other_q>.5) and np.all(other_rate>.005),'Two other processes')
    low = total-half-((other_q+.5)/(other_rate-.005)).sum(1)
    high = total+half-((other_q-.5)/(other_rate+.005)).sum(1)
    require(np.all((high>=low)&(low>0)),'Residual capacity sign')
    return low,high


def span_joint(q,u,national):
    """Project the six-variable rounded-rate and shared-quantity polytope onto total capacity."""
    from scipy.optimize import linprog
    ones = np.ones(3)
    # Three volumes and three capacities. Enforce sum(volume) in
    # [total - recycled +/- 1] using both printed totals, each +/- .5.
    A = np.vstack([np.c_[np.eye(3),-np.diag(u+.005)],
                   np.c_[-np.eye(3),np.diag(u-.005)],
                   np.r_[ones,-ones*(national+.005)], np.r_[-ones,ones*(national-.005)],
                   np.r_[ones,ones*0],np.r_[-ones,ones*0]])
    b = np.r_[np.zeros(8),q.sum()+1,1-q.sum()]
    target = np.r_[ones*0,ones]
    limits = [*zip(q-.5,q+.5,strict=True),*[(0,None)]*3]
    out = []
    for sign in (1,-1):
        fit = linprog(sign*target,A_ub=A,b_ub=b,bounds=limits,method='highs')
        if fit.status==2:
            return np.inf,-np.inf
        require(fit.success and (A@fit.x-b).max()<1.e-6,'Joint projection')
        out.append(float(target@fit.x))
    return out


def histories(base,stacked,total,scale):
    """Reopen the 54c Huatai vector bars and Tonghui raster from the independent archives."""
    import pdfplumber
    ref = read(ld.REF)
    v = read(ld.OUT)
    check_hashes(v,ld.FILES)
    loc = base/'排产时点_20261220/产能口径'
    site = loc/'原件'
    ht,th = ref['charts'][-1],ref['process']
    for entry in (ht,th):
        require(digest(site/entry['file'])==entry['sha256'],'54c report hash')
    prev = rows(loc/'正式核验/reports.csv',v['local_sha256']['reports.csv'])
    p = [r for r in prev if r['issue']==ht['issue'] and r['C']]
    with pdfplumber.open(site/ht['file'],pages=[ht['page_CQ']]) as pdf:
        c,_,unit = ld.bars(pdf.pages[0],ht)
    close([float(r['C']) for r in p],c[-len(p):],1.e-8)
    gap = [abs(float(r['C'])-total[DATES.index(r['month'])]) for r in p if r['month'] in DATES]
    x = ld.process_images(site,th)[0]
    overlap = [m for m in months('2023-06','2024-06') if np.isfinite(x[0,ld.LEVELS.index(m)])]
    agreement = []
    for m in overlap:
        c = x[0,ld.LEVELS.index(m)]
        r = stacked[m]
        agreement.append(r['sc_low']<=c+3*50000/249 and r['sc_high']>=c-3*50000/249)
    return dict(huatai_pairs=len(gap),huatai_matches=[int(sum(g<=2*e*(scale+unit) for g in gap))
                 for e in PLAN['point']],tonghui_pairs=len(overlap),tonghui_matches=int(sum(agreement)))


def timing(low,high):
    """Minimum number of constant blocks, any levels; test nondecreasing capacities separately."""
    require(np.all(low>0) and np.all(low<=high),'Positive intervals')
    first = 0
    starts = [0]
    for k in range(1,len(low)):
        if max(low[first:k+1])>min(high[first:k+1]):
            starts.append(k)
            first = k
    drop = np.maximum.accumulate(low)/high
    return dict(blocks=len(starts),up=int(sum(low[1:]>high[:-1])),down=int(sum(high[1:]<low[:-1])),
                ordered=bool(max(drop)<=1),forced_drop_pct=100*max(0.,float(1.-1./max(drop))))


def paired(q,lo,hi,group,pt):
    early = np.array([DATES.index(k) for k in rs.PLAN['early']]+[DATES.index('2025-06')])
    late = early+12
    # Hold output fixed, as in 288. D(C0,C1) is decreasing in C0, increasing in C1.
    y = q[:,0] if group=='sc' else q.sum(1)
    def contribution(x,z):
        return .5*(y[early]/x+y[late]/z)*(z-x)
    a,b = contribution(hi[early],lo[late]),contribution(lo[early],hi[late])
    gain = y[late]-y[early]
    left,right = lo[late]/hi[early]-1.,hi[late]/lo[early]-1.
    require(np.all(a<=b),'Ordered expansion bounds')
    log = [dict(group=group,point=pt,early=DATES[i],late=DATES[j],growth_low=left[k],growth_high=right[k],
                quantity_change=gain[k],capacity_low=a[k],capacity_high=b[k],
                intensity_low=gain[k]-b[k],intensity_high=gain[k]-a[k])
           for k,(i,j) in enumerate(zip(early,late,strict=True))]
    summary = []
    for start in (0,1):
        s = slice(start,start+10)
        normalizer = q[early[s]].sum()
        change = float(gain[s].sum()/normalizer)
        low,high = float(a[s].sum()/normalizer),float(b[s].sum()/normalizer)
        summary.append(dict(first=DATES[late[start]],last=DATES[late[start+9]],change=change,
            higher=int(sum(left[s]>0.)),min_growth=float(left[s].min()),
            capacity=[low,high],intensity=[change-high,change-low]))
    return summary,log



def clock_check(total,lo,hi,point):
    """Date versus day conversion on a fixed set of origin dates."""
    day = np.array([monthrange(*map(int,d.split('-')))[1] for d in DATES])
    length = np.array([365+isleap(int(d[:4])) for d in DATES])
    result = {}
    for shift in (-1,0,1):
        i = np.arange(max(0,-shift),len(total)-max(0,shift))
        for k,f in [('identity',day/day),('equal_to_day',12*day/length),('day_to_equal',length/(12*day))]:
            x = total[i+shift]
            n = ((x+point)*f[i]>=lo[i])&((x-point)*f[i]<=hi[i])
            result[k+'_'+str(shift)] = int(n.sum())
    return result


def compare(data,q,u,east_data,stacked,scale):
    a = np.array([east_data[m]['primary'] for m in DATES])
    h = np.array([east_data[m]['hydroxide'] for m in DATES])
    r = np.array([data[m]['reported'] for m in DATES])/100.
    z = np.array([data[m]['total'] for m in DATES])
    t = np.array([data[m]['oh_rate'] for m in DATES])
    source = np.array([[east_data[m][k] for k in ('primary_rate','hydroxide_rate')] for m in DATES])
    mismatches = (source.round()!=np.c_[r*100,t].round()).sum(0)
    ownlo,ownhi = (q-.5)/(u+.005),(q+.5)/(u-.005)
    jl,jh = np.array([span_joint(*s) for s in zip(q,u,r,strict=True)]).T
    panel = [dict(month=m,primary=a[i],hydroxide=h[i],primary_rate=round(source[i,0]),primary_rate_th=int(data[m]['reported']),
                  hydroxide_rate=round(source[i,1]),hydroxide_rate_th=int(data[m]['oh_rate']),sc_direct=stacked.get(m,{}).get('sc',''),
                  sc_direct_low=stacked.get(m,{}).get('sc_low',''),
                  sc_direct_high=stacked.get(m,{}).get('sc_high',''),
                  primary_issue=east_data[m]['issue'],primary_sha256=east_data[m]['sha256'])
             for i,m in enumerate(DATES)]
    days = np.array([monthrange(*map(int,k.split('-')))[1] for k in DATES])
    annual = np.array([365+isleap(int(k[:4])) for k in DATES])
    summaries,scope,pairs = [],[],[]
    for pt,suffix in zip(PLAN['point'],('','_wide'),strict=True):
        radius = 2*pt*scale[0]
        el,eh = a-radius,a+radius
        sl,sh = residual_capacity(a,radius,q[:,1:],u[:,1:])
        same = (ownlo[:,0]<=sh)&(sl<=ownhi[:,0])
        joint = (jl<=eh)&(jh>=el)
        national = ((z-.5)/(r+.005)<=eh)&((z+.5)/(r-.005)>=el)
        primary = ((q.sum(1)-1)/(r+.005)<=eh)&((q.sum(1)+1)/(r-.005)>=el)
        require(np.all(~joint|(same&primary)),'Joint interval nesting')
        earlier = []
        for i,m in enumerate(DATES):
            row = panel[i]
            for col,l,h0 in [('primary',el[i],eh[i]),('sc',sl[i],sh[i]),
                             ('hydroxide',h[i]-2*pt*scale[1],h[i]+2*pt*scale[1])]:
                row[col+'_low'+suffix] = l
                row[col+'_high'+suffix] = h0
            if m in stacked:
                b = stacked[m]
                earlier.append((b['sc_low']<=sh[i] and b['sc_high']>=sl[i],
                                b['sc_low']<=ownhi[i,0] and b['sc_high']>=ownlo[i,0]))
            scope.append(dict(month=m,point=pt,reported_rate_pct=data[m]['reported'],
                 agrees_three=int(same[i]),agrees_joint=int(joint[i]),agrees_overall=int(national[i]),
                 agrees_primary=int(primary[i]),joint_lower=jl[i] if np.isfinite(jl[i]) else '',
                 joint_upper=jh[i] if np.isfinite(jh[i]) else '',
                 route_gap=max(0.,ownlo[i].sum()-eh[i],el[i]-ownhi[i].sum()),
                 min_point=max(0.,ownlo[i].sum()-a[i],a[i]-ownhi[i].sum())/(2*scale[0])))
        dates = lambda ok: [m for m,hit in zip(DATES,ok,strict=True) if not hit]
        clocks,estimates = {},{}
        for name,low,high in [('sc',sl,sh),('primary',el,eh)]:
            clocks[name] = {'twelve_equal':timing(12*low,12*high),
                            'calendar':timing(annual*low/days,annual*high/days)}
            estimates[name],pair = paired(q,low,high,name,pt)
            pairs.extend(pair)
        intervals = clock_check(a,ownlo.sum(1),ownhi.sum(1),radius)
        summaries.append(dict(point=pt,primary=int(sum(primary)),all_products=int(sum(national)),
            clock_matches=intervals,
            missing_three=dates(same),missing_joint=dates(joint),comparison_months=len(earlier),
            stack_matches=np.sum(earlier,axis=0).tolist(),clocks=clocks,paired=estimates))
    return dict(n=len(DATES),rate_mismatches=mismatches.tolist(),checks=summaries,
                max_primary_error_pp=float(100*max(abs(q.sum(1)/a-r))),
                min_total_error_pp=float(100*min(abs(z/a-r))),
                joint_point=[d for d,c,l,b in zip(DATES,a,jl,jh,strict=True) if not l<=c<=b],
                min_joint_radius=float(max(np.max(jl-a),np.max(a-jh),0.)/(2*scale[0]))),panel,scope,pairs


def validate(v):
    check_hashes(v,FILES)
    rs.validate(read(rs.OUT))
    require(v['plan']==PLAN and v['n']==29 and len(v['checks'])==2 and len(v['vintages'])==4,
            'Scope')
    require(v['rate_mismatches'][0]==0 and v['max_primary_error_pp']<=.5 and
            v['min_total_error_pp']>.5,'Primary/unmatched aggregate quantity')
    require(set(v['yoy_max_pp'])==set(ISSUES) and
            np.max(np.asarray(list(v['yoy_max_pp'].values())))<.01,'Growth line and dates')
    for p,c in zip(PLAN['point'],v['checks'],strict=True):
        require(c['point']==p and 0<=c['all_products']<=29 and 0<=c['primary']<=29 and
                set(c['missing_three'])<=set(c['missing_joint'])<=set(DATES) and
                max(c['stack_matches'])<=c['comparison_months']==17,'Panel coverage')
        require(c['clock_matches']['identity_0']==len(DATES)-len(c['missing_three']) and
                len(c['clock_matches'])==9,'Date checks')
        for name in ('sc','primary'):
            for j,r in enumerate(c['paired'][name]):
                require(0<=r['higher']<=10 and r['capacity'][0]<=r['capacity'][1] and
                        r['intensity'][0]<=r['intensity'][1] and
                        len(months(r['first'],r['last']))==10,'Same-month pairs')
                close(np.array(r['capacity'])+np.array(r['intensity'])[::-1],np.full(2,r['change']),1.e-12)
                if j==0:
                    ref = read(rs.OUT)
                    close(r['change'],(ref['components'][0] if name=='sc' else ref['total'])[0],1.e-12)
    if 'local_sha256' in v:
        require(list(v['local_sha256'])==OUTPUTS,'Private ledgers')
    return v


def run(base,src,out):
    private_directory(out)
    reg = read(REG)
    verify_sources(base,src,reg)
    data,q,u = surveys(base)
    stack_rows = stack(src,reg)
    stacks = mapped(stack_rows,'month')
    primary,charts,scale,yoy,revisions = editions(src,reg)
    info,monthly,scope,pairs = compare(data,q,u,primary,stacks,scale)
    prior = histories(base,stacks,np.array([r['primary'] for r in monthly]),scale[0])
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,yoy_max_pp=yoy,vintages=revisions,
                      overlap_54c=prior,**info))
    return finish(out,v,dict(zip(OUTPUTS,(monthly,charts,stack_rows,scope,pairs),strict=True)))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','src','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    report = run(args.base,args.src,args.out)
    if args.publish:
        write_json(OUT,report)
    print(report['n'],report['rate_mismatches'],report['overlap_54c'])
