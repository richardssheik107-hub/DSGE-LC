"""Public brine producers, a regulatory halt and monthly price/output measurement bounds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linprog

from . import buildout_firms as blue, calendar_routes as routes
from .record import (ROOT, HERE, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     mapped, months, private_directory, read, require, rows, write_json)

SPEC = HERE/'brine_line_scope.json'
REF = ROOT/'references/lc_evidence_brine_line_20261220.json'
INTAKE = ROOT/'references/lc_phase1_intake_20261216.json'
COST = ROOT/'references/lc_phase1_firm_cost_extra_20261216.json'
STOCK = ROOT/'references/lc_evidence_stock_source_20261219.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_brine_line_20261220.json'
FILES = list(dict.fromkeys([Path(__file__).resolve(),SPEC,REF,INTAKE,COST,STOCK,*blue.FILES,
                            *routes.FILES,routes.OUT]))
CALENDAR = months(*PLAN['period'])
QUARTERS = [f'{2023+i//4}Q{i%4+1}' for i in range(11)]
SITES = ('zangge','lanke','both')
DESIGNS = ('intercept','month','month_year')
ZPAGES = [7,14,7,29,8,17,9,36,7,22,7]
EPS = PLAN['balance_tol_t']
TOL = PLAN['score_tol']


def collect(directory):
    """Optional public refresh. A different PDF is kept and flagged rather than substituted."""
    import requests

    root = private_directory(directory)
    def get(kv):
        k,src = kv
        p = root/src['file']
        result = dict(url=src['url'],same=False)
        try:
            reply = requests.get(src['url'],timeout=45)
            result.update(http=reply.status_code,final=reply.url)
            if reply.status_code==200 and reply.content.startswith(b'%PDF'):
                with p.open('xb') as f:
                    f.write(reply.content)
                result.update(sha256=digest(p),same=digest(p)==src['sha256'],bytes=p.stat().st_size)
        except requests.RequestException as error:
            result['failure'] = type(error).__name__
        result['utc'] = datetime.now(timezone.utc).isoformat()
        return k,result

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = dict(pool.map(get,read(REF)['sources'].items()))
    write_json(root/'refresh.json',records)
    require(all(v['same'] for v in records.values()),'Inspect failed or revised disclosures')


def page_check(path,sha,tags):
    from pypdf import PdfReader
    require(digest(path)==sha,'PDF digest '+path.name)
    pdf = PdfReader(path)
    for page,terms in tags.items():
        text = re.sub(r'[\s,，]','',pdf.pages[int(page)-1].extract_text())
        require(all(token in text for token in terms),f'PDF page mismatch {path.name} {page}')
    return len(pdf.pages)


def archive(base,raw):
    docs = read(REF)['sources']
    for item in docs.values():
        p = raw/item['file']
        require(page_check(p,item['sha256'],item['pdf_pages'])==item['page_count']
                and p.stat().st_size==item['bytes'],'Disclosure metadata')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    prior = read(COST)['files']
    require(docs['zg_q3']['sha256']==prior['ZG25Q3']['sha256'],'Filing revision')
    zs = mapped(read(INTAKE)['local_inputs'],'path')
    def ztable(file):
        key = '补采_企业成本/'+file
        return rows(home/key,zs[key]['sha256'])
    originals = ztable('藏格年初累计.csv')[-11:]
    check = ztable('藏格单季产销.csv')[-11:]
    require([z['截止月'] for z in originals]==CALENDAR[2::3] and
            [z['季度'] for z in check]==QUARTERS,'Firm calendar')
    lk,proof = blue.archive(home)
    lk = lk[-11:]
    ref = {(t['source'],t['pdf_page']):t for t in proof}
    table = []
    for i,(z,l,quarter,pg) in enumerate(zip(originals,lk,QUARTERS,ZPAGES,strict=True)):
        key = z['来源']
        require(l['t']==quarter and key==check[i]['来源'],'Source alignment')
        source = prior[key]
        rawvals = [z[c+'吨'] for c in ('产量','销量')]
        tags = {pg:['碳酸锂',*rawvals]}
        if key=='ZG23':
            tags[22] = ['电池级碳酸锂1万吨/年120.00%']
        if key=='ZG24':
            tags[29] = ['电池级碳酸锂1万吨/年115.66%']
        require(pg in source['pdf_pages'] and page_check(home/'补采_企业成本'/(key+'.pdf'),
                source['sha256'],tags)==source['pages'],'Zangge pages')
        lkref = ref[l['source'],l['page']]
        row = dict(quarter=quarter,z_id=key,z_page=pg,z_url=source['url'],z_sha=source['sha256'],
                   l_id=l['source'],l_page=l['page'],l_url=lkref['url'],l_sha=lkref['sha256'])
        for field,col in [('p','产量'),('s','销量')]:
            for site,value,half in [('z',float(z[col+'吨']),.5),('l',l[field],l[field+'h'])]:
                name = site+'_'+field
                prev = table[-1] if i%4 else {}
                row[name+'_ytd'],row[name+'_h'] = value,half
                row[name] = value-prev.get(name+'_ytd',0.)
                row[name+'_radius'] = half+prev.get(name+'_h',0.)
                if site=='z':
                    close(row[name],float(check[i][col+'吨']),1e-9)
        table.append(row)
    tail = read(STOCK)['sources']['zang_25']
    year = base/'机制诊断_20261219/仓储依据/原件'/tail['file']
    page_check(year,tail['sha256'],{16:['电池级碳酸锂1万吨/年88.08%'],
               29:['产量8808吨','销量8957吨'],32:['库存量吨88.00237.00','销售量吨8957.00','生产量吨8808.00']})
    return table


def quarter_change(row,prev,site):
    """Q3 minus Q2 requires the H1 endpoint twice."""
    name = site+'_p'
    require(row['quarter'].endswith('Q3') and prev['quarter']==row['quarter'][:-1]+'2','Q2 to Q3')
    point = row[name]-prev[name]
    radius = row[name+'_radius']+prev[name+'_radius']
    return point,point-radius,point+radius


def stops(table):
    q1,h,t = table[-3:]
    notice,permit,resume = (date.fromisoformat(PLAN[k]) for k in ('halt_notice','permit','restart'))
    require(notice<permit<resume,'Notice, license and actual restart')
    n = (notice-date(2025,7,1)).days+1
    capacity = PLAN['annual_design_ref']
    initial = 237
    stock = [initial+r['z_p_ytd']-r['z_s_ytd'] for r in (q1,h,t)]
    fourth = dict(p=8808-t['z_p_ytd'],s=8957-t['z_s_ytd'])
    close(stock[-1]+fourth['p']-fourth['s'],88)
    return dict(days_through_notice=n,days_full_between=(resume-notice).days-1,
                date_to_restart=(resume-permit).days,
                conditional_per_day_min=(t['z_p']-t['z_p_radius'])/n,
                historical_design_per_day=capacity/PLAN['operating_day_reference'],
                annual_rates=[v/capacity for v in (table[3]['z_p_ytd'],table[7]['z_p_ytd'],8808)],
                annual_disclosed=[1.2,1.1566,.8808],prelim_revision=h['z_p_ytd']-5350,
                plan_revision=8510-11000,conditional_stocks=stock,post_sample=fourth,
                decline=1-t['z_p']/h['z_p'],sales_decline=1-t['z_s']/h['z_s'])


def reconciliation(table,salt,rates,national):
    require(len(table)==11 and salt.shape==rates.shape==national.shape==(33,) and
            np.all((rates>.005)&(rates<.995)) and np.all(national>salt) and np.all(salt>0),'Panel')
    rows_out = []
    for i,row in enumerate(table):
        take = slice(i*3,i*3+3)
        a,w = salt[take],rates[take]
        z,l = row['z_p'],row['l_p']
        mass = float(a.sum())
        lo,hi = (float(mass/np.sum(a/(w+v))) for v in [-.005,.005])
        require(mass>z+l+row['z_p_radius']+row['l_p_radius'],'Both firms fit in quarterly tonnage')
        rows_out.append(dict(quarter=row['quarter'],salt=mass,national=float(national[take].sum()),
            z=z,l=l,other=mass-z-l,rate=mass/np.sum(a/w),low=lo,high=hi,implied_base=float(np.sum(a/w))))
    changes = []
    for i in (2,6,10):
        prev,current = rows_out[i-1:i+1]
        info = {s:quarter_change(table[i],table[i-1],s) for s in ('z','l')}
        q = current['salt']-prev['salt']
        other = [q-info['z'][k]-info['l'][k] for k in (0,2,1)]
        changes.append(dict(year=int(current['quarter'][:4]),z=list(info['z']),l=list(info['l']),
                  route_direction=int(np.sign(q)),national_direction=int(np.sign(current['national']-prev['national'])),
                  residual_direction=int(np.sign(other[0])) if other[1]*other[2]>0 else 0))
    left,right = rows_out[-2:]
    decline = left['salt']-right['salt']
    z,l = changes[-1]['z'],changes[-1]['l']
    require(decline>0,'Revisit orientation')
    summary = dict(quarter_changes=changes,lower_coverage=min((r['z']+r['l'])/r['salt'] for r in rows_out),
          upper_coverage=max((r['z']+r['l'])/r['salt'] for r in rows_out),
          z_fraction=-z[0]/decline,both_fraction=-(z[0]+l[0])/decline,
          both_bounds=[-(z[k]+l[k])/decline for k in (2,1)],rate_change=right['rate']-left['rate'],
          rate_range=[right['low']-left['high'],right['high']-left['low']],
          base_ratio=right['implied_base']/left['implied_base'],
          base_range=[(right['salt']/right[y])/(left['salt']/left[x])
                      for x,y in [('low','high'),('high','low')]])
    return summary,rows_out


def restrictions(table,salt,calendar):
    """Monthly output by firm, first Zangge then Lanke. Keep every shared YTD endpoint."""
    n = 3*len(table)
    require(salt.shape==(n,) and calendar in PLAN['cases'],'Polytope dimensions')
    a = [*np.hstack([np.eye(n),np.eye(n)])]
    b = list(salt)
    for i,row in enumerate(table):
        for shift,site in [(0,'z'),(n,'l')]:
            weight = np.zeros(n*2)
            weight[shift+12*(i//4):shift+3*(i+1)] = 1
            v,r = row[site+'_p_ytd'],row[site+'_p_h']
            a.extend((weight,-weight))
            b.extend((v+r,r-v))
    if calendar=='no_aug_sep':
        require(len(table)==11 and table[-1]['quarter']=='2025Q3','Suspension sample')
        for k in [31,32]:
            weight = np.zeros(n*2)
            weight[k] = 1
            a.append(weight)
            b.append(0.)
    return np.array(a),np.array(b)


def endpoint(poly,c):
    """Minimize over nonnegative paths. Verify both the primal and the dual with raw coefficients."""
    a,b = poly
    ans = linprog(c,A_ub=a,b_ub=b,bounds=(0,None),method='highs',
                  options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-10})
    require(ans.success and np.isfinite(ans.x).all(),'All paths infeasible or LP failure')
    x = ans.x
    y = ans.ineqlin.marginals
    violation = float(max(0.,(a@x-b).max(),-x.min()))
    dual = float(max(0.,y.max(),(a.T@y-c).max()))
    gap = float(abs(c@x-b@y))
    require(violation<EPS and dual<1e-11 and gap<TOL,'Endpoint quality')
    return x,dict(primal_t=violation,dual=dual,gap=gap)


def inner(p,q,z,kind):
    """Calendar residuals and the adjoint of monthly level changes."""
    design = routes.design(CALENDAR[1:],kind)
    u = np.column_stack((np.diff(np.log(p)),np.diff(np.log(q))))
    u -= design@np.linalg.lstsq(design,u,rcond=None)[0]
    den = np.linalg.norm(u[:,0])*np.linalg.norm(u[:,1])
    require(den>0 and np.isfinite(den),'Degenerate design')
    w = u[:,0]/(den*routes.pq.meanlog(q))
    h = np.r_[-w[0],w[:-1]-w[1:],w[-1]]
    close(float(h@z),float(w@np.diff(z)),1e-12)
    close(float(h@q),float(u[:,0]@u[:,1]/den),1e-12)
    return h,w


def identify(table,salt,p,q):
    records,vertices = [],[]
    for case in PLAN['cases']:
        poly = restrictions(table,salt,case)
        for design in DESIGNS:
            h,w = inner(p,q,salt,design)
            for site in SITES:
                c = np.concatenate([h if site in (label,'both') else np.zeros_like(h)
                                    for label in SITES[:2]])
                item = dict(case=case,design=design,site=site,total=float(h@q),salt=float(h@salt))
                for name,sign in [('low',1.),('high',-1.)]:
                    x,proof = endpoint(poly,c*sign)
                    val = float(c@x)
                    z,l = np.split(x,2)
                    remain = salt-z-l
                    target = {'zangge':z,'lanke':l,'both':z+l}[site]
                    close(val,float(w@np.diff(target)),TOL)
                    close(float(h@(remain+l+z)),item['salt'],TOL)
                    for i,m in enumerate(CALENDAR):
                        vertices.append(dict(case=case,design=design,site=site,extreme=name,
                                         month=m,z=z[i],l=l[i],remaining=remain[i]))
                    item[name] = val
                    item[name+'_check'] = proof
                records.append(item)
    return records,vertices


def validate(v):
    check_hashes(v,FILES)
    ref = read(REF)['sources']
    require(len(ref)==10 and len({d['sha256'] for d in ref.values()})==10
            and all(d['http']==200 and d['bytes']>0 and d['pdf_pages'] for d in ref.values()),
            'Document coverage')
    table = v['quarters']
    require([q['quarter'] for q in table]==QUARTERS and v['verified']==len(ref),'Quarter coverage')
    prior = read(COST)['files']
    for i,row in enumerate(table):
        require(row['z_page']==ZPAGES[i] and prior[row['z_id']]['sha256']==row['z_sha']
                and prior[row['z_id']]['url']==row['z_url'] and len(row['l_sha'])==64,
                'Source trace')
        for name in ('z_p','l_p','z_s','l_s'):
            prev = table[i-1] if i%4 else {}
            close(row[name]+prev.get(name+'_ytd',0),row[name+'_ytd'],1e-10)
            close(row[name+'_radius'],row[name+'_h']+prev.get(name+'_h',0),1e-10)
            require(row[name+'_radius']>0 and row[name]>0,'Reported point check')
    require(v['timing']==stops(table),'Timing provenance')
    rec = v['reconciliation']
    require(len(rec['quarter_changes'])==3 and
            0<rec['lower_coverage']<=rec['upper_coverage']<1 and
            rec['rate_range'][0]<=rec['rate_change']<=rec['rate_range'][1] and
            rec['base_range'][0]<=rec['base_ratio']<=rec['base_range'][1] and
            rec['both_bounds'][0]<=rec['both_fraction']<=rec['both_bounds'][1],'Interval ordering')
    for i,r in zip((2,6,10),rec['quarter_changes'],strict=True):
        require(r['year']==int(table[i]['quarter'][:4]) and
                all(r[k]==list(quarter_change(table[i],table[i-1],k)) for k in ('z','l')) and
                all(r[k] in (-1,0,1) for k in ('route_direction','national_direction','residual_direction')),
                'Quarterly comparisons')
    z,l = rec['quarter_changes'][-1]['z'],rec['quarter_changes'][-1]['l']
    close(rec['both_fraction'],rec['z_fraction']*(z[0]+l[0])/z[0],TOL)
    for i,bound in enumerate(rec['both_bounds']):
        k = 2-i
        close(bound,rec['z_fraction']*(z[k]+l[k])/z[0],TOL)
    prior = routes.validate(read(routes.OUT))
    reference = {r['design']:r for r in prior['rows'] if r['mode']=='monthly' and not r['omit']}
    order = [(r['case'],r['design'],r['site']) for r in v['bounds']]
    require(order==[(k,g,s) for k in PLAN['cases'] for g in DESIGNS for s in SITES],
            'Missing extrema')
    seen = {}
    for r in v['bounds']:
        design,site = r['design'],r['site']
        close(r['total'],reference[design]['all'],TOL)
        close(r['salt'],reference[design]['salt'],TOL)
        require(np.isfinite([r['high'],r['low']]).all() and r['low']<=r['high']+TOL,'Reversed endpoints')
        for k in ('low_check','high_check'):
            a = r[k]
            require(0<=a['primal_t']<EPS and 0<=a['dual']<1e-11 and 0<=a['gap']<TOL,'Solver residuals')
        if r['case']=='no_aug_sep':
            orig = seen['reported',design,site]
            require(r['low']>=orig['low']-TOL and r['high']<=orig['high']+TOL,'Nested support')
        if site=='both':
            a,b = [seen[r['case'],design,s] for s in SITES[:2]]
            require(a['low']+b['low']<=r['low']+TOL and a['high']+b['high']>=r['high']-TOL,
                    'Joint support')
        seen[r['case'],design,site] = r
    return v


def run(base,raw,out):
    sig = fingerprints(FILES)
    table = archive(base,raw)
    data = routes.pq.setup.po.sp.sc.panel(base)[2:]
    require([z['month'] for z in data]==CALENDAR,'Monthly coverage')
    def col(k):
        return np.array([float(z[k]) for z in data])
    p = col('monthly_spot')/col('cpi')
    q = col('book_t')
    salt = col('salt_t')
    rec,private = reconciliation(table,salt,col('salt_pct')/100,q)
    bounds,vertices = identify(table,salt,p,q)
    summary = validate(dict(sha256_lf=sig,verified=len(read(REF)['sources']),quarters=table,
                            timing=stops(table),reconciliation=rec,bounds=bounds))
    flat = [{k:v for k,v in t.items() if not k.endswith('_check')} for t in bounds]
    return finish(private_directory(out),summary,{'quarters.csv':table,'bridge.csv':private,
                                               'scores.csv':flat,'lp_not_observations.csv':vertices})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','raw','out','collect'):
        parser.add_argument('--'+key,type=Path)
    parser.add_argument('--publish',action='store_true')
    args = vars(parser.parse_args())
    refresh = args.pop('collect')
    publish = args.pop('publish')
    if refresh:
        require(not any(args.values()) and not publish,'Fetch separately')
        collect(refresh)
    else:
        if any(args.values()):
            require(all(args.values()),'Full local inputs required')
            result = run(**args)
            if publish:
                write_json(OUT,result)
        else:
            require(not publish,'Publish local run only')
            result = validate(read(OUT))
        print(len(result['quarters']),len(result['bounds']),result['timing'])
