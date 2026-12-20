"""Battery-grade refining: 20 quarterly production/sales rows and monthly stock-flow constraints."""
import argparse
from datetime import date, datetime, timezone
from pathlib import Path
import re

from .record import (HERE, ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     private_directory, read, require, write_json)

META = ROOT/'references/lc_evidence_plant_event_20261220.json'
SPEC = HERE/'plant_event_scope.json'
OUT = VERIFY/'lc_evidence_plant_event_20261220.json'
GRADE = VERIFY/'lc_evidence_grade_match_20261220.json'
FILES = [Path(__file__).resolve(), META, SPEC, GRADE]
PLAN, SOURCES = read(SPEC), read(META)['sources']
YEARS = list(range(2020,2025))
MAX_QTY = max(PLAN['tonnage_half_width'])
YEARMAP = {2019:25,2020:25,2021:22,2022:21,2023:21,2024:22}


def collect(out):
    """Replay the public PDF list without replacing a previous archive."""
    import requests
    from hashlib import sha256
    root = private_directory(out)
    attempts = []
    for key,v in SOURCES.items():
        row = dict(key=key,utc=datetime.now(timezone.utc).isoformat(),url=v['url'])
        try:
            r = requests.get(v['url'],timeout=25)
            row.update(http=r.status_code,sha256=sha256(r.content).hexdigest(),size=len(r.content))
            valid = r.ok and r.content.startswith(b'%PDF')
            if valid:
                with (root/v['file']).open('xb') as f:
                    f.write(r.content)
            row['accepted'] = valid and row['sha256']==v['sha256']
        except requests.RequestException as e:
            row.update(accepted=False,reason=type(e).__name__)
        attempts.append(row)
    write_json(root/'replay.json',attempts)
    require(all(r['accepted'] for r in attempts),'Download missing or changed; keep replay.json')


def compact(s):
    return re.sub(r'\s+','',s).replace(',','')


def one(pattern,text):
    result = re.findall(pattern,text.replace(',',''))
    require(len(result)==1,'Expected one product row: '+pattern)
    return result[0]


def product(key,first,second,rest=''):
    label = key[:4]+'年第'+'一二三四'[int(key[-1])-1]+'季度主要经营数据公告'
    require('600367' in first and label in compact(first) and
            '产量（吨）销量（吨）营业收入（万元）' in compact(first),'Announcement: '+key)
    if key[:4]=='2025':
        require('碳酸锂' not in compact(first+second+rest),'Check new disclosure')
        return dict(period=key,production=None,sales=None,income=None,price=None,prior_price=None)
    q,s,r = one(r'电池级碳酸锂\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',first)
    p,prior = one(r'电池级碳酸锂\s+([\d.-]+)\s+([\d.]+)',second)
    require((p=='-')==(float(s)==0) and '不含税' in compact(first+second),'Price unit')
    return dict(period=key,production=float(q),sales=float(s),income=float(r),
                price=None if p=='-' else float(p),prior_price=float(prior))


def extract(folder):
    from pypdf import PdfReader
    bank = {}
    for key,src in SOURCES.items():
        p = folder/src['file']
        require(p.stat().st_size==src['bytes'] and digest(p)==src['sha256'],'Version: '+key)
        pdf = PdfReader(p)
        if src['role']=='missing_line':
            require(src['pages']==list(range(1,len(pdf.pages)+1)),'Inspect all missing pages')
        bank[key] = {i:pdf.pages[i-1].extract_text() for i in src['pages']}
    def check(key,page,*pieces):
        s = compact(bank[key][page])
        for part in pieces:
            require(part in s,'Anchor '+key+' p'+str(page)+': '+part)
    quarters = []
    for y in range(2020,2026):
        for i in range(1,5):
            k = f'{y}Q{i}'
            pp = bank[k]
            quarters.append(product(k,pp[1],pp[2],''.join(v for n,v in pp.items() if n>2)))
    annual = []
    for y,page in YEARMAP.items():
        q,s,i = one(r'电池级碳酸\s*锂\s*吨\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',bank[f'{y}A'][page])
        annual.append(dict(year=y,production=float(q),sales=float(s),stock=float(i)))
    check('2020A',19,'6000吨/年碳酸锂项目')
    check('2021A',22,'电池级碳酸锂产销量同比增加主要是由于下游需求增加')
    check('2022A',22,'原材料采购难度大')
    check('2023A',21,'电池级碳酸锂产销量同比减少主要是由于原材料短缺')
    check('2025A',25,'子公司碳酸锂')
    check('2025A',32,'工业级碳酸锂')
    check('2022risk',1,'电池级碳酸锂产能为6000吨/年','200-300吨/月','1937吨','1423吨')
    check('2022risk',3,'工业级碳酸锂提纯生产电池级碳酸锂')
    check('IR20220510_1213298794',2,'176吨','630.5吨','工艺路线尚未完全贯通','采购难度加大')
    check('IR20230518_1216841875',2,'通过采购工业级碳酸锂提纯生产电池级碳酸锂')
    check('2023issue',97,'电池级碳酸锂产能（万吨）0.600.600.60',
          '产能利用率24.03%35.22%17.95%','平均售价（元）374979.0190881.0134272.53',
          '销售收入（万元）56654.8318666.963920.78')
    check('2023issue',98,'原材料采购困难','大龙锰业资金短缺','平均产能利用率仅为25.73%')
    check('2023issue',119,'公司采购价格3672537903830427')
    check('2023raise',58,'工业级碳酸锂3672537903830427','工业级碳酸锂58349.0032.6917021.9511.583903.204.12')
    check('2023issue',120,'电池级碳酸锂7.3719.83-19.20')
    check('2023issue',121,'碳酸锂产品12.49','库存水平','通常不超过一周','安全库存','通常不超过一个月')
    check('2023issue',125,'截至2023年3月末')
    check('2023issue',126,'期后销售金额','电池级碳酸锂3680.243680.24100.00%')
    contracts = [('2021-03-17',28,7.12,7.12),('2021-09-15',44.99,13.13,13.27),
                 ('2022-04-12',21.06,38.82,40.71)]
    for t,q,p,m in contracts:
        day = date.fromisoformat(t)
        check('2023issue',152,f'{day.year}年{day.month}月{day.day}日',
              f'{q}吨工业级碳酸锂',f'采购单价为{p}万元/吨',f'平均单价为{m}万元/吨')
    return dict(quarters=quarters,annual=annual,
                transactions=[dict(date=t,tonnes=q,unit_10k=p,benchmark_10k=m) for t,q,p,m in contracts],
                capacity=[dict(year=2020+i,tonnes=6000,utilization_pct=u,
                               purchase_yuan=pc,sales_yuan=ps,revenue_10k=inc,gross_margin_pct=g)
                          for i,(u,pc,ps,inc,g) in enumerate([(17.95,30427,34272.53,3920.78,-19.20),
                            (35.22,79038,90881.01,18666.96,19.83),(24.03,367253,374979.01,56654.83,7.37)])],
                orders_2022_10k=12.49,inventory_value_2022_10k=3680.24,subsequent_pct=100.)


def revenue_check(s,r,p):
    if not s:
        require(not r and p is None,'Sale-free income')
        return None
    require(s>0 and r>0 and p>0,'Price domain')
    dr = PLAN['revenue_half_width_10k']
    dp = PLAN['quote_half_width']
    return max(0.,(s-MAX_QTY)*(p-dp)-(r+dr)*10000,(r-dr)*10000-(s+MAX_QTY)*(p+dp))


def accounts(source):
    annual,quarter=source['annual'],source['quarters']
    require([t['year'] for t in annual]==[2019,*YEARS] and
            [q['period'] for q in quarter]==[f'{y}Q{i}' for y in range(2020,2026) for i in range(1,5)],
            'No gaps')
    require(all(all(q[k] is None for k in ('production','sales','income','price','prior_price'))
                for q in quarter[20:]),'No imputation')
    checks,flows = [],[]
    for j,year in enumerate(YEARS):
        group = quarter[4*j:4*j+4]
        before = annual[j]['stock']
        end = annual[j+1]
        for key in ('production','sales'):
            close(sum(x[key] for x in group),end[key],1e-10)
        inv = before
        capacity = source['capacity'][j] if year<=2022 else None
        if capacity:
            require(capacity['year']==year and capacity['tonnes']==6000 and
                    abs(end['production']/60-capacity['utilization_pct'])<=.005 and
                    abs(sum(q['income'] for q in group)-capacity['revenue_10k'])<=2.005,'Annual validation')
        for pos,q in enumerate(group):
            require(q['production']>=0 and q['sales']>=0,'Negative quantity')
            if year>2020:
                close(q['prior_price'],quarter[4*j+pos-4]['price'],1e-9)
            inv += q['production']-q['sales']
            require(inv>=0,'Negative inferred inventory')
            gap = revenue_check(q['sales'],q['income'],q['price'])
            flows.append(dict(**q,closed_end=inv,arithmetic_gap_yuan=gap,
                              required_prior_t=max(0.,q['sales']-q['production']-2*MAX_QTY),
                              load_pct=q['production']/15 if capacity else None))
        close(inv,end['stock'],1e-10)
        checks.append(dict(year=year,opening=before,produced=end['production'],sold=end['sales'],closing=inv,
                           net=before+end['production']-end['sales']-inv))
    return checks,flows

def balance(annual,flows,alpha,delta):
    """An optimistic lower bound. No scheduling restrictions, returns netted in sales."""
    import numpy as np
    from scipy.optimize import linprog

    n = 3*len(flows)
    require(len(annual)*12==n and n and 0<alpha<=1 and delta>=0,'Support')
    # Initial and end-of-month inventory, production, sales, extra inflows, free disposal.
    m = 5*n+1
    eye = np.eye(m)
    inv = eye[:n+1]
    prod,sold,inflow,dispose = eye[n+1:].reshape(4,n,m)
    eq = inv[1:]-alpha*inv[:-1]-prod+sold-inflow+dispose
    limits,upper = [],[]
    def interval(a,x):
        limits.extend([a,-a])
        upper.extend([x+delta,-max(x-delta,0.)])
    interval(inv[0],annual[0]['opening'])
    for i,a in enumerate(annual):
        interval(inv[12*(i+1)],a['closing'])
        if i:
            close(annual[i-1]['closing'],a['opening'])
        for block,key in ((prod,'produced'),(sold,'sold')):
            interval(block[i*12:(i+1)*12].sum(axis=0),a[key])
    for i,z in enumerate(flows):
        for block,key in ((prod,'production'),(sold,'sales')):
            interval(block[i*3:(i+1)*3].sum(axis=0),z[key])
    mat = np.stack(limits)
    obj = inflow.sum(axis=0)
    sol = linprog(obj,A_ub=mat,b_ub=upper,A_eq=eq,b_eq=np.zeros(n),bounds=(0,None),method='highs')
    require(sol.success,'Stock-flow LP failed')
    err = max(abs(eq@sol.x).max(),(mat@sol.x-upper).max(),-sol.x.min())
    y,z = sol.ineqlin.marginals,sol.eqlin.marginals
    dual = max(y.max(),(mat.T@y+eq.T@z-obj).max(),abs(y@upper-sol.fun))
    require(max(err,dual)<1e-7,'Numerical certificate')
    i,q,s,x,w = [v@sol.x for v in [inv,prod,sold,inflow,dispose]]
    close(i[-1]-i[0]-q.sum()+s.sum()+w.sum()+(1-alpha)*i[:-1].sum(),sol.fun,1e-7)
    path = [dict(alpha=alpha,delta=delta,t=j,open_t=i[j],close_t=i[j+1],output_t=q[j],
                 sales_t=s[j],other_in_t=x[j],other_out_t=w[j]) for j in range(n)]
    return dict(alpha=alpha,half_width=delta,minimum_inflow_t=float(sol.fun)),path


def quarter_market(base,flows):
    """No price interpolation, no logging zero quantities. Only aggregate moments leave the machine."""
    import numpy as np
    from .record import months,rows
    data = rows(base/'传导检验_20261220/品级匹配/source.csv',read(GRADE)['local_sha256']['source.csv'])
    require([z['month'] for z in data]==months('2020-01','2025-09'),'Grade panel')
    result = []
    for i,r in enumerate(flows):
        part = data[3*i:3*i+3]
        require(r['period']==part[0]['month'][:4]+'Q'+str(i%4+1),'Calendar match')
        price = np.array([float(z['price_B']) for z in part])
        defl = np.array([float(z['deflator']) for z in part])
        total = sum(float(z['total']) for z in part)
        battery = sum(float(z['volume_B']) for z in part)
        require(min(total,battery)>0 and np.min(price)>0 and np.min(defl)>0,'Positive market')
        result.append(dict(period=r['period'],spot=float(price.mean()),real=float((price/defl).mean()),
                           national=total,battery=battery,plant=r['production'],sales=r['sales'],
                           price=r['price'],gap=r['arithmetic_gap_yuan']))
    def diff(k,log=False):
        x = np.array([r[k] if r[k] is not None else np.nan for r in result])
        return np.diff(np.log(x) if log else x)
    stats = []
    for window,first in [('full',0),('late',12)]:
        for p,q,log in [('spot','price',True),('price','plant',False),('price','sales',False),
                        ('real','national',True),('real','battery',True),('real','national',False),
                        ('real','battery',False),('real','plant',False),
                        ('real','sales',False),('battery','plant',False),('plant','sales',False)]:
            # Price columns always use log changes. Align national / plant quantity differences in tonnes.
            a = diff(p,p in ('spot','price','real'))
            b = diff(q,log)
            mask = (np.arange(len(a))>=first)&np.isfinite(a)&np.isfinite(b)
            if 'price' in (p,q):
                clean = np.asarray([r['gap']==0 for r in result])
                samples = [('as_reported',mask),('amount_consistent',mask&clean[1:]&clean[:-1])]
            else:
                samples=[('as_reported',mask)]
            for sample,use in samples:
                x,y = a[use],b[use]
                require(len(x)>=3 and min(x.std(),y.std())>0,'Support')
                same = int((x*y>0).sum())
                corr = float(np.corrcoef(x,y)[0,1])
                loo = [float(np.corrcoef(np.delete(x,i),np.delete(y,i))[0,1]) for i in range(len(x))]
                stats.append(dict(window=window,x=p,y=q,log_x=p in ('spot','price','real'),log_y=log,sample=sample,n=len(x),
                                  same=same,opposite=int((x*y<0).sum()),corr=corr,
                                  loo_min=min(loo),loo_max=max(loo)))
    return stats,result


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and len(SOURCES)==36 and
            all(z['url'].startswith('https://static.cninfo.com.cn/finalpage/') and
                len(z['sha256'])==64 and z['pages'] for z in SOURCES.values()),'Archive')
    yearly,flows = accounts(v['source'])
    require(yearly==v['years'] and flows==v['flows'],'Published figures')
    require([(r['alpha'],r['half_width']) for r in v['lp']]==
            [(a,d) for a in PLAN['alpha'] for d in PLAN['tonnage_half_width']],'LP coverage')
    for r in v['lp']:
        expected,_ = balance(yearly,flows,r['alpha'],r['half_width'])
        close(expected['minimum_inflow_t'],r['minimum_inflow_t'],1e-7)
    require(len(v['market'])==28 and len({(t['window'],t['x'],t['y'],t['log_y'],t['sample'])
            for t in v['market']})==28,'Count')
    for r in v['market']:
        n = 19 if r['window']=='full' else 7
        if 'price' in (r['x'],r['y']):
            n -= 1  # One quarter with no sales
            if r['window']=='full' and r['sample']=='amount_consistent':
                n -= 4  # Two isolated rows, both adjacent differences removed
        require(r['n']==n and r['log_x']==(r['x'] in ('spot','real','price')),'Change set')
        require(3<=r['n']<=(19 if r['window']=='full' else 7) and
                0<=r['same']+r['opposite']<=r['n'] and abs(r['corr'])<=1 and
                -1<=r['loo_min']<=r['loo_max']<=1,'Market evidence')
    return v


def run(folder,base,out):
    sig = fingerprints(FILES)
    src = extract(folder)
    years,flows = accounts(src)
    lp,paths = [],[]
    for a in PLAN['alpha']:
        for d in PLAN['tonnage_half_width']:
            row,path = balance(years,flows,a,d)
            lp.append(row)
            paths.extend(path)
    market,joined = quarter_market(base,flows)
    rec = validate(dict(sha256_lf=sig,plan=PLAN,source=src,years=years,flows=flows,lp=lp,market=market))
    return finish(private_directory(out),rec,{'quarters.csv':flows,'yearly.csv':years,
              'coverage.csv':src['quarters'],'purchases.csv':src['transactions'],
              'capacity.csv':src['capacity'],'monthly_lp_witness_not_data.csv':paths,'bounds.csv':lp,
              'market.csv':joined,'moments.csv':market})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','base','out','collect'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    dirs = (args.folder,args.base,args.out)
    if args.collect:
        require(not any(dirs) and not args.publish,'Separate archive')
        collect(args.collect)
    else:
        require(all(dirs) or (not any(dirs) and not args.publish),'Complete private paths')
        z = run(*dirs) if all(dirs) else validate(read(OUT))
        if args.publish:
            write_json(OUT,z)
        print(len(z['flows']),z['lp'])
