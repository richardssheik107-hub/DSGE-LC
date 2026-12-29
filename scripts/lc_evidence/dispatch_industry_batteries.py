"""#871. Export timing is an outcome, not a proxy for new raw-material orders."""
import argparse
import calendar
from pathlib import Path
import numpy as np

from . import dispatch_industry_export_date as event
from .record import ROOT,VERIFY,read,require,digest,fingerprints,rows

REG = ROOT/'references/lc_evidence_dispatch_industry_batteries_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*event.FILES,event.PUBLIC,REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_batteries.py']
UPSTREAM = ['a6c05d2a45443bbe260c3f0e8dbfb8c964659cf9b0f3c2cd3b3d371280febabb',
            'babe7171eef36b485854128131522c23d51d40f07533b980f40aa490bb298204']
FIELDS = ('exports','sales','exports_power','sales_power')
W = np.array([[-1.,1.],[1.,-1.]])
TINY = 1.e-10


def signature():
    require(read(REG)['id']==871,'Frozen export contrast')
    return event.prior.basis.canonical(fingerprints(FILES))


def compare(x,r,d):
    # Years run down rows; earlier and later period run across columns.
    require(x.shape==r.shape==(2,2,2) and d.shape==(2,2) and np.all(d>0) and
            np.all(x>r) and np.all(r>=0) and np.isfinite(x).all(),'Ordered positive values and display radii')
    def pair(v,radius,sign):
        return [float(np.sum(W*sign*np.log(v+z*W*sign*radius))) for z in (-1,0,1)]
    q = np.array(pair(x[:,:,0],r[:,:,0],1))
    rev = np.array(pair(x[:,:,1],r[:,:,1],-1))
    by_day = q-np.sum(W*np.log(d))
    share = q+rev
    raw_ratio = x[:,:,0]/d
    reported_ratio = x[:,:,0]/x[:,:,1]
    for a,b in ((raw_ratio,by_day),(reported_ratio,share)):
        require(abs(np.log((a[1,0]/a[1,1])/(a[0,0]/a[0,1]))-b[1])<TINY,'Direct relative change')
    return dict(daily=by_day.tolist(),share=share.tolist())


def windows(values,group):
    x = values[:,:,:,2*group:2*group+2]
    months = x[:,:,0,:]
    days = np.array([[calendar.monthrange(year,m)[1] for m in range(1,7)] for year in (2025,2026)])
    q = months.reshape(2,2,3,2).sum(2)
    qdays = days.reshape(2,2,3).sum(2)
    direct = x[:,[2,5],1,:].copy()
    direct[:,1] -= direct[:,0]
    require(np.max(abs(q-direct))<=.25+TINY,'Monthly totals within display ranges of cumulative releases')
    result = dict(mid=compare(months[:,2:4,:],np.full((2,2,2),.05),days[:,2:4]),
                  qtr=compare(q,np.full((2,2,2),.15),qdays),
                  cumulative=compare(direct,np.broadcast_to(np.array([.05,.10])[None,:,None],(2,2,2)),qdays))
    # The cumulative ranges are conservative: Q2 is H1 less Q1.
    return result


def assessment(case):
    yes = {group:all(v[0]>TINY for v in row.values()) for group,row in case.items()}
    return dict(robust=yes,broad=all(yes.values()),march=bool(yes['mid']))


def values(lab):
    folder = lab/'夜间_20261229'
    paths = [folder/'电池出口2025'/'monthly.csv',folder/'电池出口'/'2026H1联盟月表.csv']
    tables = [rows(path,expected=sha) for path,sha in zip(paths,UPSTREAM,strict=True)]
    x = np.full((2,6,2,4),np.nan)
    records = []
    for y,(tab,p) in enumerate(zip(tables,paths,strict=True)):
        require([r['month'] for r in tab]==[f'{2025+y}-{i:02d}' for i in range(1,7)],'First six monthly releases')
        for j,r in enumerate(tab):
            if not y:
                source = p.parent/(r['primary']+'.html')
                url,h,when = r['primary_url'],r['primary_sha256'],r['release_date']
                require(r['classification']=='动力和其他电池','Retain older survey category')
                date_path = p.parent/(r['date_source']+'.html')
                date_url = r['date_url']
            else:
                source = p.parent/'原件'/r['source']
                url,h,when = r['source_url'],r['source_sha256'],r['public_evidence_by']
                require(r['unit']=='GWh' and '储能' in r['reporting_scope'],'Keep new survey label')
                date_path = p.parent/'原件'/r['availability_source']
                date_url = r['availability_url']
                require(digest(date_path)==r['availability_sha256'],'Timing article fingerprint')
            require(digest(source)==h and when[:7]>r['month'],'Source and subsequent disclosure')
            records.append(dict(month=r['month'],date=when,url=url,sha=h,date_url=date_url,date_sha=digest(date_path)))
            for scope in range(2):
                for k,field in enumerate(FIELDS):
                    if y:
                        key = ('ytd_' if scope else '')+field
                    else:
                        name = field.split('_')[0]
                        group = 'power' if field.endswith('_power') else 'total'
                        key = ('ytd_' if scope else 'month_')+name+'_'+group+'_gwh'
                    if r[key]:
                        x[y,j,scope,k] = float(r[key])
    require(np.isnan(x).sum()==4 and np.isnan(x[0,0,1]).all() and np.isfinite(x[:,:,0]).all()
            and np.min(x[:,:,0])>0.,'Missing January YTD retained separately')
    gaps = np.abs(np.cumsum(x[:,:,0],axis=1)-x[:,:,1])
    require(np.all(np.nan_to_num(gaps) <= .05*np.arange(2,8)[None,:,None]+TINY),'Publication precision for YTD totals')
    # Do not replace a reported ratio, even if it cannot be reconciled.
    printed = float(tables[1][1]['printed_export_share_pct'])
    m = x[1,1,0]
    discrepancy = (printed+.05)/100 < (m[0]-.05)/(m[1]+.05)
    return x,records,dict(months=12,missing_ytd=4,max_gwh=round(float(np.nanmax(gaps)),5),
                          published_share_discrepancy=bool(discrepancy))


def compute(lab):
    code = signature()
    x,records,coverage = values(lab)
    cases = {name:windows(x,i) for i,name in enumerate(('reported_total','power'))}
    a = dict(id=871,code=code,inputs=UPSTREAM,records=records,coverage=coverage,results=cases,
             status={key:assessment(case) for key,case in cases.items()})
    a['sha'] = event.prior.basis.canonical(a)
    return a


def verify(a):
    require(a['id']==871 and a['code']==signature() and a['inputs']==UPSTREAM and
            len(a['records'])==12 and a['coverage']['missing_ytd']==4 and
            a['sha']==event.prior.basis.canonical({k:v for k,v in a.items() if k!='sha'}),
            'Public source register and results')
    for row in a['records']:
        require(len(bytes.fromhex(row['sha']))==len(bytes.fromhex(row['date_sha']))==32
                and row['date'][:7]>row['month'],'Dated independent rows')
    for key in ('power','reported_total'):
        g = a['results'][key]
        require(set(g)=={'mid','qtr','cumulative'} and a['status'][key]==assessment(g),'Both comparisons')
        for block in g.values():
            require(set(block)=={'daily','share'} and
                    all(len(z)==3 and z[0]<=z[1]<=z[2] for z in block.values()),'Outer intervals')
    return a['status'],a['results']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Authorized originals needed')
    b = compute(a.lab) if a.lab else read(PUBLIC)
    print(verify(b))
    if a.publish:
        event.prior.basis.seal(PUBLIC,b)
