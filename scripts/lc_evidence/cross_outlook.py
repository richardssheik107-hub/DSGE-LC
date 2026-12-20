"""Price, output and production outlooks across three reporting systems."""
import argparse
from pathlib import Path

import numpy as np

from . import association_check as ac, outlook as survey, outlook_endpoints as time
from .record import (HERE,ROOT,VERIFY,check_hashes,close,digest,finish,fingerprints,mapped,
                     measurement,months,private_directory,read,require,rows,write_json)

NAME = 'lc_evidence_cross_outlook_20261220.json'
REF,OUT = ROOT/'references'/NAME,VERIFY/NAME
SPEC = HERE/'cross_outlook_scope.json'
PLAN = read(SPEC)
FILES = [SPEC,Path(__file__).resolve(),REF,ac.OUT,ac.REF,HERE/'association_check.py',
         HERE/'outlook.py',survey.OUT,HERE/'outlook_endpoints.py',time.OUT]
VERSIONS = [*PLAN['fixed'],'printed','original_rate']


def archived(path):
    ref = read(REF)
    d = {k:rows(path/k,v) for k,v in ref['private_sha256'].items()}
    for r in d['sources.csv']:
        require(digest(path/r['local'])==r['sha256'],'Raw source')
    archive = mapped(d['archive.csv'],'code')
    out = d['monthly.csv']
    require([r['month'] for r in out]==months(*PLAN['window']),'Window')
    for r in ref['sources']:
        require(all(archive[r['code']][k]==v for k,v in r.items()),'Source dates')
    for i,r in enumerate(out):
        a,f = archive[r['actual_code']],archive[r['plan_code']]
        require(f['plan_month']==r['month']==a['month']==f['reported'][:7]<a['reported'][:7]
                and r['reported']==a['reported'] and r['plan_reported']==f['reported']
                and a['sha256']==r['sha256'] and f['sha256']==r['plan_sha256']
                and (not i or out[i-1]['actual_code']==r['plan_code']), 'Forecast date')
        for z,k,h in [(a,'actual_t','actual_t'),(f,'actual_t','prior_t'),(f,'planned_t','planned_t')]:
            close(float(z[k]),float(r[h]))
        require(r['actual_is_forecast']=='False' and r['plan_is_forecast']=='True'
                and bool(r['old_t'])==bool(r['old_pct'])==(r['sample_changed']=='True'),'Vintage')
    return out


def envelope(x,versions,ref,dates,calendar):
    def clean(v):
        return survey.demean(dates,v,calendar)
    p,y = clean(x),clean(ref)
    s = np.linalg.norm(p)*np.linalg.norm(y)
    require(s>0 and versions.shape[1]==len(dates) and np.isfinite(versions).all(),'Scale')
    r = p@ref/s
    close(r,p@y/s,1e-11)
    vals = p*versions/s
    lo,hi = vals.min(axis=0),vals.max(axis=0)
    for a,b in ((lo,np.argmin),(hi,np.argmax)):
        choice = versions[b(vals,axis=0),np.arange(len(dates))]
        close(p@clean(choice)/s,a.sum(),1e-11)
    return [float(v) for v in (r,lo.sum(),hi.sum())]


def relate(p,y,f):
    x,z,w = map(ac.centered,(p,y,f))
    denom = np.linalg.norm(x)*np.linalg.norm(z)
    require(denom>0,'Scale')
    c = float(x@w/denom)
    d = float(x@(z-w)/denom)
    total = ac.coef(p,y)
    close(c+d,total)
    return dict(total=total,forecast=c,remainder=d,r=ac.coef(y,f),
                mae=float(abs(np.expm1(y)-np.expm1(f)).mean()*100),
                flat=float(abs(np.expm1(y)).mean()*100))


def compare(panel):
    x = np.array([r['real'] for r in panel])
    f = np.array([r['plan'] for r in panel])
    def series(k):
        return np.array([r[k] for r in panel])
    different = all(r['smm'] is not None for r in panel)
    t = {}
    for k in VERSIONS:
        y = series(k)
        stats = relate(x,y,f)
        stats['smm'] = relate(x,y,series('smm')) if different else None
        scores = [relate(np.delete(x,i),np.delete(y,i),np.delete(f,i)) for i in range(len(x))]
        stats['leave'] = {h:[min(r[h] for r in scores),max(r[h] for r in scores)]
                          for h in ['total','forecast','remainder','r']}
        t[k] = stats
    return dict(n=len(panel),cases=t,price_plan=ac.coef(x,f),
        forecasts=ac.coef(f,series('smm')) if different else None)


def validate(v):
    check_hashes(v,FILES)
    ref = read(REF)
    require(len(ref['sources'])==33 and all(r['source_url'].startswith('https://')
            and len(r['sha256'])==64 for r in ref['sources']),'Record')
    require(v['expansion']==['2024-05','2024-11','2025-02'] and v['no_pct']==['2024-11']
            and len(v['boxes'])==6, 'Changes')
    for tag,n in zip(('all','overlap','no_expansion','before_tail'),(17,11,14,15),strict=True):
        c = v['panels'][tag]
        require(c['n']==n and list(c['cases'])==VERSIONS, 'Panel')
        for k,t in c['cases'].items():
            for z in (t,t['smm']) if tag=='overlap' else [t]:
                close(z['total'],z['forecast']+z['remainder'])
                require(-1<=z['r']<=1 and z['mae']>=0 and z['flat']>=0,'Forecast')
    for z in v['boxes']:
        r,lo,hi = z['range']
        require(lo-1e-11<=r<=hi+1e-11, 'Reference interval')
    for k,a in v['timing'].items():
        for j,t in a['cells'].items():
            close(np.sum(t),a['total'][j])
    check = ac.validate(read(ac.OUT))['panels']['published']['results']
    for k in ('other','first','book'):
        close(check[k]['r'],v['panels']['all']['cases'][k]['total'])
    return v


def run(base,lab,folder,out):
    raw = archived(lab/'Mysteel')
    clock = rows(folder/'clock.csv',read(survey.OUT)['local_sha256']['clock.csv'])
    master = mapped(clock,'month')
    daily = {}
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    for a in measurement(home,'daily_local.csv','计算结果'):
        if a['P']:
            daily.setdefault(a['date'][:7],[]).append((a['date'],float(a['P'])))
    panel,legs = [],[]
    for a,b in zip(raw,ac.records(lab),strict=True):
        m = a['month']
        r = master[m]
        stamp = a['plan_reported'][:10]
        p = daily[m]
        parts = time.endpoints(daily[archive_previous(a)],p,stamp,float(r['deflator']))
        close(parts.sum(),float(r['real']))
        legs.append(parts)
        base_t = float(a['prior_t'])
        require(m==b['month'] and base_t>0,'Alignment')
        panel.append(dict(month=m,stamp=stamp,split=p[0][0]<stamp<p[-1][0],real=float(r['real']),
            plan=np.log(float(a['planned_t'])/base_t),tons=np.log(float(a['actual_t'])/base_t),
            linked=np.log(float(a['old_t'] or a['actual_t'])/base_t),
            printed=np.log1p(float(a['actual_pct'])/100),original_rate=np.log1p(float(a['old_pct'] or a['actual_pct'])/100),
            first=np.log1p(float(r['actual_pct'])/100),book=float(r['book']),other=np.log1p(b['pct']/100),
            smm=np.log1p((float(r['low'])+float(r['high']))/200) if r['low'] else None,expanded=bool(a['old_t']),
            source=a['source_url'],forecast_url=a['plan_url']))
    require([r['month'] for r in panel if r['smm'] is not None]==months(*PLAN['signed']),'Dual forecasts')
    panels = {k:compare(z) for k,z in dict(all=panel,overlap=panel[:11],no_expansion=[
        r for r in panel if not r['expanded']],before_tail=panel[:-2]).items()}
    boxes = []
    for key,n in [('book',17),('book',34),('first',34)]:
        t = clock[-n:]
        p = np.array([float(v['real']) for v in t])
        y = np.array([float(v['book']) if key=='book' else np.log1p(float(v['actual_pct'])/100) for v in t])
        versions = np.array([np.r_[y[:-17],[r[k] for r in panel]] for k in VERSIONS])
        for calendar in (False,True):
            boxes.append(dict(key=key,n=n,calendar=calendar,
                range=envelope(p,versions,y,[v['month'] for v in t],calendar)))
    timing = {}
    for k in ('all','strict'):
        ids = [i for i,r in enumerate(panel) if k=='all' or r['split']]
        a = np.array(legs)[ids]
        a -= a.mean(axis=0)
        p = a.sum(axis=1)
        f = ac.centered([panel[i]['plan'] for i in ids])
        matrix,total = {},{}
        for h in ('linked','tons','first','other'):
            y = ac.centered([panel[i][h] for i in ids])
            total[h] = ac.coef(p,y)
            matrix[h] = (a.T@np.column_stack([f,y-f])/(np.linalg.norm(p)*np.linalg.norm(y))).tolist()
        timing[k] = dict(n=len(ids),cells=matrix,total=total)
    def pick(key,val):
        return [r['month'] for r in raw if r[key]==val]
    v = validate(dict(sha256_lf=fingerprints(FILES),expansion=pick('sample_changed','True'),
        actual_conflict=pick('level_rate_compatible','False'),plan_conflict=pick('plan_rate_compatible','False'),
        no_pct=pick('planned_pct',''),panels=panels,boxes=boxes,timing=timing))
    return finish(private_directory(out),v,{'matched.csv':panel,'dates.csv':[
        dict(month=r['month'],**dict(zip(time.LABELS,a,strict=True))) for r,a in zip(panel,legs,strict=True)]})


def archive_previous(a):
    m = a['plan_code'][:6]
    return m[:4]+'-'+m[4:]


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','lab','folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    params = vars(cli.parse_args())
    publish = params.pop('publish')
    if any(params.values()):
        require(all(params.values()),'Local files')
        result = run(**params)
        if publish:
            write_json(OUT,result)
    else:
        require(not publish,'Full run required')
        result = validate(read(OUT))
    print(result['boxes'])
    for k,t in result['panels'].items():
        print(k,t['n'],*[round(t['cases'][v]['total'],3) for v in VERSIONS])
