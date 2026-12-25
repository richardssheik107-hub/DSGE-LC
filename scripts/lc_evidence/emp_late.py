"""Section 326: predeclared late Tonghui check plus two separate retrospective measurements."""
import argparse
from calendar import monthrange
from datetime import date
from pathlib import Path
import re
from urllib.parse import urljoin

from . import emp_late_chart as chart, emp_routes as prior, production_followup as th
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)

REG = ROOT/'references/lc_evidence_emp_late_20261225.json'
RULE = ROOT/'references/lc_evidence_emp_late_plan_20261225.json'
EA = ROOT/'references/lc_evidence_sc_denominator_20261225.json'
OUT = VERIFY/REG.name
FILES = [REG,RULE,EA,prior.OUT,prior.REF,th.REG,th.OUT,Path(prior.__file__),Path(th.__file__),
         Path(chart.__file__),Path(__file__).resolve()]
TAPE = '149c01f2fccc9178cfb05a70e6c8e9234698ad1338e429c17c44a172b24384e0'
RULES = read(RULE)
TARGET = RULES['targets']
BEGIN = RULES['history_end']
FIELDS = [*th.ROUTES,'total',*th.RATES]
ART = ['th_targets.csv','th_editions.csv','hc_secondary.csv','comparison.csv','ea_bounds.csv']


def protocol():
    refs = read(REG)
    require(digest(RULE,True)==refs['plan_sha256_lf']==TAPE and
            RULES['history_sha256']==read(prior.OUT)['local_sha256']['routes.csv'] and
            TARGET==months('2026-07','2026-11'), 'June cutoff or plan')
    return refs


def archive(src, old, refs):
    from bs4 import BeautifulSoup
    for key,meta in refs['sources'].items():
        rec = src/(key+'.json')
        path = src/meta['file']
        require(digest(rec)==meta['receipt_sha256'] and
                all(meta[k]==v for k,v in read(rec).items()) and
                path.stat().st_size==meta['size'] and digest(path)==meta['sha256'] and
                meta['url']==meta['final_url'] and meta['status']==200,'Retrieval '+key)
    # Do not follow or interpret an interstitial as research data. The saved prior
    # published listing contains the links to both later reports.
    require(b'WebShieldSessionVerify' in (src/'week1.html').read_bytes(), 'Excluded request')
    archived = read(th.REG)['sources']
    require(digest(old/'week1.html')==archived['week1']['sha256'] and
            archived['week1']['url']==RULES['listing'], 'Original public directory')
    page = th.Links()
    page.feed((old/'week1.html').read_text(encoding='utf8'))
    page.close()
    hc = {}
    for key in refs['directories']['HC']:
        html = BeautifulSoup((src/(key+'.html')).read_bytes(),'html.parser')
        for link in html.find_all('a',href=True):
            text = link.get_text(strip=True)
            if '碳酸锂' in text and link['href'].endswith('.pdf'):
                hc[urljoin('https://www.hicend.com',link['href'])] = text[-10:]
    chosen = dict(th0828=archived['th0828'])
    for key,m in refs['sources'].items():
        if m.get('agency')=='HC':
            require(hc[m['url']]==m['index_date']==m['issue'], 'Hicend date')
        if m.get('agency')=='TH':
            chosen[key] = m
    require(max(hc.values())=='2026-12-18' and set(k for k in page.weekly if k>'2026-07-31')==
            {m['issue'] for m in chosen.values()}, 'Available late issues')
    for m in chosen.values():
        require(page.weekly[m['issue']]==m['url'] and page.posted[m['issue']]==m['index_date'],
                'Tonghui listing date')
    return chosen


def history(cut):
    panel = rows(cut/'routes.csv', RULES['history_sha256'])
    require([x['month'] for x in panel]==months('2023-01',BEGIN), 'History only')
    series = {}
    for r in panel:
        z = {k:int(r[k+'_t']) for k in (*th.ROUTES,'total')}
        z.update({a:int(r[k+'_pct']) for a,k in zip(th.RATES,prior.ROUTES,strict=True)})
        series[r['month']] = z
    weights = {}
    for name,bounds in RULES['weights'].items():
        z = [series[t] for t in months(*bounds)]
        amount = [sum(r[k] for r in z) for k in prior.ROUTES]
        weights[name] = [a/sum(amount) for a in amount]
    return series, weights


def document(path,meta):
    require(digest(path)==meta['sha256'],'Report original')
    doc = th.pages(path)
    issue = date.fromisoformat(meta['issue'])
    require(re.search(fr'{issue.year}年0?{issue.month}月0?{issue.day}日',''.join(doc[0].split())),
            'Dated cover')
    return doc


def grade_report(path,meta):
    """In September and November the four route labels are a chart legend only."""
    doc = document(path,meta)
    q, u = doc[meta['page']-1:meta['page']+1]
    require('总产量同比环比电池级工业级' in ''.join(q.split()) and
            '碳酸锂氢氧化锂锂辉石锂云母盐湖' in ''.join(u.split()) and
            all('SMM、iFinD、通惠期货研发部' in ''.join(page.split()) for page in (q,u)),
            'Do not parse grades as routes')
    def parse(page):
        result = {}
        for line in page.splitlines():
            hit = th.DATE.search(line)
            if not hit:
                continue
            y,m,d = map(int,hit.groups()[:3])
            t = f'{y}-{m:02}'
            cells = hit[4].split()
            require(t not in result and d==monthrange(y,m)[1] and len(cells)==5 and
                    t<meta['issue'][:7], 'Closed monthly grade table')
            result[t] = cells
        require(list(result)==months(min(result),meta['month_end'])[::-1], 'Grade extent')
        return result
    qty,rate = parse(q), parse(u)
    require(list(qty)==list(rate) and len(qty)==29,'Matching rate table')
    result = {}
    for t,z in qty.items():
        total = int(z[0])
        require(total==sum(map(int,z[-2:])) and all(0<int(a)<=100 for a in rate[t][-3:]),
                'Grade identity and rate validity')
        result[t] = dict(total=total, **dict(zip(th.RATES,map(int,rate[t][-3:]),strict=True)))
    return result


def tonghui(src,old,meta,past):
    first = meta['th0828']
    require(digest(old/first['file'])==first['sha256'], 'August original')
    data = {'th0828':th.report(old/first['file'],first)}
    for key,m in meta.items():
        if key!='th0828':
            data[key] = grade_report(src/m['file'],m)
    versions, selected, logs = [], {}, {}
    for key,edition in data.items():
        common = sorted(past.keys()&edition.keys())
        checks, differences = 0,0
        for t,z in sorted(edition.items()):
            m = meta[key]
            row = {k:z.get(k,'') for k in FIELDS}
            versions.append(dict(report=key,issue=m['issue'],posted=m['index_date'],month=t,
                                 complete=all(k in z for k in FIELDS),**row))
            if t in past:
                for field in FIELDS:
                    if field in z:
                        checks += 1
                        differences += int(z[field]!=past[t][field])
        logs[key] = dict(common=len(common),fields=checks,differences=differences,last=max(edition))
    require(data['th0911']==data['th1109'], 'Recheck grade and utilization revisions')
    details, comparison, access = [], {}, {}
    for t in TARGET:
        order = sorted((k for k,ed in data.items() if t in ed), key=lambda k:meta[k]['issue'])
        complete = [k for k in order if all(f in data[k][t] for f in FIELDS)]
        key = (complete or order or [''])[0]
        v = data[key][t] if key else {}
        comparison[t] = dict(complete=complete, available=order, selected=key, missing=[
            f for f in FIELDS if f not in v], changes=sum(
                v[f]!=data[k][t][f] for k in order for f in FIELDS if f in data[k][t] and f in v))
        details.append(dict(month=t,report=key,issued=meta[key]['issue'] if key else '',
                            posted=meta[key]['index_date'] if key else '',
                            status='paired' if complete else 'grade_total_and_rates' if key else 'missing',
                            **{k:v.get(k,'') for k in FIELDS}))
        if complete:
            selected[t] = [v[k] for k in prior.ROUTES]
        if key:
            access[t] = v
    require(all(data[c[0]][t]==data[c[-1]][t] for t,row in comparison.items()
                if (c:=row['complete'])), 'First and latest paired editions')
    return selected, access, details, versions, dict(cross_history=logs,availability=comparison)


def hicend(src,refs):
    levels,printed,editions = {},{},{}
    for key,m in refs['sources'].items():
        if m.get('agency')!='HC':
            continue
        text = document(src/m['file'],m)[m['page']-1]
        body = ''.join(text.split())
        require('指标锂辉石锂云母盐湖回收' in body and '海证期货研究所' in body and
                'SMM' in body and 'Mysteel' in body, 'Hicend units and legend')
        t = m['month_end']
        require(t not in levels and t<m['issue'][:7], 'Prior month only')
        for field,table in [(f'{int(t[-2:])}月产量（吨）',levels),('环比增量（吨）',printed)]:
            raw, = [line.split(field)[1].strip().split() for line in text.splitlines() if field in line]
            require(len(raw)==4,'Four printed entries')
            table[t] = list(map(int,raw))
        require(min(levels[t])>0,'Positive levels')
        editions[t] = key
    require(sorted(levels)==[BEGIN,*TARGET],'Supplemental calendar')
    output,misaligned = [],{}
    for i,t in enumerate([BEGIN,*TARGET]):
        m = refs['sources'][editions[t]]
        d = [q-q0-change for q,q0,change in
             zip(levels[t],levels[[BEGIN,*TARGET][i-1]],printed[t],strict=True)] if i else ['']*4
        if i:
            misaligned[t] = sum(x!=0 for x in d)
        output.append(dict(month=t,report=editions[t],issue=m['issue'],page=m['page'],
            **{k+suf:v for suf,values in [('_t',levels[t]),('_reported_delta',printed[t]),
                                          ('_gap',d)] for k,v in zip(th.ROUTES,values,strict=True)}))
    return levels,output,misaligned


def assess(levels,dates,weights,group,log):
    results = {name:[] for name in weights}
    opposed, ties = 0,0
    for i,t in enumerate(dates[1:]):
        prev = dates[i]
        require(len(months(prev,t))==2, 'No spliced changes')
        a,b = levels[prev][:3],levels[t][:3]
        d = [(s-r) for r,s in zip(a,b,strict=True)]
        opposed += d[0]*sum(d[1:])<0
        ties += d[0]*sum(d[1:])==0
        for name,w in weights.items():
            z = [q/sum(b)-x for q,x in zip(b,w,strict=True)]
            tv = sum(map(abs,z))/2
            results[name].append((tv,z[0]))
            log.append(dict(sample=group,month=t,reference=name,tv=tv,sc_gap=z[0],
                            opposite=int(d[0]*sum(d[1:])<0)))
    stats = {}
    for name,terms in results.items():
        tv,sc = zip(*terms)
        stats[name] = dict(mean_tv=sum(tv)/len(tv),mean_signed_sc=sum(sc)/len(sc))
    return dict(changes=len(dates)-1,opposite=opposed,tied=ties,distance=stats)



def diagnostic(past, paired, observed, hc, weights):
    log = []
    th_levels = {BEGIN:[past[BEGIN][k] for k in prior.ROUTES],**paired}
    test = assess(th_levels,[BEGIN,*sorted(paired)],weights,'TH',log)
    require(test['changes']==1, 'Recheck support')
    # Single-observation decimal gaps stay local.
    test.pop('distance')
    combined = {**past,**observed}
    test['sc_mica_rate_opposite'] = sum((combined[b]['sc_rate']-combined[a]['sc_rate'])*
        (combined[b]['mica_rate']-combined[a]['mica_rate'])<0 for a,b in zip(
            [BEGIN,*sorted(paired)[:-1]],sorted(paired),strict=True))
    matches = {t:sum(x!=combined[t][k] for x,k in zip(hc[t],th.ROUTES,strict=True))
               for t in [BEGIN,*sorted(paired)]}
    totals = [t for t in [BEGIN,*TARGET] if t in combined and combined[t]['total']!=sum(hc[t])]
    return dict(th=test,hc=assess(hc,[BEGIN,*TARGET],weights,'HC',log),
                hc_from_aug=assess(hc,TARGET,weights,'HC_Aug',log),
                hc_vs_th_mismatches=matches,hc_vs_th_total_disagrees=totals), log


def supplementary(base,src,refs,historical,hc,weights):
    ea = read(EA)['public_files']
    home = base/'供给扩张_20261225/同源口径A/原件'
    data = {k:chart.geometry(home/a['name'],a) for k,a in ea.items() if k.startswith('EA')}
    for k,m in refs['sources'].items():
        if m.get('agency')=='EA':
            data[k] = chart.geometry(src/m['file'],m)
    return chart.check(data,TARGET,refs['supplemental']['margin_points'],historical,hc,weights)


def validate(v):
    check_hashes(v,FILES)
    require(v['protocol']==protocol()['plan_sha256_lf'] and
            v['history']==RULES['history_sha256'] and v['targets']==TARGET, 'Fixed inputs')
    require(set(v['weights'])==set(RULES['weights']) and all(len(x)==3 and min(x)>0 and
            abs(sum(x)-1.)<1.e-12 for x in v['weights'].values()), 'Weight simplex')
    for name in ('pre_joint','all'):
        require(v['weights'][name]==[z['weight'] for z in
                read(prior.OUT)['profiles'][name]['output']], 'Early weights')
    a = v['primary']['availability']
    require(list(a)==TARGET and [a[t]['selected'] for t in TARGET]==['th0828','th0911','','','']
            and [len(a[t]['missing']) for t in TARGET]==[0,4,8,8,8] and
            not sum(z['changes'] for z in a.values()),'Primary availability')
    source = v['primary']['cross_history']
    require([source[k]['fields'] for k in ('th0828','th0911','th1109')]==[224,108,108] and
            all(d['differences']==0 for d in source.values()), 'Revisions')
    metrics = v['metrics']
    require(metrics['hc_vs_th_mismatches']=={BEGIN:0,TARGET[0]:4} and
            metrics['hc_vs_th_total_disagrees']==TARGET[:2] and
            list(v['hc_gap'].values())==[4,0,0,0,0], 'Break in the auxiliary series')
    for label,n in (('th',1),('hc',5),('hc_from_aug',4)):
        z = metrics[label]
        require(z['changes']==n and 0<=z['opposite']<=n-z['tied']<=n, 'Transitions')
        if label!='th':
            require(set(z['distance'])==set(v['weights']) and all(
                abs(w['mean_signed_sc'])<=w['mean_tv']+1.e-12<=1.+1.e-12
                for w in z['distance'].values()), 'Total variation')
    require(set(v['supplement'])=={'EA20261107','EA20261128','ea1205','ea1212','EA20261221'},
            'All five supplemental reports')
    for key,readings in v['supplement'].items():
        n = 4 if key.startswith('EA202611') else 5
        for x in readings.values():
            require(x['target_months']==n and x['hc_fields']==4*(n+1) and
                    x['history_fields']==31*5+1 and 0<x['share_floor']<x['share_ceiling']<1
                    and set(x['score'])==set(v['weights']) and
                    all(0<=lo<=hi<=1 for lo,hi in x['score'].values()), 'Plot comparison')
        require(set(readings)=={'0.12','0.5'} and
                all(0<=readings['0.5']['hc_misses_by_month'][t]<=m<=4
                    for t,m in readings['0.12']['hc_misses_by_month'].items()), 'Nested margins')
    require(set(v['local_sha256'])==set(ART) and all(re.fullmatch('[0-9a-f]{64}',h)
            for h in v['local_sha256'].values()),'Local table registry')
    return v


def run(base,cut,src,out,publish=False):
    refs = protocol()
    old = base/'改期与市场_20261225/产量延续A'
    meta = archive(src,old,refs)
    past,w = history(cut)
    selected,access,target_rows,versions,summary = tonghui(src,old,meta,past)
    hc,external,gaps = hicend(src,refs)
    metrics,detail = diagnostic(past,selected,access,hc,w)
    intervals,chart_checks = supplementary(base,src,refs,{**past,**access},hc,w)
    result = dict(sha256_lf=fingerprints(FILES),protocol=TAPE,history=RULES['history_sha256'],
                  targets=TARGET,weights=w,primary=summary,hc_gap=gaps,metrics=metrics,
                  supplement=chart_checks)
    private_directory(out)
    tables = dict(zip(ART,[target_rows,versions,external,detail,intervals],strict=True))
    report = validate(finish(out,result,tables))
    if publish:
        write_json(OUT,report)
    print('Supplement only: Hicend',len(hc)-1,'new levels, East Asia',len(intervals),
          'month/margin comparisons. Tonghui pairs',len(selected),'out of',len(TARGET))
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','cut','src','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    run(**vars(cli.parse_args()))
