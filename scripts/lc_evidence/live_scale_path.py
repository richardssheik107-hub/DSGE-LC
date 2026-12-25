"""#426. Realized paths of the route denominator. No change to any policy."""
import argparse
import calendar
from datetime import date
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     months, private_directory, read, require, rows, write_json)


DOC = ROOT/'references/lc_evidence_live_scale_path_20261225.json'
require(digest(DOC, True) == '725065ae8071285695af938482f09513ab3ed8939ad3f9a385cb6548d3c61753',
        'Registered path study changed')
P = read(DOC)
OUT = VERIFY/DOC.name
ROUTES = VERIFY/'lc_evidence_emp_routes_20261225.json'
PLAN = VERIFY/'lc_evidence_live_inherited_plan_20261225.json'
SCALE = VERIFY/'lc_evidence_live_plant_scale_20261225.json'
FILES = [DOC, Path(__file__).resolve(), ROUTES, PLAN, SCALE]
DATES = months(*P['calendar'])
KEYS = P['routes']
MAIN = P['main_n']
START = MAIN-1
METHODS = tuple(P['models'])
RATE = P['rounding_pp']/100.


def inputs(study, version):
    auth = read(ROUTES)
    source = study/'真实校准_20261225'/('工艺'+version)
    require(auth == read(source/'audit.json'), 'Different route panel')
    for doc in [auth, read(PLAN), read(SCALE)]:
        check_hashes(doc, [ROOT/k for k in doc['sha256_lf']])
    r, e = [rows(source/k, auth['local_sha256'][k]) for k in ('routes.csv','editions.csv')]
    require([z['month'] for z in r] == DATES and len(r) == 42 and
            DATES[:MAIN] == months(*P['train']), 'Complete route calendar')
    path = study/'实据校核_20261225'/('续期排产复核'+version)/'c1'
    paired = read(PLAN)['cases'][1]
    pairs = rows(path/'paired.csv', paired['local_sha256']['paired.csv'])
    sample = months(*P['sections']['early'])
    require(len(pairs) == 8*len(sample) and paired['index'] == 1, 'Matched 421 notices')
    early = set()
    for m in sample:
        group = [z for z in pairs if z['month'] == m]
        require(len(group) == 8 and {int(z['tape']) for z in group} == set(range(8)),
                'Each tape once for a month')
        key, = {(z['issue'][:10], z['quote']) for z in group}
        issue, quote = map(date.fromisoformat, key)
        require(str(quote)[:7] == m, 'Quote in target month')
        if issue < quote:
            early.add(m)
    require(len(early) == paired['panels']['early']['n'] == 13, 'Strictly earlier disclosures')
    ids = {k: np.array([DATES.index(m) for m in months(*span) if k != 'early' or m in early])
           for k,span in P['sections'].items()}
    require(np.array_equal(np.r_[ids['review'],ids['later']], np.arange(MAIN,len(r))) and
            set(ids['early']).issubset(ids['review']), 'Two periods and one overlapping check')
    days = np.array([calendar.monthrange(*map(int,t.split('-')))[1] for t in DATES])
    require(np.array_equal(days,[int(z['days']) for z in r]), 'Month length')
    return r,e,days,ids


def arrays(data):
    q,u = [np.array([[float(z[k+s]) for k in KEYS] for z in data]) for s in ('_t','_pct')]
    u /= 100.
    require(q.shape == u.shape and q.shape[1] == 3 and np.isfinite(q).all() and
            q.min() > 0. and u.min() > RATE and u.max() <= 1.-RATE, 'Tons and utilization units')
    return q,u


def logs(q,u):
    return np.log(np.sum(q/u,axis=1))


def fit_weights(length, end, n):
    """Return slope and fitted endpoint weights on the whole calendar."""
    require(2 <= n <= end+1 <= length, 'Trailing window')
    k = np.arange(length)
    keep = (k>end-n) & (k<=end)
    x = (k-end+(n-1)/2.)*keep
    a = x/(x@x)
    return a, keep.astype(float)/n + ((n-1)/2.)*a


def bounds(coeff, lower, upper):
    """Tight componentwise bounds, including overlapping calibration rows."""
    require(np.all(lower <= upper), 'Ordered box')
    return (np.maximum(coeff,0.)@lower + np.minimum(coeff,0.)@upper,
            np.maximum(coeff,0.)@upper + np.minimum(coeff,0.)@lower)


def projection(y, logdays, n, method, end=START):
    require(method in METHODS, 'Unknown scale convention')
    a,h = fit_weights(len(y), end, n)
    if method in ('calendar','flat'):
        a *= 0.
    calendar_part = logdays if method in ('daily','calendar') else np.zeros(len(y))
    trend = float(a@(y-calendar_part))
    k = np.arange(len(y))-end
    predicted = calendar_part + k*trend
    if method in ('daily','monthly'):
        predicted += h@(y-calendar_part)
    else:
        predicted += y[end]-calendar_part[end]
    # Error on a given growth rate is a linear form in the entire log series.
    coef = np.diff(np.eye(len(y)),axis=0)-a[None,:]
    errors = coef@(y-calendar_part)
    require(np.allclose(errors,np.diff(y-predicted),atol=1.e-12,rtol=0.), 'Growth identity')
    return trend, predicted, coef, errors, calendar_part


def log_mean(now, old):
    require(np.all(now > 0.) and np.all(old > 0.), 'Positive scales')
    d = np.log1p((now-old)/old)
    return np.divide(now-old,d,out=old.copy(),where=d!=0.)


def components(q,u,days):
    per_day = q/days[:,None]
    parts = per_day/u
    total = parts.sum(1)
    w = log_mean(parts[1:],parts[:-1])/log_mean(total[1:],total[:-1])[:,None]
    quantity = w*np.diff(np.log(per_day),axis=0)
    utilization = -w*np.diff(np.log(u),axis=0)
    merged = quantity+utilization
    require(np.allclose(merged.sum(1),np.diff(np.log(total)),rtol=0.,atol=1.e-12),
            'Route contributions')
    return np.stack([merged,quantity,utilization],axis=2)


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def points(v,digits=2):
    return round(float(v)*100,digits)


def rms_box(lo,hi):
    require(np.all(lo <= hi+1.e-13), 'Error interval')
    near = np.maximum(np.maximum(lo,-hi),0.)
    return [points(rms(near)), points(rms(np.maximum(abs(lo),abs(hi))))]


def path(q,u,days,ids,n,method):
    low, y, high = [logs(q,x) for x in (u+RATE,u,u-RATE)]
    ld = np.log(days)
    trend,pred,coef,err,offset = projection(y,ld,n,method)
    lo,hi = low-offset,high-offset
    a,_ = fit_weights(len(y),START,n)
    slope_bounds = bounds(a,lo,hi) if method in ('daily','monthly') else (0.,0.)
    el,eh = bounds(coef,lo,hi)
    require(np.all(el <= err+1.e-12) and np.all(err <= eh+1.e-12), 'Error bounds')
    summary = dict(slope=points(trend,4),slope_box=[points(v,4) for v in slope_bounds])
    for name,j in ids.items():
        z = j-1
        s = dict(n=len(j),mae=points(np.mean(abs(err[z]))),rms=points(rms(err[z])))
        if n == MAIN:
            s['rms_box'] = rms_box(el[z],eh[z])
        if name != 'early':
            require(np.all(np.diff(j)==1),'Cumulative needs contiguous dates')
            total = y[j[-1]]-y[j[0]-1]
            net = float(err[z].sum())
            require(abs(total-net-(pred[j[-1]]-pred[j[0]-1]))<1.e-12, 'Net gap')
            s.update(actual=points(total),mapped=points(total-net),gap=points(net))
            if n == MAIN:
                s['gap_box'] = [points(v) for v in bounds(coef[z].sum(0),lo,hi)]
            if method in ('daily','monthly'):
                s['log_level_rms'] = points(rms(y[j]-pred[j]))
        summary[name] = s
    if n == MAIN and method == 'daily':
        summary['since_training'] = dict(gap=points(err[START:].sum()),
                                        gap_box=[points(v) for v in bounds(coef[START:].sum(0),lo,hi)])
    table = []
    for i in range(MAIN,len(y)):
        j = i-1
        table.append(dict(month=DATES[i],days=days[i],early=int(i in ids['early']),
                          train=n,method=method,trend=trend,actual=np.exp(y[i]),fitted=np.exp(pred[i]),
                          measured=y[i]-y[i-1],mapped=pred[i]-pred[i-1],error=err[j],low=el[j],high=eh[j],
                          cumulative=err[START:i].sum(),level_error=y[i]-pred[i]))
    return summary, table


def allocation(q,u,days,ids):
    pieces = components(q,u,days)
    a,_ = fit_weights(len(days),START,MAIN)
    w = np.cumsum(a[::-1])[::-1][1:]
    expected = np.einsum('i,ijk->jk',w,pieces)
    require(np.count_nonzero(w[START:])==0 and abs(w.sum()-1.)<1.e-12,
            'Frozen pre-window weights')
    daily = logs(q,u)-np.log(days)
    require(abs(expected[:,0].sum()-a@daily)<1.e-12, 'Training contributions')
    gap = pieces-expected
    summary = {}
    for loc,key in enumerate(KEYS):
        item = dict(pre_slope_part=points(expected[loc,0],4))
        for name in ('review','later'):
            j = ids[name]-1
            x = gap[j,loc,:].sum(0)
            item[name] = dict(actual=points(pieces[j,loc,0].sum()),gap=points(x[0]),
                              daily_output=points(x[1]),rate=points(x[2]))
        summary[key] = item
    table = [dict(month=DATES[i],route=key,weight=w[i-1],x=pieces[i-1,j,0],
                  output=pieces[i-1,j,1],rate=pieces[i-1,j,2],expected=expected[j,0],
                  gap=gap[i-1,j,0]) for i in range(1,len(q)) for j,key in enumerate(KEYS)]
    return summary,table


def versions(r,e,days,ids):
    accepted = [z for z in e if z['status'] in ('selected','other_pair')]
    options = []
    out = []
    for row in r:
        label = row['month']
        group = sorted([z for z in accepted if z['month']==label],key=lambda x:(x['issue'],x['report']))
        v, = [z for z in group if z['status']=='selected']
        require(v['report']==row['report'] and v['issue']==row['report_date'] and
                all(z['issue'][:7]>label for z in group) and
                all(float(v[k+s])==float(row[k+s]) for k in KEYS for s in ('_t','_pct')),
                'Same vintage numerator and denominator')
        q,u = arrays(group)
        y = logs(q,u)
        i = group.index(v)
        for j,z in enumerate(group):
            out.append(dict(month=label,issue=z['issue'],report=z['report'],selected=int(i==j),
                            altered=int(y[j]!=y[i]),daily_log=y[j]-np.log(float(row['days']))))
        options.append(group)
    bands = dict(rows=len(e),closed=len(accepted),alternatives=len(accepted)-len(r),
                 changed=sum(z['altered'] for z in out),
                 changed_months=len({z['month'] for z in out if z['altered']}),
                 switches=sum(x['report']!=y['report'] for x,y in zip(r,r[1:])),
                 overlap_months=sum(len(g)>1 for g in options))
    q0,u0 = arrays(r)
    b0 = projection(logs(q0,u0),np.log(days),MAIN,'daily')[0]
    for key,j in (('earliest',0),('latest',-1)):
        q,u = arrays([g[j] for g in options])
        b = projection(logs(q,u),np.log(days),MAIN,'daily')[0]
        # A single alternative issue can change one month. Do not publish
        # overlapping exact slopes that identify the isolated revision.
        bands[key+'_difference_below_0.01pp'] = bool(abs(b-b0)*100 < .01)
    for key,ix in ids.items():
        labels = {DATES[j] for j in ix}
        bands[key] = dict(overlap=sum(len(options[j])>1 for j in ix),
                          changed=sum(z['altered'] for z in out if z['month'] in labels),
                          switches=sum(r[j]['report']!=r[j-1]['report'] for j in ix))
    return bands,out


def validate(summary):
    check_hashes(summary,FILES)
    require(summary['id']==P['id'] and list(summary['results']) == [str(MAIN), '7', '12'],
            'Three frozen training windows')
    for group,n in (('review',17),('later',9),('early',13)):
        for f in summary['results'].values():
            for key,v in f.items():
                section = v[group]
                require(section['n']==n and section['mae']<=section['rms'], 'Window size and loss')
                if group == 'early':
                    require(set(section) <= {'n','mae','rms','rms_box'}, 'Early release')
                if 'rms_box' in section:
                    require(section['rms_box'][0] <= section['rms'] <= section['rms_box'][1],
                            'Rounding loss')
    main = summary['results'][str(MAIN)]['daily']
    for name in ('review','later'):
        require(abs(sum(s[name]['gap'] for s in summary['route'].values())-main[name]['gap'])<.021,
                'Rounded drift')
    require(len(read(SCALE)['runs'])==4 and
            all(main['slope']==points(z['trend']['monthly'],4) and
                main['slope_box']==[points(z['trend'][k],4) for k in ('low','high')]
                for z in read(SCALE)['runs']), 'Match #425')
    return summary


def analyze(study, version):
    r,e,days,ids = inputs(study,version)
    q,u = arrays(r)
    y = logs(q,u)-np.log(days)
    a,_ = fit_weights(len(q),START,MAIN)
    lo,hi = bounds(a,logs(q,u+RATE)-np.log(days),logs(q,u-RATE)-np.log(days))
    for d in read(SCALE)['runs']:
        z = d['trend']
        require(z['train']==MAIN and
                max(abs(a@y-z['monthly']),abs(lo-z['low']),abs(hi-z['high']))<=1.e-12,
                'Original daily slope and uncertainty')
    results,table = {},[]
    for n in [MAIN,*P['other_n']]:
        block = {}
        for method in METHODS if n==MAIN else ('daily','monthly'):
            block[method],detail = path(q,u,days,ids,n,method)
            table.extend(detail)
        results[str(n)] = block
    grouped,parts = allocation(q,u,days,ids)
    versions_out,editions = versions(r,e,days,ids)
    result = dict(id=P['id'], sha256_lf=fingerprints(FILES), results=results,
                  route=grouped, editions=versions_out)
    return validate(result), {'paths.csv':table,'contributions.csv':parts,'vintages.csv':editions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    a = parser.parse_args()
    summary, tables = analyze(a.study,a.version)
    data = finish(private_directory(a.out),summary,tables)
    if a.public:
        write_json(OUT,data)
    else:
        require(read(OUT)==data, 'Different rerun')
    print(data['results'][str(MAIN)]['daily'])


if __name__ == '__main__':
    main()
