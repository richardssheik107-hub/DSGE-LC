"""Exact common-month checks for published production, plans and growth rates."""
import argparse
from fractions import Fraction as F
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)


REF = ROOT/'references/lc_evidence_cross_outlook_20261220.json'
OUT = VERIFY/'lc_evidence_survey_rounding_20261220.json'
FILES = [REF,Path(__file__).resolve()]
WINDOW = months('2024-05','2025-09')
RULE = 'closed_half_last_digit_joint_center_v1'


def interval(value,half,rate=False):
    """Read printed decimal strings exactly. Rates and half widths in percentage points."""
    x,h = F(value),F(half)
    require(h>0,'Half width')
    lo,hi = x-h,x+h
    if rate:
        lo,hi = 1+lo/100,1+hi/100
    require(lo>0,'Positive factor or quantity')
    return lo,hi


def times(a,b):
    return a[0]*b[0],a[1]*b[1]


def over(a,b):
    return a[0]/b[1],a[1]/b[0]


def gap(*bands):
    """Exact distance needed to bring the two most separated intervals into contact."""
    return max(F(0),max(a for a,b in bands)-min(b for a,b in bands))


def quantities(r):
    return interval(r['actual_t'],r['actual_half_t'])


def growth(r):
    return interval(r['actual_pct'],r['actual_half_pp'],True)


def projected(r):
    if not r['planned_pct']:
        require(not r['plan_half_pp'],'Qualitative projection')
        return None
    level = interval(r['planned_t'],r['plan_half_t'])
    rate = interval(r['planned_pct'],r['plan_half_pp'],True)
    return level,rate


def center(prior,current,following):
    # Only four restrictions on this same month's actual level. A plan for the
    # current month uses the previous level and belongs to the previous center.
    bands = dict(own=quantities(current),forward=times(quantities(prior),growth(current)),
                 back_actual=over(quantities(following),growth(following)))
    forecast = projected(following)
    if forecast is not None:
        bands['back_plan'] = over(*forecast)
    own = bands['own']
    other = [b for k,b in bands.items() if k!='own']
    direct = all(gap(own,b)==0 for b in other)
    full = gap(*bands.values())
    realised = gap(own,bands['forward'],bands['back_actual'])
    require(full>=realised and (full>0 or direct),'Nested restrictions')
    return bands,direct,realised,full


def archive(folder):
    ref = read(REF)
    data = {k:rows(folder/k,v) for k,v in ref['private_sha256'].items()}
    a = mapped(data['archive.csv'],'code')
    src = mapped(data['sources.csv'],'code')
    require(len(ref['sources'])==len(a)==33 and len(src)==34,'File inventory')
    for code,item in src.items():
        require(digest(folder/item['local'])==item['sha256'],'Source '+code)
    for r in ref['sources']:
        code = r['code']
        require(src[code]['sha256']==r['sha256'] and all(a[code][k]==v for k,v in r.items()),
                'Public source, date and digest')
    series = data['monthly.csv']
    require([r['month'] for r in series]==WINDOW,'All months')
    for i,r in enumerate(series):
        prior,cur = a[r['plan_code']],a[r['actual_code']]
        require(prior['plan_month']==cur['month']==r['month']==prior['reported'][:7]<cur['reported'][:7]
                and r['reported']==cur['reported'] and r['plan_reported']==prior['reported']
                and prior['sha256']==r['plan_sha256'] and cur['sha256']==r['sha256']
                and r['unit']=='t' and r['rates']=='percent_mom'
                and prior['actual_t']==r['prior_t'] and (not i or series[i-1]['actual_code']==r['plan_code']),
                'Matched actual and projection')
        for source,fields in [(prior,('planned_t','planned_pct','plan_half_t','plan_half_pp')),
                              (cur,('actual_t','actual_pct','actual_half_t','actual_half_pp'))]:
            require(all(r[k]==source[k] for k in fields),'Displayed precision')
    first = a[series[0]['plan_code']]
    require(first['month']=='2024-04','Initial level')
    return [first,*series]


def inspect(series):
    summary = dict(rule=RULE,months=WINDOW,expansion=[],missing=[],actual_conflicts=[],plan_conflicts=[],
                   centers=0,clear_edges=0,failures=[])
    singles,triples = [],[]
    for i,r in enumerate(series[1:],start=1):
        date = r['month']
        last = quantities(series[i-1])
        issue = gap(quantities(r),times(last,growth(r)))
        pred = projected(r)
        planned = gap(pred[0],times(last,pred[1])) if pred else None
        require((issue==0)==(r['level_rate_compatible']=='True') and
                (('' if planned is None else str(planned==0))==r['plan_rate_compatible']),
                'Reproduce separate tests')
        if r['sample_changed']=='True':
            summary['expansion'].append(date)
        if issue:
            summary['actual_conflicts'].append(date)
        if planned is None:
            summary['missing'].append(date)
        elif planned:
            summary['plan_conflicts'].append(date)
        singles.append(dict(month=date,actual_gap_t=float(issue),plan_gap_t=None if planned is None else float(planned)))
        if i==len(series)-1:
            continue
        nxt = series[i+1]
        bands,ok,realised,full = center(series[i-1],r,nxt)
        expansion = any(v['sample_changed']=='True' for v in (r,nxt))
        summary['centers'] += 1
        summary['clear_edges'] += int(not expansion)
        report = dict(month=date,expansion_edge=expansion,direct_pass=ok,
                      actual_only_gap_t=round(float(realised),6),joint_gap_t=round(float(full),6))
        if full:
            summary['failures'].append(report)
        details = dict(**report)
        for name in ('own','forward','back_actual','back_plan'):
            pair = bands.get(name)
            details[name+'_lo_t'] = float(pair[0]) if pair else None
            details[name+'_hi_t'] = float(pair[1]) if pair else None
        triples.append(details)
    return summary,{'single.csv':singles,'centers.csv':triples}


def validate(record):
    check_hashes(record,FILES)
    v = record['summary']
    require(v['rule']==RULE and v['months']==WINDOW
            and v['expansion']==['2024-05','2024-11','2025-02'] and v['missing']==['2024-11']
            and v['actual_conflicts']==['2025-04'] and v['plan_conflicts']==['2025-05','2025-08'],
            'Level-rate checks')
    skips = set(v['expansion'])
    require(v['centers']==len(WINDOW)-1 and v['clear_edges']==sum(
        not skips.intersection((a,b)) for a,b in zip(WINDOW,WINDOW[1:])), 'Centers and expansions')
    bad = v['failures']
    require([r['month'] for r in bad]==['2025-03','2025-04','2025-05','2025-07']
            and [r['month'] for r in bad if r['direct_pass']]==['2025-05'],'Observed counterexample')
    for r in bad:
        date = r['month']
        i = WINDOW.index(date)
        direct = (date not in v['actual_conflicts'] and WINDOW[i+1] not in
                  v['actual_conflicts']+v['plan_conflicts'])
        require(direct==r['direct_pass'] and not r['expansion_edge'] and date not in skips
                and WINDOW[i+1] not in skips and 0<=r['actual_only_gap_t']<=r['joint_gap_t']
                and r['joint_gap_t']>0,'Nested checks')
    may = bad[2]
    require(382.95<may['actual_only_gap_t']<382.96 and 390.42<may['joint_gap_t']<390.44,
            'May aggregate gaps')
    return v


def run(folder,out):
    sig = fingerprints(FILES)
    summary,tables = inspect(archive(folder))
    require(sig==fingerprints(FILES),'Source drift')
    rec = dict(sha256_lf=sig,summary=summary)
    validate(rec)
    return finish(private_directory(out),rec,tables)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(bool(args.folder)==bool(args.out) and (not args.publish or args.folder),'Full local inputs')
    record = run(args.folder,args.out) if args.folder else read(OUT)
    if args.publish:
        write_json(OUT,record)
    print(validate(record)['failures'])
