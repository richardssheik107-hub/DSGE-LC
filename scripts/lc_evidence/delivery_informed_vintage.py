"""#544. Same-release planned production at the first decision after each #489 balance."""
import argparse
from collections import Counter
from datetime import date
import json
import math
from pathlib import Path

from . import delivery_previous_survey as survey
from .record import ROOT, fingerprints, months, require

BOOK = survey.BOOK
DOC = ROOT/'references/lc_evidence_delivery_informed_vintage_20261226.json'
FILES = list(dict.fromkeys([*survey.FILES,DOC,Path(__file__).resolve()]))
DATES = tuple(BOOK.DATES)
DELAYED = '2026-03'
OPENINGS = tuple(m for m in months('2024-06','2026-04') if m not in ('2025-02','2026-01'))
require(DATES==tuple(m for m in months('2024-08','2026-06') if m!='2025-04')
        and len(DATES)==22 and len(OPENINGS)==21,'Fixed main window')


def day(stamp):
    return date.fromisoformat(stamp[:10]).isoformat()


def quantity(value):
    x = float(value)
    require(math.isfinite(x) and x>0,'Positive dated survey tonnes')
    return x


def overlap(month,first,source,stamp,record,clocks,actual,planned=None):
    """No replacement of signed history by an overlapping archive version."""
    if record is None:
        return 'absent',None
    require(record['统计月']==month,'Correct overlap month')
    same = source==record['来源'] and stamp==record['发布时点']
    if planned is None:
        same &= quantity(record['数量吨'])==actual
    else:
        same &= (record['下月']==first and bool(record['下月计划吨'])
                 and quantity(record['调研产量吨'])==actual and quantity(record['下月计划吨'])==planned)
    if not same:
        return 'different',None
    clock = clocks[source]
    require(clock['period']==month and clock['shown']==stamp and clock['safe_day']>=day(stamp)
            and (planned is None or clock['plan_month']==first),'Prior source clock and period')
    return 'matched',day(clock['safe_day']) if clock['screened']=='1' else None


def one(entry,issue,stock,previous,score,production,inventory,clocks):
    """Use only release identity and time from the scoring bulletin."""
    m,d,f = entry['month'],entry['date'],entry['root']
    layer = int(d==DELAYED)
    require(f==survey.month_offset(m,1) and d==survey.month_offset(m,2+layer)
            and entry['layer']==layer and issue['target']==f and stock['month']==m
            and score['target']==d,'First decision, balance and scoring dates')
    release,published,deadline = issue['forecast'],stock['published'],score['forecast']
    src,ss = issue['plan_source'],stock['stock_url']
    require((release,published,deadline,src,ss)==tuple(entry[k] for k in
            ('volume_release','published','deadline','plan_source','source'))
            and src and ss and score['plan_source'] and src!=score['plan_source']
            and release[:7]<=f and max(day(release),day(published))<day(deadline),
            'Strictly earlier printed inventory and first-decision survey')
    Y,G,H = map(quantity,(issue['prior'],issue['planned'],stock['mysteel']))
    require(H/Y==entry['opening'],'Exact original neutral cover')
    if previous is not None:
        require(previous['target']==m and previous['release']==release
                and previous['report_source']==src and quantity(previous['reported'])==Y
                and float(previous['actual_half'])==float(issue['prior_half']),
                'Prior output in the identical issue with identical precision')
    a,sa = overlap(m,f,src,release,production,clocks,Y,G)
    b,sb = overlap(m,f,ss,published,inventory,clocks,H)
    safe = max(sa,sb) if sa and sb else None
    return dict(ratio=G/Y,cover=H/Y,first=f,release=release,published=published,
                overlap=dict(previous_issue=previous is not None,production=a,stock=b),
                safe_day=safe)


def assemble(calendar,market,issues,production,inventory,clocks):
    require(tuple(calendar)==DATES,'All 22 scored dates in order')
    out = {}
    for d,entry in calendar.items():
        m,f = entry['month'],entry['root']
        require(entry['date']==d and (m in issues or m==OPENINGS[0]),'Registered balance month')
        item = one(entry,issues[f],market[m],issues.get(m),issues[d],
                   production.get(m),inventory.get(m),clocks)
        record = out.setdefault(m,dict(**item,dates=[],deadlines={},layers={},safe_before={}))
        require(all(record[k]==v for k,v in item.items()) and
                (not record['dates'] or (m=='2025-12' and d==DELAYED)),
                'Same preannounced signal and issue on the repeated opening')
        record['dates'].append(d)
        record['deadlines'][d] = entry['deadline']
        record['layers'][d] = entry['layer']
        record['safe_before'][d] = (item['safe_day']<day(entry['deadline'])
                                     if item['safe_day'] is not None else None)
    require(tuple(out)==OPENINGS and out['2025-12']['dates']==['2026-02',DELAYED]
            and len({v['first'] for v in out.values()})==len(out)
            and len({issues[v['first']]['plan_source'] for v in out.values()})==len(out),
            'Exactly 21 distinct openings and first issues')
    for v in out.values():
        first = v['first']
        if first in calendar:
            require(first not in v['dates'] and calendar[first]['deadline']==v['release'],
                    'Cross-window overlap only, no same-date score leakage')
    return out


def observations(study,edition):
    """Private signed opening map. No score quantities or model solutions are used for that score."""
    require(edition in ('A','B') and not study.resolve().is_relative_to(ROOT),'Authorized edition')
    calendar = BOOK.vintages(study,edition)
    sources,_ = survey.read_survey(study,edition)
    return assemble(calendar,*sources)


def summary(data):
    require(tuple(data)==OPENINGS and tuple(t for v in data.values() for t in v['dates'])==DATES,
            'Identical date coverage')
    values = list(data.values())
    timing = [ok for v in values for ok in v['safe_before'].values()]
    extra = {k:dict(Counter(v['overlap'][k] for v in values)) for k in ('production','stock')}
    return dict(openings=len(values),scores=len(timing),
                prior_output_links=sum(v['overlap']['previous_issue'] for v in values),
                cross_window_issues=sum(v['first'] in DATES for v in values),
                plans_before_month=sum(v['release'][:7]<v['first'] for v in values),
                plans_in_month=sum(v['release'][:7]==v['first'] for v in values),
                printed_before_score=sum(max(day(v['published']),day(v['release']))<day(stop)
                                         for v in values for stop in v['deadlines'].values()),
                safe_before_score=timing.count(True),safe_not_before_score=timing.count(False),
                safe_unavailable=timing.count(None),overlap=extra)


def run(study):
    stamp = fingerprints(FILES)
    a,b = [observations(study,v) for v in 'AB']
    require(a==b and stamp==fingerprints(FILES),'Unchanged sources and identical editions')
    return dict(id=544,replicas_match=True,**summary(a))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    print(json.dumps(run(cli.parse_args().study),indent=2,allow_nan=False))
