"""#430a. Prior LFP growth directions from same-article printed quantities, never surprises."""
import argparse
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
import re

from . import emp_steel_demand as src
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_predemand_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
WINDOW = months(*P['window'])
BASE = DOC.with_name('lc_evidence_live_scale_decision_20261225.json')


def certificate(key):
    return VERIFY/f'lc_evidence_{key}_20261225.json'


ORIGINAL = certificate('emp_steel_demand_audit')
ANNOUNCED = certificate('live_announced')
INHERITED = certificate('live_inherited_plan')
PLAN = certificate('live_plan')
CURVE = certificate('live_curve')
MARKET = certificate('emp_market')
FILES = list(dict.fromkeys([*src.FILES, src.OUT, ORIGINAL, ANNOUNCED, INHERITED, PLAN, CURVE,
                            MARKET, BASE, DOC, Path(__file__).resolve()]))


def interval(a, da, b, db):
    """Prior reported tonnes +/- da, next planned tonnes +/- db, in the same release."""
    a, da, b, db = map(D, (a, da, b, db))
    require(a>da>0 and b>db>0, 'Positive levels and separately measured precision')
    low, high = (b-db)/(a+da), (b+db)/(a-da)
    sign = int(b-db>a+da)-int(b+db<a-da)
    require(low<=b/a<=high and sign==int(low>1)-int(high<1), 'Growth interval')
    return sign, low, high


def eligibility(target, before, after, day):
    """Check after only for dated article coverage. It cannot set the earlier sign."""
    start = date.fromisoformat(target+'-01')
    if not before or not after or not day:
        return 'missing'
    if before['grade']!='body' or after['grade']!='body':
        return 'not_body'
    if not before['same_date'] or not after['same_date']:
        return 'conflicting_date'
    prev = start-timedelta(days=1)
    t = datetime.fromisoformat(before['posted']).date()
    u = datetime.fromisoformat(after['posted']).date()
    q = date.fromisoformat(day)
    if before['target']!=target or before['period']!=prev.isoformat()[:7] or after['period']!=target:
        return 'wrong_period'
    if t!=prev or not t<start<=q<src.next_month(target) or not t<q:
        return 'wrong_clock'
    if u!=src.next_month(target)-timedelta(days=1) or not q<u:
        return 'incomplete_followup'
    return 'eligible'


def select(target, before, after, day):
    status = eligibility(target,before,after,day)
    if status!='eligible':
        return None
    return interval(before['reported_t'],before['actual_half_t'],before['planned_t'],before['plan_half_t'])


def locked():
    ref = read(BASE)
    require(ref['id']==429 and ref['dates']==['2024-08','2026-06'] and
            WINDOW==months('2026-02','2026-06') and set(WINDOW)<=set(months(*ref['dates'])) and
            P['versions']=={'A':'B','B':'C'}, 'Registered #429 subwindow')
    for key, inputs in ((ORIGINAL,[src.OUT]), (ANNOUNCED,[PLAN,CURVE,MARKET,src.OUT]),
                        (INHERITED,[ANNOUNCED,PLAN,CURVE])):
        source = read(key)['sha256_lf']
        require(all(digest(p,True)==source[p.relative_to(ROOT).as_posix()] for p in inputs),
                'Unchanged upstream evidence')
    return src.validate(read(src.OUT))


def checked(folder, cert, file):
    record = read(cert)
    local = read(folder/'audit.json')
    if cert==MARKET and folder.name=='市场A':
        # #321 preserved the earlier A build. B added a rank check, with identical table bytes.
        require(digest(folder/'audit.json')=='30ab03e9da00f3a4628bbb0206a526f9437df433dc14869972381434fc0c585e',
                'Original market A manifest')
        require(local['local_sha256']==record['local_sha256'],'Market A/B outputs differ')
    else:
        require(local==record,'Audit and release differ: '+file)
    return rows(folder/file,record['local_sha256'][file])


def crosscheck(text, record):
    """A second printed comparison, never used for the classification or the denominator."""
    excerpt = text.split('预计',1)[1]
    match = re.match(r'(?:2026年)?\d+月磷酸铁锂产量将([升降])至[\d.]+万吨，环比'
                     r'(增长|下降|增加|减少|上涨|下滑|上升|下跌|降低|提升)([\d.]+)%',excerpt)
    require(match is not None,'Explicit forward clause and monthly change')
    mark,change,rate = match.groups()
    s = 1 if change in ('增长','增加','上涨','上升','提升') else -1
    q = D(rate)
    u = D('0.5').scaleb(q.as_tuple().exponent)
    v = 1+s*q/100
    sign,low,high = interval(record['reported_t'],record['actual_half_t'],
                             record['planned_t'],record['plan_half_t'])
    return dict(printed_direction_ok=int(s==(1 if mark=='升' else -1) and s==sign),
                printed_rate_ok=int(max(low,v-u/100)<=min(high,v+u/100)))


def material(study,folder):
    """Reopen the archived body rather than taking a plan-vs-realization sign from #351."""
    tbl, paths = src.inventory(study/'钢联补充_20261225')
    src.check_long(tbl)
    raw = mapped(tbl[src.LFP],'统计月')
    prior = mapped(checked(folder,src.OUT,'lfp.csv'),'period')
    ledger = {}
    for period in months('2026-01','2026-06'):
        row, known = raw.get(period),prior.get(period)
        if row is None or known is None:
            continue
        url = row['来源']
        page = src.parse(paths[url])
        require(known['source']==url and known['sha256']==page['sha'] and
                known['posted']==page['issued']==row['发布时点'], 'Full source identity')
        if not page['full'] or known['grade']!='body':
            continue
        parsed = src.lfp(row,{url:page})
        require(all((v==D(known[k]) if isinstance(v,D) else str(v)==known[k])
                    for k,v in parsed.items()), 'Body, units, clock or display precision differ')
        if parsed['target'] in WINDOW:
            parsed.update(crosscheck(page['full'],parsed))
        ledger[period] = parsed
    return ledger


def collect(study,version):
    require(version in ('A','B'),'Replica A or B')
    locked()
    run = Path(study)/'真实校准_20261225'
    live = Path(study)/'实据校核_20261225'
    folder = run/('钢联需求'+P['versions'][version])
    articles = material(Path(study),folder)
    clocks = mapped(checked(folder,src.OUT,'plans.csv'),'target')
    issues = mapped(checked(live/('排产'+version),PLAN,'issues.csv'),'target')
    marks = mapped([a for a in checked(live/('曲线'+version),CURVE,'strip.csv')
                    if a['rank']=='10'],'month')
    original = mapped(checked(run/('市场'+version),MARKET,'monthly.csv'),'month')
    flags = checked(live/('排产实绩核'+version),ANNOUNCED,'dates.csv')
    result = []
    for target in WINDOW:
        start = date.fromisoformat(target+'-01')
        prior = (start-timedelta(days=1)).isoformat()[:7]
        a, b = articles.get(prior), articles.get(target)
        day = marks.get(target,{}).get('day')
        status = eligibility(target,a,b,day)
        fields = dict(month=target,status=status,source=None,sha256=None,posted=None,day=day,
                      later_source=None,later_sha256=None,later_posted=None,salt=None,salt_flags=None,
                      lfp_first=None,prior_t=None,prior_half_t=None,plan_t=None,plan_half_t=None,
                      lower_ratio=None,upper_ratio=None,direction=None,printed_direction_ok=None,
                      printed_rate_ok=None)
        result.append(fields)
        if status!='eligible':
            continue
        c, salt, ref = clocks[target], issues[target], original[target]
        require(c['both_body']=='True' and c['forecast_grade']==c['reported_grade']=='body'
                and c['before_quote']=='True' and c['lfp_time']==a['posted']
                and c['report_time']==b['posted'] and a['source']!=b['source']
                and day==c['quote_day']==ref['day'] and ref['rank']=='10',
                'Independent coverage or tenth-day clock disagrees')
        flag = {d['eligible'] for d in flags if d['month']==target}
        require(salt['forecast']==c['salt_plan_time'] and salt['forecast'][:10]<day<salt['release'][:10]
                and flag=={'1'} and salt['plan_source']!=a['source'] and salt['direct']=='1'
                and str(a['posted']<salt['forecast'])==c['earlier_than_salt_plan'],
                'Separate dated upstream plan')
        sign, low, high = select(target,a,b,day)
        fields.update(source=a['source'],sha256=a['sha256'],posted=a['posted'],
                      later_source=b['source'],later_sha256=b['sha256'],later_posted=b['posted'],
                      salt=salt['forecast'],salt_flags=salt['flags'],lfp_first=int(a['posted']<salt['forecast']),
                      prior_t=a['reported_t'],prior_half_t=a['actual_half_t'],plan_t=a['planned_t'],
                      plan_half_t=a['plan_half_t'],lower_ratio=low,upper_ratio=high,direction=sign,
                      printed_direction_ok=a['printed_direction_ok'],printed_rate_ok=a['printed_rate_ok'])
    return result


def inputs(study,version) -> dict[str,int]:
    """Return private same-article directions only; lack of a verified pair means no key."""
    return {z['month']:z['direction'] for z in collect(study,version) if z['status']=='eligible'}


def validate(record):
    check_hashes(record,FILES)
    n = record['eligible']
    require(record['id']=='430a' and record['replicas']==['A','B'] and record['window']==P['window']
            and n+record['omitted']==len(WINDOW) and 0<=record['ambiguous']<=n
            and record['certain']+record['ambiguous']==n and record['prior_to_tenth']==n
            and record['prior_to_month']==n and 0<=record['lfp_first']<=n
            and 0<=record['printed_direction_ok']<=n and 0<=record['printed_rate_ok']<=n
            and 0<=record['salt_flagged']<=n and not record['future_value_in_direction']
            and set(record['local_sha256'])=={'bridge.csv'}, 'Coverage or timing')
    return record


def run(study,version,dest,match=None,publish=False):
    require((version=='B')==bool(match) and (not publish or match), 'A then independent B')
    require(not dest.resolve().is_relative_to(ROOT),'Restricted storage')
    ledger = collect(study,version)
    selected = [a for a in ledger if a['status']=='eligible']
    info = dict(id='430a',sha256_lf=fingerprints(FILES),window=P['window'],
                eligible=len(selected), omitted=len(ledger)-len(selected),
                prior_to_month=sum(x['posted'][:7]<x['month'] for x in selected),
                prior_to_tenth=sum(x['posted'][:10]<x['day'] for x in selected),
                lfp_first=sum(x['lfp_first'] for x in selected),
                salt_flagged=sum(bool(x['salt_flags']) for x in selected),
                printed_direction_ok=sum(x['printed_direction_ok'] for x in selected),
                printed_rate_ok=sum(x['printed_rate_ok'] for x in selected),
                ambiguous=sum(x['direction']==0 for x in selected),
                certain=sum(x['direction']!=0 for x in selected),future_value_in_direction=False)
    info = finish(private_directory(dest),info,{'bridge.csv':ledger})
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==info and
                digest(match/'bridge.csv')==info['local_sha256']['bridge.csv'],'A/B disagreement')
        cert = validate(dict(**info,replicas=['A','B']))
        if publish:
            write_json(OUT,cert)
    print(version,'verified',info['eligible'],'decisive',info['certain'],'ambiguous',info['ambiguous'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    run(args.study,args.version,args.dest,args.match,args.public)
