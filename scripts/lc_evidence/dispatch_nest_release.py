"""#949. Fixed bulletin clocks with paired futures, dated spot and printed use of plans."""
import argparse
from bisect import bisect_left
from calendar import monthrange
from datetime import datetime, time
from math import isfinite, log
from pathlib import Path

from . import (dispatch_forecast_inputs as forecasts, dispatch_industry_notice as notice,
               forecast_extension as survey, quote_split as spot_source)
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows


REG = ROOT/'references/lc_evidence_dispatch_nest_release_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*notice.FILES, notice.PUBLIC, *forecasts.FILES, *spot_source.FILES,
                            survey.OUT, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_nest_release.py']))
MONTHS = ('2025-10','2026-01','2026-02')
SEGMENTS = ('before','across','after')
MARKS = ('close','settle')
BOOK = '【东吴电新数据库】锂电池材料价格周报-20260612.xlsx'
CLOSE = time(15,0)
EPS = 1.e-10
canonical,seal = notice.basis.canonical,notice.basis.seal


def signature():
    spec = read(REG)
    require(spec['id']==949 and tuple(spec['months'])==MONTHS,'Registered previous selection')
    return canonical(fingerprints(FILES))


def window(sessions, stamp):
    """Four archived closes, ordered strictly around the displayed bulletin time."""
    release = datetime.strptime(stamp,'%Y-%m-%d %H:%M')
    day = release.date().isoformat()
    index = bisect_left(sessions,day)
    on_session = index < len(sessions) and sessions[index]==day
    require(not on_session or release.time()!=CLOSE, 'A 15:00 minute label has no strict close ordering')
    if not on_session:
        when = 'non_session'
    elif release.time()>CLOSE:
        when = 'after_day_close'
        index += 1
    else:
        when = 'before_same_day_close'
    require(2<=index<len(sessions)-1,'Enough sessions on each side without substitution')
    return list(sessions[index-2:index+2]),when


def growth(after,before,h_after,h_before):
    require(after>h_after>=0. and before>h_before>=0.,'Positive printing intervals')
    return [100.*log(after/before),100.*log((after-h_after)/(before+h_before)),
            100.*log((after+h_after)/(before-h_before))]


def absolute_error_difference(B,H,Q,b,h,q):
    """Exact box for plan error minus prior-output error, sharing actual Q."""
    display = [(log(x-w),log(x+w)) for x,w in ((B,b),(H,h),(Q,q))]
    prior,plan,(lo,hi) = display

    def near(x, limits):
        return max(0.,limits[0]-x,x-limits[1])

    def far(x, limits):
        return max(x-limits[0],limits[1]-x)

    points = [lo,hi]
    for left,right in (prior,plan):
        points.extend(x for x in (left,(left+right)/2.,right) if lo<x<hi)
    return [100.*(abs(log(Q/H))-abs(log(Q/B))),
            100.*min(near(x,plan)-far(x,prior) for x in points),
            100.*max(far(x,plan)-near(x,prior) for x in points)]


def marks(r1,r2,spot):
    common = (r1+r2)/2.
    differences = dict(common=common,shape=r2-r1,common_minus_spot=None,spot_tracking=None,minimax=None)
    if spot is not None:
        differences.update(common_minus_spot=common-spot,spot_tracking=max(abs(r1-spot),abs(r2-spot)),
                           minimax=(max(r1,r2,spot)-min(r1,r2,spot))/2.)
    return differences


def paired(legs0,legs1,mark,spot):
    require(mark in MARKS and len(legs0)==len(legs1)==2 and
            [x['code'] for x in legs0]==[x['code'] for x in legs1],'Both same-delivery-month legs')
    bad = [j for j,x in enumerate(legs0+legs1)
           if not x['active'] or (mark=='settle' and not x['in_range'])]
    if bad:
        return dict(missing=bad,delta=None)
    require(all(isfinite(x[mark]) and x[mark]>0. for x in legs0+legs1), 'Positive usable futures marks')
    ret = [100.*(log(b[mark])-log(a[mark])) for a,b in zip(legs0,legs1,strict=True)]
    return dict(missing=[],delta=marks(*ret,spot))


def _history(lab):
    require(lab.is_absolute() and lab.resolve()==lab and not lab.is_relative_to(ROOT),'Authorized study')
    base = lab/'结构续验_20261230'/'嵌套'/'信息'
    names = dict(registration='登记.md',code='核对.py',cases='对照.json',quantity_bound='边界复核.json')
    require({k:digest(base/v) for k,v in names.items()}==read(REG)['private'],'Signed earlier historical check')
    return read(base/names['cases']),read(base/names['quantity_bound'])


def _close(a,b,why):
    require(len(a)==len(b) and all((x is None and y is None) or
            (x is not None and y is not None and abs(x-y)<=EPS) for x,y in zip(a,b,strict=True)),why)


def _quantity(m, plan, next_plan, ext, catalogue):
    B,H,Q = (float(plan[x]) for x in ('prior','plan','actual'))
    b,h,q = (float(ext[x]) for x in ('prior_half_t','plan_half_t','actual_half_t'))
    require([B,H,Q,h,q]==[float(ext[x]) for x in ('prior_t','planned_t','actual_t','plan_half_t','actual_half_t')]
            and (plan['plan_time'],plan['release'])==(ext['plan_reported'],ext['reported'])
            and (plan['plan_url'],plan['url'])==(ext['plan_url'],ext['source_url'])
            and plan['prior_matches_previous']=='1','Same internal base, amounts, and two print dates')
    require(next_plan['plan_time']==plan['release'] and plan['url']==next_plan['plan_url'] and
            next_plan['prior_matches_previous']=='1' and float(next_plan['prior'])==Q,'Two readings in one bulletin')
    source = []
    for stamp,url,sha in ((plan['plan_time'],plan['plan_url'],ext['plan_sha256']),
                          (plan['release'],plan['url'],ext['sha256'])):
        match = [r for r in catalogue if r['url']==url]
        require(len(match)==1 and match[0]['published']==stamp,'Separate saved citation clock')
        source.append(dict(id=match[0]['id'],url=url,sha257=sha,sha_schedule=match[0]['sha256']))
    year,month = map(int,m.split('-'))
    old_year,old_month = (year-1,12) if month==1 else (year,month-1)
    shift = 100.*log(monthrange(old_year,old_month)[1]/monthrange(year,month)[1])
    g = growth(H,B,h,b)
    values = dict(plan=g,plan_daily=[a+shift for a in g],executed=growth(Q,H,q,h),actual=growth(Q,B,q,b),
                  forecast_vs_unchanged=absolute_error_difference(B,H,Q,b,h,q),
                  next_plan=growth(float(next_plan['plan']),Q,float(next_plan['plan_half']),q),
                  rate_compatible=[ext[k]=='True' for k in ('plan_rate_compatible','level_rate_compatible')])
    return values,source


def _event(sessions,bars,spot,codes,stamp,old):
    days,clock = window(sessions,stamp)
    require(old['shown']==stamp and old['classification']==clock and old['days']==days,'Same five dated notices')
    quote = [[notice.strip._leg(bars,d,c) for c in codes] for d in days]
    require(dict(zip(days,quote,strict=True))==old['quote_flags'],'Unchanged underlying saved bars')
    result = {}
    for i,label in enumerate(SEGMENTS):
        x,y = days[i:i+2]
        delta = 100.*(log(spot[y])-log(spot[x])) if x in spot and y in spot else None
        prior = old['returns'][('pre','cross','post')[i]]
        _close([prior['spot']],[delta],'Matched same-source spot date and change')
        row = {'spot':delta}
        for mark in MARKS:
            r = paired(quote[i],quote[i+1],mark,delta)
            if prior[mark]['value'] is None:
                flags = [f"{(x,y)[j//2]} {codes[j%2]}" for j in r['missing']]
                require(r['delta'] is None and flags==prior[mark]['flags'],
                        'Individual unusable quotation stays missing')
            else:
                require(r['delta'] is not None and not r['missing'],'No quality substitution')
                keys = ('common','shape','mean_basis','spot_tracking_error','common_move_minimax')
                _close(list(r['delta'].values()),[prior[mark]['value'][k] for k in keys],
                       'Independently replicate all former aggregate changes')
            row[mark] = r
        result[label] = row
    return dict(stamp=stamp,close_order=clock,sessions=days,moves=result)


def replay(lab, ed, spot, calendar, history, bounds):
    study = lab.parent.parent
    dates,bars,_ = notice.strip._sources(study,ed)
    require(all(d in dates for m in MONTHS for d in calendar[m]),'Observed calendar agrees on selected dates')
    core,plans,_,inputs = forecasts._market_rows(study,ed)
    cert = read(survey.OUT)
    local = study/'改期与市场_20261225'/'排产延续A'/'核验'/'monthly.csv'
    source = mapped(rows(local,cert['local_sha256']['monthly.csv']),'month')
    catalogue = rows(notice.SURVEY)
    result = {}
    for m in MONTHS:
        old = history['cases'][m]
        nxt = str(notice.strip.src.src.shift(m,1))
        codes = [notice.strip.src.name(m,k) for k in (1,2)]
        require(codes==old['codes'] and core[m]['day']==old['d10'],'Fixed listed codes and original scoring date')
        q,a = _quantity(m,plans[m],plans[nxt],source[m],catalogue)
        for k, v in q.items():
            if k=='rate_compatible':
                require(v==[p=='True' for p in old['plan_and_execution']['published_rates_compatible']],
                        'Original incompatible printed rate remains flagged')
            else:
                _close(v,old['plan_and_execution'][k],'Same displayed quantity relationship')
        _close(q['forecast_vs_unchanged'][1:],bounds[m]['forecast_error_range'],
               'Independent printing-box extremum')
        events = {
            'plan': _event(dates,bars,spot,codes,plans[m]['plan_time'],old['events']['plan']),
            'realization': _event(dates,bars,spot,codes,plans[m]['release'],old['events']['actual']),
        }
        result[m] = dict(codes=codes,d10=core[m]['day'],quantity=q,anchors=a,release=events)
    ref = notice.load(lab,ed)
    event = result['2026-01']['release']['plan']
    require(event['sessions'][1:3]==list(notice.DAYS[1:3]),'Unchanged prior January bracket')
    for mark in MARKS:
        p = event['moves']['across'][mark]['delta']
        _close([p['common']/100.,p['shape']/100.],[ref['segments'][mark]['first'][k]
               for k in ('common','shape')],'Original #867 pair, counted once')
    return dict(cases=result,market_sources=inputs)


def _rounded(v):
    if isinstance(v,bool) or v is None or isinstance(v,(str,int)):
        return v
    if isinstance(v,float):
        return round(v,6)
    if isinstance(v,list):
        return [_rounded(x) for x in v]
    return {k:_rounded(x) for k,x in v.items()}


def build(lab):
    code = signature()
    history,bounds = _history(lab)
    bk = lab.parent.parent.parent.parent/'IC-DSGE'/'data'/BOOK
    calendar,spot,*_ = spot_source.inputs(lab.parent.parent,bk)
    a,b = (replay(lab,ed,spot,calendar,history,bounds) for ed in 'AB')
    require(a==b and code==signature(),'Independent signed readouts before publication')
    cases = a['cases']
    stamps = {item['stamp'] for z in cases.values() for item in z['release'].values()}
    require(len(stamps)==5,'January realization and February plan count once')
    return dict(id=949,source=code,private=canonical(a),editions=2,articles=len(stamps),
                source_anchors=dict(spot=digest(bk),print257=digest(survey.OUT, True),
                    futures825=digest(notice.strip.REG, True),notice867=digest(notice.PUBLIC, True),
                    market723=canonical(a['market_sources']),catalogue=digest(notice.SURVEY, True)),
                cases=_rounded(cases))


def verify(root):
    require(root['id']==949 and root['source']==signature() and len(bytes.fromhex(root['private']))==32 and
            root['articles']==5 and root['editions']==2 and tuple(root['cases'])==MONTHS,
            'Portable signatures and predetermined cases')
    hashes = root['source_anchors']
    require(set(hashes)=={'spot','print257','futures825','notice867','market723','catalogue'} and
            hashes['spot']==spot_source.lo.PLAN['spot']['sha256'] and
            hashes['print257']==digest(survey.OUT, True) and hashes['futures825']==digest(notice.strip.REG, True) and
            hashes['notice867']==digest(notice.PUBLIC, True) and hashes['catalogue']==digest(notice.SURVEY, True) and
            all(len(bytes.fromhex(h))==32 for h in hashes.values()),'Verified public source anchors')
    stamped = {}
    catalogue = mapped(rows(notice.SURVEY),'id')
    for d,z in root['cases'].items():
        require(set(z)=={'codes','d10','quantity','anchors','release'} and
                z['codes']==[notice.strip.src.name(d,i) for i in (1,2)] and z['d10'].startswith(d) and
                set(z['release'])=={'plan','realization'},'Same two legs at both endpoints')
        require(set(z['quantity'])=={'plan','plan_daily','actual','executed','next_plan','forecast_vs_unchanged',
                                     'rate_compatible'}, 'Only aggregate quantities')
        for k,r in z['quantity'].items():
            if k=='rate_compatible':
                require(len(r)==2 and all(type(v) is bool for v in r),'Two original rate flags')
            else:
                require(len(r)==3 and all(isfinite(x) for x in r) and r[1]<=r[0]<=r[2], 'Ordered display box')
        for key,src in zip(('plan','realization'),z['anchors'],strict=True):
            v = z['release'][key]
            c = catalogue[src['id']]
            require((c['url'],c['sha256'],c['published'])==(src['url'],src['sha_schedule'],v['stamp']) and
                    len(bytes.fromhex(src['sha257']))==32,'Saved catalogue anchor')
        for e in z['release'].values():
            days,stamp = e['sessions'],e['stamp']
            require(set(e)=={'sessions','stamp','close_order','moves'} and len(days)==4 and
                    days==sorted(set(days)) and days[1]+' 15:00'<stamp<days[2]+' 15:00' and
                    window(days,stamp)==(days,e['close_order']),'Strict 15:00 bracket')
            require(tuple(e['moves'])==SEGMENTS,'Three original return intervals')
            for p in e['moves'].values():
                require(set(p)=={'spot',*MARKS} and (p['spot'] is None or isfinite(p['spot'])),
                        'Dated spot change only')
                for mark in MARKS:
                    r = p[mark]
                    require(set(r)=={'missing','delta'} and (r['delta'] is None)==bool(r['missing']) and
                            all(0<=j<4 for j in r['missing']),'Missing marks not filled')
                    if r['delta'] is not None:
                        x = r['delta']
                        require(set(x)=={'common','shape','common_minus_spot','spot_tracking','minimax'} and
                                all(v is None or isfinite(v) for v in x.values()), 'Aggregate movements only')
                        reconstructed = marks(x['common']-.5*x['shape'], x['common']+.5*x['shape'],p['spot'])
                        require(all((x[k] is None and v is None) or (x[k] is not None and v is not None and
                                    abs(x[k]-v)<=3.e-6) for k,v in reconstructed.items()),'Rounded movement identities')
            if stamp in stamped:
                prior_event,prior_codes = stamped[stamp]
                require(prior_event['sessions']==days and
                        all(prior_event['moves'][s]['spot']==e['moves'][s]['spot'] for s in SEGMENTS),
                        'One spot history for the shared bulletin')
                shared = set(prior_codes)&set(z['codes'])
                for shared_code in shared:
                    j,k = prior_codes.index(shared_code),z['codes'].index(shared_code)
                    for segment in SEGMENTS:
                        for mark in MARKS:
                            a = prior_event['moves'][segment][mark]
                            b = e['moves'][segment][mark]
                            require((j in a['missing'],j+2 in a['missing'])==
                                    (k in b['missing'],k+2 in b['missing']),
                                    'Same usability of shared contract')
                            if a['delta'] is not None and b['delta'] is not None:
                                va = a['delta']['common']+(j-.5)*a['delta']['shape']
                                vb = b['delta']['common']+(k-.5)*b['delta']['shape']
                                require(abs(va-vb)<=2.e-6,'Same movement of shared contract')
            stamped[stamp] = (e,z['codes'])
    require(len(stamped)==root['articles'],'No duplicated announcement count')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda value:Path(value).resolve())
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(not args.publish or args.lab,'Publish only the paired licensed replay')
    result = build(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish:
        require(not PUBLIC.exists(),'Initial explicit publication only')
        seal(PUBLIC,result)
    require(result==read(PUBLIC),'Unchanged portable result')
    print(result['id'],result['articles'],result['editions'])


if __name__=='__main__':
    main()
