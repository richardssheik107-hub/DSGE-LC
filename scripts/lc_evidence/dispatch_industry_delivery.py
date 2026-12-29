"""#854. Single-contract terminal proxies and their data limitations. No change to #607."""
import argparse
import hashlib
import mmap
from datetime import date
from math import log
from pathlib import Path

from . import (dispatch_delivery_terminal as bridge, dispatch_delivery_gap as gap,
               dispatch_industry_finance as finance, dispatch_industry_strip as strip)
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows

basis, ct = finance.basis, bridge.contract
REG = ROOT/'references/lc_evidence_dispatch_industry_delivery_20261229.json'
PUBLIC = VERIFY/REG.name
PARENTS = {116:ct.OUT, 739:bridge.PUBLIC, 748:gap.PUBLIC, 825:finance.PUBLIC}
FILES = list(dict.fromkeys([*bridge.FILES, *gap.FILES, *finance.FILES, *PARENTS.values(), REG,
                            Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_delivery.py']))
DATES = tuple(strip.MONTHS)
CODES = tuple(strip.src.name(m, 1) for m in DATES[:-1])
TIERS = ('dual', 'tape_only', 'daily_range', 'incomplete')


def signature():
    spec = read(REG)
    require(spec['id']==854 and spec['official'] is False and tuple(spec['sha256'])==CODES
            and all(len(v[k])==64 for v in spec['sha256'].values() for k in ('tick','5min')),
            'Original registration and complete raw pairs')
    require(all(digest(p, True)==spec['registered'][str(i)] for i,p in PARENTS.items()),
            'Frozen previous publications')
    return basis.canonical(fingerprints(FILES))


def location(lab):
    require(lab.is_absolute() and lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private lab')
    return lab/'夜间_20261229/交割对齐'


def archive(lab, edition):
    """Reopen the earlier signed calendars, endpoint archives, and raw Sina bars."""
    require(edition in ('A','B'), 'Archive')
    study = lab.parent.parent
    spot, calendar, _, old, hist, _ = bridge.inputs(study, edition)
    dates, bars, _ = strip._sources(study, edition)
    require(all(v==[d for d in dates if d.startswith(m)] for m,v in calendar.items()),
            'Identical LC business days')
    for public, folder in [(bridge.PUBLIC,lab/'delivery739/repository_recheck'),
                           (gap.PUBLIC,lab/'delivery748')]:
        signed = read(public)
        check = read(folder/edition/'audit.json')
        require(check['local_sha256']==signed['private_output_sha256'] and
                all(digest(folder/edition/k)==v for k,v in check['local_sha256'].items()),
                'Signed #739 and #748 tables')
    root = lab/'delivery739/repository_recheck'/edition
    cross = mapped(rows(root/'crosswalk.csv'),'same_contract')
    prior = mapped(rows(lab/'delivery748'/edition/'comparison.csv'),'contract')
    require(len(cross)==24 and len(prior)==11, 'Previous scopes')
    h = basis.folder(lab)
    file = h/f'finance{edition}.json'
    require(read(h/f'strip{edition}.json')==read(finance.PUBLIC) and
            digest(file)==read(finance.PUBLIC)['private'], 'Frozen #825')
    levels = read(file)['levels']['10']
    require(tuple(z['month'] for z in levels)==DATES,'No month selection')
    for k,meta in ct.SOURCES['documents'].items():
        require(digest(study/meta['relative'])==meta['sha256'],k)
    require(digest(location(lab)/'登记.json')==read(REG)['first_plan_sha256'],'First private protocol')
    return spot,calendar,bars,old,hist,cross,prior,levels


def tape_b(p, code, days, sha):
    """Independent last-month pass. Start after final previous-month line, aggregate integers."""
    sums = {d:[0,0,0,0] for d in days}
    prev = strip.src.src.shift(days[0][:7],-1).encode()
    with p.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        require(hashlib.sha256(data).hexdigest()==sha, 'Tick digest B')
        j = data.rfind(b'\n'+code.lower().encode()+b','+prev+b'-')
        require(j>0,'Prior month on tape')
        data.seek(j+1)
        data.readline()
        while row := data.readline():
            ticker, stamp, price, v, a, _ = row.split(b',',5)
            day = stamp[:10].decode()
            require(ticker.decode().upper()==code and day in sums,'Trade code and month')
            lots, amount = float(v),float(a)
            require(lots.is_integer() and amount.is_integer() and lots>=0 and amount>=0 and
                    bool(lots)==bool(amount),'Nonnegative snapshot quantities')
            r = sums[day]
            r[0] += 1
            r[1] += int(lots)
            r[2] += int(amount)
            if lots:
                r[3] = int(float(price))
    return sums


def last_marks(p, code, days):
    """Check the last positive-volume price, never a previous-day mark on an empty day."""
    result = {}
    with p.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        for d in days:
            marker = b'\n'+code.lower().encode()+b','+d.encode()
            end = data.rfind(marker)
            require(end>0,'Tick date')
            while end>0 and data[end:end+len(marker)]==marker:
                _,_,pr,v,_ = data[end+1:data.find(b'\n',end+1)].split(b',',4)
                if float(v)>0:
                    result[d] = int(float(pr))
                    break
                end = data.rfind(b'\n',0,end)
    return result


def native(folder,code,days,edition,meta):
    name = code+'.csv'
    p = folder/'data_tick/futures'/name
    five = folder/'option_5min data/futures'
    if code>'LC2606':
        with p.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            require(hashlib.sha256(data).hexdigest()==meta['tick'] and
                    data.find(b','+days[0][:7].encode()+b'-')<0,'No delivery-month tape')
        require(not any(r['date'][:10] in days for r in rows(five/name,meta['5min'])),
                'Reassess new five-minute coverage')
        return {},{}
    if edition=='A':
        t = ct.snapshots(p,dict(filename=name,bytes=p.stat().st_size,sha256=meta['tick']),code,days)
        marks = last_marks(p,code,days)
        tape = {d:(r[0],int(r[1]),int(r[2]),marks.get(d,0)) for d,r in t.items()}
        bins = ct.bars_by_day(five,dict(sha256=meta['5min']),code,days)
    else:
        tape = tape_b(p,code,days,meta['tick'])
        bins = {d:[] for d in days}
        for r in rows(five/name,meta['5min']):
            d = r['date'][:10]
            if d in bins:
                require(r['StockID'].upper()==code,'Five-minute code')
                bins[d].append(r)
    return tape,bins


def session(day,bar,native_row=None,minutes=()):
    """Input bar uses Sina o,h,l,c,v,p,s. Missing fields are never implicit zeroes."""
    raw = {k:int(float(bar[k])) for k in 'hlcvps'} if bar else {}
    n,v,amount,last = native_row or (None,raw.get('v'),None,None)
    result = dict(day=day,snapshots=n,lots=v,turnover=amount,low=raw.get('l'),high=raw.get('h'),
                  close=raw.get('c') if v else None,raw_settle=raw.get('s'),interest=raw.get('p'),
                  bars_5min=len(minutes),missing_5min=False,daily_in_range=None,bars_in_range=None)
    if native_row is None:
        return result
    require(n>0 and v>=0 and amount>=0 and bool(amount)==bool(v) and
            ((not bar and not v) or raw.get('v')==v),'Daily vs native volume')
    active = [r for r in minutes if float(r['vol'])>0]
    require(all(float(r['vol'])>=0 and float(r['amount'])>=0 and
                bool(float(r['vol']))==bool(float(r['amount'])) for r in minutes),'Bar sign')
    if not v:
        require(not active and not last,'Zero volume proved by native observations')
        return result
    require(raw['c']==last,'Last active close')
    result['daily_in_range'] = raw['l']*v<=amount<=raw['h']*v
    if not active:
        require(not minutes,'Unexpected empty active bar panel')
        result['missing_5min'] = True
        return result
    require(sum(float(r['vol']) for r in active)==v and sum(float(r['amount']) for r in active)==amount
            and float(active[-1]['close'])==last,'Five-minute turnover, quantity, close')
    result['bars_in_range'] = (min(float(r['low']) for r in active)*v<=amount<=
                               max(float(r['high']) for r in active)*v)
    return result


def terminal(group):
    require(len(group)==10 and [r['day'] for r in group]==sorted({r['day'] for r in group})
            and len({r['day'][:7] for r in group})==1, 'Ten distinct ordered dates')
    native_ok = all(r['turnover'] is not None for r in group)
    require(native_ok or all(r['turnover'] is None for r in group),'No mixed turnover histories')
    complete = all(r['lots'] is not None for r in group)
    traded = [r for r in group if r['lots']]
    require(traded and (not native_ok or complete),'Active delivery month')
    qty = sum(r['lots'] for r in traded)
    lo,hi = (sum(r[key]*r['lots'] for r in traded)/qty if complete else None
             for key in ('low','high'))
    tape = sum(r['turnover'] for r in group)/qty if native_ok else None
    dual = native_ok and not any(r['missing_5min'] for r in group)
    total_ok = lo<=tape<=hi if native_ok else None
    full = tape if dual and total_ok else None
    bad = sum(r['daily_in_range'] is False for r in group)
    five_bad = sum(r['bars_in_range'] is False for r in group)
    clean = full if bad==five_bad==0 else None
    tier = ('dual' if dual else 'tape_only') if native_ok else ('daily_range' if complete else 'incomplete')
    return dict(tier=tier,delivery_vwap_tape=tape,delivery_vwap_strict=full,
                turnover=sum(r['turnover'] for r in group) if native_ok else None,
                lots=qty if complete else None,
                day_range_conflict_lots=sum(r['lots'] for r in traded if r['daily_in_range'] is False)
                if native_ok else None,
                delivery_vwap_clean=clean,conditional_vwap_low=lo,conditional_vwap_high=hi,
                whole_range_ok=total_ok,daily_outside=bad,five_outside=five_bad,
                positive_days=len(traded),zero_days=sum(r['lots']==0 for r in group),
                missing_days=sum(r['lots'] is None for r in group),last_trade=traded[-1]['day'],
                expiry_close=group[-1]['close'],expiry_raw_settle=group[-1]['raw_settle'],
                expiry_lots=group[-1]['lots'],official_delivery=None)


def cash(price, F, adjustment=0, cost=0):
    """Long plus receipt. The adjustment is signed, for example a discount is negative."""
    return None if None in (price,F,adjustment,cost) else price-adjustment-F-cost


def rowset(lab,edition):
    spot,calendar,bars,original,history,cross,prior,levels = archive(lab,edition)
    study = lab.parent.parent
    tape_root = study.parents[1]/'python/组会/碳酸锂/碳酸锂高频数据获取'
    meta = read(REG)['sha256']
    oldmeta,_ = ct.archive(study/'第一阶段_产业依据与方程检验/研究复核')
    ev = strip.src.src.ev
    files = mapped(read(ev.lo.FUTURES)['files'],'name')
    extra,urls = ev.archives(study/'真实校准_20261225/后段核对来源A')
    core_hash = digest(study/bridge.forecast.JOINT/('verified'+edition)/'core.csv')
    report,records = [],[]
    for j,code in enumerate(CODES):
        issue,term = levels[j],levels[j+1]
        m,n = issue['month'],term['month']
        sessions = calendar[n]
        d = sessions[:10]
        start,E = issue['day'],term['day']
        L = sessions[12] if len(sessions)>=13 else None
        leg = issue['legs'][0]
        require(start==calendar[m][9]<d[0] and E==d[-1] and code==leg['code']==strip.src.name(n,0)
                and term['legs'][0]['code']==strip.src.name(n,1)!=code and max(bars[code])<=E
                and leg['active'] and leg['in_range'], 'Calendar and contract')
        quote = strip.src.quote(bars,start,code)
        require(all(leg[k]==v for k,v in quote.items()),'Raw issue fields')
        F = leg['close']
        for month,r in [(m,issue),(n,term)]:
            if month in spot:
                source = spot[month]
                require(source['day']==r['day'] and source['source_p']=='book'
                        and source['contract']==r['legs'][0]['code']
                        and float(source['close'])==r['legs'][0]['close'],'Original #607 convention')
        p0 = float(spot[m]['spot']) if m in spot else None
        p1 = float(spot[n]['spot']) if n in spot else None
        if code<='LC2509':
            require(all(oldmeta[code,k]['sha256']==meta[code][k] for k in ('tick','5min')),
                    'Previous native signatures')
        if code in ev.OLD:
            v = files['sina_'+code.lower()+'.txt']
            sha,url = v['sha256'],v['url']
        else:
            name = 'sina'+code[-4:]
            sha,url = digest(extra[name]),urls[name]
        signs = dict(tick_sha256=meta[code]['tick'],bar5_sha256=meta[code]['5min'],
                     daily_sha256=sha,daily_url=url,core_sha256=core_hash,strip_sha256=read(finance.PUBLIC)['private'])
        tape,bins = native(tape_root,code,d,edition,meta[code])
        group = []
        for rank,day in enumerate(d,1):
            bar = bars[code].get(day)
            if bar is not None:
                strip.src.quote(bars,day,code)
            z = session(day,bar,tape.get(day),bins.get(day,[]))
            group.append(dict(contract=code,session=rank,**z,
                              original_daily=bar is not None,**signs))
        records.extend(group)
        end = terminal(group)
        base = original.get(code)
        if base:
            require((start,E,L)==tuple(base[k] for k in ('start','expiry','delivery'))
                    and abs(float(base['expiry_spot'])-p1)<1.e-9 and abs(float(base['spot10'])-p0)<1.e-9 and
                    float(base['close10'])==F and float(base['vwap'])==end['delivery_vwap_strict'],
                    '#116 reproduction')
            for daily,prev in zip(group,history[code],strict=True):
                require(daily['day']==prev['date'] and daily['lots']==float(prev['volume']) and
                        daily['turnover']==float(prev['turnover']) and daily['snapshots']==int(prev['observations']),
                        'Every earlier delivery session')
        front,back = (period in bridge.forecast.DAYS for period in (m,n))
        old = cross.get(code)
        require(bool(old)==(front or back),'All #739 addresses')
        if old:
            require((old['issue_day'],old['expiry_session_10'],old['scheduled_delivery_session_13'])==(start,E,L)
                    and float(old['F_close'])==F and float(old['issue_spot'])==p0
                    and bridge.num(old,'next_spot_same_source')==p1 and not old['signed_official_delivery']
                    and (old['linked_scored_607']=='True')==(front and back),'#739 reproduction')
        prev = prior.get(code)
        require(bool(prev)==bool(front and back and base),'Exactly #748 overlap')
        delta = None
        if p0 and p1:
            delta = log(float(spot[n]['cpi'])/float(spot[m]['cpi']))
            bridge.close(log(p1/p0)-delta,spot[n]['dp'],1.e-10)
        if prev:
            require((prev['issue_month'],prev['terminal_month'])==(m,n),'#748 original dates')
            bridge.close(log(float(base['vwap'])/p1),prev['delivery_over_spot'])
            bridge.close(delta,prev['implied_cpi_log_change'])
        report.append(dict(
            issue_month=m,terminal_month=n,issue_day=start,expiry_session_10=E,scheduled_delivery_session_13=L,
            same_contract=code,next_month_quoted_contract=term['legs'][0]['code'],
            issue_scored_607=front,terminal_scored_607=back,linked_scored_607=front and back,
            original_748=bool(prev),F_close=F,F_same_day_settle=leg['settle'],F_volume=leg['vol'],
            F_open_interest=leg['interest'],issue_spot=p0,next_spot_same_source=p1,
            log_cpi_change=delta,delivery_vwap_116=float(base['vwap']) if base else None,
            scheduled_delivery_spot_116=bridge.num(base,'delivery_spot'),
            calendar_days_to_scheduled_delivery=(date.fromisoformat(L)-date.fromisoformat(start)).days if L else None,
            calendar_days_to_expiry=(date.fromisoformat(E)-date.fromisoformat(start)).days,
            grade_adjustment_actual=None,location_adjustment_actual=None,carrying_cost_actual=None,
            statutory_alternative_adjustment=-25000 if code<'LC2512' else -15000,
            realized_spot_less_F=cash(p1,F),dual_less_F=cash(end['delivery_vwap_strict'],F),
            tape_less_F=cash(end['delivery_vwap_tape'],F),**end,**signs))
    return report,records


def summarize(panel,sessions):
    def totals(g):
        return dict(n=len(g),old=sum(r['delivery_vwap_116'] is not None for r in g),
                    official=sum(r['official_delivery'] is not None for r in g),
                    spot=sum(r['next_spot_same_source'] is not None for r in g),
                    strict=sum(r['delivery_vwap_strict'] is not None for r in g),
                    clean=sum(r['delivery_vwap_clean'] is not None for r in g),
                    tape=sum(r['delivery_vwap_tape'] is not None for r in g),
                    tiers={k:sum(r['tier']==k for r in g) for k in TIERS})
    raw = [r for r in sessions if r['snapshots'] is not None]
    return dict(all_pairs=totals(panel),**{key:totals([r for r in panel if r[key]]) for key in
                ('issue_scored_607','terminal_scored_607','linked_scored_607','original_748')},
                sessions=len(sessions),native=len(raw),zero=sum(not r['lots'] for r in raw),
                five_missing=sum(r['missing_5min'] for r in raw),
                daily_outside=sum(r['daily_in_range'] is False for r in raw),
                bars_outside=sum(r['bars_in_range'] is False for r in raw),
                outside_lot_share=(sum(r['lots'] for r in raw if r['daily_in_range'] is False)/
                                   sum(r['lots'] for r in raw)),
                outside_pre=sum(r['daily_in_range'] is False and 'LC2402'<=r['contract']<='LC2509' for r in raw),
                outside_post=sum(r['daily_in_range'] is False and r['contract']>'LC2509' for r in raw),
                both_outside=sum(r['bars_in_range'] is False and r['daily_in_range'] is False for r in raw),
                restored_zero=sum(not r['lots'] and not r['original_daily'] and r['contract']>'LC2509' for r in raw),
                unknown_lots=sum(r['lots'] is None for r in sessions),
                undated_L=sum(not r['scheduled_delivery_session_13'] for r in panel))


def verify(body):
    require(body['id']==854 and body['code']==signature() and set(body)=={'id','code','private','coverage'}
            and set(body['private'])=={'contracts.json','sessions.json'}
            and all(len(v)==64 and int(v,16)>=0 for v in body['private'].values()),'Frozen code and evidence')
    r = body['coverage']
    for k,n,old in zip(('all_pairs','issue_scored_607','terminal_scored_607','linked_scored_607','original_748'),
                       (36,22,22,20,11),(20,12,13,11,11),strict=True):
        scope = r[k]
        t = scope['tiers']
        require(scope['n']==sum(t.values())==n and set(t)==set(TIERS) and min(t.values())>=0 and
                scope['old']==old and scope['official']==0 and scope['spot']<=n and
                0<=scope['clean']<=scope['strict']==t['dual']<=scope['tape']==t['dual']+t['tape_only']<=n,
                'Partition and terminal qualification')
    require(r['sessions']==360 and r['native']==300 and r['zero']==13 and r['restored_zero']==6 and
            r['five_missing']==1 and r['undated_L']==1 and
            0<=r['both_outside']<=min(r['daily_outside'],r['bars_outside'])<=r['native'] and
            0<r['outside_lot_share']<1 and r['outside_pre']+r['outside_post']==r['daily_outside'] and
            r['outside_pre']==24 and r['outside_post']==13 and r['unknown_lots']==2 and
            r['linked_scored_607']['clean']==6 and r['original_748']['clean']==4 and
            r['linked_scored_607']['tape']==20 and r['linked_scored_607']['strict']==19,
            'Native coverage and missing observations')
    return r


def load(lab,edition='A'):
    """Return 36 dated market pairs, without assigning a score to new months."""
    require(edition in ('A','B'),'Edition')
    out = location(lab)/edition
    body = read(out/'audit.json')
    verify(body)
    if PUBLIC.exists():
        require(body==read(PUBLIC),'Certified audit')
    require(all(digest(out/name)==v for name,v in body['private'].items()),'Private signatures')
    panel = read(out/'contracts.json')
    require(tuple(r['same_contract'] for r in panel)==CODES and
            summarize(panel,read(out/'sessions.json'))==body['coverage'],'Authenticated rows')
    return panel


def compute(lab,edition,publish=False):
    require(edition in ('A','B') and (not publish or edition=='B'),'A followed by B to publish')
    folder = location(lab)/edition
    code = signature()
    panel,group = rowset(lab,edition)
    folder.mkdir(exist_ok=True)
    private = {}
    for key,data in [('contracts.json',panel),('sessions.json',group)]:
        basis.seal(folder/key,data)
        private[key] = digest(folder/key)
    body = dict(id=854,code=code,private=private,coverage=summarize(panel,group))
    verify(body)
    basis.seal(folder/'audit.json',body)
    require(load(lab,edition)==panel,'Saved private data')
    if edition=='B':
        require(read(folder.parent/'A/audit.json')==body and load(lab,'A')==panel,'Dual replay')
    if publish:
        basis.seal(PUBLIC,body)
    return body


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(bool(args.lab)==bool(args.edition) and (not args.publish or args.lab),'Complete CLI')
    print(verify(compute(args.lab,args.edition,args.publish) if args.lab else read(PUBLIC)))
