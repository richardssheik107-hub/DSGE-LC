"""Read signed local daily bars and D45-D53 only. No quote reconstruction or download."""
from pathlib import Path
from decimal import Decimal
import csv, json, re

import argparse
from .record import ROOT as repo, fingerprints, write_json, require, digest as sha, read
DEFAULT = repo/'local/dispatch_20261227/quote_clock'
EXTRACT = '2a1837cbeb2c15e86739fbe9e5d0c88d8c0ff0709f28f766946d8a302442c3d1'
public = repo / 'references/lc_industry_mechanisms_20261227.csv'
source = repo / 'references/lc_phase1_gfex_extra_20261216.json'
clock = repo / 'docs/validation/lc_evidence_emp_market_20261225.json'


def csvrows(p):
    with p.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def numeric(v):
    return Decimal(v) if v not in ('', None, '-', '--') else None


def match(raw, bounds):
    if raw is None:
        return dict(available=False, traded=None, settlement=None, settlement_inside=None, overlap=None, contains=None)
    v,l,h,o,c,s = [numeric(raw.get(k)) for k in 'vlhocs']
    traded = v>0 if v is not None else None
    intraday = bool(traded and None not in [l,h,o,c] and 0<l<=min(o,c)<=max(o,c)<=h)
    settled = s is not None and s>0
    # Settlement is checked against its own contract's high/low only.
    # Never equate point-fixing intervals with close or settlement.
    result = dict(available=True, traded=traded, settlement=settled, intraday=intraday,
                  settlement_inside=(l<=s<=h) if settled and intraday else None,
                  overlap=None, contains=None)
    if intraday and bounds is not None:
        a,b = bounds
        result.update(overlap=max(l,a)<=min(h,b),contains=l<=a<=b<=h)
    return result


def run(base,out=DEFAULT):
    require(out.resolve().is_relative_to((repo/'local').resolve()),'Keep packet private')
    out.mkdir(parents=True,exist_ok=True)
    bars = base/'第一阶段_产业依据与方程检验/研究复核/补采_期货'
    reports = base/'产业研报/本地核对_方正中期成交与点价.csv'
    require(sha(reports)==EXTRACT,'Same private extract')
    files = {f['name']: f for f in read(source)['files']}
    contracts = ['LC2607','LC2609']
    calendar, quotes, inputs = set(), {c:{} for c in contracts}, {}
    for j in range(33):
        code = f'LC{24+j//12:02d}{1+j%12:02d}'
        p = bars / ('sina_'+code.lower()+'.txt')
        info = files[p.name]
        inputs[p.name] = sha(p)
        require(inputs[p.name]==info['sha256'] and info['url'].endswith('symbol='+code), 'Contract fingerprint')
        text = p.read_text(encoding='utf-8')
        series = json.loads(re.search('var _'+code.lower()+r'=\((\[.*\])\);', text, re.S)[1])
        days = [r['d'] for r in series]
        require(days == sorted(set(days)), 'Ordered trading dates')
        calendar.update(d for d in days if d.startswith('2026-06-'))
        if code in contracts:
            quotes[code] = {r['d']:r for r in series if r['d'] in calendar}
    dates = sorted(calendar)
    require(len(dates)>=10,'Common calendar')
    anchor = dates[9]
    for edition in 'AB':
        p = base / ('真实校准_20261225/市场'+edition+'/monthly.csv')
        require(sha(p)==read(clock)['local_sha256']['monthly.csv'],'#321 monthly signature')
        ref, = [r for r in csvrows(p) if r['month']=='2026-06']
        bar = quotes[contracts[0]][anchor]
        require((ref['day'],ref['contract'],ref['rank'])==(anchor,contracts[0],'10')
                and numeric(ref['close'])==numeric(bar['c']) and numeric(ref['settle'])==numeric(bar['s']),
                '#321 contracts and split clocks')
        inputs['monthly'+edition] = sha(p)
    meta = {r['编号']:r for r in csvrows(public)}
    data = csvrows(reports)
    require([r['证据编号'] for r in data]==[f'D{i}' for i in range(45,54)],'Complete signed report roster')
    packet = {}
    for row in data:
        item = row['证据编号']
        spec = meta[item]
        day = row['报告日']
        require(day==spec['索引日'] and day in dates and day not in packet and row['PDF页']==spec['PDF物理页']=='1'
                and row['SHA256'].lower().startswith(spec['原件SHA256前16位'].lower()), 'Report source')
        low,high = [numeric(row['文中点价区间'+k+'_元']) for k in ('下限','上限')]
        amt = numeric(row['百川贸易市场样本成交_吨'])
        require((amt is not None and amt>0 and low is not None and high is not None and 0<low<=high)
                or amt is low is high is None, 'Coverage and ordered endpoints')
        bounds = (low,high) if low is not None else None
        packet[day] = dict(id=item, trading_rank=dates.index(day)+1 if day in dates else None,
                           volume_reported=amt is not None, range_reported=bounds is not None,
                           other07=row['其他07合约成交'] or None, later=row['后点价'] or None,
                           **{c:match(quotes[c].get(day),bounds) for c in contracts})
    month = {day:{c:match(quotes[c].get(day),None) for c in contracts} for day in dates}
    summary = dict(june_days=len(dates),tenth=anchor,report_at_tenth=anchor in packet,
                   reports=len(packet), intervals=sum(a['range_reported'] for a in packet.values()))
    for code in contracts:
        summary[code] = {window:{k:sum(r[code][k] is True for r in table.values())
                        for k in ('available','traded','settlement','settlement_inside','overlap','contains')}
                        for window,table in [('june',month),('reports',packet)]}
    inputs['extract']=sha(reports)
    stamp=fingerprints([public,source,clock,Path(__file__).resolve()])
    audit = dict(id=626,sha256_lf=stamp,inputs=inputs, summary=summary, reports=packet, month=month,
                 scope='Sina secondary daily bars. Inclusive intraday range check only. No settlement-to-fixing comparison. No per-contract spot tonnes or pairing of discount and fixing.')
    path=out/'audit.json'
    if not path.exists():
        write_json(path,audit)
    require(read(path)==audit,'Authorized quote check differs')
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    print(json.dumps(run(cli.parse_args().study),allow_nan=False))
