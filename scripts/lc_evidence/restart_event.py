"""June 2023: set identification of route-level misses given only a national forecast."""

import argparse
from datetime import datetime
from fractions import Fraction
from itertools import combinations
import re
from pathlib import Path

from .record import (ROOT, VERIFY, check_hashes, close, digest, finish, fingerprints,
                     mapped, private_directory, read, require, rows, write_json)


REF = ROOT/'references/lc_evidence_restart_event_20261220.json'
OUT = VERIFY/'lc_evidence_restart_event_20261220.json'
UNITS = VERIFY/'lc_evidence_plan_units_20261220.json'
PHASE = VERIFY/'lc_evidence_phase1_20261217.json'
FILES = [REF, UNITS, PHASE, Path(__file__).resolve()]
DATES = ('2023-05', '2023-06')
ROUTES = ('sc', 'mica', 'salt', 'recycle')
FLOORS = {'nonnegative': Fraction(0), 'daily': Fraction(30, 31), 'monthly': Fraction(1)}
PLAN = dict(event=DATES[1], cutoff='2023-06-09 10:25', prior=DATES[0],
            selection='Influential month already selected in 48h. No tuning, no price inputs.',
            plan='One published national total only. No observed route-level forecast.',
            floors={k: str(v) for k, v in FLOORS.items()}, unit='monthly tonnes',
            assumption='Treat the later May route allocation as the forecast base for sensitivity only.',
            rate_note='Rates rounded to integer percent, independent half-point rounding stress. '
                      'No recycling rate. A ratio is not engineering capacity.')


def timeline(records):
    result = []
    cutoff = datetime.fromisoformat(PLAN['cutoff'])
    for name, r in records.items():
        d = datetime.fromisoformat(r['date_bjt'])
        role = r['role']
        if r['url'].startswith('https://static.cninfo.com.cn/finalpage/'):
            require('/'+str(d.date())+'/' in r['url'], 'Disclosure date')
        if role in ('prior', 'prior_secondary'):
            require(d.date() < cutoff.date(), 'Pre-release information required')
        elif role == 'announced':
            require(d == cutoff, 'Forecast cutoff')
        else:
            require(d.date() > cutoff.date() and role in ('realised', 'follow_up',
                    'file_creation_only', 'reconstruction'), 'Unexpected date or source role')
        result.append(dict(file=name, release=r['date_bjt'], role=role, title=r['source'],
                           url=r['url'], pages=','.join(r['markers']), sha256=r['sha256']))
    return sorted(result, key=lambda x: (x['release'], x['file']))


def texts(home, original):
    from bs4 import BeautifulSoup
    import pypdfium2 as pdf

    data = {}
    for name, r in read(REF)['sources'].items():
        folder = original if r['collection']=='new' else home/'来源原件'
        p = folder/name
        require(p.stat().st_size == r['bytes'] and digest(p) == r['sha256'], name)
        if p.suffix == '.html':
            data[name, '0'] = BeautifulSoup(p.read_text(encoding='utf8'),
                                            'html.parser').get_text(' ', strip=True)
        else:
            with pdf.PdfDocument(p) as pdf_doc:
                if r['role'] == 'file_creation_only':
                    stamp = 'D:'+datetime.fromisoformat(r['date_bjt']).strftime('%Y%m%d%H%M')
                    require(pdf_doc.get_metadata_dict()['CreationDate'].startswith(stamp), name)
                for i in r['markers']:
                    page = pdf_doc[int(i)-1]
                    tx = page.get_textpage()
                    data[name, i] = tx.get_text_bounded()
                    tx.close()
                    page.close()
        for i, targets in r['markers'].items():
            require(all(s in re.sub(r'\s+', '', data[name, i]) for s in targets), name+' '+i)
    return data


def extract(data):
    def value(file, pattern, page='0', times=1):
        hit = re.findall(pattern, re.sub(r'\s+', '', data[file, page]))
        require(len(hit)==1, file+' quantity')
        number = Fraction(hit[0].replace(',', ''))*times
        require(number.denominator==1, 'Fractional printed amount')
        return int(number)

    totals = [value('SMM2305.html', r'碳酸锂5月，中国碳酸锂产量为([\d,]+)吨'),
              value('SMM2306.html', r'碳酸锂6月，中国碳酸锂产量为([\d,]+)吨')]
    plan = value('SMM2305.html', r'行业整体开工率仍上行，预计6月产量为([\d,]+)吨')
    extra = [value('mysteel2306.pdf', m+r'月国内碳酸锂'+label+r'为([\d.]+)万吨', '39', 10000)
             for m, label in [('5','产量'), ('6','预估产量')]]
    line = value('tq0418.pdf', r'碳酸锂约([\d,]+)吨', '15')
    require(line == value('tq0831.pdf', r'电池级碳酸锂约([\d,]+)吨', '13'), 'Annual unit')

    def parse(file, page, day, n):
        candidates = [s.split() for s in data[file+'.pdf', page].splitlines()
                      if s.strip().startswith(day+' ')]
        require(len(candidates)==1 and len(candidates[0])==n+1, 'Dated columns')
        return candidates[0][1:]

    q, rates = [], []
    for day, total in zip(('2023/5/31', '2023/6/30'), totals):
        raw = [list(map(int, parse(k, '13', day, 6))) for k in ('TH2310', 'TH2310B')]
        u = [list(map(int, parse(k, '14', day, 5))) for k in ('TH2310', 'TH2310B')]
        later = parse('TH2509', '14', day, 7)
        require(raw[0]==raw[1] and u[0]==u[1] and sum(raw[0][:2])==sum(raw[0][2:])==total and
                int(later[0])==total and list(map(int, later[-4:]))==raw[0][2:], 'Vintage')
        q.append(raw[0][2:])
        rates.append(u[0][2:])
    return dict(totals=totals, plan=plan, q=q, rates=rates, parallel=extra, recycling_nameplate=line)


def reconcile(home, f):
    key = read(PHASE)['local_sha256']

    def panel(name):
        p = home/'第一阶段交付_20261217'/name
        return mapped(rows(p, key[name]), 'month')

    vintage, joint = panel('产量版本.csv'), panel('联合观察.csv')
    sources = read(REF)['sources']
    for i, month in enumerate(DATES):
        v, j = vintage[month], joint[month]
        s = sources['SMM230'+month[-1]+'.html']
        require(v['source_sha256']==s['sha256'] and v['source_url']==s['url'] and
                v['published_at']==s['date_bjt'] and j['report']=='TH2310B', 'Vintage origin')
        require(all(int(r[k])==f['totals'][i] for r in (v,j) for k in
                    ('first_t','book_t','case_t','later_t')), 'National tonnes')
        require([int(j[k+'_t']) for k in ROUTES]==f['q'][i] and
                [int(j[k+'_pct']) for k in ROUTES[:3]]==f['rates'][i], 'Panel route')


def rate_check(q0, q1, u0, u1):
    """Symmetric product difference q = u * (q/u), with u in percentage points."""
    require(min(q0, q1)>0 and .5<min(u0, u1) and max(u0,u1)<99.5, 'Rate or tonnes')

    def terms(a, b):
        load = (b-a)*(q0/a+q1/b)/2
        remainder = (a+b)*(q1/b-q0/a)/2
        close(load+remainder, q1-q0)
        return load, remainder, (q1/b)/(q0/a)

    load, remainder, _ = terms(u0, u1)
    # The load term increases in b and decreases in a. The intensity ratio does the opposite.
    low, _, upper = terms(u0+.5, u1-.5)
    high, _, lower = terms(u0-.5, u1+.5)
    return dict(load=load, residual=remainder, load_bounds=[low, high],
                residual_bounds=[q1-q0-high, q1-q0-low],
                monthly_constant_possible=lower<=1<=upper,
                daily_constant_possible=lower<=30/31<=upper,
                monthly_intensity_ratio=[lower, upper], daily_intensity_ratio=[lower*31/30, upper*31/30])

def route_bounds(q0, q1, forecast, mode):
    """All subsets, no signs imposed on surprises. Return constructive certificates too."""
    require(len(q0)==len(q1)==len(ROUTES) and min(q0)>0 and min(q1)>=0, 'Route inputs')
    floors = [FLOORS[mode]*q for q in q0]
    slack = forecast - sum(floors)
    gap = sum(q1) - forecast
    require(slack>=0 and gap>0, 'Forecast outside scope')
    idx = range(len(q0))
    # Vertices exhaust the residual forecast allocated after route-specific floors.
    vertices = [[b+(slack if i==j else 0) for i, b in enumerate(floors)] for j in idx]
    margins = [q1[i]-floors[i] for i in idx]
    result, witnesses = [], []
    for size in range(1, len(q0)+1):
        for group in combinations(idx, size):
            key = '+'.join(ROUTES[i] for i in group)
            level = sum(q0[i] for i in group)
            growth = sum(q1[i] for i in group) - level
            margin = sum(margins[i] for i in group)
            # Proper subsets can receive none or all of the free allocation.
            lo = margin-slack
            hi = margin if size<len(q0) else lo
            by_vertex = [sum(q1[i]-x[i] for i in group) for x in vertices]
            require(lo==min(by_vertex) and hi==max(by_vertex), 'Non-sharp bound')
            # Existence of a plan with nonnegative misses in group and exact hits outside.
            supports = min(margins)>=0 and margin>=gap
            if supports:
                missing = [gap*margins[i]/margin if i in group else Fraction(0) for i in idx]
                plan = [q1[i]-missing[i] for i in idx]
                require(sum(plan)==forecast and all(floors[i]<=plan[i]<=q1[i] for i in idx)
                        and sum(missing)==gap, 'Certificate')
                witnesses.append(dict(case=mode, subset=key,
                    **{r+'_planned': str(plan[i]) for i, r in enumerate(ROUTES)},
                    **{r+'_error': str(missing[i]) for i, r in enumerate(ROUTES)}))
            result.append(dict(case=mode, subset=key, size=size, change=growth,
                min_net=float(lo), max_net=float(hi), sufficient=supports,
                plan_change_if_all=growth-gap,
                min_monthly_decline_share=max(0, gap-growth)/level))
    return result, witnesses


def mineral_test(ore_may, other_june, forecast, mode):
    """Only the joint ore forecast is floored. The two other routes have no trend constraint."""
    floor = FLOORS[mode]
    need = forecast - other_june
    require(0<need<=forecast and floor*ore_may<=forecast, 'Ore-plan feasibility')
    threshold = need/floor if floor else None
    return dict(min_other_net=float(floor*ore_may-need),
                implied_ore_forecast_if_other_on_target=need,
                may_ore_break_even=float(threshold) if floor else None,
                shift_to_break_even=float(ore_may-threshold) if floor else None)


def analyze(f):
    q0, q1 = f['q']
    u0, u1 = f['rates']
    prior, actual = f['totals']
    plan = f['plan']
    require([sum(q0),sum(q1)]==[prior,actual] and len(u0)==len(u1)==3, 'Accounting')
    old = read(UNITS)
    require(actual==old['evidence']['june_actual'] and actual-plan==
            mapped(old['influence']['pair'], 'month')[PLAN['event']]['difference'], '48h')
    stats = dict(prior=prior, plan=plan, actual=actual, announced_change=plan-prior,
                 change=actual-prior, surprise=actual-plan, pct_surprise=100*(actual-plan)/plan,
                 parallel_change=f['parallel'][1]-f['parallel'][0],
                 annual_to_monthly_scale_only=f['recycling_nameplate']/12)
    routes = {k:dict(may=q0[i], june=q1[i], change=q1[i]-q0[i],
                    share_of_change=(q1[i]-q0[i])/(actual-prior),
                    rates=[u0[i],u1[i]] if i<3 else None,
                    operating=rate_check(q0[i],q1[i],u0[i],u1[i]) if i<3 else None)
              for i,k in enumerate(ROUTES)}
    close(sum(r['share_of_change'] for r in routes.values()), 1.)
    sets, certificates, summary = [], [], {}
    for mode in FLOORS:
        table, cert = route_bounds(q0, q1, plan, mode)
        sets.extend(table)
        certificates.extend(cert)
        conditional = mineral_test(sum(q0[:2]), sum(q1[2:]), plan, mode)
        close(conditional['min_other_net'], mapped(table, 'subset')['salt+recycle']['min_net'])
        summary[mode]=dict(
            ore_floor_only=conditional,
            possible_singles=[r['subset'] for r in table if r['size']==1 and r['sufficient']],
            sufficient_pairs=[r['subset'] for r in table if r['size']==2 and r['sufficient']],
            net_ranges={r['subset']:[r['min_net'],r['max_net']] for r in table if r['size']<=2})
    return dict(national=stats, routes=routes, cases=summary), {
        'bounds.csv':sets, 'existence_only.csv':certificates,
        'sources.csv':timeline(read(REF)['sources'])}


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and v['facts']==dict(
        totals=[33382,41123], plan=36982, q=[[11319,8452,7678,5933],[12579,10489,9299,8756]],
        rates=[[55,37,63],[61,43,76]], parallel=[32500,35500], recycling_nameplate=2500),
        'Printed values')
    stats, tables = analyze(v['facts'])
    require(stats==v['results'] and v['table_sizes']=={k:len(t) for k,t in tables.items()},
            'Reconstructed ranges')
    require(len(tables['sources.csv'])==20 and read(REF)['cutoff_bjt']==PLAN['cutoff'] and
            read(REF)['excluded']['local_status']==403, 'Versions')
    require(set(v['local_sha256'])==set(tables) and all(re.fullmatch('[0-9a-f]{64}', x)
            for x in v['local_sha256'].values()), 'Private audit')
    return v


def run(base, original, out):
    sig = fingerprints(FILES)
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    facts = extract(texts(home, original))
    reconcile(home, facts)
    results, tables = analyze(facts)
    require(sig==fingerprints(FILES), 'Input changed')
    record = dict(plan=PLAN, sha256_lf=sig, facts=facts, results=results,
                  table_sizes={k:len(t) for k,t in tables.items()})
    return validate(finish(private_directory(out), record, tables))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'original', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    report = run(args.base, args.original, args.out)
    if args.publish:
        write_json(OUT, report)
    print(report['results']['national'])
