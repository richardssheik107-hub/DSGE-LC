"""Section 320: reconcile printed production and operating rates with the 69-month core.

Private tables are written only beneath a fresh local output folder. This does
not update any model defaults or substitute historical estimates for releases.
"""
import argparse
from calendar import monthrange
from collections import Counter
from datetime import date
from pathlib import Path
import re
import subprocess

from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     measurement, months, private_directory, read, require, rows, write_json)

REF = ROOT/'references/lc_evidence_emp_routes_20261225.json'
OUT = VERIFY/REF.name
ARCHIVE = ROOT/'references/lc_phase1_sources_20261216.csv'
LATE = ROOT/'references/lc_evidence_production_followup_20261225.json'
JOINT = VERIFY/'lc_evidence_equation_map_20261219.json'
CORE = ROOT/'data/recovered/core_monthly_panel_2020-01_2025-09.csv'
FIRST = VERIFY/'lc_phase1_measurement_20261216.json'
MONTHLY = VERIFY/'monthly_observations_20261210.json'
FILES = [REF, ARCHIVE, LATE, VERIFY/LATE.name, JOINT, FIRST, MONTHLY, Path(__file__).resolve()]
PLAN = read(REF)
ROUTES = tuple(PLAN['order'])
LABELS = ('sc_t', 'mica_t', 'salt_t', 'recycle_t', 'total_t', 'sc_pct', 'mica_pct', 'salt_pct')
CORE_COLS = dict(zip((*LABELS[:3], 'total_t'), ('lc_output_spodumene_t', 'lc_output_lepidolite_t',
                                                'lc_output_brine_t', 'lc_output_total_t'), strict=True))
DATES = months(*PLAN['contrasts']['all'])
ARTIFACTS = ['routes.csv', 'editions.csv', 'core_check.csv', 'weights.csv']
PAT = re.compile(r'(20\d\d)/(\d{1,2})/(\d{1,2})\s+(.+)$')


def metadata():
    entries = mapped(rows(ARCHIVE), 'key')
    late = read(LATE)['sources']['th0723']
    index = {}
    for key, start, end, issue, q_page, u_page, kind in PLAN['versions']:
        if key == 'th0723':
            r = late
            require((issue, q_page, u_page)==(r['issue'], r['page'], r['rate_page']), 'July pages')
        else:
            r = entries[key]
            require(r['name'].endswith(issue) and r['pages']==f'{q_page},{u_page}', 'Earlier pages')
        require(end < issue[:7] and key not in index, 'Post-month selection')
        index[key] = dict(report=key, report_date=issue, q_page=q_page, rate_page=u_page,
                          total_type=kind, source_url=r['url'], sha256=r['sha256'])
    return index


def schedule():
    result = {}
    for key, start, end, *_ in PLAN['versions']:
        for t in months(start, end):
            require(t not in result, 'Overlapping cuts')
            result[t] = key
    require(list(result)==DATES and len(DATES)==42, 'Coverage')
    return result


def printed(file, info):
    """Read only same-report pairs ending after 2022 and before the report month."""
    require(digest(file)==info['sha256'], 'Source hash '+file.name)
    receipt = read(file.with_suffix('.json'))
    require(receipt['url']==info['source_url'] and receipt['sha256']==info['sha256'], 'PDF receipt')
    data = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(file), '-'],
                                   stderr=subprocess.DEVNULL).decode('utf8').split('\f')
    issued = date.fromisoformat(info['report_date'])
    require(re.search(fr'{issued.year}年0?{issued.month}月0?{issued.day}日', ''.join(data[0].split())),
            'Cover date')
    parts = []
    for field in ('q_page', 'rate_page'):
        text = data[info[field]-1]
        clean = ''.join(text.split())
        heading = '锂辉石锂云母盐湖回收' if field=='q_page' else '碳酸锂氢氧化锂锂辉石锂云母盐湖'
        units = '碳酸锂产量（吨）' if field=='q_page' else '锂盐开工率（%）'
        require(all(s in clean for s in (heading, units, 'SMM', 'iFinD', '通惠期货研发部')), 'Units')
        page = {}
        for line in text.splitlines():
            hit = PAT.search(line)
            if not hit:
                continue
            y, m, d = map(int, hit.groups()[:3])
            t = f'{y}-{m:02}'
            if t not in DATES or t >= info['report_date'][:7]:
                continue
            require(t not in page and d==monthrange(y, m)[1], 'Calendar')
            cells = hit[4].split()
            if field=='q_page':
                grades = info['total_type']=='grades'
                require(len(cells)==(6 if grades else 7), 'Output columns')
                total = sum(map(int, cells[:2])) if grades else int(cells[0])
                page[t] = [*map(int, cells[-4:]), total]
            else:
                require(len(cells)==5, 'Survey columns')
                page[t] = list(map(int, cells[-3:]))
        parts.append(page)
    q, u = parts
    require(u.keys()<=q.keys(), 'Rates without output')
    result = {}
    for t in sorted(u):
        require(min(q[t])>0 and 0<min(u[t]) and max(u[t])<=100, 'Amounts and rates')
        result[t] = dict(zip(LABELS, q[t]+u[t], strict=True))
    return result


def archived(home, late):
    """Read all prior control vintages, including superseded or incomplete observations."""
    earlier = measurement(home, '开工率版本.csv')
    controls = {}
    for a in earlier:
        if a['month'] not in DATES:
            continue
        cols = {k: int(float(a[k])) for k in LABELS if a[k]}
        require(all(v==float(a[k]) for k,v in cols.items()), 'Integer units')
        controls[a['key'],a['month']] = (a['report'], cols)
    hashes = read(VERIFY/LATE.name)['local_sha256']
    reg = read(LATE)['sources']
    for a in rows(late/'核验/vintages.csv', hashes['vintages.csv']):
        key = a['source']
        key = 'TH2603' if key=='march' else key
        t = a['month']
        if t not in DATES:
            require((key,t)==('th0828','2026-07'), 'Outside version control period')
            continue
        issue = '2026-03-12' if key=='TH2603' else reg[key]['issue']
        cols = {k: int(a[k.replace('_t','').replace('_pct','_rate')]) for k in LABELS}
        if (key,t) in controls:
            require(controls[key,t]==(issue,cols), 'Repeated extraction disagrees')
        controls[key,t] = (issue,cols)
    first = rows(home/'第一阶段交付_20261217/联合观察.csv',
                 read(JOINT)['summary']['private_panels']['联合观察.csv'])
    return controls, mapped([r for r in first if r['sc_t']], 'month')


def reconcile(base):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    late = base/'改期与市场_20261225/产量延续A'
    meta = metadata()
    pdf = {k: printed((late if k=='th0723' else home/'来源原件')/(k+'.pdf'), z)
           for k,z in meta.items()}
    controls, original = archived(home, late)
    require(list(original)==DATES[:33], '33-month parent')
    for k, series in pdf.items():
        for t, z in series.items():
            require(controls[k,t]==(meta[k]['report_date'],z), 'PDF vs archive '+k+' '+t)
    source = schedule()
    panel = {}
    for t,k in source.items():
        z = pdf[k][t]
        if t in original:
            a = original[t]
            require(k==a['report'] and meta[k]['report_date']==a['report_date'] and
                    all(int_value==float(a['paired_t' if j=='total_t' else j])
                        for j,int_value in z.items()), 'Preserve parent observations')
        q = sum(z[j] for j in LABELS[:3])
        gap = q + z['recycle_t'] - z['total_t']
        require(gap==int(t=='2023-03'), 'Preserve rounding difference')
        panel[t] = dict(month=t, **z, primary_t=q, sum_gap_t=gap, recycle_pct='',
                        days=monthrange(*map(int,t.split('-')))[1], **meta[k])
    versions = []
    for (k,t),(issue,z) in sorted(controls.items()):
        paired = len(z)==len(LABELS)
        status = ('selected' if k==source[t] else 'not_closed' if issue[:7]<=t
                  else 'incomplete' if not paired else 'other_pair')
        require(status!='selected' or z==pdf[k][t], 'Selected vintage')
        delta = {f'd_{j}':z[j]-panel[t][j] if j in z else '' for j in LABELS}
        versions.append(dict(month=t, report=k, issue=issue, status=status, selected=source[t],
                             n_fields=len(z), different=sum(v!='' and v!=0 for v in delta.values()),
                             **{j:z.get(j,'') for j in LABELS}, **delta))
    return panel, versions, controls


def inspect_core(base, panel, controls):
    expected = read(MONTHLY)['base']['source_hashes'][CORE.relative_to(ROOT).as_posix()]
    require(digest(CORE, True)==expected, 'Core LF hash')
    raw = mapped(rows(CORE), 'month')
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    check = mapped(measurement(home, 'months_local.csv', '计算结果'), 'month')
    require(list(raw)==list(check)==months('2020-01','2025-09'), '69-month support')
    audit = []
    for t,z in raw.items():
        data = {k:int(float(z[c])) for k,c in CORE_COLS.items()}
        require(all(v==float(check[t][CORE_COLS[k]])==float(z[CORE_COLS[k]]) for k,v in data.items()),
                'Core crosswalk')
        residual = data['total_t'] - sum(data[k] for k in LABELS[:3])
        delta = {'d_'+k:(panel[t][k]-v if t in panel else '') for k,v in data.items()}
        if t=='2024-06':
            issue, alt = controls['TH2406',t]
            require(issue=='2024-06-26' and all(alt[k]==v for k,v in data.items()),
                    'June same-month version')
        audit.append(dict(month=t, **data, residual_t=residual,
                          comparison=panel[t]['report'] if t in panel else '', **delta))
    return audit



def share(v):
    require(len(v)==3 and min(v)>0, 'Three primary terms')
    return [x/sum(v) for x in v]


def sums(data, mode, tonnes=0., pp=0.):
    """At each extreme the same direction is applied to every month within one route."""
    require(mode in ('output', 'denominator'), 'Definition')
    base = [0.,0.,0.]
    for a in data:
        for j,k in enumerate(ROUTES):
            q, u = a[k+'_t'] + tonnes, a[k+'_pct'] - pp
            require(q>0 and 0<u<=100, 'Interior rounding box')
            base[j] += q if mode=='output' else 100*q/u
    return base


def profile(data, mode):
    points = sums(data, mode)
    fixed = share(points)
    monthly = [share(sums([r], mode)) for r in data]
    omit = [share(sums(data[:i]+data[i+1:], mode)) for i in range(len(data))]
    out = []
    for j,k in enumerate(ROUTES):
        fields = dict(weight=fixed[j], mean_month=sum(v[j] for v in monthly)/len(monthly),
                      omit_lo=min(v[j] for v in omit), omit_hi=max(v[j] for v in omit))
        for label, margin in zip(('printed', 'wide'), PLAN['round_t'], strict=True):
            lo = sums(data, mode, -margin, -PLAN['rate_half_pp'])
            hi = sums(data, mode, margin, PLAN['rate_half_pp'])
            # Marginal bounds use opposite extremes for the other two routes.
            for suffix, own, rest in [('lo',lo,hi), ('hi',hi,lo)]:
                z = rest.copy()
                z[j] = own[j]
                fields[label+'_'+suffix] = share(z)[j]
        out.append(dict(route=k, **fields))
    return out


def diagnostic(panel):
    details, results = [], {}
    for name, bounds in PLAN['contrasts'].items():
        ts = months(*bounds)
        data = [panel[t] for t in ts]
        # No transition across the edges of a subperiod.
        signs = []
        for a,b in zip(data,data[1:]):
            dsc = b['sc_t']-a['sc_t']
            dother = b['primary_t']-a['primary_t']-dsc
            signs.append(dsc*dother)
        summary = dict(months=len(ts), changes=len(signs), opposite=sum(x<0 for x in signs),
                       tied=sum(x==0 for x in signs))
        for mode in ('output','denominator'):
            w = profile(data, mode)
            summary[mode] = w
            details.extend(dict(period=name, start=ts[0], end=ts[-1], basis=mode, **r) for r in w)
        results[name] = summary
    return results, details


def summarize(panel, editions, core):
    pairs = [v for v in editions if v['status']=='other_pair']
    matched = [a for a in core if a['comparison']]
    return dict(coverage=[min(panel),max(panel),len(panel)], units=PLAN['units'],
                picked=dict(Counter(r['report'] for r in panel.values())),
                vintage_rows=len(editions), status=dict(Counter(r['status'] for r in editions)),
                comparisons=len(pairs)*len(LABELS),
                discrepancies={r['report']+'_'+r['month']:r['different'] for r in pairs if r['different']},
                missing={k:sum(a[k]=='' for a in panel.values()) for k in (*LABELS,'recycle_pct')},
                imbalance={t:r['sum_gap_t'] for t,r in panel.items() if r['sum_gap_t']},
                core=[len(core),len(matched),len(panel)-len(matched)],
                core_mismatch={k:[r['month'] for r in matched if r['d_'+k]] for k in CORE_COLS},
                negative_core_remainder=[a['month'] for a in core if a['residual_t']<0])


def validate(v):
    check_hashes(v, FILES)
    require(v['sources']==metadata() and v['config']==PLAN, 'Registered vintage plan')
    a = v['reconciliation']
    require(a['coverage']==[DATES[0],DATES[-1],42] and a['units']==PLAN['units'] and
            a['picked']==dict(Counter(schedule().values())) and a['core']==[69,33,9] and
            a['negative_core_remainder']==['2021-09'] and a['imbalance']=={'2023-03':1},
            'Coverage, timing or aggregate gap')
    require(a['vintage_rows']==210 and a['status']==dict(selected=42, other_pair=127,
            incomplete=39, not_closed=2) and a['comparisons']==1016 and
            a['discrepancies']=={'TH2310_2023-09':6,'TH2406_2023-10':1} and
            a['missing']==dict.fromkeys(LABELS,0)|{'recycle_pct':42}, 'Survey reconciliation')
    require(a['core_mismatch']=={k:(['2023-04'] if k=='total_t' else [])+['2024-06']
                                for k in CORE_COLS}, 'Core differences')
    require(set(v['profiles'])==set(PLAN['contrasts']), 'Each comparison')
    for name, options in v['profiles'].items():
        n = len(months(*PLAN['contrasts'][name]))
        require(options['months']==n and options['changes']==n-1 and
                0<=options['opposite']<=n-1-options['tied']<=n-1, 'Matched differences')
        for basis in ('output','denominator'):
            profile_rows = options[basis]
            require(tuple(w['route'] for w in profile_rows)==ROUTES, 'Route order')
            for f in ('weight','mean_month'):
                require(abs(sum(w[f] for w in profile_rows)-1.)<1.e-12,'Normalization')
            for w in profile_rows:
                require(0.<w['wide_lo']<=w['printed_lo']<=w['weight']<=w['printed_hi']<=
                        w['wide_hi']<1. and 0.<w['omit_lo']<=w['weight']<=w['omit_hi']<1.,
                        'Marginal envelopes')
    require(v['profiles']['joint']['opposite']==9 and set(v['local_sha256'])==set(ARTIFACTS)
            and all(re.fullmatch('[a-f0-9]{64}',x) for x in v['local_sha256'].values()),
            'Joint count and output hashes')
    return v


def run(base, out, publish=False):
    panel, editions, controls = reconcile(base)
    core = inspect_core(base, panel, controls)
    profiles, weights = diagnostic(panel)
    val = dict(sha256_lf=fingerprints(FILES), config=PLAN, sources=metadata(),
               reconciliation=summarize(panel, editions, core), profiles=profiles)
    private_directory(out)
    tables = dict(zip(ARTIFACTS,[list(panel.values()),editions,core,weights],strict=True))
    result = validate(finish(out, val, tables))
    if publish:
        write_json(OUT,result)
    print('Verified versions',len(editions),'months',len(panel),'core',len(core))
    print('Route table SHA256',result['local_sha256']['routes.csv'])
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    run(**vars(cli.parse_args()))
