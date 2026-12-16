"""Rebuild dates from a local evidence folder and keep every observed level private."""
from pathlib import Path
import argparse
import json
import re
import subprocess
from datetime import date
import pandas as pd
import numpy as np

from cost_store import HOME, SRC, RES, OUT, take, REPO, sha
from verify_book import verify_inputs
from release_clock import CPI, INDEX, ensure, evaluate, calendar, month_end, read_csv

ADDED = {
    'TH250506': ('2025-04-30', 'grade_sum'),
    'TH250509': ('2025-05-08', 'grade_sum'),
    'TH250820': ('2025-08-20', 'total'),
    'TH250915': (None, 'daily'),
    'TH250916': ('2025-09-15', 'total_and_rates'),
    'TH250929': (None, 'daily'),
    'TH251014': ('2025-10-13', 'total_and_rates')
}


def filename_day(url):
    stamp = url.rsplit('/', 1)[1][:8]
    return date.fromisoformat(stamp[:4]+'-'+stamp[4:6]+'-'+stamp[6:8]).isoformat()


def parse_weekly(text, key, day, kind):
    ensure(day.replace('-', '') in re.sub(r'\D', '', text[0]), key)
    prod, util = text[13:15]
    ensure('碳酸锂月度产量' in prod and '云母' in prod and '盐湖' in prod, key)
    ensure('开工率' in util and '碳酸锂' in util, key)
    z = {}
    for pg, page in [(14, prod), (15, util)]:
        for line in page.splitlines():
            hit = re.search(r'(20\d\d)/(\d+)/(\d+)\s+(.+)$', line)
            if not hit:
                continue
            m = f'{hit[1]}-{int(hit[2]):02d}'
            ensure(int(hit[3]) == month_end(m).day and m < day[:7], (key, m))
            fields = hit[4].split()
            if pg == 14:
                ensure(m not in z, (key, m))
                if kind == 'grade_sum':
                    ensure('工业级' in prod and len(fields) == 6, key)
                    total = int(fields[0]) + int(fields[1])
                    parts = fields[2:]
                else:
                    ensure('总产量' in prod and len(fields) in (3, 7), (key, m))
                    total = int(fields[0])
                    parts = fields[3:]
                z[m] = dict(key=key, report=day, month=m, q_page=14, total_t=total,
                            final_period=True, reliable_pair=False)
                if parts:
                    z[m].update(zip(('sc_t', 'mica_t', 'salt_t', 'recycle_t'), map(int, parts), strict=True))
                else:
                    ensure((key, m) == ('TH250916', '2025-08'), 'Undocumented missing route values')
            else:
                ensure(m in z and 'util_pct' not in z[m] and len(fields) == 5, (key, m))
                z[m].update(zip(('util_pct', 'oh_pct', 'sc_pct', 'mica_pct', 'salt_pct'),
                                map(int, fields), strict=True))
                z[m].update(util_page=15, reliable_pair='sc_t' in z[m])
    ensure(len(z) == 29, key)
    ensure(sum('util_pct' in row for row in z.values()) == (29 if kind == 'total_and_rates' else 0), key)
    return list(z.values())


def additions(folder):
    extra, rows = {}, []
    for key, (cover, kind) in ADDED.items():
        file = folder / (key + '.pdf')
        entry = json.loads(file.with_suffix('.json').read_text(encoding='utf8'))
        url = entry['url']
        ensure(re.fullmatch(r'https://www\.(thqh|tlqh)\.com\.cn/A_UpLoad/upload_file/\d{14}_\d+\.pdf', url), key)
        ensure(entry['key'] == key and entry['sha256'] == sha(file) and entry['http'] == 200, key)
        pages = subprocess.check_output(['pdftotext', '-layout', '-enc', 'UTF-8', str(file), '-'],
                                        stderr=subprocess.DEVNULL).decode().split('\f')
        daily = kind == 'daily'
        ensure(len(pages) - 1 == (7 if daily else 24 if kind == 'grade_sum' else 23), key)
        ensure('碳酸锂' in pages[0], key)
        if daily:
            ensure('日度市场总结' in pages[0], key)
        else:
            rows.extend(parse_weekly(pages, key, cover, kind))
        extra[key] = dict(issuer='通惠期货', cover=cover, url=url, sha256=entry['sha256'],
                          retrieved_utc=entry['retrieved_utc'], pages=len(pages) - 1, kind=kind,
                          used_pages=[] if daily else [14, 15],
                          use='screened_out' if daily else 'Q_and_U' if kind == 'total_and_rates' else 'Q_only')
    return extra, pd.DataFrame(rows)


def prepare(folder):
    ensure(RES == HOME/'经营成本核对' and OUT == HOME/'计算结果', 'Frozen data folders required')
    verify_inputs()
    extra, new = additions(folder)
    old = take('开工率版本')
    cols = [c for c in new.columns if c in old.columns]
    full = pd.concat([old[cols], new[cols]], ignore_index=True)
    ensure(not full.duplicated(['month', 'key']).any(), 'Duplicate month')
    for field in ['util_pct', 'sc_pct', 'salt_pct', 'mica_pct']:
        ensure(full[field].dropna().between(0, 100).all(), field)
    ensure((full.final_period == (full.month < full.report.str[:7])).all(), 'Forecast flag')
    full['national'] = full.final_period & full.util_pct.notna() & full.total_t.notna()
    full['route'] = full.national & full[['sc_t','mica_t','salt_t','sc_pct','mica_pct','salt_pct']].notna().all(axis=1)
    ensure((full.route == full.reliable_pair).all(), 'Inconsistent route mask')
    registry = {x['key']:x for x in read_csv(REPO / 'references/lc_phase1_sources_20261216.csv')}
    reports = {}
    for k, g in full.groupby('key'):
        meta = registry.get(k) or extra[k]
        stamp = filename_day(meta['url'])
        ensure(g.report.nunique() == 1, k)
        d = g.report.iloc[0]
        ensure(stamp >= d, k)
        reports[k] = dict(cover=d, path_day=stamp, q_page=int(g.q_page.iloc[0]),
                          u_page=int(g.util_page.dropna().iloc[0]) if g.national.any() else None,
                          quantity=sorted(g.loc[g.final_period & g.total_t.notna(), 'month']),
                          national=sorted(g.loc[g.national, 'month']), by_route=sorted(g.loc[g.route, 'month']))
    full['path_day'] = full.key.map({k:r['path_day'] for k,r in reports.items()})
    q = pd.read_csv(HOME/'补充核验/35月发布核对.csv')
    aux = take('统计局旬价')
    cpi = {x['month']:x for x in read_csv(CPI) if x['series']=='CPI' and x['measure']=='mom'}
    obs = take('联合观察月表').set_index('month')
    monthly = []
    for x in q.itertuples():
        m = x.month
        v = cpi[m]
        f = (CPI.parent / v['raw_file']).resolve()
        ensure(f.is_relative_to(CPI.parent) and sha(f) == v['raw_sha256'], m)
        g = aux[aux.mth==m].sort_values('ten_index')
        ensure(g.ten_index.tolist()==[1,2,3], m)
        dekads = [z.release if z.verified_page else None for z in g.itertuples()]
        ensure((all(dekads) and max(dekads)==obs.at[m,'last_aux_date']) or
               (not all(dekads) and pd.isna(obs.at[m,'basket'])), m)
        if x.key != 'SMM_202408_brief':
            ensure(registry[x.key]['sha256']==x.sha256, x.key)
        unit = 'none' if pd.isna(x.origin_t) else 'tonne' if x.unit_type=='吨' else 'rounded_or_approximate'
        monthly.append(dict(month=m, smm_key=x.key, smm=x.date, amount_kind=unit,
                            rate_decimals=int(x.pct_digits), cpi=v['release_date'], dekads=dekads))
    public = dict(version=1, input_commit='544ad139660d22dc95dc9234e59bbafbfbf02c3b',
                  source_registry='references/lc_phase1_sources_20261216.csv',
                  cpi_release_registry='data/public_downloads/nbs_monthly_price_indices.csv',
                  supplemental_smm='docs/validation/lc_phase1_measurement_20261216.json#supplement_2024_08',
                  time_zone='Asia/Shanghai', cutoff='End of the indicated calendar day',
                  weekly_dates='Later of cover date and date embedded in source URL, also tested plus 7 days. No proof of exact publication hour or earliest availability.',
                  commercial_delivery='Assume monthly nominal spot, mineral and FX quotes known by period end. Vendor arrival and revision history unverified.',
                  quantity='Separate SMM rounded rates, SMM printed amounts, and within-report pairs of monthly levels. Never use a future monthly estimate as an outcome.',
                  change='Require adjacent months. Q/U pairs require the two months in a single dated report. National and route availability tracked separately.',
                  caveat='Dates and availability metadata only. No commercial levels or rates. Later retrieval cannot establish what any agent actually observed.',
                  additional_sources=extra, weekly=reports, months=monthly)
    return public, full, obs


def compare(archive, full, obs, dest):
    by_key = full.set_index(['key','month'])
    compare = []
    for i, r in enumerate(calendar(archive)):
        m = r['month']
        for kind, metrics in [('QU', {'Q':'total_t','U':'util_pct'}),
                ('QU_route', {'Q_SC':'sc_t','U_SC':'sc_pct','Q_LM':'mica_t','U_LM':'mica_pct'})]:
            key = r[kind + '_source']
            if not key:
                continue
            prior = obs.index[i - 1]
            for var, col in metrics.items():
                a, b = [float(by_key.at[(key, s), col]) for s in [prior, m]]
                target = {'Q':'Q_same','U':'U_same'}.get(var,var)
                factor = 100 if var.startswith('U') else 1
                u, v = [float(obs.at[s,target])*factor for s in [prior,m]]
                x, y = np.log(b/a), np.log(v/u)
                compare.append(dict(month=m, series=var, unit='%' if factor==100 else 't', key=key,
                    date_proxy=r[kind], earlier_t0=a, earlier_t1=b, frozen_t0=u, frozen_t1=v,
                    earlier_change=x, frozen_change=y, delta_log=x-y,
                    changed=abs(x-y)>1.e-10, opposite_sign=x*y < -1.e-16))
    z = pd.DataFrame(compare)
    ensure(z.shape[0]==32*6, 'Month-pair count')
    z.to_csv(dest/'同报差分与后报差分.csv', encoding='utf-8-sig', index=False, lineterminator='\n', float_format='%.15g')
    full.sort_values(['month','path_day','key']).to_csv(dest/'周报逐版对照.csv', encoding='utf-8-sig', index=False,
                                                        lineterminator='\n', float_format='%.15g')
    return dict(report_rows=len(full), same_month_excluded=int((~full.final_period).sum()),
                same_report_changes=len(z), changes_by_variable=z.groupby('series').changed.sum().to_dict(),
                reversals=z.groupby('series').opposite_sign.sum().to_dict(),
                cpi_local_sha_checks=len(obs), national_rows=int(full.national.sum()), route_rows=int(full.route.sum()))


def second_read(full, folder):
    """Optional independent check with pdfplumber 0.11.10 using XY positions, not text lines."""
    import pdfplumber
    from collections import Counter
    counts = Counter()
    for key, g in full.groupby('key'):
        f = (folder if key in ADDED else SRC) / (key + '.pdf')
        base = g.set_index('month')
        start = int(g.q_page.iloc[0])
        with pdfplumber.open(f, pages=[start, start+1]) as pdf:
            for page in pdf.pages:
                prod = page.page_number == start
                words = sorted(page.extract_words(), key=lambda item: item['x0'])
                seen = set()
                labels = [d for d in words if re.fullmatch(r'20\d\d/\d+/\d+',d['text'])]
                tops = sorted(d['top'] for d in labels)
                margin = min(4., .35 * min(np.diff(tops), default=12.))
                for d in labels:
                    day = pd.Timestamp(d['text'])
                    m = day.strftime('%Y-%m')
                    if not '2022-11' <= m <= '2025-09':
                        continue
                    ensure(day.is_month_end and m not in seen and m in base.index, (key, m))
                    seen.add(m)
                    a = [w['text'] for w in words if w['x0']>d['x0'] and abs(w['top']-d['top'])<margin]
                    if prod:
                        ensure(len(a) in (3, 6, 7), (key, m))
                        values = [sum(int(z) for z in a[:2]) if len(a)==6 else int(a[0])]
                        values += [float(z) for z in a[-4:]] if len(a)>=6 else [np.nan]*4
                        fields = ['total_t','sc_t','mica_t','salt_t','recycle_t']
                        counts['production_rows'] += 1
                    else:
                        ensure(len(a) in (2,4,5), (key, m))
                        fields = ['util_pct','sc_pct','mica_pct','salt_pct']
                        values = [int(a[0])] + ([int(z) for z in a[-3:]] if len(a)>2 else [np.nan]*3)
                        counts['utilization_rows'] += 1
                    for c, value in zip(fields, values, strict=True):
                        old = base.at[m,c]
                        ensure((pd.isna(old) and pd.isna(value)) or old == value, (key,m,c))
                        counts['numeric_cells' if pd.notna(value) else 'blank_cells'] += 1
                expected = set(base.index[base['total_t' if prod else 'util_pct'].notna()])
                ensure(expected==seen, (key, page.page_number, expected ^ seen))
    return dict(counts, library='pdfplumber', version=pdfplumber.__version__, reports=full.key.nunique())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path, help='New local-only destination')
    p.add_argument('--source', type=Path, default=HOME/'发布时间核对/原件')
    p.add_argument('--double-read', action='store_true', help='Additionally compare with pdfplumber==0.11.10')
    args = p.parse_args()
    ensure(not args.out.exists(), 'Use a new destination')
    record, df, obs = prepare(args.source)
    if INDEX.is_file():
        previous = json.loads(INDEX.read_text(encoding='utf8'))
        for key in ADDED:
            # Same publication, different retrieval session is permissible.
            previous['additional_sources'][key]['retrieved_utc'] = record['additional_sources'][key]['retrieved_utc']
        ensure(record == previous, 'Released calendar mismatch')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/INDEX.name).write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')
    summary = evaluate(record, args.out)
    evidence = compare(record, df, obs, args.out)
    if args.double_read:
        evidence['independent_parser'] = second_read(df, args.source)
    print(json.dumps(evidence, ensure_ascii=False))
    (args.out/'本地版本核验.json').write_text(json.dumps(dict(public=summary, local=evidence),
                       ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__=='__main__':
    main()
