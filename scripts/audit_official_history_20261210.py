"""Parse retained official responses and produce auditable public-data intake.

This script leaves the recovered core panel and model inputs untouched.
See the intake audit for provenance and redistribution restrictions.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean
from urllib.parse import urlencode

from bs4 import BeautifulSoup
from openpyxl import load_workbook

from download_official_history_20261210 import months, MOF, UN, SAFE_ARCHIVE

NBS_NAMES = {
    '居民消费价格': 'CPI',
    '工业生产者出厂价格': 'PPI',
    '工业生产者购进价格': 'PPIRM',
    '燃料动力类': 'PPIRM_FUEL',
    '燃料、动力类': 'PPIRM_FUEL',
    '化工原料类': 'PPIRM_CHEM',
    '有色金属材料及电线类': 'PPIRM_NONFERROUS',
    '黑色金属材料类': 'PPIRM_FERROUS',
    '木材及纸浆类': 'PPIRM_WOOD_PULP',
    '建筑材料及非金属类': 'PPIRM_CONSTRUCTION',
    '其它工业原材料及半成品类': 'PPIRM_OTHER_INDUSTRIAL',
    '其他工业原材料及半成品类': 'PPIRM_OTHER_INDUSTRIAL',
    '农副产品类': 'PPIRM_FARM',
    '纺织原料类': 'PPIRM_TEXTILE',
}
KNOWN_NBS = {
    'cpi_2024-07': 'https://www.stats.gov.cn/sj/zxfb/202408/t20240809_1955948.html',
    'ppi_2024-07': 'https://www.stats.gov.cn/sj/zxfb/202408/t20240809_1955949.html',
    'ppi_2024-01': 'https://www.stats.gov.cn/sj/zxfb/202402/t20240208_1947624.html',
}
TENORS = {'3M':'threeMonth', '6M':'sixMonth', '1Y':'oneYear'}
TARGET = months('2026-11')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def number(raw):
    if raw in (None, '', '—', '–', '-', '…', '...'):
        return None
    result = float(raw)
    if not math.isfinite(result):
        raise ValueError(f'Non-finite number: {raw}')
    return result


def html_rows(raw):
    soup = raw if isinstance(raw, BeautifulSoup) else BeautifulSoup(raw, 'html.parser', from_encoding='utf-8')
    for t in soup.find_all('table'):
        yield [[re.sub(r'\s+', '', c.get_text()) for c in tr.find_all(['th','td'], recursive=False)]
               for tr in t.find_all('tr') if tr.find_parent('table') == t]


def parse_nbs(raw, key):
    kind, month = key.split('_')
    year, mm = month.split('-')
    title_token = f'{year}年{int(mm)}月'
    text = BeautifulSoup(raw, 'html.parser', from_encoding='utf-8')
    plain = re.sub(r'\s+', '', text.get_text())
    if title_token not in plain:
        return {}, ''
    rows = {}
    for table in html_rows(text):
        cols = next((row for row in table[:5] if len(row) >= 3
                     and '环比' in row[1] and '同比' in row[2]), None)
        if cols is None:
            continue
        section = None
        for row in table:
            if len(row) < 3:
                continue
            label = re.sub(r'^[一二三四]、', '', row[0])
            if label in ('工业生产者出厂价格', '工业生产者购进价格'):
                section = label
            var = NBS_NAMES.get(label)
            if var is None or (kind == 'cpi') != (var == 'CPI'):
                continue
            if var.startswith('PPIRM_') and section != '工业生产者购进价格':
                continue
            try:
                pair = number(row[1]), number(row[2])
            except ValueError:
                continue
            if var in rows and rows[var] != (row[0], pair):
                raise ValueError(f'Conflicting official table rows: {key}, {var}')
            rows[var] = row[0], pair
    pub = text.find('meta', attrs={'name':'PubDate'})
    visible = text.get_text(' ', strip=True)[:1300]
    release = re.search(r'(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})', pub['content'] if pub else visible)
    return rows, date(*map(int, release.groups())).isoformat() if release else ''


class Intake:
    def __init__(self, stage, legacy, out):
        self.stage, self.legacy, self.out = stage, legacy, out
        self.logs = {}
        for log in stage.rglob('download_log.jsonl'):
            self.logs[log.parent] = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
        self.probes = read_json(stage/'probes.json') if (stage/'probes.json').exists() else {}
        self.inventory = []
        self.quality = {}

    def log(self, path):
        if path.parent == self.stage and path.suffix == '.raw' and path.stem in self.probes:
            p = self.probes[path.stem]
            return dict(p, http_status=p.get('status'), started_utc=p.get('time'))
        for root in path.parents:
            if root in self.logs:
                key = path.relative_to(root).as_posix()
                return next((row for row in reversed(self.logs[root])
                             if row.get('response_file') == key), {})
        return {}

    def preserve(self, source, path, dataset, status, source_url=None, params=None, **extra):
        name = f'local_only/{path}'
        dest = self.out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = source.read_bytes()
        if dest.exists() and dest.read_bytes() != raw:
            raise ValueError(f'Different bytes already exist: {dest}')
        if not dest.exists():
            shutil.copyfile(source, dest)
        log = self.log(source)
        sha = hashlib.sha256(raw).hexdigest()
        if status in {'downloaded_this_run', 'HTTP_200_EMPTY'} and (
                log.get('http_status') != 200 or not log.get('started_utc') or not log.get('final_url')):
            raise ValueError(f'Official response is missing its completed HTTP log: {source}')
        if log.get('sha256', sha) != sha:
            raise ValueError(f'Raw hash mismatch: {source}')
        row = dict(dataset=dataset, status=status, raw_file=name, sha256=sha, bytes=len(raw),
                   source_url=source_url or log.get('url'), request_url=log.get('final_url'),
                   request_params=params or log.get('params') or log.get('form'),
                   request_method=log.get('method'), http_status=log.get('http_status'),
                   downloaded_utc=(datetime.fromisoformat(log['started_utc']).astimezone(timezone.utc).isoformat()
                                   if log.get('started_utc') else None))
        row.update(extra)
        self.inventory.append(row)
        return row

    def csv(self, name, rows):
        if not rows:
            return
        path = self.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def nbs(self):
        observations, missing_publications = [], []
        dir_name = 'nbs_monthly_price_indices_raw'
        for month in TARGET:
            for kind in ('cpi','ppi'):
                key = f'{kind}_{month}'
                name = key + '.html'
                main = self.stage / dir_name / name
                candidates = [self.stage / 'nbs_alternate' / dir_name / name, main]
                if month == '2026-11':
                    candidates.insert(0, self.stage / f'nbs_{kind}.raw')
                candidates.append(self.legacy / 'nbs' / ('nbs_' + name))
                for path in candidates:
                    if not path.exists() or b'<table' not in path.read_bytes().lower():
                        continue
                    rows, release = parse_nbs(path.read_bytes(), key)
                    if ('CPI' if kind == 'cpi' else 'PPI') not in rows:
                        continue
                    legacy = path == candidates[-1]
                    source_url = (self.log(path).get('url') or KNOWN_NBS.get(key)
                                  or self.log(main).get('url'))
                    if month == '2026-11' and path.suffix == '.raw':
                        article = '1966050' if kind=='cpi' else '1966049'
                        source_url = f'https://www.stats.gov.cn/sj/zxfb/202612/t20261209_{article}.html'
                    record = self.preserve(path, f'{dir_name}/{name}', 'nbs',
                                           'retained_previous' if legacy else 'downloaded_this_run',
                                           source_url=source_url, release_date=release)
                    for series, (label, pair) in sorted(rows.items()):
                        for measure, val in zip(('mom','yoy'), pair):
                            if val is not None:
                                observations.append(dict(month=month, series=series, indicator_label=label,
                                    measure=measure, rate_pct=val, comparison_index=round(100+val,6),
                                    frequency='monthly', seasonal_adjustment='not_reported',
                                    basket_base_year=2025 if month>='2026-01' else 2020 if month>='2021-01' else 2015,
                                    vintage='published_release_table', release_date=release,
                                    source_url=record['source_url'], raw_file=record['raw_file'],
                                    raw_sha256=record['sha256']))
                    break
                else:
                    missing_publications.append(key)
        # Confirm uniqueness and report each series' gaps independently.
        keys = [(r['month'],r['series'],r['measure']) for r in observations]
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate NBS series-month-measure')
        expected = {series: {measure: sorted(set(TARGET)-{r['month'] for r in observations
                                  if r['series']==series and r['measure']==measure})
                       for measure in ('mom','yoy')} for series in sorted(set(NBS_NAMES.values()))}
        self.quality['nbs'] = dict(rows=len(keys), duplicate_keys=0, missing_months=expected,
            days_before_reference_month=[list(k) for k,r in zip(keys,observations)
                                         if r['release_date'] and r['release_date'][:7]<=r['month']],
            missing_publications=missing_publications,
            release_date_blank_rows=sum(not r['release_date'] for r in observations),
            abs_rates_over_50_pct=[list(k) for k,r in zip(keys,observations) if abs(r['rate_pct'])>50],
            provenance=dict(Counter(r['status'] for r in self.inventory if r['dataset']=='nbs')))
        self.csv('nbs_monthly_price_indices.csv', observations)

    def bond(self):
        daily = []
        bad = []
        for p in sorted((self.stage/'mof_run/chinabond_mof_raw').glob('mof_*.json')):
            payload = read_json(p)
            if payload.get('flag') != '0' or not payload.get('heList'):
                bad.append(p.name)
                continue
            record = self.preserve(p, f'chinabond_mof_raw/{p.name}', 'bond','downloaded_this_run')
            year = int(p.stem.split('_')[-1])
            for row in payload['heList']:
                when = date.fromisoformat(row['workTime'])
                if when.year != year or when > date(2026,12,10):
                    raise ValueError(f'MOF response outside request {p.name}: {when}')
                for tenor, field in TENORS.items():
                    daily.append(dict(date=when.isoformat(),tenor=tenor,yield_pct_pa=number(row.get(field)),
                        query_curve='财政部-中国国债收益率曲线',source_curve_label=row.get('qxmc'),
                        frequency='daily',unit='percent_per_annum',source_url=MOF,raw_file=record['raw_file'],
                        raw_sha256=record['sha256']))
        summary = self.aggregate(daily, 'yield_pct_pa', 'tenor')
        self.csv('local_only/chinabond_mof_govt_yield_daily.csv', daily)
        self.csv('local_only/chinabond_govt_yield_monthly.csv', summary)
        self.quality['bond'] = self.daily_check(daily,'yield_pct_pa','tenor',summary,-5,20)
        self.quality['bond']['invalid_responses'] = bad
        self.quality['bond']['years_without_payload'] = sorted(set(range(2020,2027)) -
            {int(r['date'][:4]) for r in daily})
        self.quality['bond']['weekend_dates_returned'] = sorted({r['date'] for r in daily
            if date.fromisoformat(r['date']).weekday() >= 5})

    def comtrade(self):
        predir = self.legacy/'comtrade'
        fresh_dirs = [self.stage/'un_run', self.stage/'un_2025_run', self.stage/'un_full_run']
        monthly, errors = [], []
        for month in TARGET:
            period = month.replace('-','')
            for flow, alias in [('M','import'),('X','export')]:
                params = dict(period=period,reporterCode=156,partnerCode=0,
                    partner2Code=0,customsCode='C00',cmdCode='283691',flowCode=flow,
                    motCode=0,maxRecords=500)
                candidates = [d/f'un_comtrade_hs283691_monthly_raw/{month}_{flow}.json' for d in fresh_dirs]
                candidates += sorted(predir.glob(f'comtrade_cn_hs283691_{alias}_{period}*.json'))
                empty = False
                for path in candidates:
                    if not path.exists():
                        continue
                    try:
                        payload = read_json(path)
                    except ValueError:
                        continue
                    data = payload.get('data') or []
                    if not data:
                        if path.parent != predir and self.log(path) and not payload.get('error'):
                            empty = True
                            self.preserve(path, f'un_comtrade_hs283691_monthly_raw/{month}_{flow}_empty.json',
                                          'un_comtrade_empty', 'HTTP_200_EMPTY', source_url=UN, params=params)
                        continue
                    if payload.get('error') or len(data) != 1:
                        continue
                    row = data[0]
                    selectors = {k:v for k,v in params.items() if k!='maxRecords'}
                    selectors['motCode']='0'
                    if any(str(row.get(k)) != str(v) for k,v in selectors.items()):
                        continue
                    if row.get('freqCode') != 'M' or row.get('typeCode') != 'C':
                        continue
                    net = number(row.get('netWgt'))
                    value = number(row.get('primaryValue'))
                    if any(v is not None and v<0 for v in (net,value,number(row.get('qty')))):
                        raise ValueError(f'Negative trade value/quantity: {path.name}')
                    if net is None and value is None:
                        continue
                    record = self.preserve(path, f'un_comtrade_hs283691_monthly_raw/{month}_{flow}.json',
                              'un_comtrade', 'retained_previous' if path.parent==predir else 'downloaded_this_run',
                              source_url=UN, params=params)
                    monthly.append(dict(month=month,flow=flow,reporter_code=156,partner_code=0,
                        cmd_code=row['cmdCode'],hs_version=row.get('classificationCode'),
                        is_original_classification=row.get('isOriginalClassification'),customs_code='C00',
                        mode_of_transport_code=0,net_weight_kg=net,net_weight_t=None if net is None else net/1000,
                        primary_value_usd=value,qty=row.get('qty'),qty_unit_code=row.get('qtyUnitCode'),
                        is_net_weight_estimated=row.get('isNetWgtEstimated'),
                        is_qty_estimated=row.get('isQtyEstimated'),is_reported=row.get('isReported'),
                        frequency='monthly',source_url=UN+'?'+urlencode(params),raw_file=record['raw_file'],
                        raw_sha256=record['sha256']))
                    break
                else:
                    errors.append(dict(month=month,flow=flow,status='HTTP_200_EMPTY' if empty else 'NO_VALID_RESPONSE'))
        keys = {(r['month'],r['flow']) for r in monthly}
        if len(keys) != len(monthly):
            raise ValueError('Duplicate Comtrade month-flow')
        self.quality['un_comtrade'] = dict(rows=len(monthly),duplicate_keys=0,missing=errors,
            by_flow=dict(Counter(r['flow'] for r in monthly)),
            first_month=min((r['month'] for r in monthly),default=None),
            last_month=max((r['month'] for r in monthly),default=None),
            missing_net_weight=sum(r['net_weight_kg'] is None for r in monthly),
            missing_primary_value=sum(r['primary_value_usd'] is None for r in monthly),
            estimated_net_weight=sum(r['is_net_weight_estimated'] is True for r in monthly),
            estimated_qty=sum(r['is_qty_estimated'] is True for r in monthly),
            versions=sorted({r['hs_version'] for r in monthly}),
            provenance=dict(Counter(r['status'] for r in self.inventory if r['dataset']=='un_comtrade')))
        self.csv('local_only/un_comtrade_china_hs283691_monthly.csv',monthly)
        self.write_json('un_comtrade_errors.json',errors)

    def fx(self, fred_path):
        rows = []
        for p in sorted((self.stage/'safe_run/safe_fx_raw').glob('rmb_parity_*')):
            if p.suffix == '.xlsx':
                w = load_workbook(p,read_only=True,data_only=True)
                try:
                    pairs = [r[:2] for r in w.active.values if len(r)>=2]
                finally:
                    w.close()
                assert pairs[0] == ('日期','美元'), pairs[0]
            else:
                pairs = next([row[:2] for row in table if len(row)>=2] for table in html_rows(p.read_bytes())
                             if table and table[0][:2]==['日期','美元'])
            record = self.preserve(p,f'safe_fx_raw/{p.name}','fx','downloaded_this_run')
            for day, val in pairs[1:]:
                if not re.fullmatch(r'20\d\d-\d\d-\d\d', str(day)) or not '2020-01-01'<=day<='2026-12-10':
                    continue
                date.fromisoformat(day)
                quote = number(val)
                rows.append(dict(date=day, cny_per_100_usd=quote,
                    cny_per_usd=None if quote is None else quote/100,frequency='daily',
                    source='SAFE / CFETS',source_url=record['source_url'],
                    raw_file=record['raw_file'],raw_sha256=record['sha256']))
        summary = self.aggregate(rows,'cny_per_usd')
        self.quality['fx'] = self.daily_check(rows,'cny_per_usd',None,summary,5,9)
        if fred_path and fred_path.exists():
            with fred_path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                date_col,val_col=reader.fieldnames[:2]
                fred={r[date_col][:7]:float(r[val_col]) for r in reader}
            pair = [dict(month=r['month'],cfets_monthly_mean=r['mean'],fred_exchus=fred[r['month']],
                         cfets_minus_fred=r['mean']-fred[r['month']])
                    for r in summary if r['month'] in fred and r['mean'] is not None]
            self.csv('local_only/usd_cny_cfets_vs_fred.csv',pair)
            self.quality['fx']['fred_comparison_n'] = len(pair)
            if pair:
                self.quality['fx']['fred_comparison_mean_difference'] = mean(r['cfets_minus_fred'] for r in pair)
                self.quality['fx']['fred_comparison_max_abs_difference'] = max(abs(r['cfets_minus_fred']) for r in pair)
        self.csv('local_only/usd_cny_cfets_pbc_daily.csv', rows)
        self.csv('local_only/usd_cny_cfets_pbc_monthly.csv', summary)

    @staticmethod
    def aggregate(daily, value, group=None):
        groups=defaultdict(list)
        for r in daily:
            groups[(r['date'][:7],r[group] if group else '')].append(r)
        rows=[]
        for (month,term),chunk in sorted(groups.items()):
            chunk.sort(key=lambda r:r['date'])
            vals=[r[value] for r in chunk if r[value] is not None]
            rows.append(dict(month=month,tenor=term,n_source_dates=len(chunk),n_numeric=len(vals),
                             last_source_date=chunk[-1]['date'],last_observation=chunk[-1][value],
                             mean=mean(vals) if vals else None,month_in_progress=month=='2026-12'))
        return rows

    @staticmethod
    def daily_check(rows,value,group,summary,lo,hi):
        dates={r['date'] for r in rows}
        keys={(r['date'],r[group] if group else '') for r in rows}
        if len(keys)!=len(rows):
            raise ValueError(f'Duplicate daily key: {value}')
        return dict(rows=len(rows), dates=len(dates), start=min(dates,default=None), end=max(dates,default=None),
             duplicate_keys=0, missing_cells=sum(r[value] is None for r in rows),
             unusual_values=[{k:r[k] for k in ('date',value)} for r in rows
                             if r[value] is not None and not lo<=r[value]<=hi],
             monthly_rows=len(summary), missing_months=sorted(set(TARGET)-{r['month'] for r in summary}),
             max_gap_calendar_days=max(((date.fromisoformat(y)-date.fromisoformat(x)).days
                  for x,y in zip(sorted(dates),sorted(dates)[1:])),default=None))

    def write_json(self, name, obj):
        (self.out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def finish(self):
        # Persist request metadata without exporting raw gateway block pages.
        probes = self.probes
        for key,record in probes.items():
            p=self.stage/(key+'.raw')
            if p.exists():
                record['raw_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            record.pop('first',None)
            if record.get('status') == 403:
                record['outcome']='forbidden or gateway block'
        self.write_json('connectivity_probes.json', probes)
        self.write_json('download_log.json', [row for rows in self.logs.values() for row in rows])
        self.write_json('raw_manifest.json',self.inventory)
        self.write_json('quality.json',self.quality)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,type=Path)
    parser.add_argument('--legacy',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--fred',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    a=Intake(args.stage,args.legacy,args.out)
    a.nbs()
    a.bond()
    a.comtrade()
    a.fx(args.fred)
    a.finish()
    for label,quality in a.quality.items():
        print(label, quality['rows'], quality.get('start'), quality.get('end'),quality.get('provenance'))


if __name__=='__main__':
    main()
