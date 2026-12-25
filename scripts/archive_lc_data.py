"""Index named public tables and prepare an isolated local snapshot of licensed inputs.

Public verification needs only the checkout. Rebuilding private coverage requires
the versioned inputs. Never infer a data license from an existing local file.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT/'data/catalog'
OFFICIAL = ROOT/'data/public_downloads'
AUDIT = ROOT/'docs/validation'
TABLES = {
    'nbs_monthly_chain_2020-01_2026-11':'derived_indices',
    'core_monthly_panel_2020-01_2025-09':'existing_recovery',
    'usd_cny_fred_exchus_2020-01_2025-09':'fred',
    'nbs_monthly_price_indices':'nbs',
    'company_observations_2025_2026H1':'filings',
    'miit_industry_2026H1':'miit',
}
# Published record, type of date, scope and relative input location. Underlying
# records are addressed by their own audit file and their exact byte hash.
LAYERS = [
    ('01_inputs','emp_inputs','month','投入A/inputs.csv'),
    ('02_supply','emp_routes','month','工艺A/routes.csv'),
    ('02_supply','emp_late','month','工艺延后A/th_targets.csv'),
    ('03_market','emp_market','month','市场A/monthly.csv'),
    ('03_market','emp_market','day','市场A/clocks.csv'),
    ('03_market','emp_validation','month','后段核对A/calendar.csv'),
    ('03_market','emp_validation','month','后段核对A/inventory.csv'),
    ('04_vintages','forecast_extension','month','改期与市场_20261225/排产延续A/核验/monthly.csv'),
    ('05_firms','emp_rawstock','period','矿料核对B/rh_selected.csv'),
    ('05_firms','emp_rawstock','period','矿料核对B/jl_flows.csv'),
    ('05_firms','emp_rawstock','month','矿料核对B/external_sample.csv'),
    ('05_firms','emp_rawstock_tq','period','矿料到港A/tianqi.csv'),
    ('06_prices','emp216','day','216A/daily.csv'),
    ('06_prices','emp216','month','216A/monthly.csv'),
    ('06_prices','emp216_clock','day','216时点C/same_date.csv'),
    ('06_prices','emp216_monthly','month','216月核A/monthly.csv'),
    ('07_calendars','emp_calendar','month','联合月历A/calendar.csv'),
    ('07_calendars','emp216_join','month','216联合A/calendar.csv'),
    ('07_calendars','emp216_join','day','216联合A/clocks.csv'),
    ('07_calendars','emp_steel','month','钢联交叉A/calendar.csv'),
    ('07_calendars','emp_steel','month','钢联交叉A/survey.csv'),
]
ARCHIVE = ['listed_files.csv','private_tables.csv','month_coverage.csv']


def require(q,msg):
    if not q:
        raise ValueError(msg)


def file_sha(p,normalize=False):
    data = p.read_bytes()
    if normalize:
        data = data.replace(b'\r\n',b'\n')
    return sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def records(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def encoded(records):
    f = io.StringIO(newline='')
    w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    return f.getvalue().encode('utf-8')


def audit_file(tag):
    return AUDIT/('lc_evidence_'+tag+'_20261225.json')


def table_info(p,source,stamp=''):
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.reader(f)
        cols = next(reader)
        rows = list(reader)
    require(all(len(r)==len(cols) for r in rows),p.name+' shape')
    dates = [r[cols.index(stamp)] for r in rows if stamp and r[cols.index(stamp)]]
    return dict(source=source,records=len(rows),columns=len(cols),date_field=stamp,
                first=min(dates,default=''),last=max(dates,default=''))


def inventory():
    # Purpose-limited directories. Never traverse ignored raw, processed,
    # downloads/local_only, scratch, attachments or posterior directories.
    found = []
    for folder in ['data/derived','data/recovered','data/public','data/public_downloads',
                   'data/templates','references','docs/validation','results/local_stochastic',
                   'results/cost_sensitivity_20261210']:
        for file in sorted((ROOT/folder).glob('*.csv')):
            key = file.stem
            if folder.startswith('data/'):
                if 'template' in key:
                    role,stamp = 'schema',''
                else:
                    role = TABLES[key]
                    stamp = 'period' if role in ('filings','miit') else 'month'
            elif folder=='references':
                role,stamp = 'source_register',''
            elif folder=='docs/validation':
                role,stamp = 'audit_or_diagnostic',''
            else:
                role,stamp = 'model_output',''
            found.append(dict(path=file.relative_to(ROOT).as_posix(),
                        **table_info(file,role,stamp),sha256_lf=file_sha(file,True)))
    return found


def date_range(c):
    y,m = (int(k) for k in c.split('-'))
    return (y-2005)*12+m-1


def calendar(items):
    result = []
    for ix,v in enumerate(items):
        t = v['month']
        require(date_range(t)==ix,'Gap in combined calendar')
        def status(field):
            return 'present' if v[field]=='1' else ''
        grade = {'':'','257':'previous','网页正文':'body','登录页正文核对':'manual'}
        result.append(dict(month=t,inputs=status('has_inputs'),cost_proxies=status('has_cost'),
            primary_routes=status('has_routes') or ('extension' if v['supp_primary_t'] else ''),
            market=('early' if t<='2026-02' else 'extension') if status('has_market') else '',
            wind_216=('partial' if v['p216_lc_battery_wind_partial']=='1' else 'observed')
                       if v['p216_lc_battery_wind_mean'] else '',
            rank10_future=('extension' if v['supp_f_close'] and not status('has_market')
                           else status('has_market')),
            plan=grade[v['supp_plan_basis']],actual=grade[v['supp_actual_basis']],
            stock=('body' if v['market_mysteel'] or v['supp_i_t']
                   else 'later_check' if v['supp_i_later_t'] else '')))
    return result

def verify_public():
    require(encoded(inventory())==(PUBLIC/ARCHIVE[0]).read_bytes().replace(b'\r\n',b'\n'),
            'Published file catalogue drift')
    local = records(PUBLIC/ARCHIVE[1])
    require(len(set(v['asset'] for v in local))==len(local),'Repeated local entry')
    for row in local:
        require(not Path(row['asset']).is_absolute() and '..' not in row['asset']
                and len(row['sha256'])==64 and int(row['columns'])>0,'Private reference')
        if row['source'].startswith('emp') or row['source']=='forecast_extension':
            record = read(audit_file(row['source']))
            require(record['local_sha256'][row['file']]==row['sha256'],'Upstream receipt')
    checks = records(PUBLIC/ARCHIVE[2])
    require(len(checks)==264 and all(date_range(r['month'])==i for i,r in enumerate(checks)),
            'Month sequence')
    counts = {k:sum(bool(r[k]) for r in checks) for k in checks[0]}
    require(list(counts.values())==[264,69,35,43,26,112,31,17,16,31],'Window changes')
    require(Counter(r['market'] for r in checks if r['market'])=={'early':22,'extension':4}
            and [v['month'] for v in checks if v['stock']=='later_check']==
            ['2026-09','2026-10','2026-11'],'Do not pool tiers')
    sums = read(PUBLIC/'receipts.json')
    for key in ARCHIVE:
        require(file_sha(PUBLIC/key,True)==sums['sha256_lf'][key],key)
    require(len(local)==sums['private_tables'] and sums['official']['empty']==46,
            'Coverage report')
    print('Public index OK:',len(inventory()),'published CSVs,',len(local),
          'private receipts,',len(checks),'calendar rows')


def official():
    manifest = read(OFFICIAL/'raw_manifest.json')
    require(len({x['raw_file'] for x in manifest})==len(manifest)==341,'Official file list')
    for item in manifest:
        p = (OFFICIAL/item['raw_file']).resolve()
        require(p.is_relative_to((OFFICIAL/'local_only').resolve()) and
                p.stat().st_size==item['bytes'] and file_sha(p)==item['sha256'],'Raw file '+p.name)
    return dict(total=len(manifest),empty=sum(v['status']=='HTTP_200_EMPTY' for v in manifest),
                sha256_lf=file_sha(OFFICIAL/'raw_manifest.json',True))


def prepare(study,dest,create=False):
    """An immutable local copy. Refuse both a reused directory and an in-repo destination."""
    run = study/'真实校准_20261225'
    steel = study/'钢联补充_20261225'
    dest = dest.resolve()
    require(dest.is_relative_to(study.resolve()) and not dest.is_relative_to(ROOT) and
            not dest.exists(),'Use a new directory under your private study root')
    packed = []
    def add(p,asset,src,stamp,sha=None):
        require(p.is_file() and (dest/asset).resolve().is_relative_to(dest),'Asset path')
        hx = file_sha(p)
        require(sha is None or hx==sha,'Unexpected vintage '+p.name)
        packed.append((p,dict(asset=asset,file=p.name,**table_info(p,src,stamp),sha256=hx)))
    for group,tag,key,name in LAYERS:
        cert = read(audit_file(tag))
        p = (study if tag=='forecast_extension' else run)/name
        add(p,group+'/'+tag+'_'+p.name,tag,key,cert['local_sha256'][p.name])
    manifest = steel/'文件清单.sha256'
    check = read(audit_file('emp_steel'))
    require(file_sha(manifest)==check['plan']['bundle_sha256'],'Survey receipt')
    for row in manifest.read_text(encoding='utf-8-sig').splitlines():
        hx,name = row.split('  ',1)
        p = (steel/name).resolve()
        require(p.is_relative_to(steel.resolve()) and file_sha(p)==hx,'Survey files')
        if name.startswith('研究表/') and p.suffix=='.csv':
            keys = records(p)[0].keys()
            stamp = next((k for k in ['统计月','统计日','统计期','月份'] if k in keys),'')
            add(p,'08_surveys/'+p.name,'steel_v1',stamp,hx)
    for file in ['chinabond_govt_yield_monthly','chinabond_mof_govt_yield_daily',
                 'un_comtrade_china_hs283691_monthly','usd_cny_cfets_pbc_daily',
                 'usd_cny_cfets_pbc_monthly','usd_cny_cfets_vs_fred']:
        p = OFFICIAL/'local_only'/(file+'.csv')
        add(p,'09_official/'+p.name,'official','date' if file.endswith('daily') else 'month')
    tables = [r for _,r in packed]
    cover = calendar(records(run/'钢联交叉A/calendar.csv'))
    files = dict(zip(ARCHIVE,map(encoded,[inventory(),tables,cover]),strict=True))
    report = dict(version='20261225.1',official=official(),private_tables=len(tables),
                  sha256_lf={k:sha256(v).hexdigest() for k,v in files.items()})
    files['receipts.json'] = (json.dumps(report,indent=2)+'\n').encode()
    require(len(set(a['asset'] for a in tables))==len(tables),'Local key collision')
    for k,v in files.items():
        if create:
            PUBLIC.mkdir(exist_ok=True)
            with (PUBLIC/k).open('xb') as f:
                f.write(v)
        else:
            require((PUBLIC/k).read_bytes().replace(b'\r\n',b'\n')==v,'Rebuild mismatch '+k)
    verify_public()
    dest.mkdir(parents=True)
    for p,row in packed:
        target = dest/row['asset']
        target.parent.mkdir(parents=True,exist_ok=True)
        with p.open('rb') as src,target.open('xb') as out:
            shutil.copyfileobj(src,out)
        require(file_sha(target)==row['sha256'],'Local copy')
    for k,v in files.items():
        with (dest/k).open('xb') as f:
            f.write(v)
    print('Local archive verified',report['private_tables'],report['official'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path)
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--initial-catalog',action='store_true')
    args = parser.parse_args()
    if args.study and args.destination:
        prepare(args.study,args.destination,args.initial_catalog)
    elif not any(vars(args).values()):
        verify_public()
    else:
        parser.error('Supply study and destination together.')
