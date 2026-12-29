"""#830–831. Preserve distinct market releases, vintages and a narrow route comparison."""
import argparse
from datetime import date
from math import isfinite
from pathlib import Path

from . import (dispatch_industry_basis as basis,dispatch_industry_sources as src,
               dispatch_industry_route_demand as routes)
from .record import ROOT,VERIFY,digest,fingerprints,mapped,months,read,require,rows

REG = ROOT/'references/lc_evidence_dispatch_industry_supplement_20261229.json'
FILES = list(dict.fromkeys([*src.FILES,*routes.FILES,*basis.FILES,*basis.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_supplement.py']))
PUBLIC = [VERIFY/r.name for r in (REG,routes.REG)]
DATES = tuple(months('2025-10','2026-11'))
CLOCK = 'f12b99b8a9bcfafc81a9fc75b2abe2e192d21ca20a4abc94019e666a5127935f'


def signature():
    return basis.canonical(fingerprints(FILES))


def inputs(lab):
    home = lab/'长期补采_20261229'
    spec = read(REG)
    require(spec['id']==830 and len(spec['sha256'])==7 and home.is_absolute()
            and not home.resolve().is_relative_to(ROOT),'Registered private tables')
    sheets = {}
    for name,h in spec['sha256'].items():
        table = rows(home/name,h)
        if name.endswith('月表分版.csv'):
            sheets['editions'] = table
            continue
        table = mapped(table,'月' if name.startswith('原料') else 'month')
        require(tuple(table)==DATES,'All fourteen level months in order')
        sheets[name.split('/')[0]] = table
    return sheets


def stock_panel(sheets):
    """One point per indicator and month, notwithstanding multiple reprints."""
    panel = {}
    for d,r in sheets['库存分版'].items():
        def get(key,name):
            cell = [int(v['printed_tonnes']) for v in sheets['editions']
                    if (v['month'],v['series'],v['field'])==(d,key,name)]
            require(len(set(cell))==1 and min(cell)>0,'Missing or conflicting monthly stock')
            return cell[0]
        smm,down,total = [get('SMM M2',k) for k in ('冶炼厂','下游','上下游总计')]
        mill = get('钢联月度单环','调查冶炼厂家')
        require(abs(total-smm-down)<=1 and float(r['chart_max_abs_error_t'])<=1.
                and r['unit']=='实物吨' and r['smm_month_other']==r['smm_month_all']
                ==('未设指标' if d<'2026-05' else '本次未取得'),'Stock definition and precision')
        if panel:
            prev = panel[next(reversed(panel))]
            for k,y in (('smm',smm),('steel',mill)):
                change = (y>prev[k])-(y<prev[k])
                require(change==int(r[k+'_ref_change']),'Preserve opposite changes')
        panel[d] = dict(smm=smm,down=down,reported=total,steel=mill)
    return panel


def clocks(lab,sheets):
    base = lab/'长期补采_20261229'/'排产首发'/'严格时点'
    file = base/'时点SHA256.json'
    require(digest(file)==CLOCK,'Separate publication review')
    hashes = read(file)
    require(all(digest(base/k)==h for k,h in hashes.items()),'Signed metadata review')
    old = mapped(rows(base/'原二十二月时间遮罩.csv'),'month')
    common = mapped(rows(base/'重叠九月原表逐项对照.csv'),'month')
    require(len(old)==22 and '2025-04' not in old and tuple(common)==DATES[:9]
            and all(v[k]==v[k+'_with_sep09'] for v in old.values() for k in ('early','joint')),
            'No replacement of original evidence clock')
    for d,v in common.items():
        p = sheets['排产首发'][d]
        require(v['score_day']==p['tenth_session'] and v['next_contract_close_book_cpi_match']=='1'
                and v['same_levels_and_halfwidths']=='1' and all(v[k]==old[d][k] for k in ('early','joint'))
                and v['real_change_available']>v['score_day'],'Signed overlapping scores')
    return {name:[sum(int(r[k]) for r in t.values()) for k in ('early','joint')]
            for name,t in [('original',old),('overlap',common)]}


def positive(row,keys):
    return all(row[k] and isfinite(float(row[k])) and float(row[k])>0. for k in keys)


def classify(sheets,last):
    out = []
    previous = None
    for d in DATES:
        p,y,b,s,f = [sheets[name][d] for name in ('排产首发','需求与物价','产能开工','原料与冶炼','独立实物流')]
        start = date.fromisoformat(d+'-01')
        plan,actual,day = [date.fromisoformat(p[k][:10])
                           for k in ('plan_published','actual_published','tenth_session')]
        require(p['unit']=='实物吨' and positive(p,('plan_t','actual_t','prior_t'))
                and (plan<start)==bool(int(p['strict_pre_month_plan']))
                and plan<day<actual and p['plan_before_tenth']=='1' and p['actual_before_tenth']=='0',
                'Publication labels, not audited first availability')
        if previous:
            require(p['prior_t']==previous['actual_t'] and p['prior_half_t']==previous['actual_half_t']
                    and p['plan_published']==previous['actual_published'],'Original previous release')
        previous = p
        cpi = float(y['cpi_chain_2020_01'])
        require(abs(last*(1+float(y['cpi_mom_pct'])/100.)-cpi)<1.e-9 and
                positive(y,('battery_total_gwh','battery_install_lfp_gwh','battery_install_ncm_gwh')),
                'Continuous CPI chain and separate installed power fields')
        last = cpi
        keys = ('sc_pct','mica_pct','salt_pct')
        util = positive(b,keys)
        require((util and max(float(b[k]) for k in keys)<=100) or all(b[k]=='' for k in keys),
                'Complete route-specific observations or missing')
        require(all(not b[k] for k in b if k.endswith(('_hours','_effective_t_month'))) and
                all(not f[k] for k in f if k.startswith('new_')),'No inferred capacity or gate receipts')
        require(not y['lfp_original_workbook_t'] and all(s[k].startswith('缺') for k in
                ('SMM总量H','盐湖E','云母F','辉石G','SMM国产99.5%月均C','SC6同日折元月均')),
                'No unlicensed extrapolation')
        alt = [bool(y[k]) for k in ('lfp_numeric_bridge_t','lfp_eafutures_actual_candidate_t',
                                    'lfp_smm_public_actual_t')]
        out.append(dict(month=d,plan_before_month=plan<start,bulletin_before_tenth=plan<day,
                        survey_before_tenth=actual<day,month_end_evening=bool(int(p['actual_at_month_end_evening'])),
                        cpi=True,installation=True,same_installation_snapshot=y['battery_same_322_snapshot']=='yes',
                        alternative_lfp=any(alt),overlap_lfp=alt[0],public_lfp=alt[2],
                        original_lfp=False,original_complete=False,utilization=util,capacity=False,
                        production_hours=False,dispatch=False,acceptance=False,used=False,
                        uncollected_paid=False,refinery=True,downstream=True))
    return {k:sum(int(v[k]) for v in out) for k in out[0] if k!='month'}


def compute(lab):
    code = signature()
    home = basis.folder(lab)
    source,public = src.inspect(lab)
    shas = {row['sha256'] for v in source.values() for row in v['records'] if 'file' in row}
    sheets = inputs(lab)
    counts = []
    for e in 'AB':
        z,_,proof = basis.levels(lab,e)
        require(proof['inputs']==read(basis.PUBLIC[0])['inputs'],'Unchanged industrial levels')
        counts.append(classify(sheets,float(z['cpi'][-1])))
    require(counts[0]==counts[1],'A and B calendars')
    stock = stock_panel(sheets)
    changes = [((b['steel']-a['steel'])*(b['smm']-a['smm'])) for a,b in zip(
               list(stock.values())[:-1],list(stock.values())[1:],strict=True)]
    stats = dict(agree=sum(t>0 for t in changes),opposite=sum(t<0 for t in changes),
                 flat=sum(t==0 for t in changes),printed_gap=sum(v['reported']!=v['smm']+v['down']
                                                                 for v in stock.values()))
    file = home/'supplement.json'
    basis.seal(file,dict(sources=source,month=sheets,stock=stock))
    report = dict(id=830,code=code,private=digest(file),coverage=counts[0],months=len(DATES),
                  distinct_sha256=len(shas),sources=public,clock=clocks(lab,sheets),stock=stats)
    basis.seal(home/'supplement_summary.json',report)
    detail,brief = routes.compute(lab)
    f = home/'relative_demand.json'
    basis.seal(f,detail)
    other = dict(id=831,code=code,private=digest(f),**brief)
    basis.seal(home/'relative_demand_summary.json',other)
    require(code==signature(),'Fixed inputs throughout review')
    return report,other


def verify(data):
    a,b = data
    require((a['id'],b['id'])==(830,831) and a['code']==b['code']==signature() and
            all(len(bytes.fromhex(v['private']))==32 for v in data),'Current files')
    counts = a['coverage']
    require(a['months']==14 and all(0<=n<=14 for n in counts.values()) and counts['original_complete']==0
            and a['clock']==dict(original=[8,6],overlap=[7,6])
            and sum(a['stock'][k] for k in ('agree','opposite','flat'))==13,'Separate labels, dates and stocks')
    sums = {k:sum(r[k] for r in a['sources'].values())
            for k in ('records','verified','not_saved','response_only','shell_only')}
    require(sums['records']==sums['verified']+sums['not_saved']+sums['response_only'] and
            0<a['distinct_sha256']<=sums['verified'] and len(a['sources'])==6,'Inventory of receipts')
    require(sum(b['unconditional_pattern'].values())==b['changes']==6 and all(
            sum(v.values())==6 and sum(b['triggered_pattern'][p].values())==v['trigger']
            for p,v in b['gates'].items()),'Complete comparison including conflicts')
    return sums,counts,a['stock'],b['gates']['price_consensus'],b['triggered_pattern']['price_consensus']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require(a.lab or not a.publish,'Original receipts required')
    records = compute(a.lab) if a.lab else list(map(read,PUBLIC))
    print(verify(records))
    if a.publish:
        for path,info in zip(PUBLIC,records,strict=True):
            basis.seal(path,info)
