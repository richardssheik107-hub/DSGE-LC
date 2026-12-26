"""#487. Stress the date eligibility of saved delivery-tree comparisons."""
import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
import re

import numpy as np

from . import delivery_market as m, emp_validation as ev, live_plan, survey_followup as sf
from .record import (ROOT, VERIFY, digest, fingerprints, finish, mapped, months, private_directory,
                     read, require, rows)

rep, b, tail = m.rep, m.b, m.e
clk, se = tail.clk, sf.se
DOC = ROOT/'references/lc_evidence_delivery_timing_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*m.FILES, *sf.FILES, sf.OUT, *se.FILES, se.OUT, *ev.FILES, ev.OUT,
                            live_plan.PRIOR, live_plan.ARCHIVE, DOC, Path(__file__).resolve()]))
GRAPH = frozenset(months('2024-08','2024-10'))
METADATA_PLANS = ('2024-08','2024-10','2025-08')
METADATA_ROOTS = ('2024-09','2024-11','2025-09')
DELAYED, SAVED = '2025-02','2025-01'
CASES = ('original','stock_bound','no_graph','stock_bound_no_graph','root_printed',
         'root_and_plan_without_flags','no_production_metadata')


def before(first, second, limit):
    """Use natural dates and reject a release on the cutoff day."""
    return max(date.fromisoformat(first[:10]), date.fromisoformat(second[:10])) < date.fromisoformat(limit[:10])


def audit_day(target, opening, stock_safe, volume_safe, root_day, target_day, plan,
              plan_source=''):
    return dict(date=target['date'], start=opening['month'], root=opening['root'],
                layer=opening['layer'], stock_shown=opening['published'], stock_safe=stock_safe,
                volume_shown=opening['volume_release'], volume_safe=volume_safe,
                stock_source=opening.get('source',''),volume_source=opening.get('plan_source',''),
                plan_source=plan_source,
                plan=target['deadline'], plan_safe=plan, root_day=root_day, target_day=target_day,
                printed_root=before(opening['published'],opening['volume_release'],root_day),
                printed_plan=before(opening['published'],opening['volume_release'],target['deadline']),
                printed_target=before(opening['published'],opening['volume_release'],target_day),
                stock_bound_plan=before(stock_safe,opening['volume_release'],target['deadline']),
                stock_bound_root=before(stock_safe,opening['volume_release'],root_day))


def older_stock_day(study, target, market, registries):
    key = target['month']
    registry, folder = next((r,p) for r,p in registries if key in r)
    reg = registry[key]
    signed = market[key]
    require(reg['url']==target['source']==signed['stock_url'] and reg['sha256']==signed['stock_sha256'],
            'Same stock receipt')
    shown,pub,modified,meta = clk.article(se.source(study/folder,reg).read_bytes())
    require(shown==target['published']==signed['published'] and shown==reg['seen_label'],
            'Original stock display time')
    day = datetime.strptime('20'+reg['url'].split('/')[4][:6],'%Y%m%d').date().isoformat()
    return clk.compare(shown,pub,modified,meta,day)['safe_day']


def production_days(study, issues):
    """The three flagged historical desktop receipts can contain repeated meta tags."""
    warm = study/'生产决策_20261220/Mysteel'
    index = mapped(rows(warm/'sources.csv',read(live_plan.PRIOR)['private_sha256']['sources.csv']),
                   'source_url')
    days = {}
    for d in METADATA_PLANS:
        issue = issues[d]
        info = index[issue['plan_source']]
        archived = warm/info['local']
        require(digest(archived)==info['sha256'],'Production source receipt')
        page = clk.html.fromstring(archived.read_text(encoding='utf8'))
        shown = page.xpath('//span[contains(@class,"publish-time")]/text()')
        meta = page.xpath('//meta[@name="publish"]/@content')
        require([x.strip() for x in shown]==[issue['forecast']] and meta,'Printed bulletin clock')
        values = [re.fullmatch(r'published at (.{19}) from .+', ' '.join(field.split())) for field in meta]
        require(all(values),'Production metadata format')
        latest = max(datetime.strptime(match[1],'%Y-%m-%d %H:%M:%S') for match in values)
        require(latest.date().isoformat()=='2025-11-06','Three affected metadata records')
        days[issue['plan_source']] = latest.isoformat(' ')
    return days


def clocks(study, version):
    original, extension = b.vintages(study,version), tail.vintages(study,version)
    market = mapped(rows(study/'真实校准_20261225'/('市场'+version)/'monthly.csv',
                         read(b.level.PIN['emp_market'])['local_sha256']['monthly.csv']),'month')
    issues = mapped(rows(study/'实据校核_20261225'/('排产'+version)/'issues.csv',
                         read(b.level.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    newer,_, metadata = tail.sources(study,version)
    stock_registries = [
        (read(se.pc.REF)['monthly'],'排产时点_20261220/库存口径/原件'),
        (read(se.REG)['monthly'],'改期与市场_20261225/调查扩展A/原件'),
        (read(sf.REG)['monthly'],'改期与市场_20261225/调查延续A/原件'),
    ]
    quote = ev.validate(read(ev.OUT))
    tenth = {d:r['day'] for d,r in market.items()}
    tenth.update(zip(quote['targets'],quote['rank_days'],strict=True))
    production = production_days(study, issues)
    receipts = {}
    for d, item in (original | extension).items():
        if d in original:
            stock = older_stock_day(study,item,market,stock_registries)
            obs = issues[d]
            require(issues[m.PRIOR[d]]['release']==obs['forecast'] and
                    issues[m.PRIOR[d]]['report_source']==obs['plan_source'],
                    'Target plan and prior actual share the bulletin')
            plan = obs['plan_source']
        else:
            stock = item['safe'][0]
            parent = newer[m.PRIOR[d]]
            require(parent['下月']==d and parent['发布时点']==item['deadline'],
                    'Extension plan and prior actual share the bulletin')
            plan = parent['来源']
        volume = item['plan_source']
        volume_safe = production.get(volume,metadata.get(volume,{}).get('safe_day',''))
        plan_safe = production.get(plan,metadata.get(plan,{}).get('safe_day',''))
        receipts[d] = audit_day(item,item,stock,volume_safe,tenth[item['root']],tenth[d],plan_safe,plan)
    require([d for d,r in receipts.items() if not r['stock_bound_plan']]==[DELAYED]
            and all(r['printed_plan'] for r in receipts.values()),'Stock-only clock change')
    require([d for d in original if issues[d]['plan_source'] in production]==list(METADATA_PLANS)
            and [d for d,t in original.items() if t['plan_source'] in production]==list(METADATA_ROOTS),
            'Same report can affect its two adjacent uses')
    require(original[DELAYED]['layer']==0 and original['2026-03']['layer']==1 and
            original[SAVED]['layer']==0 and original[SAVED]['month']=='2024-11',
            'Frozen layer convention')
    first = original[SAVED]
    delayed = audit_day(original[DELAYED],dict(first,layer=1),receipts[SAVED]['stock_safe'],
                        receipts[SAVED]['volume_safe'],tenth[first['root']],tenth[DELAYED],
                        receipts[DELAYED]['plan_safe'],receipts[DELAYED]['plan_source'])
    require(delayed['stock_bound_plan'] and delayed['root']==m.PRIOR[m.PRIOR[DELAYED]],
            'One more transition from the previously accepted opening')
    return original,extension,receipts,delayed


def uses_stock(d, opening):
    return {opening['start'],m.PRIOR[d],d}


def eligible(case,d,clock):
    if case in ('no_graph','stock_bound_no_graph','root_and_plan_without_flags') and d in GRAPH:
        return False
    if case=='no_production_metadata' and d in (*METADATA_PLANS,*METADATA_ROOTS):
        return False
    if case=='root_printed':
        return clock['printed_root']
    if case=='root_and_plan_without_flags':
        return d!=DELAYED and clock['printed_root'] and clock['printed_plan']
    return True


def accepted(data, tables):
    """The comparison receipts may contain failed dates but no branches for them."""
    ledger,dates,branches = tables
    solved = {(r['date'],int(r['shift'])):r for r in dates if r['status']=='accepted'}
    require(len(dates)==len(data)*len(b.P['offsets']) and
            {(r['date'],int(r['shift'])) for r in dates}==set((d,h) for d in data for h in b.P['offsets']),
            'Full accepted/failed calendar')
    grouped = defaultdict(list)
    for row in branches:
        grouped[row['date'],int(row['shift'])].append(row)
    require(solved.keys()==grouped.keys(),'Accepted branch support only')
    for key, receipt in solved.items():
        r = data[key[0]]
        require(int(receipt['layer'])==r['layer'] and receipt['balance']==r['month'] and
                len(grouped[key])==8**(r['layer']+1),'Frozen dated layers')
    return mapped(ledger,'trial'),solved,grouped


def next_layer(study,version,archive,settings,item,tables):
    ledger,solved,groups = tables
    usable = [shift for shift in b.P['offsets'] if (SAVED,shift) in solved]
    if not usable:
        return {}
    system,_ = b.construct(study,version,*settings)
    folder = b.group(archive,*settings)
    result = {}
    for shift in usable:
        receipt = solved[SAVED,shift]
        proof = ledger[receipt['trial']]
        path = folder/receipt['trial']
        require(proof['passed']=='1' and proof['audit']==digest(path/'audit.json'),
                'Original accepted trial receipt')
        record,control = b.read_trial(system,path,item['opening'],shift,source=proof['previous'])
        require(record['passed'] and record['artifact']==proof['artifact'] and not record['scan']['failed']
                and not record['scan']['bad'],'Unchanged accepted control arrays')
        _,original = rep.collect(system,control,item)
        recorded = groups[SAVED,shift]
        require(len(original)==len(recorded) and all(all(float(r[k])==v for k,v in x.items())
                for x,r in zip(original,recorded,strict=True)),'Original scoring branch identity')
        _,branch = rep.collect(system,control,dict(item,layer=1))
        require(len(branch)==64 and int(receipt['layer'])==0,'Extract the following layer')
        result[shift] = branch
    return result


def harvest(study,version,base,scope,data,settings,certificate):
    suffix = '' if scope=='book' else '后段'
    archive = base/('交付树'+suffix+'A')
    manifests = {v:base/('交付复核'+suffix+v) for v in ('A','B')}
    outcomes, shifts, sources = {},{},{}
    certified = {} if certificate is None else mapped(certificate['cases'],'name')
    for key in settings:
        signature,tables = rep.record(manifests[version],archive,*key)
        counterpart,_ = rep.record(manifests['B' if version=='A' else 'A'],archive,*key)
        require(signature==counterpart and signature['scope']==scope,'Equivalent A/B tree audits')
        tag = rep.tag(*key)
        replicas = rep.replicas(manifests['A'],manifests['B'],key)
        if certified:
            require(certified[tag]=={k:v for k,v in signature.items() if k!='sha256_lf'}
                    and certificate['rules'][tag]==replicas,'Matches both published tree receipts')
        sources[tag] = dict(index=signature['index'], files=signature['local_sha256'],
                            **replicas)
        accepted_tables = accepted(data,tables)
        _,_,branch = accepted_tables
        replacements = next_layer(study,version,archive,key,data[SAVED],accepted_tables) if scope=='book' else {}
        for shift in b.P['offsets']:
            group = f'{tag}_{shift}'
            outcomes[group] = {d:branch[d,shift] for d in data if (d,shift) in branch}
            if shift in replacements:
                shifts[group] = replacements[shift]
    return outcomes,shifts,sources


def joint_order(target, direct, prediction):
    denom = np.square(target).sum(axis=0)
    if len(target)<3 or denom.min()<=m.EPS:
        return None
    change = (np.square(prediction-target)-np.square(direct-target)).sum(axis=0)/denom
    gap = float(change.mean())
    return 'better' if gap < -m.EPS else 'worse' if gap > m.EPS else 'tied'


def influence(panel,dates,openings,key,private,labels):
    """Remove each level from every role and keep the remaining dates identical across methods."""
    if not dates:
        return {}
    method_rows = [panel[d]['pred'] for d in dates]
    y = np.array([panel[d]['target'] for d in dates])
    direct = np.array([row['direct'] for row in method_rows])
    stock = labels.index('stock')
    depend = [uses_stock(d,openings[d]) for d in dates]
    levels = sorted(set().union(*depend))
    mask = {level:np.array([level not in roles for roles in depend]) for level in levels}
    effects = {}
    for method in [a for a in method_rows[0] if a!='direct']:
        x = np.array([row[method] for row in method_rows])
        base = joint_order(y,direct,x)
        win = (x[:,stock]-y[:,stock])**2 < (direct[:,stock]-y[:,stock])**2-m.EPS
        counts = Counter()
        retained = []
        for level, keep in mask.items():
            outcome = joint_order(y[keep],direct[keep],x[keep])
            counts[outcome or 'unscorable'] += 1
            remaining = int(win[keep].sum())
            if outcome is not None:
                retained.append(remaining)
            private.append(dict(**key,method=method,removed_level=level,
                                removed_targets='|'.join(d for d,r in zip(dates,keep,strict=True) if not r),
                                n=int(keep.sum()),joint=outcome,stock_wins=remaining))
        opposite = {'better':'worse','worse':'better'}.get(base)
        effects[method] = dict(full_joint=base,stock_wins=int(win.sum()),levels=len(levels),
                               joint=dict(sorted(counts.items())),reversals=counts[opposite],
                               remaining_stock_wins=[min(retained),max(retained)] if retained else None)
    return effects


def compare(scope,observed,original,replacement,timing,delay):
    windows = list(m.WINDOWS)[:-1] if scope=='book' else ['extension']
    quantities = m.QUANTITIES if scope=='book' else ('steel',)
    labels = m.TARGETS if scope=='book' else m.TARGETS[1:3]
    diagnostics,linked = {},[]
    for case in CASES:
        substitute = scope=='book' and case in ('stock_bound','stock_bound_no_graph')
        use = dict(timing,**{DELAYED:delay}) if substitute else timing
        tables = {}
        for group, dates in original.items():
            table = dates.copy()
            if substitute:
                table.pop(DELAYED,None)
                if group in replacement:
                    table[DELAYED] = replacement[group]
            tables[group] = {d:r for d,r in table.items() if eligible(case,d,use[d])}
        common = set.intersection(*(set(table) for table in tables.values()))
        groups = {}
        for group, table in tables.items():
            tests = {}
            for quantity in quantities:
                panel = {d:m.line(d,quantity,observed[d],r) for d,r in table.items()}
                for window in windows:
                    selected = [d for d in m.WINDOWS[window] if d in panel]
                    match = [d for d in selected if d in common]
                    requested = len([d for d in m.WINDOWS[window] if eligible(case,d,use[d])])
                    trial = {}
                    for support, sample in [('available',selected),('intersection',match)]:
                        if support=='intersection' and sample==selected:
                            trial[support] = None
                            continue
                        key = dict(section=scope,case=case,group=group,output=quantity,
                                   window=window,support=support)
                        trial[support] = dict(score=m.score(panel,sample,labels),
                                              influence=influence(panel,sample,use,key,linked,labels))
                    tests[quantity+'_'+window] = dict(requested=requested,**trial)
            groups[group] = tests
        diagnostics[case] = dict(common=len(common),groups=groups)
    return diagnostics,linked


def check_baseline(table,expected):
    baseline = table['original']
    require(baseline['common']==expected['paired'] and
            baseline['groups'].keys()==expected['tests'].keys(),'Certified comparison coverage')
    for group,windows in baseline['groups'].items():
        require(windows.keys()==expected['tests'][group].keys(),'Certified comparison windows')
        for key,result in windows.items():
            for support in ('available','intersection'):
                score = None if result[support] is None else result[support]['score']
                require(score==expected['tests'][group][key][support],'Unchanged original scores')


def run(study,base,version,dest,depths):
    require(len(set(depths))==len(depths) and set(depths)<=set(b.P['depths']),'Registered depths only')
    require(not dest.resolve().is_relative_to(ROOT),'Use a fresh private path outside the repository')
    full = set(depths)==set(b.P['depths'])
    depths = [d for d in b.P['depths'] if d in depths]
    certificates = {scope:rep.validate(scope) for scope in rep.SOURCES} if full else {}
    market_certificate = m.validate() if full and m.OUT.is_file() else None
    certified_files = [source.OUT for source in rep.SOURCES.values()] if full else []
    if market_certificate:
        certified_files.append(m.OUT)
    settings = list(rep.designs(depths))
    original,extension,timing,delayed = clocks(study,version)
    observed = m.panel(study,version)
    report = dict(id=P['id'],depths=depths,tree_certificates=full,
                  market_certificate=market_certificate is not None,
                  sha256_lf=fingerprints([*FILES,*certified_files]))
    linked = []
    for scope,data in [('book',original),('tail',extension)]:
        outcomes,shifts,sources = harvest(study,version,base,scope,data,settings,certificates.get(scope))
        table,detail = compare(scope,observed,outcomes,shifts,timing,delayed)
        if market_certificate:
            check_baseline(table,market_certificate[scope])
        report[scope] = dict(tests=table,accepted_witnesses={k:len(v) for k,v in outcomes.items()},
                             replacement_witnesses=len(shifts),sources=sources)
        linked.extend(detail)
    report['clock_totals'] = {scope:{field:sum(timing[d][field] for d in data)
                                   for field in ('printed_root','printed_plan','printed_target',
                                                 'stock_bound_root','stock_bound_plan')}
                             for scope,data in [('book',original),('tail',extension)]}
    receipt = [dict(rule='original',**r) for r in timing.values()]+[dict(rule='stock_bound',**delayed)]
    return finish(private_directory(dest),report,{'clocks.csv':receipt,'influence.csv':linked})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for arg in ('study','base','dest'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--depths',type=int,nargs='+',default=b.P['depths'])
    result = run(**vars(cli.parse_args()))
    print('Clock totals:',result['clock_totals'],
          '| replacement witnesses:',result['book']['replacement_witnesses'],flush=True)
