"""#504 additional restrictions on the exact, previously audited #489 or #495 roots.

run(source,version,entries,dest,antecedent_dir,inputs=()) replays the old ledger
before attaching the new test. compare(dirA,dirB) reopens both ledgers. Supply
antecedent_dirs=(oldA,oldB) if the archives have been moved independently.
Complete counts refer to supplied signed arrays with reproducible predecessor
calculations. Full continuation verification belongs to the source audits.
"""
from collections import Counter
import json
from os.path import relpath
from pathlib import Path

from . import delivery_antecedent as old, delivery_prior_resource as resource
from .record import ROOT, digest, finish, fingerprints, private_directory, read, require, rows

FILES = list(dict.fromkeys([*old.sources(),*resource.FILES,Path(__file__).resolve()]))
BRANCHES = tuple(k for k,_ in resource.ALTERNATIVES)
UNIONS = {'':('negative_open','positive_open','initial'),
          'registered_':('negative','positive','initial'),'history_':('negative','positive')}
STATUSES = tuple(prefix+'status' for prefix in UNIONS)
BASE = ('reverse','collateral','production','budget')
SIGNED = (*BASE,'physical','history')
SKIPS = ('reverse_prerequisite','stock_corner','worker_below_floor','worker_at_floor',
         'worker_ambiguous','production_prerequisite')
REASONS = set(SKIPS) | set("""
alternative_news necessary_only narrow_price_interval no_positive_volume labor_outside
near_labor_endpoint near_volume_or_price_boundary labor_precision numeric_precision
""".split())
for _key in ('own','feed','unassigned','residual','prior_stock','collateral','earlier_order',
             'old_output_plan','resource_shortfall','resource_surplus'):
    REASONS.update((_key,'near_'+_key))


def ledger(directory,source,version):
    path = Path(directory)
    original = read(path/'audit.json')
    require(source in (489,495) and version in ('A','B') and original['source']==source and
            original['version']==version and original['sha256_lf']==fingerprints(old.sources(original['inputs'])),
            'Matching predecessor ledger and code')
    table = rows(path/'antecedents.csv',original['local_sha256']['antecedents.csv'])
    keys = [(int(r['ix']),r['mode'],r['month']) for r in table]
    require(tuple(keys)==old.KEYS and not any(r['outcome']=='audit_error' for r in table),
            'All registered openings and no unresolved predecessor audit errors')
    return dict(zip(keys,table,strict=True)),original


def verify(result):
    """Recheck open, registered and signed unions. Never reject missing alternatives."""
    cases = result['branches']
    if not cases:
        require(result['reason'] in SKIPS and result['status'] in ('ambiguous','ineligible') and
                all(result[prefix+k]==result[k] for k in ('status','reason') for prefix in UNIONS),
                'Withheld test must preserve prerequisite')
        return
    require(set(cases)==set(BRANCHES),'Both versions of the signed alternatives plus initialization')
    for prefix,names in UNIONS.items():
        labels = [cases[k]['status'] for k in names]
        reasons = {cases[k]['reason'] for k in names}
        why = next(iter(reasons)) if len(reasons)==1 else 'alternative_news'
        require(set(labels)<=set(('compatible','ambiguous','contradicted')) and
                result[prefix+'status']==resource.union(labels) and result[prefix+'reason']==why,
                'Alternatives aggregated without discarding uncertain outcomes')


def inspect(source,item,previous):
    replay = old.inspect(source,*item)
    require({k:str(v) for k,v in replay.items()}==previous,
            'Changed root support, previous calculation or source outcome')
    row = dict(ix=previous['ix'],mode=previous['mode'],month=previous['month'],
               outcome=previous['outcome'],**dict.fromkeys(STATUSES,'not_tested'),evidence='')
    if previous['outcome']=='complete':
        t,_,x,u = item[:4]
        result = resource.independent(t,x,u,json.loads(previous['evidence'])['reverse'])
        verify(result)
        row.update(**{k:result[k] for k in STATUSES},
                   evidence=json.dumps(result,allow_nan=False,sort_keys=True,default=lambda v:v.item()))
    return row


def run(source,version,entries,dest,antecedent_dir,*,inputs=()):
    previous,original = ledger(antecedent_dir,source,version)
    collected = {}
    for group in old.DESIGNS if callable(entries) else (None,):
        for item in entries(*group) if group else entries:
            t,month = item[:2]
            key = (t.ix,t.mode,month)
            require(key in previous and key not in collected and (not group or group==key[:2]),
                    'One exact replay per rule and opening')
            collected[key] = inspect(source,item,previous[key])
    require(set(collected)==set(old.KEYS),'Retain every missing and failed opening')
    paths = [(ROOT/f).resolve() for f in inputs]
    pos = Path(antecedent_dir).resolve()
    try:
        location = relpath(pos,Path(dest).resolve())
    except ValueError:  # Different Windows volumes.
        location = str(pos)
    log = dict(id=504,source=source,version=version,antecedent_dir=location,
               antecedent_sha256=digest(pos/'audit.json'),original=original['local_sha256'],
               inputs=[p.relative_to(ROOT).as_posix() for p in paths],
               sha256_lf=fingerprints([*FILES,*paths]))
    return finish(private_directory(Path(dest)),log,{'resources.csv':[collected[k] for k in old.KEYS]})


def increment(items,fields=BASE):
    """Main screen allows the zero-news start. Additional history screens need a signed date."""
    eligible = [(r,s) for r,s in items if all(r[k]=='compatible' for k in fields)]
    fresh = [s for _,s in eligible if s['status']=='contradicted']
    registered = [s for _,s in eligible if s['registered_status']=='contradicted']
    signed = [s for _,s in eligible if s['history_status']=='contradicted']
    return dict(n=len(items),previous_compatible=len(eligible),
                **{k:old.counts((s[k] for _,s in eligible),old.STATES) for k in STATUSES},
                added_exclusions=len(fresh),registered_exclusions=len(registered),
                registered_to_open_compatible=sum(s['status']=='compatible' for s in registered),
                signed_exclusions=len(signed),
                initialization_compatible_after_signed_exclusion=sum(
                    s['registered_status']=='compatible' for s in signed))


def summary(pairs):
    """Disclose counts only. A signed rejection and a rejection across all alternatives differ."""
    active = []
    reasons = {k:Counter() for k in ('all','registered','signed',*BRANCHES)}
    branches = {k:Counter() for k in BRANCHES}

    def register(group,why):
        reasons[group][why if why in REASONS else 'other'] += 1

    for r,s in pairs:
        require(all(r[k]==s[k] for k in ('ix','mode','month','outcome')),'Same original rows')
        if r['outcome']!='complete':
            require(all(s[k]=='not_tested' for k in STATUSES) and not s['evidence'],
                    'Missing or failed root cannot be tested')
            continue
        z = json.loads(s['evidence'])
        verify(z)
        require(all(s[k]==z[k] for k in STATUSES),'Resource outcome matches branches')
        active.append((r,s))
        register('all',z['reason'])
        register('registered',z['registered_reason'])
        register('signed',z['history_reason'])
        for name,case in z['branches'].items():
            register(name,case['reason'])
            branches[name][case['status']] += 1

    passed = [(r,s) for r,s in active if not int(r['plan']) and not int(r['portfolio'])]
    failed = [(r,s) for r,s in active if int(r['plan']) or int(r['portfolio'])]
    return dict(n=len(pairs),outcomes=old.counts((r['outcome'] for r,s in pairs),
                ('complete',*old.MISSING,*old.FAILURES)),
                **{k:old.counts((s[k] for r,s in active),old.STATES) for k in STATUSES},
                branch_status={k:dict(v) for k,v in branches.items()},
                reasons={k:dict(v) for k,v in reasons.items()},all_signed=increment(active),
                prior_compatible=increment(passed),prior_failed=increment(failed),
                after_signed_history=increment(active,SIGNED),
                after_prior_and_signed_history=increment(passed,SIGNED))


def compare(dirA,dirB,antecedent_dirs=None):
    """Reopen old A/B receipts and require identical new outcomes on the same private material."""
    dirs = (Path(dirA),Path(dirB))
    logs = [read(d/'audit.json') for d in dirs]
    if antecedent_dirs is None:
        antecedent_dirs = tuple(d/log['antecedent_dir'] for d,log in zip(dirs,logs,strict=True))
    original = old.compare(*antecedent_dirs)
    tables = []
    for version,d,log,before in zip('AB',dirs,logs,antecedent_dirs,strict=True):
        require(log['id']==504 and log['source']==original['source'] and log['version']==version and
                log['antecedent_sha256']==digest(Path(before)/'audit.json') and
                log['original']==original['local_sha256'] and set(log['local_sha256'])=={'resources.csv'},
                'Original and additional audit receipts')
        tables.append(rows(d/'resources.csv',log['local_sha256']['resources.csv']))
    a,b = logs
    require(a['inputs']==b['inputs'] and a['local_sha256']==b['local_sha256'] and tables[0]==tables[1] and
            a['sha256_lf']==b['sha256_lf']==fingerprints([*FILES,*[ROOT/f for f in a['inputs']]]),
            'Matching new A/B audit and source fingerprints')
    previous = rows(Path(antecedent_dirs[0])/'antecedents.csv',original['local_sha256']['antecedents.csv'])
    pairs = list(zip(previous,tables[0],strict=True))
    totals = summary(pairs)
    require(totals['all_signed']['previous_compatible']==original['totals']['all_signed']['three_compatible']
            and totals['outcomes']==original['totals']['outcomes'],'Unchanged denominator and prior decisions')
    groups = [dict(ix=i,mode=m,**summary([(r,s) for r,s in pairs if (int(r['ix']),r['mode'])==(i,m)]))
              for i,m in old.DESIGNS]
    if original['source']==495:
        require(totals['prior_failed']['n']==0,'No unclosed #495 prior in completed root rows')
    return dict(id=504,source=original['source'],prior_checks=original['checks'],replicas_match=True,
                complete_means='signed_inputs_and_prior_calculations_replayed',
                verified_source_tree_required=True,source_tree_reverified_here=False,
                prior_plan_and_portfolio_required=original['source']==495,
                necessary_conditions_only=True,equilibrium_established=False,
                slack_collateral_only=True,positive_inventory_only=True,interior_worker_producer_downstream=True,
                alternatives=list(UNIONS['']),registered=list(UNIONS['registered_']),
                history_only=list(UNIONS['history_']),
                results=groups,totals=totals,sha256_lf=a['sha256_lf'],local_sha256=a['local_sha256'],
                antecedent_sha256=[log['antecedent_sha256'] for log in logs],original=a['original'])
