"""#585. Diagnose F funding only where the equations closed and a financial test failed."""
import argparse
import json
from pathlib import Path

from . import delivery_worker_finance as finance, delivery_worker_reconcile as gate
from .record import ROOT, check_hashes, digest, fingerprints, read, require
from .delivery_history_release import validate_counts

REG = ROOT/'references/lc_evidence_delivery_worker_accounts_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_accounts_20261226.json'
FILES = list(dict.fromkeys([*gate.FILES,gate.PUBLIC,*finance.FILES,REG,Path(__file__).resolve()]))
w = gate.w
LAYERS = tuple(f'layer_{j}' for j in range(5))
MINIMUM = ('minimum_collateral_path_collateral_failure','minimum_collateral_path_wealth_failure',
           'minimum_collateral_path_still_fails')
CORE = ('collateral_failure','wealth_failure','zero_margin_still_collateral_failure',
        'zero_margin_repairs_all_collateral','zero_margin_still_financial_failure',
        'inherited_nonpositive','wealth_failure_inherited_nonpositive','wealth_failure_settlement_needed',
        'wealth_failure_without_negative_settlement','worst_collateral_fails_at_zero_margin',
        'worst_wealth_inherited_nonpositive','worst_wealth_settlement_needed',*MINIMUM)
EVENTS = ('first_collateral_failure','first_wealth_failure')


def add(values):
    def tally(rows, keys):
        require(all(set(z)==set(keys) and all(type(v) is int and v in (0,1) for v in z.values())
                    for z in rows), 'One binary record per financial witness')
        return {k:sum(z[k] for z in rows) for k in keys}
    require(all(set(q['layers'])==set(LAYERS) for q in values), 'Keep every layer')
    totals = tally([{k:v for k,v in q.items() if k!='layers'} for q in values],
                   (*CORE,'minimum_collateral_path_checked'))
    levels = {k:tally([q['layers'][k] for q in values],(*CORE,*EVENTS)) for k in LAYERS}
    return dict(pairs=len(values),totals=totals,layers=levels)


def check(row, reference):
    stats = reference['financial']
    n = stats['wealth']+stats['collateral']-stats['both']
    require(set(row)=={'pairs','totals','layers'} and n==row['pairs']
            and set(row['layers'])==set(LAYERS), 'Exact union of prior financial failures')
    a = row['totals']
    layers = list(row['layers'].values())
    gate.counts(a, (*CORE,'minimum_collateral_path_checked'),n)
    for z in layers:
        gate.counts(z, (*CORE,*EVENTS),n)
    require(a['collateral_failure']==stats['collateral'] and a['wealth_failure']==stats['wealth']
            and all(sum(z['first_'+k+'_failure'] for z in layers)==stats[k]
                    for k in ('collateral','wealth')), 'First occurrence and reported denial')
    for k in ('collateral_failure','wealth_failure','zero_margin_still_collateral_failure',
              'inherited_nonpositive','wealth_failure_inherited_nonpositive',
              'wealth_failure_settlement_needed','wealth_failure_without_negative_settlement',*MINIMUM):
        require(max(z[k] for z in layers)<=a[k]<=sum(z[k] for z in layers), 'Union over layers')
    for z in [a,*layers]:
        c,f = z['collateral_failure'],z['wealth_failure']
        cash = z['zero_margin_still_collateral_failure']
        first,second = MINIMUM[:2]
        require(c==cash+z['zero_margin_repairs_all_collateral'] and
                max(cash,f)<=z['zero_margin_still_financial_failure']<=cash+f and
                z['worst_collateral_fails_at_zero_margin']<=cash and
                max(z['wealth_failure_inherited_nonpositive'],z['wealth_failure_settlement_needed'])<=f
                <=z['wealth_failure_inherited_nonpositive']+z['wealth_failure_settlement_needed'] and
                z[first]<=c and z[second]<=f and max(z[first],z[second])<=z[MINIMUM[-1]]
                <=min(a['minimum_collateral_path_checked'],z[first]+z[second]), 'Funding partitions')


def selected(row):
    _,b,status = row
    return status=='other_checks' and all(z['limit']<=gate.RAW for z in b['checks']) and any(
        set(z['scan']['bad']).intersection(('wealth','collateral')) for z in b['checks'])


def inspect_group(base, i, mode, proofs, ref):
    label = f'i{i}_{mode}'
    history = read(base/'工人核查576'/label/'A'/'audit.json')['history']
    requests = []
    for lane in (0,1):
        roots = gate.ext.folders(base,i,mode,lane)
        for (d,k),(first,extra) in gate.lane_rows(base,i,mode,lane,history,proofs).items():
            final = extra or first
            if selected(final):
                paths = [r/d/f'pair{k}' for r in roots]
                requests.append((d,k,paths[0],paths[2 if extra else 1],final))
    if not requests:
        result = add([])
    else:
        initial = w.src.prepare(base,i,mode,'A')
        t,source,stamp,_,_ = w.src.prepare(base,i,mode,'B')
        gate.same(history,stamp)
        gate.same(history,initial[2])
        results = []
        for day,k,old,where,(r,b,_) in requests:
            key = source(day,k)[0]
            gate.same(initial[1](day,k)[0],key)
            initial_tree = w.src.load(t,old,key,False)[1] if r['preserved'] else None
            meta = {j:r[j] for j in ('sign','seed','preserved','original','day')}
            record,arrays = w.load(t,where,key,meta,initial_tree,True)
            gate.same(r,record)
            gate.same(b,w.review(t,key,r,arrays))
            results.append(finance.inspect(t,*arrays,key,b['checks']))
        result = add(results)
    check(result, ref)
    return result


def portable(q):
    check_hashes(q, FILES)
    prior = read(gate.PUBLIC)
    gate.portable(prior)
    require(set(q)=={'id','groups','sha256_lf'} and q['id']==read(REG)['id']==585
            and set(q['groups'])==set(gate.RULES), 'Original four rules')
    validate_counts(q['groups'])
    for name,row in q['groups'].items():
        check(row,prior['groups'][name])


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT),'Private archive')
    proof = fingerprints(FILES)
    prior = gate.release(base)
    gate.same(prior,read(gate.PUBLIC))
    files = {558:w.src.FILES,574:gate.report.independent.FILES,575:w.FILES,577:gate.ext.FILES}
    hashes = {k:fingerprints(s) for k,s in files.items()}
    groups = {k:inspect_group(base,*p,hashes,prior['groups'][k]) for k,p in gate.RULES.items()}
    q = dict(id=585,groups=groups,sha256_lf=proof)
    portable(q)
    return q


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized archive or portable check required')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        gate.same(q,read(PUBLIC))
        print('Verified #585','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
