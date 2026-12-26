"""#583. Keep #582 separate from the published #575/#577 comparisons."""
import argparse
import json
from pathlib import Path
import math

from . import delivery_worker_descent as d, delivery_worker_reconcile as gate
from .record import ROOT, read, require, check_hashes, fingerprints, digest
from .delivery_history_release import validate_counts

REG = ROOT/'references/lc_evidence_delivery_worker_progress_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_progress_20261226.json'
FILES = list(dict.fromkeys([*gate.FILES, gate.PUBLIC, *d.FILES, REG, Path(__file__).resolve()]))
STOPS = ('internal','cap','no_step','error')
EVENTS = ('any_step','tiny_first','tiny_any','lower_squares','lower_limit','halved_limit',
          'changed_face','changed_terminal_face','other_financial')
TINY = read(REG)['tiny']


def indicators(record, verdict):
    rows = record['trace']
    n = len(rows)-1
    require(0 <= n <= d.PLAN['iterations'] and record['limit'] == rows[-1]['limit'] and
            rows[0]['step'] == rows[0]['alpha'] == 0., 'Same start and final trial')
    for j,r in enumerate(rows):
        require(len(r['raw']) == len(r['score']) == len(r['layers']) ==
                len(r['columns']) == len(r['worker_faces']) == len(r['masks']) == 5 and
                r['limit'] == max(*r['raw'], *r['score']) and
                r['squares'] == sum(r['layers']) and all(math.isfinite(x) and x >= 0.
                    for x in r['raw'] + r['score'] + r['layers']) and
                all(0 <= v <= 8**k for k,v in enumerate(r['worker_faces'])) and
                all(0 <= v < 32 for v in r['columns']) and
                all(len(h) == 64 for h in r['masks']), 'Original norms, row indices and worker sets')
        if j:
            require(rows[j-1]['limit'] > d.PLAN['internal'] and
                    r['alpha'] in {2.**-h for h in range(d.PLAN['halvings']+1)}
                    and d.rule(rows[j-1],r,r['step'],r['alpha']), 'Every accepted step descends')
    stop = record['reason']
    require((record['limit'] <= d.PLAN['internal']) == (stop == 'internal') and
            (stop == 'internal' or (n == d.PLAN['iterations']) == (stop == 'cap')),
            'Stopping ledger includes failed attempts')
    if stop not in STOPS:
        require(stop in ('FloatingPointError','OverflowError','ZeroDivisionError','RuntimeWarning',
                         'ValueError','LinAlgError','ArithmeticError'), 'Recognized solver error')
        stop = 'error'
    status = gate.gate(record, verdict, record['sign'])
    tiny = [z['alpha'] <= TINY for z in rows[1:]]
    checks = verdict['checks']
    finance = status == 'other_checks' and all(z['limit'] <= d.w.RAW for z in checks) and any(
        set(z['scan']['bad']).intersection({'wealth','collateral'}) for z in checks)
    return dict(**{k:int(status==k) for k in gate.STATUS}, **{k:int(stop==k) for k in STOPS},
                any_step=int(n>0), tiny_first=int(bool(tiny) and tiny[0]), tiny_any=int(any(tiny)),
                lower_squares=int(rows[-1]['squares'] < rows[0]['squares']),
                lower_limit=int(record['limit'] < rows[0]['limit']),
                halved_limit=int(record['limit'] < rows[0]['limit']*.5),
                changed_face=int(any(v['masks'] != rows[0]['masks'] for v in rows)),
                changed_terminal_face=int(any(v['masks'][-1] != rows[0]['masks'][-1] for v in rows)),
                other_financial=int(finance))


def summarize(base,i,m):
    rows = []
    for lane in (0,1):
        _,origin,previous = d.extension.folders(base,i,m,lane)
        folder = d.folder(base,i,m,lane)
        index = folder/'certified'/'index.json'
        seal = read(index)
        review = read(index.parent/'review.json')
        expected = d.eligible(base,i,m,lane)
        gate.same(seal,dict(id=582,ix=i,mode=m,lane=lane,source=digest(previous/'review.json'),
                            sha256_lf=fingerprints(d.FILES),items=seal['items']))
        gate.same(review,dict(first=digest(index),checks=review['checks']))
        for (day,k,h),entry,check in zip(expected,seal['items'],review['checks'],strict=True):
            path = folder/day/f'pair{k}'
            rec,_ = gate.receipt(path/'audit.json',entry['receipt'])
            b,_ = gate.receipt(path/'check.json',check)
            gate.same(entry,dict(day=day,pair=k,receipt=digest(path/'audit.json')))
            prior = read(origin/day/f'pair{k}'/'audit.json')
            require(not rec['preserved'] and rec['sign'] == 2*k+1 and rec['day']==day and
                    rec['original']==h and rec['artifact']==digest(path/'worker.npz') and
                    rec['seed']==prior['seed'] and all(prior['trace'][0][k]==rec['trace'][0][k]
                    for k in ('limit','raw','score','merit')), 'Same rejected case and starting vector')
            rows.append(indicators(rec,b))
    return dict(cases=len(rows), **{k:sum(x[k] for x in rows) for k in (*gate.STATUS,*STOPS,*EVENTS)})


def validate_summary(z,n):
    require(set(z)=={'cases',*gate.STATUS,*STOPS,*EVENTS} and
            all(type(x) is int and 0<=x<=n for x in z.values())
            and n == z['cases'] == sum(z[k] for k in gate.STATUS) == sum(z[k] for k in STOPS)
            and z['tiny_first']<=z['tiny_any']<=z['any_step']==z['lower_squares']
            and z['halved_limit']<=z['lower_limit']<=z['any_step']
            and z['changed_terminal_face']<=z['changed_face']<=z['any_step']
            and z['other_financial']<=z['other_checks'] and z['internal']<=n-z['numerical'],
            'No skipped numerical rejection and consistent stop and status counts')


def portable(q):
    check_hashes(q,FILES)
    result = read(gate.PUBLIC)
    gate.portable(result)
    require(set(q)=={'id','groups','sha256_lf'} and q['id']==read(REG)['id']==583
            and set(q['groups'])==set(gate.RULES), 'Four prespecified rules')
    validate_counts(q['groups'])
    for k,y in q['groups'].items():
        reference = result['groups'][k]
        previous = read(d.extension.PUBLIC)['groups'][k]['extension']
        require(previous['numerical']<=reference['numerical'], 'Numerical failures after continuation')
        validate_summary(y,previous['numerical'])


def release(base):
    base = Path(base).resolve()
    require(not base.is_relative_to(ROOT),'Private archive')
    proof = fingerprints(FILES)
    gate.same(gate.release(base),read(gate.PUBLIC))
    result = dict(id=583,sha256_lf=proof,groups={k:summarize(base,*p) for k,p in gate.RULES.items()})
    portable(result)
    return result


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
        print('Verified #583', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False))
