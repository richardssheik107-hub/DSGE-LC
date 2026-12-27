"""#639. Audit #636–638 together; never promote the projected leaf into the original panel."""
import argparse
from pathlib import Path
import numpy as np
from . import (dispatch_high_release as original, dispatch_high_replay as replay,
               dispatch_terminal_run as alt, dispatch_terminal_overlap as overlap,
               dispatch_twin_census as twins)
from .record import ROOT, digest, read, require, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_terminal_census_20261228.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_dispatch_terminal_20261228.json'
BASELINE = ROOT/'docs/validation/lc_evidence_dispatch_census_20261228.json'
FILES = list(dict.fromkeys([*original.FILES, original.PUBLIC, *replay.FILES, *alt.FILES,
                            *overlap.FILES, *twins.FILES, REG, Path(__file__).resolve()]))
six, release = alt.six, original.release
TOL = 1.e-8
EPS = read(REG)['threshold']


def pins():
    table = fingerprints(FILES)
    return dict(files=len(table), sha256_lf=release.previous.hash_object(table))


def record(folder, header, pair):
    """Check the hashes, solver accounting and both original, independent screening results."""
    audit = six.signed(folder, header)
    trial = read(folder/'trial.json')
    six.trace(trial)
    kernel = read(folder/'kernel.json')
    n, counts = len(trial['trace'])-1, kernel['counts']
    require(kernel['workers']==counts['workers'] in range(1,9)
            and n<=counts['updates']<=n+1 and
            (not counts['updates'] or (counts['parity_blocks']==12 and counts['shared_bytes']>0)),
            'Kernel receipt for the original trial')
    if 'error' in trial:
        require(not audit['passed'] and trial['error']==audit['error'] and 'checks' not in audit,
                'Keep a numerical failure separate')
        return audit, None
    checks = audit['checks']
    require(release.review.check_pair(checks, pair, six.EDGES)==audit['passed'] and
            checks[0]['limit']==trial['trace'][-1]['limit'] and
            digest(folder/'tree.npz')==trial['sha'], 'Signed final tree')
    for c in checks:
        release.margins_check(c)
        require(c['fraction']==1. and c['passed']==(
                not c['bad'] and not c['failed'] and c['limit']<=TOL and
                not any(u['over'] or u['nonpositive'] for u in c['margins'])),
                'Original shock and decision criteria')
    return audit, trial['sha']


def inspect_old(base, root, k):
    """Start without using the violation list to select states. Check all siblings."""
    t, key, _, header = alt.high.prepare(base,root,k,'B')
    folder = root/'runs636'/f'pair{k}'
    audit, sha = record(folder, header, k)
    require(not audit['passed'] and sha, 'Rejected saved candidate')
    file = root/f'violation637_{k}.json'
    item = read(file)
    results = item['results']
    require(item['id']==637 and item['receipt']==digest(folder/'review.json')
            and item['sha256_lf']==fingerprints(alt.check.FILES) and
            item['summary']==alt.check.summarize(results)
            and [a['sign'] for a in results]==[2*k+1,2*k], 'Same rejected pair and signs')
    for a,c in zip(results, audit['checks'], strict=True):
        require(abs(a['minimum']-c['minima']['strict'])<=1.e-11 and
                bool(a['issues'])==('strict' in c['bad']), 'Reconciled minimum')
    old = six.load(folder/'tree.npz',sha)
    np.testing.assert_array_equal(old[0][0][0],t.s)
    with six.d5.model.installed(t,'both'):
        counts = twins.census(t,*old,key,results)
    out = dict(pair=k, limit=max(c['limit'] for c in audit['checks']),
               violations=item['summary'], counts=counts,
               strict_only=all(list(c['bad'])==['strict'] and not c['failed'] and c['limit']<=TOL
                   and not any(u['over'] or u['nonpositive'] for u in c['margins'])
                   for c in audit['checks']))
    return out, (t, key, old, results, digest(file))


def levels(t,x,v):
    z = t.allocation(x,v)
    stock = six.d5.model.observed(t.m,z)
    a = np.log(original.market.levels(z,stock))
    a[:,3] -= a[:,0]
    return a


def layer_change(t,x,v,y,w):
    """Pointwise comparison with common histories; these are log levels, not growth rates."""
    require(len(x)==len(v)==len(y)==len(w)>0, 'Common history support')
    maximum = np.zeros(4)
    changed = 0
    for i in range(0,len(x),768):
        sl = slice(i,i+768)
        a = levels(t,x[sl],v[sl])
        b = levels(t,y[sl],w[sl])
        diff = abs(b-a)
        require(diff.shape==(len(x[sl]),4) and np.isfinite(diff).all(), 'Four finite outcomes')
        changed += int((diff.max(1)>EPS).sum())
        maximum = np.maximum(maximum, diff.max(0))
    return dict(max_abs=maximum.tolist(), changed=changed)


def contrast(root, inputs):
    t, key, old, issues, source = inputs
    folder = root/'runs638'/'pair4'
    head = read(folder/'registration.json')
    ids, other = [a['issues']['debt_W']['6']['rows'] for a in issues]
    require(head['id']==638 and head['pair']==alt.PAIR==4 and head['source']==source
            and head['sha256_lf']==fingerprints(alt.FILES) and ids==other
            and head['offending']==len(ids)>0 and head['initial_peak']>TOL and
            0.<=head['derivative']<1.e-11, 'Whole-tree comparison to the first rejection')
    audit, sha = record(folder, head, 4)
    info = dict(pair=4, passed=audit['passed'], derivative=head['derivative'],
                prior_error=head['initial_peak'], original_positions=len(ids),
                steps=len(read(folder/'trial.json')['trace'])-1)
    if sha is None:
        return dict(info, status='numerical_failure')
    checks = audit['checks']
    bindings = [c['worker_binding'] for c in checks]
    require(all(type(n) is int and 0<=n<=8**6 for n in bindings), 'Stored leaf counts')
    info.update(peak=max(c['limit'] for c in checks), bindings=bindings,
                strict_min=min(c['minima']['strict'] for c in checks),
                worker_peak=max(c['maxima'][name] for c in checks for name in alt.guard.leaf.WORKER_KEYS))
    if not audit['passed']:
        return dict(info, status='rejected')
    x,v = old
    y,w = six.load(folder/'tree.npz',sha)
    np.testing.assert_array_equal(y[0],x[0])
    with six.d5.model.installed(t,'both'), alt.tp.terminal(t):
        require(alt.verify_projection(t,x[-1],v[-1],ids)==head['derivative'],
                'Same projected derivative on former violations')
        require(float(abs(t.residual(x[-1][ids],v[-1][ids])[:,10]).max())==head['initial_peak'],
                'Same initial projection error')
        active = overlap.inspect(t,y,w,ids)
        require(bindings==[active['bound']]*2, 'Same measured binding counts')
        before = six.d5.snapshot(t,x,v,key)
        after = six.d5.snapshot(t,y,w,key)
        require(before==head['prior'] and after==audit['after'], 'Same conditional snapshots')
        changes = [layer_change(t,*row) for row in zip(x,v,y,w,strict=True)]
        delta = abs(np.subtract(after['mean'],before['mean'])).tolist()
    return dict(info, status='accepted', active=active, levels=changes, mean_abs_delta=delta)


def project(base, root, baseline=False):
    require(not root.resolve().is_relative_to(ROOT), 'Private replay only')
    stamp = pins()
    ref = read(original.PUBLIC)
    original.verify(ref)
    report = read(root/'high636.json')
    rejected = replay.saved_rejections(report)
    require(report['summary']==ref and ref['distribution'] is None and report['market'] is None
            and rejected[0]==4 and all(c['passed'] for c in report['cases'][:4]),
            'Keep the original non-aggregation decision')
    old, numerical, comparison = [], [], None
    for c in report['cases']:
        k = c['pair']
        d = root/'runs636'/f'pair{k}' if k else root/'runs627'/'both'/'rank0'
        require(c['receipt']==digest(d/'review.json') and read(d/'review.json')['passed']==c['passed'],
                'Same finite-horizon results')
        if k in rejected:
            result, inputs = inspect_old(base,root,k)
            require(result['limit']==c['limit'], 'Same signed residual')
            old.append(result)
            if k==4 and not baseline:
                comparison = contrast(root,inputs)
            del inputs
            print('census',k,result['counts'],flush=True)
        else:
            head = read(d/'registration.json')
            require(head['sha256_lf']==fingerprints(alt.high.FILES if k else six.FILES)
                    and (not k or head['pair']==k), 'Same program')
            audit, sha = record(d,head,k)
            if not c['passed']:
                require(sha is None, 'No missing rejection')
                numerical.append(k)
    require(stamp==pins(), 'Stable programs')
    return dict(id=637 if baseline else 639,source=stamp,original_passed=ref['passed'],numerical=numerical,
                failures=old,alternative=comparison)


def four(values):
    return len(values)==4 and all(np.isfinite(v) and v>=0. for v in values)


def validate_change(a):
    require(a['status']=='accepted' and a['passed'] is True and
            0.<=a['peak']<=TOL and a['strict_min']>0. and 0.<=a['worker_peak']<=TOL,
            'Accepted comparison must pass the full original verification and the worker tests')
    f = a['active']
    require(all(type(f[k]) is int and 0<=f[k]<=8**6
                for k in ('retained','freed','previous','added','bound')) and
            f['retained']+f['freed']==f['previous']==a['original_positions'] and
            f['retained']+f['added']==f['bound'] and a['bindings']==[f['bound']]*2
            and 0.<=f['floor_error']<=TOL, 'Old and new binding positions')
    require(len(a['levels'])==7 and four(a['mean_abs_delta']), 'All seven layers and four conditional means')
    for j,entry in enumerate(a['levels']):
        n = entry['changed']
        require(type(n) is int and 0<=n<=8**j and four(entry['max_abs']) and
                (n>0)==(max(entry['max_abs'])>EPS),'Changes at common addresses')


def verify(body, baseline=False):
    ref = read(original.PUBLIC)
    original.verify(ref)
    require(EPS==1.e-10 and ref['distribution'] is None and body['id']==(637 if baseline else 639)
            and body['source']==pins() and body['original_passed']==ref['passed'],
            'Original verdict stays separate')
    old, new = body['failures'], body['alternative']
    indexes = [f['pair'] for f in old]+body['numerical']
    require(len(set(indexes))==len(indexes)==8-ref['passed'] and min(indexes)==4
            and all(type(i) is int and i in range(4,8) for i in indexes)
            and old[0]['pair']==4, 'Every rejection included exactly once')
    for q in old:
        rows = q['violations']
        total = roots = 0
        for layers in rows.values():
            for layer, cell in layers.items():
                require(layer in map(str, range(7)) and cell['signs'] in (1,2)
                        and cell['signs']<=cell['positions']<=cell['signs']*8**int(layer)
                        and np.isfinite(cell['minimum']) and cell['minimum']<=0.,
                        'Finite nonpositive margins by layer')
                total += cell['positions']
                if layer=='0':
                    roots += cell['positions']
        require(q['counts']==dict(signs=2,edges_per_sign=six.EDGES,reduced=total,expanded=2*total-roots)
                and np.isfinite(q['limit']) and q['limit']>=0. and
                (not q['strict_only'] or (q['limit']<=TOL and total>=2)),
                'Both initial signs and explicit sibling checks')
    first = old[0]
    if baseline:
        require(new is None and first['strict_only'] and list(first['violations'])==['debt_W'] and
                list(first['violations']['debt_W'])==['6'], 'Only the original decisions in the census')
        return release.previous.hash_object(body)
    require(new['pair']==4 and first['strict_only'] and list(first['violations'])==['debt_W']
            and list(first['violations']['debt_W'])==['6'] and
            first['counts']['reduced']==2*new['original_positions']>0 and
            0.<=new['derivative']<1.e-11 and new['prior_error']>TOL,
            'Original violation isolated to the leaf')
    if new['passed']:
        validate_change(new)
    else:
        require(new['passed'] is False and new['status'] in ('rejected','numerical_failure')
                and not {'levels','active','mean_abs_delta'}.intersection(new),
                'Do not score failed solves')
    return release.previous.hash_object(body)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--private', type=Path)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--baseline', action='store_true', help='Original signed failures only, without #638')
    args = cli.parse_args()
    require(bool(args.base)==bool(args.private), 'Both private directories together')
    path = BASELINE if args.baseline else PUBLIC
    result = project(args.base,args.private,args.baseline) if args.private else None
    if args.publish:
        require(result is not None, 'Private review required')
        verify(result,args.baseline)
        write_json(path,result)
    body = read(path)
    if result is not None:
        require(body==result, 'Independent results must agree')
    print('Verified private diagnostic' if result else 'Portable checks',verify(body,args.baseline))


if __name__=='__main__':
    main()
