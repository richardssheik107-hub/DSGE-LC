"""#801. Audit the sealed one-step displacements without invoking an optimizer."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from . import dispatch_commit_interior as run
from .record import ROOT, digest, fingerprints, read, require


prior = run.prior
old = run.old
PUBLIC = ROOT/'docs/validation'/run.REG.name
FILES = [*run.FILES, Path(__file__).resolve()]
KEYS = ('enrolled', 'original', 'old_funded', 'adjusted_strict', 'inside', 'funded',
        'retained', 'gained', 'lost', 'neither', 'both_inside', 'unresolved')
REASONS = ('no_step', 'invalid', 'interior', 'hard', 'outer', 'carry', 'product',
           'purchase', 'valuation', 'resource', 'sign', 'magnitude', 'guard')


def code():
    return old.canonical(fingerprints(FILES))


def displacement(x, y, norm):
    require(x.shape == y.shape == (34,) and np.isfinite([x, y]).all()
            and x[-1] == 1. and np.array_equal(x[32:], y[32:]), 'Fixed reserve and constant')
    move = float(np.max(np.abs(x[:32]-y[:32])))
    require(move == norm and move <= run.STEP, 'Recorded displacement within budget')
    return move


def failures(report, gt, ht, stock, hard):
    """Overlapping reasons. The full outer stack also contains the carry and order rows."""
    point = report['post']
    if not point['valid']:
        require(not report['inside'], 'Invalid point')
        return {'invalid'}
    market = point['market']
    checks = dict(interior=point['inner'] > run.T, hard=hard <= run.EPS,
                  outer=point['physical'] <= run.EPS, carry=point['g'] <= gt,
                  product=stock*point['g'] <= run.T, purchase=point['H'] <= ht,
                  valuation=point['price'] <= run.T, resource=point['tight'] >= -run.T,
                  sign=market['sign'], magnitude=market['distance'] <= .01,
                  guard=report['distance'] > run.T)
    bad = {k for k, passed in checks.items() if not passed}
    require(report['inside'] == (not bad) and report['inside'] ==
            (point['strict'] and report['distance'] > run.T), 'Direct point gate')
    return bad


def contexts(lab, edition, keys):
    """Read each signed input and supporting plane once per edition."""
    planes = run.p.core.planes
    dataset = old.sources(lab, edition)
    data = planes.variables(lab, edition)
    signature = planes.signature()
    mask = planes.target(lab)
    for day, panel in mask.items():
        for i in range(len(panel)):
            selected = [(int(s), int(t)) for s, t in np.argwhere(panel[i])
                        if f'{day}_{i}_{s}_{t}' in keys]
            if not selected:
                continue
            name = planes.prefix(lab, day, i)
            ab = planes.verify(name, signature, day, i, planes.params(data, day, i))
            r = old.item(data[0][day], i)
            for s, t in selected:
                yield f'{day}_{i}_{s}_{t}', run.p.make(dataset[day], r, ab, i, s, t)


def load(lab):
    sig = run.signature()
    folder = lab/run.FOLDER
    require(folder.resolve() == folder and not folder.is_relative_to(ROOT), 'Private point archive')
    ref = read(prior.PUBLIC)
    prior.verify(ref)
    parent = lab/run.job.FOLDER/'paired.json'
    require(digest(parent) == ref['archive'], 'Original #797 paired release')
    original = {k:v for k,v in read(parent)['labels'].items() if v['witness']}
    inputs, hashes = {}, {}
    for lane in range(8):
        src = run.source(lab, lane)
        path = folder/f'check{lane}.json'
        book = read(path)
        require(book['id'] == 801 and book['lane'] == lane and book['source'] == sig
                and digest(path.with_suffix('.npz')) == book['proof'], 'Sealed #801 lane')
        hashes[path.name] = digest(path)
        expected = {k for k in original if int(k.split('_')[1]) % 8 == lane}
        require(set(src) == set(book['records']) == expected and expected.isdisjoint(inputs),
                'One assigned lane per eligible address')
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as blob:
            used = set()
            for key, candidates in src.items():
                group = book['records'][key]
                require(set(group) == set(candidates) and set(group) <= {'A','B'}
                        and any(v[1] for v in candidates.values()) == original[key]['strict'],
                        'No edition missing, promoted or relabelled')
                inputs[key] = {}
                for ed, (x, was) in candidates.items():
                    item = group[ed]
                    status = item['solver']
                    require(item['original'] == was, 'Original #797 point status')
                    y = None
                    if status['status'] == 0:
                        name = key+'_'+ed
                        used.add(name)
                        y = blob[name]
                        displacement(x, y, status['norm'])
                        require(set(item['archives']) == {'A','B'}, 'Both postchecks')
                    else:
                        require(not item['archives'], 'No trial after failed tangent')
                    inputs[key][ed] = (x, y, item)
            require(len(blob.files) == len(used) and set(blob.files) == used, 'No unlinked vectors')
    require(set(inputs) == set(original), 'Full population')
    return inputs, original, hashes


def replay(lab, inputs):
    """A candidate must pass on both archives, without switching the point."""
    results = {}
    for edition in 'AB':
        seen = set()
        for key, c in contexts(lab, edition, inputs):
            require(key not in seen, 'Unique conditional history')
            seen.add(key)
            z = c['b']['z']
            gt = run.T*min(1., z['pref'])
            ht = run.T*(min(1., z['spotref']) + (1.-z['late'])*min(1., z['pref']))
            for ed, (x, y, saved) in inputs[key].items():
                start = run.job.assess(c, x)
                require(start['witness'] and start['strict'] == saved['original'],
                        'Same #797 point in either reconstruction')
                info = results.setdefault(key, {}).setdefault(ed, dict(
                    old=saved['original'], strict=True, funded=True, inside=True,
                    status=saved['solver']['status'], norm=saved['solver'].get('norm', 0.),
                    reasons=[], old_edge=1., edge=1., check=0., tight=None, g=0., H=0., price=0., physical=0.))
                info['old_edge'] = min(info['old_edge'], run.distance(run.ratio(c), x))
                if y is None:
                    info.update(strict=False, funded=False, inside=False, reasons=['no_step'])
                    continue
                result = run.assess(c, y)
                require(result == saved['archives'][edition], 'Exact archived cross-replay')
                post = result['post']
                bad = failures(result, gt, ht, float(c['I'][0]@y), float(np.max(c['hard']@y)))
                info['reasons'] = sorted(set(info['reasons']) | bad)
                info['strict'] &= post['strict']
                info['inside'] &= result['inside']
                info['funded'] &= result['inside'] and post['funded']
                info['edge'] = min(info['edge'], result['distance'])
                if post['valid']:
                    info['check'] = max(info['check'], post['difference'])
                    for k in ('g','H','price','physical'):
                        info[k] = max(info[k], post[k])
                    info['tight'] = post['tight'] if info['tight'] is None else min(info['tight'], post['tight'])
        require(seen == set(inputs), 'Both archives cover every address')
    return results


def row(group, old_funded):
    values = list(group.values())
    old_ok = any(q['old'] for q in values)
    now = any(q['inside'] for q in values)
    return [1, int(old_ok), int(old_funded), int(any(q['strict'] for q in values)), int(now),
            int(any(q['funded'] for q in values)), int(now and old_ok), int(now and not old_ok),
            int(old_ok and not now), int(not (now or old_ok)), int(sum(q['inside'] for q in values)==2),
            int(not now)]


def solver(records, edition):
    rows = [g[edition] for g in records.values() if edition in g]
    attempted = [v for v in rows if v['status']==0]
    ok = [v for v in rows if v['inside']]
    rejected = [v for v in rows if not v['inside']]
    return dict(points=len(rows), original=sum(v['old'] for v in rows), steps=len(attempted),
                retained=sum(v['old'] for v in ok), gained=sum(not v['old'] for v in ok),
                inside=len(ok), funded=sum(v['funded'] for v in rows),
                failures=dict(Counter('+'.join(v['reasons']) for v in rejected)),
                status=dict(Counter(str(v['status']) for v in rows)),
                max_step=max((q['norm'] for q in attempted), default=0.),
                original_max_edge=max(v['old_edge'] for v in rows),
                min_edge=min((q['edge'] for q in ok), default=None),
                min_tight=min((q['tight'] for q in ok), default=None),
                max_check=max(v['check'] for v in rows),
                max_pass={k:max((q[k] for q in ok), default=0.) for k in ('g','H','price','physical')})


def compute(lab):
    key = code()
    inputs, original, hashes = load(lab)
    records = replay(lab, inputs)
    windows = {d:[0]*len(KEYS) for d in old.DAYS}
    for k, group in records.items():
        d = k.split('_')[0]
        windows[d] = [a+b for a,b in zip(windows[d], row(group, original[k]['funded']), strict=True)]
    require(key == code(), 'Unchanged inputs')
    return dict(id=801, source=key, archive=old.canonical(hashes), columns=list(KEYS), windows=windows,
                all=run.p.market.summary(windows,old.DAYS),
                rising=run.p.market.summary(windows,read(old.cap.PUBLIC)['accumulation']),
                solver={ed:solver(records,ed) for ed in 'AB'})


def validate_row(values, parent):
    n, old_ok, funded, strict, inside, paid, kept, gained, lost, neither, both, unresolved = values
    require(all(type(v) is int and v>=0 for v in values)
            and [n, old_ok, funded] == [parent[2],parent[5],parent[6]]
            and n >= strict >= inside >= paid and inside >= both
            and old_ok == kept+lost and inside == kept+gained
            and unresolved == n-inside == lost+neither, 'Nested old and adjusted outcomes')


def verify(report):
    parent = read(prior.PUBLIC)
    prior.verify(parent)
    require(report['id']==801 and report['source']==code() and report['columns']==list(KEYS)
            and len(bytes.fromhex(report['archive']))==32 and tuple(report['windows'])==old.DAYS,
            'Original calendar and paired sources')
    for day, values in report['windows'].items():
        validate_row(values, parent['windows'][day])
    for name, dates in [('all',old.DAYS), ('rising',read(old.cap.PUBLIC)['accumulation'])]:
        require(report[name]==run.p.market.summary(report['windows'],dates),'Weighted counts by window')
    data = report['solver']
    require(set(data)=={'A','B'}, 'Paired trials')
    for e,d in data.items():
        require(d['points']==parent['solver'][e]['found'] and d['original']==parent['solver'][e]['strict']
                and d['steps']==d['status'].get('0',0) and sum(d['status'].values())==d['points']
                and 0<=d['funded']<=d['inside']==d['retained']+d['gained']<=d['steps']<=d['points']
                and 0<=d['retained']<=d['original'] and d['gained']<=d['points']-d['original']
                and sum(d['failures'].values())==d['points']-d['inside']
                and all(set(k.split('+'))<=set(REASONS) for k in d['failures'])
                and 0<=d['max_step']<=run.STEP and 0<=d['max_check']<=run.EPS,
                'Per-edition outcomes and gates')
        if d['inside']:
            require(d['min_edge']>run.T and d['min_tight']>=-run.T
                    and d['max_pass']['physical']<=run.EPS
                    and max(d['max_pass'].values())<=2.*run.T
                    and d['max_pass']['price']<=run.T, 'Same-point strict replay')
    a,b = data['A'],data['B']
    v = report['all']['addresses']
    require(a['inside']+b['inside']-v[10]==v[4] and v[10]<=min(a['inside'],b['inside'])
            and max(a['funded'],b['funded'])<=v[5]<=a['funded']+b['funded']
            and a['points']+b['points']-v[0]==parent['overlap']['witness']['checked'],
            'Deduplicated original and adjusted coverage')
    return report['all'],report['rising']


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=lambda s:Path(s).resolve())
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(not args.publish or args.lab is not None, 'Only verified private archives can publish')
    output = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(output))
    if args.publish:
        old.store(PUBLIC,output)
