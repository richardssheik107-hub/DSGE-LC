"""#641. Open the complete signed #613 demand panel one tree at a time."""

from pathlib import Path

import numpy as np

from . import dispatch_depth_review as review
from .record import ROOT, fingerprints, read, require


REG = ROOT / 'references/lc_evidence_dispatch_demand_panel_20261228.json'
d5 = review.d5
solver, market = d5.solver, d5.market
archive = market.receipts
FILES = list(dict.fromkeys([*review.FILES, REG, Path(__file__).resolve()]))
RULE = 'i1_near'
ARMS = ('identity', 'both')
HEADER_FILES = ('registration.json', 'index.json', 'review.json')


def _passed(checks, pair, branches):
    require(type(checks) is list and len(checks) == 2 and
            [c['sign'] for c in checks] == [2*pair+1, 2*pair]
            and all(type(c['sign']) is int and type(c['branches']) is int and c['branches'] == branches
                    and c['passed'] is True and archive._number(c['limit']) for c in checks),
            'Both original signed cases must pass at the registered depth')


def _legacy_keys(base, receipt_hashes, days, pair):
    folder = base / '前期载荷571' / RULE / f'lane{pair%4}'
    keys = {}
    for day in days:
        path = folder / day / f'pair{pair}' / 'audit.json'
        row, checksum = archive._receipt(path)
        key = row['key']
        month, horizon = market.market.opening(day)
        require(checksum == receipt_hashes[day,pair] and row['passed'] is True and key['id'] == 571
                and type(key['sign']) is int and key['sign'] == 2*pair+1 and key['day'] == day
                and type(key['layer']) is int and key['layer'] in (1,2)
                and (key['month'],key['layer']) == (month,horizon-1)
                and all(archive._number(key[k]) and key[k]>0. for k in ('cover','ratio')),
                'Original #571 source, opening month and target layer')
        keys[day] = key
    return keys


def _both_sources(root, days, origin, old, stamp):
    parent = root / 'runs607' / 'both' / RULE
    for folder in reversed((parent, parent.parent, parent.parent.parent)):
        archive._path(folder, folder=True)
    references = {}
    for lane in range(4):
        folder = parent / f'lane{lane}'
        archive._path(folder, folder=True)
        reg, _ = archive._receipt(folder / 'registration.json')
        index, checksum = archive._receipt(folder / 'index.json')
        receipt, _ = archive._receipt(folder / 'review.json')
        header = dict(id=607, arm='both', rule=RULE, lane=lane, origin=origin, sha256_lf=stamp)
        entries = index['entries']
        roster = solver.lag.pairs(lane)
        require(archive._same(reg,header) and archive._same(index,dict(header,entries=entries))
                and [(r['day'],r['pair']) for r in entries] == roster and len(entries) == 44
                and all(set(r) == {'day','pair','passed','sha'} and type(r['pair']) is int
                        and type(r['passed']) is bool and archive._hash(r['sha']) for r in entries)
                and archive._same(receipt,dict(index=checksum,edition='B',passed=sum(r['passed'] for r in entries))),
                'Signed #607 both lane with the original #571 lineage')
        for entry in entries:
            day,pair = entry['day'],entry['pair']
            if day not in days:
                continue
            sub = folder / day / f'pair{pair}'
            archive._path(sub.parent, folder=True)
            archive._path(sub, folder=True)
            row, proof = archive._receipt(sub / 'audit.json')
            last = row['steps'][-1]
            require(entry['passed'] is row['passed'] is True and proof == entry['sha'] and row['arm'] == 'both'
                    and row['source'] == old[day,pair] and last['label'] in ('direct','retry'),
                    'Original accepted full-width #607 parent')
            _passed(last['checks'], pair, 9360)
            references[day,pair] = proof
    require(len(references) == 56, 'Every selected #607 parent is signed')
    return references


def _mean(snap):
    values = snap['mean']
    require(type(values) is list and len(values) == 4 and
            all(type(n) in (int,float) and np.isfinite(n) for n in values)
            and archive._number(snap['min_shadow_slack']) and snap['min_shadow_slack'] > 0.,
            'Four finite signed snapshot means')
    return tuple(values)


def _eligible(root, days, sources, keys, summary, origin, stamp):
    parent = root / 'runs613full'
    archive._members(parent, directories=ARMS)
    result = {}
    for arm in ARMS:
        archive._members(parent / arm, directories=[f'pair{k}' for k in range(8)])
        for pair in range(8):
            folder = parent / arm / f'pair{pair}'
            archive._members(folder, directories=days, files=HEADER_FILES)
            header = dict(id=613, arm=arm, pair=pair, origin=origin, sha256_lf=stamp)
            registration, _ = archive._receipt(folder / 'registration.json')
            index, checksum = archive._receipt(folder / 'index.json')
            receipt, review_hash = archive._receipt(folder / 'review.json')
            entries = index['entries']
            require(archive._same(registration,header) and archive._same(index,dict(header,entries=entries))
                    and [r['day'] for r in entries] == list(days)
                    and archive._same(receipt,dict(index=checksum,edition='B',passed=7))
                    and review_hash == summary['receipts'][arm+str(pair)], 'Exact #613 registration, index and B review')
            for day, entry in zip(days, entries, strict=True):
                path = folder / day
                archive._members(path, files=('audit.json','candidate.npz'))
                row, audit_hash = archive._receipt(path / 'audit.json')
                key = keys[day,pair]
                require(archive._same(entry,dict(day=day,passed=True,sha=audit_hash))
                        and row['passed'] is True and 'error' not in row and archive._hash(row['sha'])
                        and type(row['sign']) is int and type(row['layer']) is int
                        and (row['day'],row['sign'],row['layer'],row['source']) ==
                            (day,key['sign'],key['layer'],sources[arm][day,pair]), 'Signed #613 warm parent and verdict')
                _passed(row['checks'], pair, 74896)
                require(row['checks'][0]['limit'] == row['trace'][-1]['limit'], 'Original #613 convergence record')
                result[arm,pair,day] = (path / 'candidate.npz', row['sha'], row['layer'], _mean(row['delayed']))
    return result


def signed(base, root):
    """Return the uninstalled model, fixed ordered dates and a read-only tree loader."""
    base, root = map(archive._root, (base,root))
    spec = read(REG)
    require(spec['id'] == 641 and spec['source'] == [613,640] and d5.P['rule'] == RULE
            and tuple(d5.P['arms']) == ARMS and d5.P['targets'] == 7, 'Original #641 and #613 registration')
    t, _, origin = solver.prepare(base, RULE, 'B')
    old_receipts, old = archive._origin(base, RULE, fingerprints(solver.lag.FILES))
    require(old_receipts == origin, 'Same #571 B lineage as the prepared model')
    first = _legacy_keys(base, old, market.DATES, 0)
    cover = {day:key['cover'] for day,key in first.items()}
    days = d5.selected(cover, market.timing.private_flags(base.parent))
    require(len(days) == 7 and min(cover,key=cover.get) in days
            and sum(first[day]['layer']==2 for day in days)==1, 'Fixed #613 selection on the whole date screen')
    keys = {(day,0):first[day] for day in days}
    for pair in range(1,8):
        keys.update({(day,pair):key for day,key in _legacy_keys(base,old,days,pair).items()})
    for (day,_),key in keys.items():
        require(all(key[k]==first[day][k] for k in ('month','layer','cover','ratio','delta')),
                'Every pair starts at the same measured opening and history')
    parents = dict(identity=old, both=_both_sources(root,days,origin,old,fingerprints(solver.FILES)))
    summary, _ = archive._receipt(root / 'depth_review.json')
    require(summary['id'] == 613 and summary['sha256_lf'] == fingerprints(review.FILES)
            and set(summary['receipts']) == {arm+str(k) for arm in ARMS for k in range(8)}
            and set(summary['summary']) == set(ARMS)
            and all(r['attempts'] == r['passed'] == 56 and r['exceptions'] == 0 and
                    r['accepted_edges'] == 56*149792 for r in summary['summary'].values()),
            'Complete #613 signed depth reconciliation')
    eligible = _eligible(root,days,parents,keys,summary,origin,fingerprints(d5.FILES))
    h,_,title = solver.PLAN['arms']['both']
    require(title == 0, 'Matched full pickup and flexible-receipt arm')
    m = t.m
    pickup = h*m.e*(1.-m.late)
    openings = {}
    for (day,pair),key in keys.items():
        before = solver.screen.old.root(t,key['cover'],key['sign'],key['ratio'],key['delta'])
        both = before.copy()
        older_lot = (before[19]-(1.-m.late)*before[5])/m.late
        both[18] -= pickup*older_lot
        require(both[18]>=0., 'Same opening survives the original paid-lot adjustment')
        openings['identity',pair,day], openings['both',pair,day] = before,both

    def get(arm, k, day):
        address = (arm,k,day)
        require(arm in ARMS and type(k) is int and type(day) is str and address in eligible,
                'Only an eligible signed #613 panel entry can be loaded')
        path, sha, layer, mean = eligible[address]
        ident = archive._identity(archive._path(path,folder=False))
        x,v = d5.read_tree(path,sha)
        require(archive._identity(archive._path(path,folder=False)) == ident, 'Candidate changed during loading')
        np.testing.assert_allclose(x[0][0],openings[address],atol=1.e-11,rtol=0.)
        return x,v,layer,list(mean)

    return t,days,get
