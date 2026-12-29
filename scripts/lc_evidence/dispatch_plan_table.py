"""#766. Outer bounds for simultaneous hits and common own-production slots."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from . import dispatch_pair_support as pair
from .record import ROOT, VERIFY, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_plan_table_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*pair.FILES, pair.PUBLIC, REG, Path(__file__).resolve()]))
data = pair.data
canonical = pair.one.canonical
DAYS, PAIRS = data.CALENDAR, pair.DAYS
EVENTS = ('2025-03', '2026-03')
BREAKS = ('2024-11', '2025-02')
GAPS = ('plan', 'joint', 'calendar_plan', 'calendar_joint')
MASKS = (np.arange(256)[:, None] >> np.arange(8)) & 1
EPS = 1.e-10


def signature():
    spec = read(REG)
    require(spec['id'] == 766 and tuple(spec['events']) == EVENTS and
            tuple(spec['expansions']) == BREAKS and spec['tolerance'] == EPS and
            len(PAIRS) == 20 and len(DAYS) == 22 and set(DAYS)-set(PAIRS) == {'2025-03', '2026-06'},
            'Complete target months, consecutive starts and events')
    return canonical(fingerprints(FILES))


def count_bound(w, lower, upper, box, continuation=None):
    """Relax different sides to favorable printed endpoints. Never a sufficiency test."""
    pl, hl, ql = box[0]
    ph, hh, qh = box[1]
    require(w.shape == lower.shape == upper.shape and w.shape[-1] == 8 and
            (w > 0).all() and (lower >= 0).all() and (lower <= upper+EPS).all() and
            box.shape == (2, 3) and (box[0] > 0).all() and (box[0] <= box[1]).all(),
            'Eight weighted children and one positive box for p, h, q')
    data.close(w.sum(-1), np.ones(w.shape[:-1]))
    mass = w @ MASKS.T
    lo = mass*ql + pl*((w*lower) @ (1-MASKS).T)
    hi = mass*qh + ph*((w*upper) @ (1-MASKS).T)
    score = MASKS.sum(1)
    if continuation is not None:
        require(continuation.shape == w.shape and continuation.dtype.kind in 'iu' and
                (continuation >= 0).all() and (continuation <= 8).all(), 'Eight conditional ceilings')
        score = continuation @ MASKS.T
    return np.where((lo <= hh+EPS) & (hi >= hl-EPS), score, 0).max(-1)


def slots(w, toll, active, box, days_ratio):
    """Lower bounds on extra reserved own output units. Negative gaps are retained."""
    require(active.shape == (*w.shape, 3) and toll.shape == w.shape and days_ratio > 0 and
            (active >= -EPS).all() and (toll >= -EPS).all() and (w < 1).all(), 'Three own routes')
    ph, _, qh = box[1]
    _, hl, ql = box[0]
    mean = (w*toll).sum(-1, keepdims=True)
    baseline = active.max(-2).sum(-1, keepdims=True)
    plan = np.broadcast_to(hl/ph-mean, w.shape)
    # If hl-w*qh < 0, this last bound is redundant for nonnegative slots.
    rest = ((hl-w*qh)/ph-mean+w*toll)/(1.-w)
    joint = np.maximum.reduce([plan, ql/ph-toll, rest])
    gaps = np.stack([need-scale*baseline for scale in (1., days_ratio) for need in (plan, joint)])
    return baseline[..., 0], gaps


def ratio(start, target):
    prior_days = (date.fromisoformat(start+'-01')-timedelta(days=1)).day
    return monthrange(*map(int, target.split('-')))[1]/prior_days


def stage(r, box, start, target, continuation=None):
    hi = r['toll']+r['installed'].sum(-1)
    n = count_bound(r['w'], r['batch'], hi, box, continuation)
    base, gap = slots(r['w'], r['toll'], r['slots'], box, ratio(start, target))
    return n, base, gap


def record(result, second=None):
    n, base, gap = result
    row = dict(count=n.tolist(), reserved=base.tolist(), gap=gap.tolist())
    if second is not None:
        row['second'] = record(second)
        gap = np.maximum(gap[..., None], second[2])
    row['minimum'] = dict(zip(GAPS, gap.reshape(4, -1).min(1).tolist(), strict=True))
    return row


def missing(study, edition):
    """Read signed solutions only. The #758 manifest omits two non-starts by design."""
    archive = data.prior.archive
    stream = archive.generate(study/'交付与存量_20261226', study/'交付与货权_20261227',
                              'i1_near', edition, 0, 1)
    extra = {}
    for day in DAYS:
        parts = []
        for i in range(8):
            d, k, j, t, (x, v), seal = next(stream)
            require((d, k, j, seal['arm']) == (day, i, 2 if day == '2026-03' else 1, 'both'),
                    'Ordered original D addresses')
            if d not in PAIRS:
                with archive.market.model.installed(t, 'both'):
                    den = t.allocation(x[j-1], v[j-1])['q']
                    piece = {s:data.stage(t, x, v, j, off, den) for off,s in enumerate(data.STAGES)}
                    parts.append(data.validate(piece, 1))
        if parts:
            extra[day] = data.validate({s:{k:np.concatenate([r[s][k] for r in parts])
                                            for k in data.FIELDS} for s in data.STAGES}, 8)
            print('Read missing single opening', day, flush=True)
    require(next(stream, None) is None and set(extra) == set(DAYS)-set(PAIRS), 'Complete archive')
    return extra


def inputs(lab, study, edition):
    public = read(pair.PUBLIC)
    pair.verify(public)
    masks = read(lab/'pair759'/f'masks{edition}.json')
    require(public == read(lab/'pair759'/f'summary{edition}.json') and
            public['private_sha'] == canonical(masks) and tuple(masks) == PAIRS, 'Signed #759 masks')
    a = pair.one.get_panel(lab, edition)
    ledger = list(pair.one.stock.src.load(lab/'absorption726'))
    levels = [v for _,v,_ in ledger]
    panels = dict(data.load(lab, edition))
    require(tuple(panels) == PAIRS and tuple(d for d,_,_ in ledger) == DAYS, 'Signed #758 and #726')
    panels.update(missing(study, edition))
    observed = {}
    for d, _, arms in ledger:
        panel = panels[d]
        data.link726(panel, arms['D'])
        data.link755(panel['first'], a, d)
        raw = a['observed'][a['day'] == d]
        require((raw == raw[0]).all(), 'Same survey across initial states')
        observed[d] = np.stack([raw[0,:3]+k*raw[0,3:] for k in (-1,1)])
    seen = set()
    boxes = {}
    for d in PAIRS:
        nxt = DAYS[DAYS.index(d)+1]
        z = np.asarray(masks[d])
        require(z.dtype.kind == 'b' and z.shape == (4, len(panels[d]['first']['w']), 8, 8)
                and z[pair.CASES.index('installed_free')].all() and pair.detail(z) == public['rows'][d],
                'Full #759 installed/free individual-address baseline')
        bounds = np.stack(pair.observations(a, levels, d))
        p = levels[DAYS.index(d)][0]
        data.close(bounds[:,[0,6,1]], observed[d]/p)
        data.close(bounds[:,[1,7,4]], observed[nxt]/p)
        boxes[d] = (bounds[:,[0,6,1]], bounds[:,[0,7,4]])
        seen.update((d, nxt))
    require(seen == set(DAYS), 'All 22 surveys validated through #759')
    return panels, boxes, {d:b/b[:,0].mean() for d,b in observed.items()}


def calculate(panels, boxes, single):
    rows = dict(single={}, double={})
    for d in DAYS:
        first = panels[d]['first']
        rows['single'][d] = record(stage(first, single[d], d, d))
        if d in PAIRS:
            nxt = DAYS[DAYS.index(d)+1]
            a, b = boxes[d]
            data.close(a, single[d])
            second = stage(panels[d]['second'], b, d, nxt)
            both = stage(first, a, d, d, second[0])
            require((both[0] <= 8*np.array(rows['single'][d]['count'])).all(),
                    'Joint hit count bounded by first siblings')
            rows['double'][d] = record(both, second)
    return rows

def summarize(rows, days):
    return dict(counts={d:sum(rows[d]['count']) for d in days},
                excluded={k:[d for d in days if rows[d]['minimum'][k] > EPS] for k in GAPS},
                march={d:rows[d]['minimum'] for d in days if d in
                       (EVENTS if days == DAYS else ('2025-02', '2026-02', '2026-03'))})


def totals(block, days):
    n = 8 if days == DAYS else 64
    size = {d:n*(64 if d == '2026-03' else 8) for d in days}
    counts = block['counts']
    require(tuple(counts) == days and all(type(v) is int and 0 <= v <= size[d] for d,v in counts.items()),
            'Number of simultaneous addresses')
    return dict(addresses=sum(size.values()), ceiling=sum(counts.values()),
                equal_window=sum(counts[d]/size[d] for d in days)/len(days))


def verify(body):
    pair.verify(read(pair.PUBLIC))
    require(set(body) == {'id','source','private_sha','single','double'} and body['id'] == 766 and
            body['source'] == signature() and len(body['private_sha']) == 64 and
            set(body['private_sha']) <= set('0123456789abcdef'), 'Source and private signature')
    for name, days in (('single', DAYS), ('double', PAIRS)):
        block = body[name]
        require(set(block) == {'counts','excluded','march','totals'} and
                block['totals'] == totals(block, days) and tuple(block['excluded']) == GAPS and
                tuple(block['march']) == (EVENTS if name == 'single' else ('2025-02','2026-02','2026-03')),
                'Exact calendar and registered event detail')
        fail = block['excluded']
        for k in GAPS:
            require([d for d in days if d in fail[k]] == fail[k], 'Ordered exclusions')
        for a,b in zip(GAPS[::2], GAPS[1::2], strict=True):
            require(set(fail[a]) <= set(fail[b]), 'Joint test includes plan')
        for d, z in block['march'].items():
            require(tuple(z) == GAPS and all(np.isfinite(v) and (v > EPS) == (d in fail[k])
                                            for k,v in z.items()) and
                    z['plan'] <= z['joint']+EPS and z['calendar_plan'] <= z['calendar_joint']+EPS,
                    'Signed event gaps and exclusions')
    first, both = body['single'], body['double']
    require(all(both['counts'][d] <= 8*first['counts'][d] for d in PAIRS) and
            all(set(first['excluded'][k]).intersection(PAIRS) <= set(both['excluded'][k])
                for k in GAPS), 'First-stage necessary restrictions')
    return canonical(body)


def run(lab, study, edition, publish):
    code = signature()
    folder = (lab/'table766').resolve()
    require(folder == lab.resolve()/'table766' and not folder.is_relative_to(ROOT), 'Private directory')
    rows = calculate(*inputs(lab, study, edition))
    body = dict(id=766, source=code, private_sha=canonical(rows))
    for name, days in (('single', DAYS), ('double', PAIRS)):
        result = summarize(rows[name], days)
        body[name] = dict(result, totals=totals(result, days))
        print(name, body[name], flush=True)
    seal = verify(body)
    for name, obj in (('addresses', rows), ('summary', body)):
        path = folder/f'{name}{edition}.json'
        if edition == 'B':
            require(obj == read(folder/f'{name}A.json'), 'Same A/B table at every address')
        if not path.exists():
            write_json(path, obj)
        require(read(path) == obj, 'Immutable private results')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC, body)
    if PUBLIC.exists():
        require(body == read(PUBLIC), 'Exact published summary')
    print(seal)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study', type=Path)
    cli.add_argument('--lab', type=Path)
    cli.add_argument('--edition', choices=('A','B'))
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    require(bool(args.study) == bool(args.lab) == bool(args.edition) and
            (not args.publish or args.edition == 'B'), 'Complete archive or portable validation')
    if args.lab:
        run(**vars(args))
    else:
        print('Aggregate verification only', verify(read(PUBLIC)))
