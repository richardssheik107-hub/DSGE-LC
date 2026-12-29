"""Read the sealed #796 address universe and same-point #801 witnesses, without solving."""
from pathlib import Path

import numpy as np

from . import (dispatch_commit_inputs as inputs, dispatch_commit_profiler as profile,
               dispatch_commit_resources as resources, dispatch_commit_stability as stability,
               dispatch_forecast_inputs as forecast)
from .record import ROOT, digest, read, require

FILES = list(dict.fromkeys([*stability.FILES, stability.PUBLIC, *profile.FILES, profile.p.market.PUBLIC,
                            *inputs.FILES, *resources.FILES, *forecast.FILES, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_witness.py']))
TOL = 1.e-8


def _address(key):
    day, *numbers = key.split('_')
    require(day in inputs.DAYS and len(numbers) == 3, 'Original two-month window')
    i, s, t = map(int, numbers)
    require(0 <= i < (64 if day == '2026-03' else 8) and 0 <= s < 8 and 0 <= t < 8
            and key == f'{day}_{i}_{s}_{t}', 'Canonical parent, realization and successor')
    return day, i, s, t


def _accepted(key, group, archive, used):
    """A and B candidate labels differ from the two postcheck editions."""
    require(bool(group) and set(group) <= {'A', 'B'}, 'Original candidate labels')
    labels, points = [], []
    for label, row in sorted(group.items()):
        checks = row['archives']
        if row['solver']['status'] != 0:
            require(not checks, 'No evaluations without a displacement')
            continue
        name = key+'_'+label
        require(name in archive and name not in used and set(checks) == {'A', 'B'},
                'One archived vector and both independent postchecks')
        used.add(name)
        y = archive[name]
        require(y.shape == (34,) and y.dtype == np.float64 and np.isfinite(y).all() and y[-1] == 1.,
                'A homogeneous #801 point')
        if all(checks[ed]['inside'] is True for ed in 'AB'):
            points.append(y.copy())
            labels.append(label)
    return tuple(labels), points


def _records(lab):
    """Authenticate all eight lanes once. No refit and no new tangent calculation."""
    public = read(stability.PUBLIC)
    stability.verify(public)
    _, roster = profile.inputs(lab)
    addresses = {_address(key): ((), []) for key in roster}
    require(len(addresses) == len(roster) == 3803, 'Every final linear survivor')
    folder = lab/stability.run.FOLDER
    files = [folder/f'check{i}.json' for i in range(8)]
    require(stability.old.canonical({p.name: digest(p) for p in files}) == public['archive'],
            'Signed #801 lane index')
    enrolled = set()
    source = stability.run.signature()
    for lane, path in enumerate(files):
        ledger = read(path)
        points = path.with_suffix('.npz')
        require(ledger['id'] == 801 and ledger['source'] == source and ledger['lane'] == lane
                and digest(points) == ledger['proof'], 'Signed #801 input and vectors')
        with np.load(points, allow_pickle=False) as archive:
            used = set()
            for key, group in ledger['records'].items():
                addr = _address(key)
                require(addr in addresses and addr not in enrolled and addr[1] % 8 == lane,
                        'One candidate group per enrolled #796 address')
                enrolled.add(addr)
                addresses[addr] = _accepted(key, group, archive, used)
            require(len(archive.files) == len(used) and set(archive.files) == used, 'No orphaned point')
    for day, counts in public['windows'].items():
        groups = [addresses[k][0] for k in enrolled if k[0] == day]
        for label, count in [('enrolled', len(groups)), ('inside', sum(map(bool, groups))),
                             ('both_inside', groups.count(('A', 'B')))]:
            require(count == counts[stability.KEYS.index(label)], 'Paired window count '+label)
    require(sum(bool(y) for _, y in addresses.values()) == 2160, 'Unique same-point witnesses')
    return addresses


def _weights(probability, kernel, producer, buyer):
    """Normalize probability times SDF separately for producer, downstream and investor."""
    require(probability.shape == producer.shape == buyer.shape == (8,) and kernel.shape == (8, 4)
            and (probability > 0).all() and abs(probability.sum()-1.) <= 1.e-10,
            'All eight physical successors')
    mass = probability[:, None]*kernel[:, 1:]
    require(np.isfinite(mass).all() and (mass > 0).all()
            and np.max(np.abs(mass[:, 0]-producer)) < 1.e-12
            and np.max(np.abs(mass[:, 1]-buyer)) < 1.e-12, 'Same #789 and #793 pricing mass')
    return (mass/mass.sum(0)).T


def _align(day, z, r, first):
    """Check the full parent and first-child order against #733, including delayed March."""
    lag = 1+int(day == '2026-03')
    for key in inputs.ADDRESS:
        require(np.array_equal(z[key], r[key]), 'Common #789 and #793 address')
    for key in ('P1', 'P2', 'F1', 'F2', 'Q1', 'Q2'):
        require(np.allclose(z[key], r[key], atol=1.e-10, rtol=0.), 'Same physical input '+key)
    n = 8**lag
    require(z['P'].shape == (n,) and first.shape == (n*8, 4)
            and (z['lag'] == lag).all() and (r['layer2'] == lag+1).all()
            and not r['terminal2'].any(), 'Dynamic first and second decisions')
    changes = [np.log(z[k+'1']/z[k][:, None]) for k in ('P', 'Q', 'stock')]
    actual = np.stack([*changes, np.log(z['F1']/z['P1'])], axis=2).reshape(-1, 4)
    require(np.allclose(first, actual, rtol=0., atol=1.e-10), 'First D address order and stock definition')


def price_gap(mass, y):
    """Keep #801's reduction order at the original absolute cutoff."""
    a, b, f = (mass.T@y[24:32])/mass.sum(0)
    return max(a-y[23], y[23]-b, abs(f-y[23]))


def load(lab, edition):
    """Return {(month, parent_index, first_child, second_child): row}.

    Original D variables are unscaled levels. p2 selects child t, p2_all
    and F2 include all eight successors of s. truth has two [p,q,i,b] rows.
    w, wI and wD are normalized financial, producer and downstream weights.
    mass contains their unnormalized columns in the original I, D, F order.
    ys contains the 34-vectors in candidate-label order (editions), including
    both points when both survived. An empty list does not certify rejection.
    """
    lab = Path(lab).resolve()
    require(edition in ('A', 'B') and lab.is_dir() and not lab.is_relative_to(ROOT),
            'Authorized private inputs and edition')
    groups = _records(lab)
    panel = forecast.load(lab.parent.parent, edition)
    require(tuple(panel['dates']) == tuple(inputs.pairs.CALENDAR), 'Unchanged original targets')
    result = {}
    for (day, z), (other, r) in zip(inputs.load(lab, edition), resources.load(lab, edition), strict=True):
        j = inputs.pairs.CALENDAR.index(day)
        require(day == other and j+1 < len(inputs.pairs.CALENDAR)
                and np.datetime64(day, 'M')+np.timedelta64(1, 'M') ==
                np.datetime64(inputs.pairs.CALENDAR[j+1], 'M'), 'Natural adjacent dates only')
        _align(day, z, r, panel['branches'][j])
        truth = panel['actual'][j:j+2]
        require(truth.shape == (2, 4) and np.isfinite(truth).all(), 'Paired actual market coordinates')
        for addr, (labels, ys) in groups.items():
            d, i, s, t = addr
            if d != day:
                continue
            prob = z['prob1'][i, s]
            wi, wd, w = _weights(r['prob2'][i, s], r['M2'][i, s],
                                 prob*z['M_I1'][i, s], prob*z['M_D1'][i, s])
            p2 = z['P2'][i, s]
            mass = r['prob2'][i, s, :, None]*r['M2'][i, s, :, 1:]
            require(abs(w@p2-z['F1'][i, s]) <= TOL, 'Original interior financial price')
            for y in ys:
                require(np.min(y[22:32]) > 0 and price_gap(mass, y) <= TOL,
                        'Same-point #801 price inequalities')
            result[addr] = dict(p0=float(z['P'][i]), q0=float(z['Q'][i]), stock0=float(z['stock'][i]),
                                p1=float(z['P1'][i, s]), q1=float(z['Q1'][i, s]),
                                stock1=float(z['stock1'][i, s]), F1=float(z['F1'][i, s]),
                                F2=z['F2'][i, s].copy(), p2=float(p2[t]), p2_all=p2.copy(),
                                truth=truth.copy(), w=w.copy(), wI=wi.copy(), wD=wd.copy(), mass=mass,
                                ys=ys, editions=labels, **{k: int(z[k][i]) for k in inputs.ADDRESS})
    require(result.keys() == groups.keys(), 'No missing or promoted address')
    return result
