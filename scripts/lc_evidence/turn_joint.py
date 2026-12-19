"""Solve the first three dates against frozen D. C controls are starting values only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
from time import monotonic

if __name__ == '__main__':
    for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[env] = '1'

import numpy as np

from model.dsge.state import next_state
from . import stress_joint as seed, turn_fit as trainer
from .record import check_hashes, digest, fingerprints, private_directory, read, require, write_json

FILES = list(dict.fromkeys([*seed.FILES, *trainer.FILES, Path(__file__).resolve()]))
path, t, d, GRID = seed.path, seed.t, seed.d, seed.GRID
ORDER = (0, 6, 1, 2, 3, 4, 5)
NAMES = tuple(d.name(None, ratio) for ratio in GRID)


def source(lab):
    """The public C ledger pins all seven local initial guesses, including h2."""
    folder = lab/'扩展重解/联立'
    ledger = folder/'index.json'
    summary = read(trainer.grid.joint.OUT)
    require(digest(ledger) == summary['tree_ledger'], 'Archived C trees')
    idx = read(ledger)
    check_hashes(idx, seed.FILES)
    require(idx['policy'] == summary['weights'] == trainer.PLAN['source'] == seed.PLAN['weights']
            and set(idx['files']) == set(NAMES) and len(set(NAMES)) == len(ORDER)
            and seed.PLAN['scaled'] == t.PLAN['target'], 'C identity and specification')
    return idx['files']


def design(lab):
    freeze = lab/'转向训练/freeze.json'
    stamp = read(freeze)
    check_hashes(stamp, trainer.FILES)
    require(stamp['plan'] == trainer.PLAN and stamp['weights'] == digest(freeze.with_name('weights.npy'))
            and stamp['weights'] != seed.PLAN['weights'], 'Frozen D identity')
    return dict(sha256_lf=fingerprints(FILES), policy=stamp['weights'], freeze=digest(freeze),
                seeds=source(lab), scaled=t.PLAN['target'])


def match(m, lab):
    # A caller handing reconstructed() a model with C coefficients must fail
    # before checking tolerances, even if the first three dates barely move.
    a = np.load(lab/'转向训练/weights.npy', allow_pickle=False)
    fit = trainer.fit
    require(m.variant == trainer.PLAN['variant'] and np.isfinite(a).all()
            and np.array_equal(m.weights, fit.w.unroll(a[:fit.COMMON]))
            and np.array_equal(m.extra, a[fit.COMMON:]) and m.branch_count == 16
            and np.all(m.prob == 1/16), 'In-memory D coefficients and law')


def init(base, lab, spec):
    global context
    m, stamp = trainer.load(base, lab)
    require(stamp['weights'] == spec['policy'] and design(lab) == spec, 'Worker identity')
    match(m, lab)
    context = m, lab, spec


def controls(row, arm, policy):
    require(row['target'] and row['arm'] == arm and row['draw'] is None
            and row['ratio'] == GRID[arm] and row['policy'] == policy, 'Joint arm or policy')
    last = row['trials'][-1]
    u, mask = np.asarray(last['controls']), np.asarray(last['start_active'])
    require(last['target'] and last['history'][-1]['size'] <= t.PLAN['target']
            and u.shape == (t.R, t.D) and np.isfinite(u).all() and mask.shape == (t.R,)
            and mask.dtype == bool and np.array_equal(mask, last['requested'])
            and not mask[1+t.B:].any(), 'Incomplete joint tree or inconsistent active set')
    return u, mask


def metadata(arm, spec):
    return dict(ratio=GRID[arm], draw=None, arm=arm, seed=spec['seeds'][NAMES[arm]],
                policy=spec['policy'], freeze=spec['freeze'])


def solve(arg):
    arm, out = arg
    tic = monotonic()
    m, lab, spec = context
    key = NAMES[arm]
    meta = metadata(arm, spec)
    p = lab/'扩展重解/联立'/key
    require(digest(p) == meta['seed'], 'C guess changed')
    u, mask = controls(read(p), arm, seed.PLAN['weights'])
    if (out/key).exists():
        ans = read(out/key)
        require(all(ans[k] == v for k, v in meta.items()), 'Different saved solution')
    else:
        try:
            with np.errstate(invalid='raise', over='raise', divide='raise'):
                r = t.regime(m, m.base[None], GRID[arm]*m.c0.q, mask, u)
            ans = dict(**meta, **r)
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError, ZeroDivisionError) as e:
            ans = dict(**meta, target=False, error=str(e))
        d.dump(out/key, ans)
    print(arm, round(monotonic()-tic, 1), ans['target'], ans.get('error'),
          [[a['size'] for a in tr['history']] for tr in ans.get('trials', [])], flush=True)
    return key, digest(out/key)


def run(base, lab, out, workers):
    require(out.resolve() == lab.resolve()/'转向重解/联立' and 1 <= workers <= len(ORDER),
            'Use the dedicated D tree directory and at most seven workers')
    spec = design(lab)
    if not (out/'design.json').is_file():
        private_directory(out)
        write_json(out/'design.json', spec)
    require(read(out/'design.json') == spec and not (out/'index.json').exists(), 'D restart')
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base, lab, spec)) as pool:
        results = dict(pool.map(solve, [(arm, out) for arm in ORDER]))
    require(design(lab) == spec and read(out/'design.json') == spec and set(results) == set(NAMES)
            and all(digest(out/k) == h for k, h in results.items()), 'D joint archive')
    write_json(out/'index.json', dict(**spec, files=results))


def reconstructed(m, lab):
    """Replay the D system and hand all 7 x 16 x 16 histories to the raw audit."""
    folder = lab/'转向重解/联立'
    spec = design(lab)
    match(m, lab)
    idx = read(folder/'index.json')
    require(read(folder/'design.json') == spec and all(idx[k] == v for k, v in spec.items())
            and set(idx['files']) == set(NAMES), 'D ledger')
    rules, initial = [], {}
    for arm, ratio in enumerate(GRID):
        key = NAMES[arm]
        rec = read(folder/key)
        require(digest(folder/key) == idx['files'][key]
                and all(rec[k] == v for k, v in metadata(arm, spec).items()), 'D solution')
        u, mask = controls(rec, arm, spec['policy'])
        last = rec['trials'][-1]
        fn = t.Tree(m, m.base[None], ratio*m.c0.q, mask)
        loss = t.peak(fn(u))
        update, _ = fn.update(u)
        require(loss <= t.PLAN['target'] and abs(loss-last['history'][-1]['size']) < 2e-12
                and np.array_equal(mask, update), 'D system replay')
        rules.append(dict(ratio=ratio, arm=arm, solution=idx['files'][key], scaled=loss,
                          initial=last['history'][0]['size'], steps=len(last['history'])-1,
                          jac=max(last['derivatives'], default=0.), regimes=len(rec['trials'])))
        layers, masks = t.layers(u), t.layers(mask)
        s0 = replace(m.unpack_state(m.base), inventory_prev=ratio*m.c0.q)
        c0 = path.check.choice(m, s0, (), layers, masks)
        for i, e in enumerate(m.eps):
            s1 = next_state(s0, c0, e, m.p)
            c1 = path.check.choice(m, s1, (i,), layers, masks)
            for j, g in enumerate(m.eps):
                s2 = next_state(s1, c1, g, m.p)
                c2 = path.check.choice(m, s2, (i, j), layers, masks)
                require(c2.inventory == 0., 'D handover regime')
                # h3 endogenous coordinates with pre-innovation z; the suffix
                # simulator, not this placeholder, realizes the h3 shock.
                x = m.pack_state(next_state(s2, c2, m.eps[0], m.p))
                x[:4] = s2.z
                levels = {k: [float(getattr(c, n)) for c in (c0, c1, c2)] for k, n in path.KEYS.items()}
                initial[f'{arm}_{16*i+j}'] = dict(pair=[i, j], arm=arm, state=x.tolist(), levels=levels)
    require(len(initial) == 7*16*16, 'D handover count')
    return rules, initial


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'lab', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--workers', type=int, default=7)
    run(**vars(cli.parse_args()))
