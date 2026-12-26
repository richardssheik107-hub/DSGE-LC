"""Resume and check private #495 archives with same-volume staged installs."""
import argparse
import json
import math
import os
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

from . import delivery_closure_solve as sol
from .record import ROOT, read, require


TRIAL_ERRORS = (ValueError, ArithmeticError, RuntimeWarning, np.linalg.LinAlgError, AssertionError)
STAGING_ERRORS = TRIAL_ERRORS + (OSError, EOFError, KeyError, BadZipFile)


def confined(path, archive):
    require(path.is_relative_to(archive) and path != archive and path.resolve() == path,
            'Use unredirected paths within the private archive')
    return path


def receipt(file):
    """A truncated JSON file is an interruption. A parseable receipt must pass validation."""
    if not file.exists():
        return False
    require(file.is_file(), 'Expected a receipt file')
    try:
        read(file)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return False
    return True


def sync(file):
    with file.open('rb+') as f:
        os.fsync(f.fileno())


def move(source, target, archive):
    confined(source, archive)
    confined(target, archive)
    require(not target.exists(), 'Preserve the occupied archive path')
    source.rename(target)


def preserve(path, recovery, archive):
    saved = confined(recovery / 'interrupted' / uuid4().hex / path.name, archive)
    saved.parent.mkdir(parents=True)
    move(path, saved, archive)


def check_layers(x, v):
    require(len(x) == len(v) == sol.H + 1, 'Every root and continuation layer')
    counts = []
    for j, (states, choices) in enumerate(zip(x, v, strict=True)):
        n = 8 ** (j + 1)
        require(states.shape == (n, 27) and choices.shape == (n, 32)
                and states.dtype == choices.dtype == np.dtype('float64')
                and np.isfinite(states).all() and np.isfinite(choices).all(),
                f'Canonical finite state and control arrays, layer {j}')
        counts.append(2 * n)
    return counts


def check_outcome(note, counts):
    check = note['check']
    scan, margins = check['scan'], check['margins']
    require(scan['branches'] == 16 * sum(counts[:-1]) and len(margins) == len(counts),
            'All expanded dynamic successors and terminal layers')
    require(all(m['month'] == j and m['n'] == n
                for j, (m, n) in enumerate(zip(margins, counts, strict=True))),
            'Expanded state count per layer')
    require(all(math.isfinite(z) and z >= 0. for z in
                [scan['raw'], scan['scaled'], scan['initial'], check['limit'], check['metrics']['limit']])
            and math.isfinite(scan['minimum']), 'Finite audit measurements')
    dynamic = sol.s.d.accepted(scan, check['limit']) and all(
        m['nonpositive'] == 0 and m['over'] == 0 for m in margins)
    if 'prior' in check:
        require('issue' not in check, 'One predecessor outcome')
        price_plan = sol.good_prior(check['prior'])
    else:
        require(bool(check.get('issue')), 'Document the failed predecessor check')
        price_plan = False
    passed = dynamic and price_plan and check['metrics']['limit'] <= sol.EPS
    if passed:
        cause = 'accepted'
    elif not dynamic:
        cause = 'future_condition'
    elif not price_plan:
        cause = 'prior_condition'
    else:
        cause = 'verification_failed'
    require(check['dynamic'] is dynamic and check['price_plan'] is price_plan
            and check['passed'] is passed and note['passed'] is passed and note['cause'] == cause
            and 'error' not in note, 'Outcome and failure cause follow the verified gates')


def validate_trial(t, folder, month, item, initial, stamp):
    note, x, v = sol.frozen(t, folder, month, item, initial, stamp, verify=False)
    if x is None:
        cause = 'missing_pair' if initial is None else 'solver_failed'
        require(note['cause'] == cause and 'check' not in note
                and (initial is None or bool(note.get('error'))),
                'Documented failure without a solution witness')
        return
    counts = check_layers(x, v)
    with np.load(folder / 'solution.npz', allow_pickle=False) as data:
        expected = {f'{name}{j}' for name in ('x', 'v') for j in range(sol.H + 1)}
        require(len(data.files) == len(expected) and set(data.files) == expected,
                'Exactly the registered solution layers')
    if 'check' in note:
        check_outcome(note, counts)
    else:
        require(note['cause'] == 'verification_failed' and bool(note.get('error')),
                'Documented verification exception')
        # The frozen reader cannot rescan a saved witness without a check.
        # Reproduce the original exception or leave the discrepancy for inspection.
        try:
            with np.errstate(all='raise', under='ignore'):
                sol.rescan(t, x, v, item['amount'])
        except TRIAL_ERRORS as exc:
            require(type(exc).__name__ == note['error'] and str(exc)[:250] == note['info'],
                    'Same original verification exception')
        else:
            raise ValueError('Saved verification exception could not be reproduced')


def install(staged, target, recovery, archive):
    """Flush the checked files, then install by same-volume directory rename."""
    for name in ('audit.json', 'solution.npz'):
        file = confined(staged / name, archive)
        if file.is_file():
            sync(file)
    if target.exists():
        require(target.is_dir() and not receipt(target / 'audit.json'),
                'A completed month already occupies the destination')
        preserve(target, recovery, archive)
    target.parent.mkdir(parents=True, exist_ok=True)
    move(staged, target, archive)


def recover_month(t, month, item, initial, stamp, design, recovery, archive, check_only):
    target = confined(design / month, archive)
    if receipt(confined(target / 'audit.json', archive)):
        validate_trial(t, target, month, item, initial, stamp)
        return False
    require(not check_only, 'A month has no complete receipt')
    stages = confined(recovery / 'staged' / month, archive)
    stages.mkdir(parents=True, exist_ok=True)
    for candidate in sorted(stages.iterdir()):
        if not candidate.is_dir() or not receipt(confined(candidate / 'audit.json', archive)):
            continue
        try:
            validate_trial(t, candidate, month, item, initial, stamp)
        except STAGING_ERRORS as exc:
            print('Preserved unusable staging attempt', month, candidate.name, type(exc).__name__,
                  flush=True)
            continue
        staged = candidate
        break
    else:
        staged = confined(stages / uuid4().hex, archive)
        sol.one(t, staged, month, item, initial, stamp)
        validate_trial(t, staged, month, item, initial, stamp)
    install(staged, target, recovery, archive)
    return True


def run(study, base, archive, ix, mode, check_only=False):
    require(ix in sol.b.P['timings'] and mode in sol.b.P['positions'], 'Registered rule')
    archive = archive.resolve()
    require(not archive.is_relative_to(ROOT), 'Use the authorized private archive')
    design = confined(sol.b.group(archive, ix, mode, sol.H), archive)
    recovery = confined(design.with_name(design.name + '.recovery'), archive)
    index = confined(design / 'index.json', archive)
    sealed = receipt(index)
    t, info, source, indices, stamp = sol.inputs(study, base, 'A', ix, mode)
    installed = 0
    for month, item in sorted(info.items()):
        initial = sol.seed(t, source, month, item, indices)
        installed += int(recover_month(t, month, item, initial, stamp,
                                       design, recovery, archive, check_only or sealed))
        del initial
    action = 'read' if receipt(index) else 'resume'
    if action == 'resume':
        require(not check_only, 'Use recovery to publish the missing index')
        if index.exists():
            preserve(index, recovery, archive)
    for _ in sol.stream(study, base, archive, 'A', ix, mode, action):
        pass
    if action == 'resume':
        sync(index)
    return dict(months=len(info), installed=installed, index_action=action)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='Recover one inactive private #495 design.')
    for name in ('study', 'base', 'archive'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--ix', type=int, choices=sol.b.P['timings'], required=True)
    cli.add_argument('--mode', choices=sol.b.P['positions'], required=True)
    cli.add_argument('--check-only', action='store_true', help='Require all receipts and the sealed index.')
    result = run(**vars(cli.parse_args()))
    print('Recovered', result['installed'], 'of', result['months'],
          'months. Index check:', result['index_action'], flush=True)
