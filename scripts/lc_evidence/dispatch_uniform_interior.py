"""#645. Replay accepted originals under the uniform #422 worker leaf. No solve."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_terminal_run as previous
from .record import ROOT, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_uniform_20261228.json'
FILES = list(dict.fromkeys([*previous.FILES, REG, Path(__file__).resolve()]))
high, six = previous.high, previous.six
tp, guard = previous.tp, previous.guard


def _source(root, key, pair, head):
    require(head['id'] == 636 and head['arm'] == 'both' and head['pair'] == pair
            and key['sign'] == 2*pair+1 and head['sha256_lf'] == fingerprints(high.FILES),
            'Original high-cover opening and sign pair')
    path = Path('runs636')/f'pair{pair}' if pair else Path('runs627/both/rank0')
    folder = root/path
    require(folder.resolve() == root.resolve()/path, 'Original signed pair directory')
    receipt = digest(folder/'review.json')
    if pair:
        return folder, head, receipt

    # high.prepare authenticates rank zero and identifies the selected day.
    # Reconstruct the older #627 header including the signed #619 continuation.
    pos = read(folder/'registration.json')['position']
    require(type(pos) is int and pos in range(7) and head['reference'] == receipt,
            'Signed rank-zero incumbent')
    parent = root/'runs619'/'both'/f'position{pos}'
    origin = digest(parent/'review.json')
    roll = read(root/'roll_review.json')
    require(roll['sha256_lf'] == fingerprints(six.review.FILES)
            and roll['receipts'][f'long_both_{pos}'] == origin
            and read(parent/'review.json') == dict(edition='B', index=digest(parent/'index.json'),
                                                   stage='root_rejected'),
            'Signed initial #627 continuation')
    header = dict(id=627, arm='both', rank=0, position=pos, day=key['day'],
                  sha256_lf=fingerprints(six.FILES), reference=origin, before=head['five'],
                  layer=key['layer'])
    return folder, header, receipt


def _verdict(checks, pair, projected):
    passed = high.release.review.check_pair(checks, pair, six.EDGES)
    for c in checks:
        high.release.margins_check(c)
        expected = (not c['bad'] and not c['failed'] and c['limit'] <= guard.screen.ck.threshold('raw')
                    and not any(r['over'] or r['nonpositive'] for r in c['margins']))
        require(c['fraction'] == 1. and c['passed'] == expected, 'Original full-shock thresholds')
        if projected:
            require(type(c['worker_binding']) is int and 0 <= c['worker_binding'] <= 8**guard.H
                    and set(guard.leaf.WORKER_KEYS) <= c['maxima'].keys(),
                    'Terminal worker accounts on both signs')
    return passed


def _original(folder, header, pair):
    audit = six.signed(folder, header)
    require(audit['passed'] is True and _verdict(audit['checks'], pair, False),
            'Only accepted original candidates may be replayed without correction')
    trial = read(folder/'trial.json')
    six.trace(trial)
    kernel = read(folder/'kernel.json')
    counts, n = kernel['counts'], len(trial['trace'])-1
    require('sha' in trial and 'error' not in trial and kernel['workers'] == counts['workers'] in range(1, 9)
            and n <= counts['updates'] <= n+1
            and (not counts['updates'] or (counts['parity_blocks'] == 12 and counts['shared_bytes'] > 0))
            and audit['checks'][0]['limit'] == trial['trace'][-1]['limit'],
            'Original kernel, steps and signed norm')
    x, v = six.load(folder/'tree.npz', trial['sha'])
    return x, v, audit['after']


def run(base, root, pair):
    require(type(pair) is int and pair in range(8) and read(REG)['id'] == 645,
            'Registered high-cover pair')
    stamp = fingerprints(FILES)
    t, key, seed, head = high.prepare(base, root, pair, 'B')
    del seed
    folder, header, receipt = _source(root, key, pair, head)
    x, v, before = _original(folder, header, pair)
    np.testing.assert_array_equal(x[0], t.s[None])
    with six.d5.model.installed(t, 'both'), tp.terminal(t):
        checks = guard.verify(t, x, v, key)
        passed = _verdict(checks, pair, True)
        after = six.d5.snapshot(t, x, v, key) if passed else None
        require(not passed or after == before, 'Same tree, same target transition and shadow slack')
    require(fingerprints(FILES) == stamp and receipt == digest(folder/'review.json'),
            'Unchanged verifier and original receipt')
    result = dict(id=645, pair=pair, receipt=receipt, sha256_lf=stamp, checks=checks,
                  passed=passed, after=after)
    out = root/f'interior645_{pair}.json'
    require(out.resolve() == root.resolve()/out.name, 'Separate uniform replay')
    if not out.exists():
        write_json(out, result)
    require(read(out) == result, 'Exact repeat of the signed projection replay')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pair', type=int, choices=range(8), required=True)
    args = parser.parse_args()
    print('interior', args.pair, run(args.base, args.root, args.pair)['passed'], flush=True)
