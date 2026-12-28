"""#715 supplementary check of net positions at the target, conditional on sealed #714."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_exposure_release as run, dispatch_exposure_guard as guard
from .record import read, digest, require


def count(root):
    report = read(run.PUBLIC)
    run.verify(report)
    require(report['summary']['passed'] == 176, 'All matched trees required')
    for k in range(8):
        require(guard.preflight(root, k) == 0, 'No errors in the signed roster')
    items = run.review(root)
    require(run.summarize(items) == report['summary'], 'Complete #714 replay receipts')
    result = {'old': [], 'new': []}
    for (date, k), (p, header, record) in items.items():
        src = header['original']
        original = root/'runs607'/'both'/'i1_near'/f'lane{k%4}'/date/f'pair{k}'
        require(digest(original/'audit.json') == src['audit'] and src['step'] in ('direct','retry'),
                'Original signed D step')
        for name, path, sha in [('old', original/(src['step']+'.npz'), src['tree']),
                                ('new', p/'final.npz', record['sha'])]:
            j = src['layer']
            require(digest(path) == sha, 'Same policy as the market comparison')
            with np.load(path, allow_pickle=False) as data:
                v = data['v'+str(j)]
            require(v.shape == (8**j,32) and np.isfinite(v).all(), 'Original address layout')
            # dispatch_accounts.controls checks npositive == 24 and the zero-sum identity.
            pair = v[:,24:26]
            h = np.column_stack((pair, -pair.sum(1)))
            cap = header['limits'][name]
            result[name].append(np.max(abs(h-[-cap, cap, 0.]), axis=1))
    for name, blocks in result.items():
        err = np.concatenate(blocks)
        require(len(err) == 1856, 'Every target address')
        print(name, len(err), 'I short, D long, F zero', int((err<=1.e-8).sum()),
              'worst absolute discrepancy', float(err.max()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--private', type=Path, required=True)
    count(parser.parse_args().private)
