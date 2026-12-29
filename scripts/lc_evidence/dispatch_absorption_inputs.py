"""#726. Stream signed #607 and fixed #705 two-date flow panels to private storage."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_linked_release as linked, dispatch_round_inputs as rounding
from .record import ROOT, require, read, fingerprints, private_directory, write_json, digest


REG = ROOT/'references/lc_evidence_dispatch_absorption_20261229.json'
FILES = list(dict.fromkeys([*linked.FILES, linked.PUBLIC, *rounding.FILES, REG, Path(__file__).resolve()]))
DAYS = linked.seq.DAYS
ARMS = ('D', 'fixed')
FIELDS = (*linked.balance.FIELDS, 'unassigned', 'toll')


def inputs(base, root):
    """Validate the entire signed roster, including two right-censored first dates."""
    choice = linked.choice
    records = choice.review(base, root, 705)
    require(choice.summarize(records) == linked.parent(linked.fixed, 705), 'Signed fixed tree archive')
    solve = choice.solve
    stream = solve.inputs.stream(base, root, 'B', 0, 1)
    for day in DAYS:
        panel = {k: [] for k in ARMS}
        for k in range(8):
            d, index, j, t, (x, v), seal, _, _ = next(stream)
            folder, h, item = records[day, k]
            require((d, index) == (day, k) and h['original'] == seal and item['passed'],
                    'Same D start and registered path')
            with solve.model.installed(t, 'both'):
                require(t.m.loss == .99, 'Original survival rate')
                panel['D'].append(linked.seq.rows.extract(t, x, v, j))
                X, V = solve.archive.load(folder, item['sha'], j)
                linked.rows.same(X[j][:, 27]-t.m.c0.flexible, X[0]-x[0])
                panel['fixed'].append(linked.rows.extract(t, X, V, j))
        yield day, {a: {f: np.concatenate([z[f] for z in panel[a]]) for f in FIELDS} for a in ARMS}
    require(next(stream, None) is None, 'Complete D archive')


def stamp():
    return linked.choice.signature(FILES)


def extract(base, root, folder):
    require(not folder.resolve().is_relative_to(ROOT), 'Private study folder outside the repository')
    folder = private_directory(folder)
    signature = stamp()
    levels = rounding.levels(base.parent, 'A', DAYS)
    require(levels == rounding.levels(base.parent, 'B', DAYS), 'Both signed survey copies')
    manifest = {}
    for day, panel in inputs(base, root):
        arrays = {arm+'_'+k: v for arm, z in panel.items() for k, v in z.items()}
        path = folder/(day+'.npz')
        with path.open('xb') as fh:
            np.savez(fh, levels=np.asarray(levels[day]), **arrays)
        manifest[day] = digest(path)
        print('Checked openings', 8*len(manifest), flush=True)
    require(stamp() == signature, 'Stable source')
    write_json(folder/'manifest.json', dict(source=signature, sha=manifest))


def load(folder):
    record = read(folder/'manifest.json')
    require(record['source'] == stamp() and tuple(record['sha']) == DAYS, 'Signed extract source and dates')
    for day in DAYS:
        path = folder/(day+'.npz')
        require(digest(path) == record['sha'][day], 'Intact flow extract')
        with np.load(path, allow_pickle=False) as data:
            yield day, data['levels'], {a: {k: data[a+'_'+k] for k in FIELDS} for a in ARMS}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('base', 'private', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    extract(args.base, args.private, args.out)
