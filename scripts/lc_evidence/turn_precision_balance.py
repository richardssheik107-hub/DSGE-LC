"""Post hoc support breakdown. Distances are in the frozen 13 coordinates, never policy weights."""
import argparse
from ast import literal_eval
from pathlib import Path

import numpy as np

from . import turn_precision as main
from .record import digest, fingerprints, finish, private_directory, read, require, rows

FILES = [*main.FILES, main.OUT, Path(__file__).resolve()]


def nearest(nodes, z):
    """Brute force over all rows without changing the solution or the distance metric."""
    require(nodes.shape[1] == 13 and np.shape(z) == (13,), 'Coordinate system')
    squares = (nodes-z)**2
    real = squares[:, :10].sum(1)
    assets = squares[:, 10:].sum(1)
    full = real+assets
    i, j, k = [int(np.argmin(r)) for r in (real, assets, full)]
    gap = full[k]-real[i]-assets[j]
    require(gap >= -1e-14 and full[k] > 0, 'Nonzero distance, independent minima')
    return dict(full=float(np.sqrt(full[k])), real=float(np.sqrt(real[i])), assets=float(np.sqrt(assets[j])),
        joint_index=k, real_index=i, assets_index=j, asset_share=float(assets[k]/full[k]),
        unmatched=float(gap/full[k]), components=(squares[k]/full[k]).tolist())


def run(base, root, lab, source, out):
    sig = fingerprints(FILES)
    r = main.validate(read(main.OUT))
    require(read(source/'audit.json') == r and main.sm.COORDS[-3:] == ('bond_W', 'settled_I', 'settled_D')
            and digest(root/'统一冻结/freeze.json') == r['plan']['input']['B_freeze'], 'Checked inputs')
    support = rows(source/'support.csv', r['local_sha256']['support.csv'])
    points = [p for p in support if p['grid'] == 'union' and p['child'] == '-1']
    ref = main.grid.grid(base, root, lab, read(root/'统一冻结/freeze.json')).reshape(-1, 13)
    result = []
    for p, saved in zip(points, r['support'][12:], strict=True):
        z = np.array(literal_eval(p['coordinates']))
        item = nearest(ref, z)
        a, h, k = int(p['arm']), int(p['h']), int(p['nearest'])
        require((a, h) == (saved['arm'], saved['h']) and item['joint_index'] == k
                and abs(item['full']-saved['distance']) < 1e-12, 'Nearest match')
        if saved['gap'] is not None:
            w = np.array(literal_eval(p['normal']))
            top = np.max(ref@w)
            require(abs(top-float(p['support'])) < 1e-12 and
                    abs(z@w-top-saved['gap']) < 1e-12, 'Direct plane')
        result.append(dict(arm=a, h=h, **item))
    require(len(result) == 12 and fingerprints(FILES) == sig, 'All C endpoint dates')
    info = dict(sha256_lf=sig, rows=12, nodes=len(ref), coordinates=main.sm.COORDS,
                formula='Post hoc nearest distances. Real = columns 0..9, assets = 10..12. '
                        'Unmatched is the joint squared distance minus the two free minima, '
                        'divided by the joint squared distance. Not a causal share.')
    return finish(private_directory(out), info, {'nearest.csv': result})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'root', 'lab', 'source', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    print(run(**vars(cli.parse_args()))['local_sha256'])
