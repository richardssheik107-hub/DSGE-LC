"""Spatial checks at the active projection coordinates on the realized C suffixes."""
import numpy as np
from scipy.spatial import cKDTree

from .record import check_hashes, digest, read, require
from .turn_precision_path import PLAN, sm, tail


def grid(base, root, lab, info):
    data = [sm.development(base, root, info)]
    directory = lab/'扩展配点'
    index = directory/'index.json'
    d = read(index)
    require(digest(index) == PLAN['input']['C_training'] and len(d['files']) == 32, 'Grid identity')
    check_hashes(d, tail.joint.new.trainer.grid.FILES)
    for name, sig in d['files'].items():
        require(digest(directory/name) == sig, 'Grid block')
        with np.load(directory/name, allow_pickle=False) as z:
            rows = z['arr_3']
            require(np.all(rows[:, :, -1] == 1.), 'Projection constant')
            data.append(rows[:, :, :-1])
    x = np.vstack(data)
    require(x.shape == (19000, 9, 13) and np.isfinite(x).all(), 'C development support')
    return x


def geometry(nodes, coordinates):
    points = np.stack(list(coordinates.values()))
    require(points.shape == (12, 17, 13), 'Own C positions only')
    summary, rows = [], []
    guard = PLAN['support_guard']
    for key, ref in [('fit', nodes[:, 0, :]), ('union', nodes.reshape(-1, 13))]:
        distances, nearest = cKDTree(ref).query(points, workers=1)
        lo, hi = ref.min(0), ref.max(0)
        for (a, h), z, d, j in zip(coordinates, points, distances, nearest, strict=True):
            w = sm.separator(ref, z[0])
            witness = None
            if w is not None:
                top = np.max(ref@w)
                witness = z@w-top
                require(abs(np.linalg.norm(w)-1) < 1e-12 and witness[0] > guard, 'Unit separator')
            axis = np.maximum(lo-z, z-hi).max(1)
            for child, p in enumerate(z):
                rows.append(dict(grid=key, arm=a, h=h, child=child-1, coordinates=p.tolist(),
                    distance=d[child], nearest=int(j[child]), axis_gap=axis[child],
                    gap=witness[child] if w is not None else None,
                    support=top if w is not None else None, normal=w.tolist() if w is not None else None))
            summary.append(dict(grid=key, nodes=len(ref), arm=a, h=h, distance=d[0],
                near_child=float(min(d[1:])), far_child=float(max(d[1:])),
                axis=bool(axis[0] > guard), gap=witness[0] if w is not None else None,
                children=int(np.sum(witness[1:] > guard)) if w is not None else 0))
    return summary, rows
