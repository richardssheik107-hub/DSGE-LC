"""Locate the largest two dynamic-layer gaps on the saved #719 trial."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_obstruction_release as obs, dispatch_feasible_release as trial
from .record import read, require, digest


def replay(base, root):
    p = root/'step719'
    a = read(p/'trial.json')
    r = read(trial.PUBLIC)
    trial.verify(r)
    require(a['result'] == r and r['decreased'] and digest(p/'controls.npz') == a['sha']
            and read(p/'review.json')['trial'] == digest(p/'trial.json'), 'Reviewed projected candidate')
    t, start, _, _ = obs.init.source(base, root, 4, 'B')
    with obs.init.six.d5.model.installed(t, 'both'), obs.init.tp.terminal(t), np.errstate(all='raise', under='ignore'):
        t.s = start.copy()
        with np.load(p/'controls.npz', allow_pickle=False) as f:
            v = [f['arr_'+str(j)] for j in range(7)]
        x, v = t.init(6, v)
        for j in (4, 5):
            d = obs.stats(obs.block(t, x, v, j, r['attempts'][-1]))
            print(j, d['excess'], d['finance'], sorted(enumerate(d['scaled']), key=lambda p: -p[1])[:6])


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--private', type=Path, required=True)
    args = cli.parse_args()
    replay(args.base, args.private)
