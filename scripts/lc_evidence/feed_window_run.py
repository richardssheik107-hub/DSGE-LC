"""Independent, preregistered-size replay of the four G6 rules for the small-window comparison."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import feed_transfer as tr, feed_windows as fw
from . import feed_audit as audit, feed_outcomes as fo
from .record import digest, fingerprints, finish, private_directory, require

PLAN = dict(seed=202612237481, batches=4, size=64, months=69, front=53,
            probes=[0,34,53,64,68], probe_paths=[0,64,128,192],
            pairing="One common draw, no antithetic copies. Never count models as independent paths.")
FILES = [*tr.FILES, *fw.FILES, Path(__file__).resolve()]


def tape():
    return np.random.default_rng(PLAN['seed']).integers(16, size=(PLAN['batches'], PLAN['size'], PLAN['months']))


def run(root, key, out):
    private_directory(out)
    ref = fw.inputs()[key][0]
    with tr.settings() if key in tr.KEYS else nullcontext():
        m, f, meta = tr.pr.load_rule(key, root/'原料投影政策', root/'原料随机')
    require(meta['policy'] == ref['policy'] and meta['correction'] == ref['frozen'], 'Signature')
    data = dict(sha256_lf=fingerprints(FILES), plan=PLAN, key=key, policy=ref['policy'],
                correction=ref['frozen'], checks=[])
    grid = []
    paths = tape().reshape(-1,69)
    state = np.tile(m.base,(len(paths),1))
    state[:,:4] += m.eps[paths[:,0]]*np.array(m.p.shock_scales)
    for t in range(69):
        z = f(state)
        detail = audit.detail(m,state,z)
        if t in PLAN['probes']:
            reports = list(audit.audit(m, state[PLAN['probe_paths']], f))
            data['checks'].append(dict(t=t, rows=reports))
            print(key,t,max(v['peak'] for v in reports),flush=True)
        for i,v in enumerate(paths[:,t]):
            grid.append(dict(path=i, t=t, sign=int(v), floor=float(detail['floor'][i]),
                             ledger=float(detail['peak'][i]), **{k:float(z[k][i]) for k in fo.pc.KEYS}))
        if t < 68:
            state = m.successors(state,z)[np.arange(len(paths)),paths[:,t+1]]
    require(digest(root/'原料投影政策'/key/'rule.npz') == ref['frozen'] and
            digest(root/'原料随机'/key/'order6.npz') == ref['policy'], 'Frozen')
    return finish(out, data, {'rows.csv':grid})


if __name__ == '__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--root', type=Path, required=True)
    cmd.add_argument('--key', choices=fw.inputs(), required=True)
    cmd.add_argument('--out', type=Path, required=True)
    x = cmd.parse_args()
    run(x.root, x.key, x.out)
