"""#688. Keep the #685 plan contrasts at each original #684 address."""
from pathlib import Path

import numpy as np

from . import dispatch_forward_release as forward
from .record import require


FILES = [*forward.FILES, forward.PUBLIC, Path(__file__).resolve()]
titles, advance = forward.titles, forward.advance


def _month(blocks, sealed, market):
    """Compare to the signed inherited plan and output before pooling any rows."""
    n = len(market)
    require(n in (64, 512) and market.shape == (n, 4)
            and sealed.shape == (n, len(forward.intent.NAMES))
            and np.isfinite(market).all() and np.isfinite(sealed).all(),
            'Complete original market and plan panels')
    keys = ('prev_q', 'q', 'current_plan', 'next_plan', 'delay')
    require(len(blocks) == 8 and all(b[k].shape == (n//8,) for b in blocks for k in keys),
            'Eight opening letters with the same number of target addresses')
    d = {k: np.concatenate([b[k] for b in blocks]) for k in keys}
    require(all(np.isfinite(v).all() for v in d.values())
            and all((d[k] > 0.).all() for k in keys[:-1]), 'Finite plans and positive output')
    # H_t and Q_t refer to this opening's own parent. H_{t+1} comes from
    # the current policy, never the inherited plan of the next restart.
    y = forward.plans(d)
    forward.same(np.log(d['current_plan']/d['prev_q']), sealed[:, 4])
    forward.same(y[:, 0], sealed[:, 5:8].sum(1))
    forward.same((d['delay'] > 1.e-8).astype(float), sealed[:, -1])
    forward.same(np.log(d['q']/d['prev_q']), market[:, 1])
    forward.same(y[:, 1], y[:, 0]+y[:, 2])
    return y


def gather(base, root):
    """Per arm and target date return [execution, revision, next_vs_output].

    Opening pair is the most significant base-eight digit. The final
    innovation varies fastest, including in the delayed three-letter month.
    """
    sealed = forward.intent.load(root)
    market, _ = titles.inputs(root)
    announced = advance.complete(advance.release, root)
    revoked = advance.complete(titles.revoke.release, root)
    surprise = titles.joint.release.review(root)
    stream = advance.release.stream(base, root, announced)
    result = {arm: [] for arm in titles.ARMS}
    for i, day in enumerate(titles.DAYS):
        rows = []
        for k in range(8):
            item = next(stream, None)
            require(item is not None and item[:2] == (day, k), 'Original #685 opening order')
            _, _, j, t, x, v, prob, tree = item
            require(j in (1, 2) and all(len(market[a][i]) == 8**(j+1) for a in titles.ARMS),
                    'Original #684 target depth')
            path, _, tag, _ = surprise[day, k]
            dest, _, seal, _ = revoked[day, k]
            s = titles.joint.solve.load(path, tag['sha'], 4-j)
            r = titles.revoke.release.solve.load(dest, seal['sha'], j)
            rows.append(forward.orders.extract(t, x, v, j, prob, *tree, *s, *r))
        for arm in titles.ARMS:
            result[arm].append(_month([row[arm] for row in rows], sealed[arm][i], market[arm][i]))
    require(next(stream, None) is None, 'No additional target or opening')
    return result
