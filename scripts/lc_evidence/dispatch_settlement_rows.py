"""#710. One conditional settlement distribution per first-month address."""
from pathlib import Path

import numpy as np

from . import dispatch_sequence_rows as sequence, dispatch_settlement_risk as risk
from .record import require


FILES = list(dict.fromkeys([*sequence.FILES, *risk.FILES, Path(__file__).resolve()]))
FIELDS = ('P', 'F', 'mean', 'variance', 'premium', 'growth', 'spread', 'logbasis',
          'outlook', 'premium_log', 'inventory', 'free_change', 'gate', 'orders')
ALL = (*FIELDS, *risk.FIELDS)
same, real = sequence.same, sequence.real


def _successors(owner, x, z, child, v):
    """Expand the actual first-month state to all signs after any menu selection."""
    m, n = owner.m, len(x)
    states = real(m.successors(x, z), (n, 16, 27))
    gap = states[:, 1::2]-states[:, ::2]
    same(gap[:, :, :3], gap[:, :, 4:], gap[:, :, 3]-2.*m.p.shock_scales[3],
         states[:, 1::2].reshape(-1, 27)-child, states[:, :, 17]-z['planned'][:, None])
    require((gap[:, :, 3] > 0.).all(), 'Distinct native collateral signs')
    # Reuse each retained policy at both collateral signs, keeping the
    # corresponding states distinct. Neither policy nor state is re-solved.
    full = owner.allocation(states.reshape(-1, 27), np.repeat(v, 2, axis=0))
    saved = owner.allocation(child, v)
    require(full.keys() == saved.keys(), 'Same allocation columns on both kernels')
    for k, a in full.items():
        real(a, (16*n, *a.shape[1:]))
        real(saved[k], (8*n, *a.shape[1:]))
        same(a[1::2]-saved[k])
        if k != 'collateral':
            same(a[::2]-a[1::2])
    return full, saved


def extract(t, X, V, j, problem=None):
    """Keep the first month in original order and average only its own successors.

    Price moments use equal physical probabilities. The log outlook uses
    the arithmetic price mean. Stock growth is for the entire plant, while
    the free-inventory change, dispatch and orders use this arm's parent Q.
    """
    paths = sequence.extract(t, X, V, j, problem)
    n = 8**j
    owner = t if problem is None else problem
    z = owner.allocation(X[j], V[j])
    full, saved = _successors(owner, X[j], z, X[j+1], V[j+1])
    P, F = z['spot'], z['forward']
    future = full['spot'].reshape(n, 16)
    prices = saved['spot'].reshape(n, 8)
    mean = prices.mean(axis=1)
    variance = np.mean((prices-mean[:, None])**2, axis=1)
    same(mean-future.mean(axis=1), variance-future.var(axis=1),
         np.log(prices.ravel()/np.repeat(P, 8))-paths['spot'][:, 1])
    prev_q, prev_free = X[j][:, 4], X[j][:, 18]
    inventory = paths['stock'][::8, 0]
    result = dict(P=P, F=F, mean=mean, variance=variance, premium=mean-F, growth=mean-P,
                  spread=F-P, logbasis=np.log(F/P), outlook=np.log(mean/P),
                  premium_log=np.log(mean/F), inventory=inventory,
                  free_change=(z['inv']-prev_free)/prev_q, gate=z['gate_out']/prev_q,
                  orders=z['c']/prev_q)
    same(result['growth']-result['premium']-result['spread'],
         result['outlook']-result['logbasis']-result['premium_log'],
         result['logbasis']-paths['basis'][::8, 0])
    additions = risk.risk(t, z, full)
    require(set(additions) == set(risk.FIELDS) and not result.keys() & additions.keys(),
            'Complete separate pricing accounts')
    result.update(additions)
    output = {k: real(result[k], (n,)).copy() for k in ALL}
    same(output['expected']-mean, output['gap']-result['premium'])
    return output
