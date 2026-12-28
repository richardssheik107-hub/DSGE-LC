"""#689–690. Signed schedule, selected schedule and target-date market rows."""
from itertools import product
from pathlib import Path

import numpy as np

from . import dispatch_titles_rows as titles
from .record import ROOT, require


REG = ROOT/'references/lc_evidence_dispatch_contingent_20261228.json'
FILES = [*titles.FILES, REG, Path(__file__).resolve()]
MARKET = ('spot', 'output', 'stock', 'basis')
FIELDS = (*MARKET, 'prev_q', 'plan', 'menu', 'selected', 'q', 'sc', 'mica', 'salt',
          'gate', 'picked', 'flex', 'physical', 'prev_physical', 'free', 'orders',
          'prev_orders', 'forecast', 'batch', 'unassigned')
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
same = titles._same


def _node(problem, x, v):
    z = problem.allocation(x, v)
    n = len(x)
    zero = np.zeros(n)
    titles._ledger(problem.m, x, z, zero, zero, None)
    for name in ('defer', 'backlog'):
        if name in z:
            same(titles._real(z[name], (n,)))
    producer = titles._real(z['consumption'], (n, 4))[:, 1]
    require(producer.min() > 0. and z['unassigned'].min() >= -1.e-8 and
            all(titles._real(z[k], (n,)).min() > 0. for k in
                ('planned', 'spot', 'forward', 'q_sc', 'q_mica', 'q_salt')),
            'Positive plans, producer consumption, prices and process quantities')
    if v.shape[1] == 33:
        menu = titles._real(z['menu'], (n,))
        same(menu-v[:, 32]*problem.m.qref)
        require((z['planned'] > abs(menu)).all(), 'Both posted schedules must be positive')
    elif 'menu' in z:
        same(titles._real(z['menu'], (n,)))
    return z


def _edge(problem, x, z, child, control, selected, contingent):
    """Test both collateral signs, retaining one address per physical successor."""
    m = problem.m
    n = len(x)
    full = titles._real(m.successors(x, z), (n, 16, 27)).copy()
    same(full[:, :, 17]-z['planned'][:, None])
    full[:, :, 17] = selected
    same(full[:, 1::2].reshape(-1, 27)-child)
    f = _node(problem, full.reshape(-1, 27), np.repeat(control, 2, axis=0))
    saved = _node(problem, child, control)
    for key in ('q', 'q_sc', 'q_mica', 'q_salt', 'gate_out', 'picked', 'ds', 'plant_stock',
                'inv', 'c', 'planned', 'batch_new', 'unassigned', 'spot', 'forward', 'consumption'):
        same(f[key][::2]-f[key][1::2], f[key][1::2]-saved[key])
    c = f['consumption'][:, 1].reshape(n, 16)
    sdf = m.p.beta*(z['consumption'][:, 1, None]/c)**m.p.gamma[1]
    require(np.isfinite(sdf).all() and sdf.min() > 0., 'Positive producer discount factors')
    errors = sdf*(selected-f['q'].reshape(n, 16))
    # A pooled zero can conceal two opposite conditional errors.
    groups = (m.eps[:, problem.axis] < 0., m.eps[:, problem.axis] > 0.) if contingent else (slice(None),)
    for group in groups:
        raw = errors[:, group].mean(1)
        require(np.max(abs(raw)) <= 1.e-8 and np.max(abs(raw/m.qref)) <= 1.e-8,
                'Raw and scaled conditional schedule FOC')
    return saved


def extract(problem, X, V):
    """Return native levels except for the four #667 market log measures.

    The signed menu is the positive-sign schedule minus its midpoint, even
    on negative-sign addresses. Only selected is the realized inherited plan.
    """
    m, j = problem.m, problem.j
    require(m is problem.inner.m and type(j) is int and j in (1, 2)
            and problem.arm in ('demand', 'material') and problem.axis == int(problem.arm == 'material')
            and len(X) == len(V) == 5 and m.qref > 0. and m.title_excluded == 0.
            and m.late == m.e == .25 and m.tau == .5 and m.pickup_r == .09375 and 0. < m.loss <= 1.
            and np.array_equal(m.eps, SIGNS) and np.array_equal(m.prob, np.full(16, 1./16))
            and np.array_equal(problem.inner.prob, np.full(8, .125)), 'Registered BOTH contingent tree')
    for i, (s, u) in enumerate(zip(X, V, strict=True)):
        titles._real(s, (8**i, 27))
        titles._real(u, (8**i, 32+int(i == j-1)))
    if hasattr(problem, 'start'):
        require(np.array_equal(X[0], problem.start), 'Unchanged contingent opening')
    if j == 2:
        root = _node(problem, X[0], V[0])
        same(m.successors(X[0], root)[:, 1::2].reshape(-1, 27)-X[1])
    parent = _node(problem, X[j-1], V[j-1])
    schedule = parent['planned'][:, None]+parent['menu'][:, None]*m.eps[None, :, problem.axis]
    z = _edge(problem, X[j-1], parent, X[j], V[j], schedule, True)
    _edge(problem, X[j], z, X[j+1], V[j+1], z['planned'][:, None], False)

    def prev(k):
        return np.repeat(parent[k], 8)

    same(X[j][:, 4]-prev('q'), X[j][:, 5]-prev('c'), X[j][:, 18]-prev('inv'),
         X[j][:, 19]-prev('due_next'), z['gate_out']+z['plant_stock']-z['q']-m.loss*prev('plant_stock'))
    growth = [np.log(z[k]/prev(k)) for k in ('spot', 'q', 'plant_stock')]
    values = (*growth, np.log(z['forward']/z['spot']), prev('q'), prev('planned'), prev('menu'),
              X[j][:, 17], z['q'], z['q_sc'], z['q_mica'], z['q_salt'], z['gate_out'], z['picked'],
              z['ds'], z['plant_stock'], prev('plant_stock'), z['inv'], z['c'], prev('c'),
              z['planned'], z['batch_new'], z['unassigned'])
    return {k: titles._real(y, (8**j,)).copy() for k, y in zip(FIELDS, values, strict=True)}
