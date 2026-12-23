"""Independent level audit for three contingent dates and a frozen G6 continuation.

Controls are shared across slack collateral draws, never the underlying states,
balance sheets, transition checks or ledger residuals. No solver is called.
"""
from pathlib import Path

import numpy as np

from . import contingent_audit as ca, contingent_read as cr
from .record import require

c, fa = cr.c, ca.fa
FILES = list(dict.fromkeys([*cr.FILES, *ca.FILES, Path(__file__).resolve()]))
CASES = ['base_known', 'both_known', 'hard25']
PROBE = [0, 15, 240, 255, 3840, 3855, 4080, 4095]
COUNTS = dict(t0=1, t1=16, t2=256, t3=4096, probes=len(PROBE), t4=16*len(PROBE))
DYNAMIC = ['t0', 't1', 't2', 'probes']
FIELDS = ['spot', 'q', 'forward', 'inv', 'physical', 'c', 'j', 'planned', 'toll',
          'q_sc', 'q_mica', 'q_salt', 'a_sc', 'a_mica', 'a_salt', 'active', 'capacity',
          'earmarked', 'client', 'hurry', 'window', 'window_used', 'rush_gap',
          'temporary_sc', 'temporary_mica', 'temporary_salt', 'standby_cost',
          'basis', 'position_I', 'position_D']
LIMIT, CASH = cr.PLAN['solve']['limits']
PLAN = dict(cases=CASES, dates=COUNTS, probe=PROBE, fields=FIELDS, dynamic=DYNAMIC,
            limits=[LIMIT, CASH], event={'base_known':[-1,0.,0.], 'both_known':[1,.15,.20],
                                         'hard25':[0,.25,0.]},
            scope='Full t0-t2 dynamics; all t3 G6 static checks. Only eight t3 dynamic '
                  'probes and all their t4 ledgers. Uniform primitive branches; no repairs.')


def groups(depth):
    """Convert a full base-16 path to the matching base-8 decision path."""
    require(depth in (0, 1, 2, 3), 'Audited depth')
    labels = np.zeros(1, dtype=int)
    for _ in range(depth):
        labels = (labels[:, None]*8+np.arange(16)[None, :]//2).ravel()
    return labels


def event(m, case, t):
    require(case in CASES and t in (0, 1, 2), 'Dated treatment')
    when, loss, slot = PLAN['event'][case]
    if t != when:
        return np.zeros(3), 0.
    return np.array([0., loss, 0.]), slot*m.c0.q


def check_pairing(m, x, v, case):
    fa.check_model(m)
    require(case in CASES and m.storage and x.shape == (1, 27) and v.shape == (73, 26)
            and np.isrealobj(v) and np.isrealobj(x)
            and np.isfinite(v).all() and np.isfinite(x).all(), 'Tree inputs')
    require(np.array_equal(m.eps[::2, :3], m.eps[1::2, :3]) and
            np.all(m.eps[::2, 3] != m.eps[1::2, 3]), 'Only collateral differs in a pair')


def branch(m, state, v, case, t):
    label = groups(t)
    offset = (0, 1, 9)[t]
    # On known regimes the same controls are applied to every member of a
    # pair. Validate the noncollateral coordinates at *each* level.
    first = np.unique(label, return_index=True)[1]
    mask = np.arange(m.ns) != 3
    require(np.array_equal(state[:, mask], state[first[label]][:, mask]),
            'State disagreement beyond collateral')
    b = v[offset+label]
    a = m.positive_anchor*(1.+b[:, :24])
    head = m.base[m.hslice]+b[:, 24:]
    h = np.column_stack([head, -head.sum(1)])
    loss, slot = event(m, case, t)
    z = c.recover(m, state, a, h, loss, slot)
    require(np.all(z['availability'] == m.usable*(1.-loss)) and
            np.all(z['window'] == slot), 'Event implementation')
    return z


def levels(m, state, z):
    n = len(state)
    early = z['client']+z['earmarked']
    shortage = m.share*(z['delivered']-early)-m.p.inventory_survival*state[:, 18]
    window = z.get('window', np.zeros(n))
    temp = z.get('temporary', np.zeros((n, 3)))
    values = dict(z, basis=z['forward']-z['spot'], window=window,
                  window_used=np.minimum(np.maximum(shortage, 0.), window),
                  rush_gap=shortage-window, standby_cost=z.get('standby_cost', np.zeros(n)),
                  position_I=z['h'][:, 0], position_D=z['h'][:, 1])
    for j, k in enumerate(fa.ROUTES):
        values['temporary_'+k] = temp[:, j]
    out = {k: values[k] for k in FIELDS}
    require(all(a.shape == (n,) and np.isfinite(a).all() for a in out.values()), 'Decision shape')
    return out


def accepted(peak, slack, settlement):
    return bool(peak <= LIMIT and slack > 0. and settlement <= CASH)


def static(book, z):
    out = []
    for i in range(len(book['floor'])):
        r = {k:float(v[i]) for k,v in book['errors'].items()}
        out.append(dict(raw=r, binding=max(r, key=lambda k: abs(r[k])),
                        peak=float(book['peak'][i]), floor=float(book['floor'][i]),
                        settlement=float(abs(z['settlement_error'][i]))))
    return out


def collect(name, reports, values):
    """For a dynamic group, slack and settlement include the immediate successors."""
    n = COUNTS[name]
    ids = PROBE if name == 'probes' else list(range(n))
    require(len(reports) == n and all(len(x) == n for x in values.values()), 'Full coverage')
    for i,r in zip(ids, reports, strict=True):
        r['index'] = i
        if name == 't4':
            r['parent'] = PROBE[i//16]
            r['sign'] = i%16
        require(r['peak'] == max(map(abs, r['raw'].values())) ==
                abs(r['raw'][r['binding']]), 'Unscaled maximum')
        r['passed'] = accepted(r['peak'], r['floor'], r['settlement'])
    top = max(reports, key=lambda r:r['peak'])
    low = min(reports, key=lambda r:r['floor'])
    cash = max(reports, key=lambda r:r['settlement'])
    mean = {k:float(np.mean(x)) for k,x in values.items()}
    if name in DYNAMIC:
        for k in ['forecast', 'premium']:
            mean[k] = float(np.mean([r[k] for r in reports]))
    result = dict(n=n, peak=top['peak'], binding=top['binding'], critical=top['index'],
                  signed=top['raw'][top['binding']], slack=low['floor'], slack_at=low['index'],
                  settlement=cash['settlement'], settlement_at=cash['index'],
                  passed=all(r['passed'] for r in reports), failed=sum(not r['passed'] for r in reports),
                  mean=mean, on_rush=int((values['hurry']>0.).sum()),
                  on_shift=int((values['temporary_mica']>0.).sum()))
    if name in DYNAMIC:
        result['cross'] = max(r['raw']['reduced_crosscheck'] for r in reports)
    return result


def validate(summary):
    require(summary['case'] in CASES, 'Unknown event')
    for name,n in COUNTS.items():
        a = summary[name]
        ids = PROBE if name == 'probes' else range(n)
        mean = a['mean']
        expected = FIELDS+(['forecast','premium'] if name in DYNAMIC else [])
        require(a['n'] == n and set(mean) == set(expected) and
                np.isfinite(list(mean.values())).all() and
                np.isfinite([a[k] for k in ('peak','slack','settlement','signed')]).all()
                and a['binding'] and abs(a['signed']) == a['peak'] and a['settlement'] >= 0.
                and all(a[k] in ids for k in ('critical','slack_at','settlement_at'))
                and all(0 <= a[k] <= n for k in ('on_rush','on_shift','failed'))
                and (a['failed']==0) == a['passed'] == accepted(a['peak'],a['slack'],a['settlement']),
                'Node statistics '+name)
        require(abs(mean['basis']-mean['forward']+mean['spot']) <= 1.e-11, 'Basis sign')
        if name in DYNAMIC:
            require(0. <= a['cross'] <= a['peak'] and
                    abs(mean['premium']-mean['forecast']+mean['forward']) <= 1.e-11,
                    'Dynamic checks')
        if name != 't1' or summary['case'] != 'both_known':
            require(mean['window']==mean['window_used']==0., 'Window at wrong date')
        else:
            require(mean['window']>0. and 0.<=mean['window_used']<=mean['window'], 'Window size')
        if name in ('t3','t4','probes'):
            require(a['on_shift']==0 and mean['standby_cost']==0., 'Unchanged G6 continuation')
    for name,nxt in [('t0','t1'),('t1','t2'),('t2','t3'),('probes','t4')]:
        require(abs(summary[name]['mean']['forecast']-summary[nxt]['mean']['spot']) <= 1.e-11,
                'Conditional means do not match the full successor tree')
    blocks = [summary[k] for k in COUNTS]
    top = max(COUNTS, key=lambda k:summary[k]['peak'])
    require(summary['peak']==summary[top]['peak'] and summary['peak_group']==top
            and summary['binding']==summary[top]['binding'] and summary['critical']==summary[top]['critical']
            and summary['slack']==min(r['slack'] for r in blocks)
            and summary['settlement']==max(r['settlement'] for r in blocks)
            and summary['passed']==all(r['passed'] for r in blocks), 'No silent failures')
    return summary


def audit(m, f, x, v, case):
    """Return a portable summary and a private, JSON-ready per-node audit."""
    x, v = np.asarray(x), np.asarray(v)
    check_pairing(m, x, v, case)
    states, controls, nexts = [x], [], []
    for t in range(3):
        z = branch(m, states[t], v, case, t)
        controls.append(z)
        nexts.append(m.successors(states[t], z))
        states.append(nexts[t].reshape(-1,m.ns))
    terminal = cr.repeat_controls(m, f, states[3], groups(3))
    controls.append(terminal)
    part = {k:x[PROBE] for k,x in terminal.items()}
    nxt = m.successors(states[3][PROBE], part)
    states.append(nxt.reshape(-1,m.ns))
    labels = np.repeat(np.arange(8*len(PROBE)), 2)
    after = cr.repeat_controls(m,f,nxt,labels)
    controls.append(after)
    ledgers = [fa.detail(m,states[t],controls[t]) for t in (3,4)]
    raw = {'t'+str(t):ca.audit(m,states[t],controls[t],nexts[t],controls[t+1]) for t in range(3)}
    raw['t3'] = static(ledgers[0],terminal)
    raw['probes'] = list(fa.branches(m,states[3][PROBE],part,nxt,after,
                                    fa.detail(m,states[3][PROBE],part),ledgers[1]))
    raw['t4'] = static(ledgers[1],after)
    values = {'t'+str(t):levels(m,state,z) for t,(state,z) in
              enumerate(zip(states,controls,strict=True))}
    values['probes'] = {k:z[PROBE] for k,z in values['t3'].items()}
    result = {name:collect(name,raw[name],values[name]) for name in COUNTS}
    top = max(COUNTS,key=lambda k:result[k]['peak'])
    summary = dict(case=case, peak_group=top, peak=result[top]['peak'], binding=result[top]['binding'],
                   critical=result[top]['critical'], slack=min(a['slack'] for a in result.values()),
                   settlement=max(a['settlement'] for a in result.values()),
                   passed=all(a['passed'] for a in result.values()), **result)
    private = dict(case=case, raw=raw, states={'t'+str(t):s.tolist() for t,s in enumerate(states)},
                   decisions={name:{k:v.tolist() for k,v in table.items()} for name,table in values.items()
                              if name!='probes'})
    return validate(summary), private
