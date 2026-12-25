"""#414. Replay rolling roots without solving. Diagnose each discrepancy on all 16 signs."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import live_roll as base, live_credit as credit
from .record import (ROOT, VERIFY, read, require, private_directory, digest,
                     fingerprints, write_csv, write_json)

DOC = ROOT/'references/lc_evidence_live_roll_gap_20261225.json'
P, OUT = read(DOC), VERIFY/DOC.name
FILES = list(dict.fromkeys([*credit.FILES, DOC, Path(__file__).resolve()]))
T = base.op.T
PEAK = base.check.peak
REQUEST = [f'{s}:{i}' for s in (411, 413) for i in range(4)]
LABELS = ('index wage clearing output starts order W I D F quote D_I F_I mature '
          'build1 build2 ramp1 ramp2 schedule storage invoice activate_sc activate_mica '
          'activate_salt feed_sc feed_mica own_sc own_mica own_salt toll_sc toll_mica toll_salt').split()


def labels(mode):
    names = LABELS.copy()
    if mode == 'near':
        names[10:13] = ['shadow_quote', 'position_I', 'position_D']
    return names


def stamp(*a):
    return hashlib.sha256(b''.join(v.astype('<f8').tobytes() for v in a)).hexdigest()


def split(a, b, u, v):
    """Exact symmetric two-factor decomposition of mean(b*v-a*u)."""
    return float(np.mean((v-u)*(a+b)*.5)), float(np.mean((b-a)*(u+v)*.5))


def terms(t, z, f):
    """Independent signed future contributions to parent equations, prior to any projection."""
    m, p = t.m, t.m.p
    s = p.beta*(z['consumption']/f['consumption'])**np.array(p.gamma)
    w, i, d, g = s.T
    pay = f['spot']-z['forward']
    one = np.ones(16)
    a = p.inventory_survival
    terms = {}
    def add(k, name, discount, value):
        terms[k, name] = (discount, value)
    add(3, 'next_output', i, p.adjustment_q*(f['q']-z['q']))
    add(4, 'completion', i, -f['shadow'][:, 2])
    add(5, 'delivery_right', d, -m.late*f['shadow_due'])
    add(5, 'order_adjust', d, -p.adjustment_c*(f['c']-z['c']))
    for k, b in enumerate((w, i, d, g), 6):
        add(k, 'discount', b, -one)
    add(10, 'I_payoff', i, pay)
    for k, b in enumerate((d, g), 11):
        add(k, 'value_spread', b/b.mean()-i/i.mean(), pay)
    for k, j in enumerate([0, 3, 1, 4, 0], 13):
        add(k, 'capital', i, -f['shadow'][:, j]*(1-p.depreciation if k in (13, 16, 17) else 1.))
    add(18, 'next_output', i, z['planned']-f['q'])
    add(19, 'sale', i, -a*f['spot'])
    add(19, 'rush', i, -a*(1-m.share)*f['U'])
    add(19, 'adjust', i, -m.factor*m.c0.spot/m.c0.q*(f['inv']-z['inv']))
    add(20, 'marginal_sales', d, -p.alpha_c*f['pb']*f['yb']/f['due'])
    add(20, 'price', d, (1-m.e)*f['spot'])
    add(20, 'processing', d, (1-m.e)*m.tau*f['charge'])
    for k, key in enumerate(('sc', 'mica', 'salt'), 21):
        add(k, 'activation', i, -f['change_'+key])
    for k in range(2):
        add(24+k, 'raw_pressure', i, -f['raw_rho'][:, k])
    return terms


def measure(t, x, z, states, action, src):
    """Reconstruct submitted rows and underlying shadow values on the unfurled 16-way law."""
    m = t.m
    require(states.shape == (8, m.ns) and action.shape == (8, t.nu), 'Complete sibling set')
    check = credit.check if src == 413 else base.check
    err, room = check.parent(t, x, z, states, action, False)
    failed = sorted(k for k, v in err.items() if not v <= check.threshold(k))
    require(min(room.values()) > 0., 'Nonpositive margin on accepted branch')
    y = base.check.stock.old.transition(m, x, z, False).reshape(16, m.ns)
    np.testing.assert_allclose(y[1::2], states, atol=1e-11, rtol=0.)
    f = t.allocation(y, np.repeat(action, 2, axis=0))
    values, wedge, weights = base.check.risk.pricing(m.p, z, f)
    gap, _ = base.check.carry(t, x, z, y, f, wedge, weights)
    dual, amount = base.check.stock.kkt(z['inv'], gap, m.qref, m.pref)
    eta, debt, norm, _ = credit.check.debt(m, z, f)
    if t.mode == 'near':
        prices, _ = base.check.risk.intervals(z['h'], values, z['forward'], t.volume, t.unit)
    cap = np.minimum(z['space']/(m.c0.q*np.r_[m.other, m.ded*m.mix]), z['mult']/m.c0.spot)
    full = {k: v[None] for k, v in f.items()}
    folded = {k: v[1::2] for k, v in f.items()}
    eq = {}
    for flag, name in enumerate(('raw', 'scaled')):
        a = m.conditions(x, z, full, bool(flag), m.prob).reshape(1, 26)
        if not flag:
            eq['underlying'] = np.r_[a[0], cap[0]]
        a[:, 19] = dual if flag else amount
        if src == 413:
            a[:, 8] = norm if flag else debt
        if t.mode == 'near':
            a[:, 10:13] = prices/np.r_[m.c0.spot, m.c0.q, m.c0.q] if flag else prices
        r = np.r_[a[0], cap[0]]
        submitted = t.equations(x, z, folded, bool(flag))[0]
        np.testing.assert_allclose(r, submitted, atol=1.e-10, rtol=1.e-11)
        require(abs(PEAK(r)-err[name]) <= 1.e-10, 'Mismatch in diagnostics')
        eq[name] = r
    info = dict(raw=err['raw'], scaled=err['scaled'], eta=float(eta[0]), gap=float(gap[0]),
                failures=failed, valuation_gap=(values-z['forward'][:, None])[0].tolist(),
                discounted_payoff=wedge[0].tolist(), errors=err)
    return eq, terms(t, z, f), info


def decompose(before, after, under):
    """Reconcile the signed *change* of every unprojected dynamic equation."""
    require(set(before) == set(after), 'Terms align')
    net = np.zeros(32)
    detail = {}
    for key, (a, u) in before.items():
        b, v = after[key]
        q, r = split(a, b, u, v)
        k, label = key
        net[k] += q+r
        detail[f'{k}.{label}'] = dict(payoff=q, discount=r, total=q+r)
    np.testing.assert_allclose(net, under, atol=2.e-11, rtol=1.e-10)
    return detail


def summary(t, z):
    """Ratios to fixed benchmark output or model units; hit counts on distinct economic states."""
    m = t.m
    b = credit.check.slack(m, z)
    h = z['h']
    near = t.mode == 'near'
    return dict(credit_min=float(b.min()), credit_hits=int(sum(abs(b) <= T['raw'])),
                position_q=float(np.max(np.sum(abs(h), axis=1))/(2*m.c0.q)),
                position_hits=int((abs(abs(h)-t.volume) <= T['raw']).sum()) if near else None,
                inventory_hits=int(sum(abs(z['inv']) <= T['raw'])),
                capacity_hits=int((abs(z['space']) <= T['raw']).sum()))


def compare(t, src, x, v, states, plans, proj):
    choices = plans[0]
    z = t.allocation(x, v[0])
    orig, t0, a = measure(t, x, z, states, v[1], src)
    require(not a['failures'], 'Original root must pass')
    fresh, t1, b = measure(t, x, z, states, choices, src)
    diag = decompose(t0, t1, fresh['underlying']-orig['underlying'])
    rows = []
    for k, label in enumerate(labels(t.mode)):
        rows.append(dict(row=k, equation=label, raw=float(fresh['raw'][k]), scaled=float(fresh['scaled'][k]),
                         old_raw=float(orig['raw'][k]), old_scaled=float(orig['scaled'][k]),
                         old_underlying=float(orig['underlying'][k]), new_underlying=float(fresh['underlying'][k])))
    flows = ledgers(t,z,t.allocation(states,v[1]),t.allocation(states,choices))
    tail = endpoints(t,z,states,v[1:],plans,src==413,proj)
    for method in (tail, flows):
        change = np.asarray(list(method['gap'].values())).sum(0)
        np.testing.assert_allclose(change, fresh['underlying'][6:10]-orig['underlying'][6:10],
                                   rtol=1.e-10, atol=1.e-11)
    return dict(before=a, after=b, rows=rows, changes=diag, parent=summary(t, z), flows=flows, tail=tail,
                planned=summary(t, t.allocation(states, v[1])), replanned=summary(t, t.allocation(states, choices)),
                raw_peak=int(abs(fresh['raw']).argmax()), scaled_peak=int(abs(fresh['scaled']).argmax()),
                limits=([t.volume/t.m.c0.q, t.unit] if t.mode=='near' else [None, None]),
                free_scale=t.m.risk_scale**2*t.m.c0.spot)


def revision(t, s, planned, chosen):
    a, b = [t.allocation(s[None], q[None]) for q in (planned, chosen)]
    result = {}
    for label in ['spot', 'forward', 'q', 'physical', 'j', 'c', 'inv', 'planned', 'bond_price']:
        result[label] = float((b[label]-a[label])[0])
        if label != 'inv':
            require(a[label][0] > 0., 'Positive comparison base')
            result[label+'_rel'] = result[label]/float(a[label][0])
    for j, owner in enumerate('WIDF'):
        result['cons_'+owner] = float(b['consumption'][0,j]/a['consumption'][0,j]-1)
        if j:
            result['h_'+owner] = float((b['h'][0,j-1]-a['h'][0,j-1])/t.m.c0.q)
    result['inv_q'] = result['inv']/t.m.c0.q
    result['D_slack_change'] = float((credit.check.slack(t.m, b)-credit.check.slack(t.m, a))[0])
    return result


def projector(T):
    """Spectral projector onto +1, preserving non-orthogonal transitory directions."""
    a = T-np.eye(len(T))
    u, d, vh = np.linalg.svd(a)
    require(d[-4] > 1.e-7 and d[-3] < 1.e-8, 'Three unit directions')
    left, right = u[:, -3:].T, vh[-3:].T
    proj = right@np.linalg.solve(left@right, left)
    roots = np.linalg.eigvals(T)
    trans = abs(roots[abs(roots-1)>2.e-7])
    require(len(trans)==len(T)-3 and trans.max() < 1. and np.linalg.matrix_rank(right[11:14])==3,
            'Wealth rank and decaying remainder')
    err = PEAK(proj@proj-proj, T@proj-proj, proj@T-proj)
    require(err < 1.e-8, 'Left/right projector')
    return proj, dict(unit=3, other=float(trans.max()), error=err)


def local(t, study, version):
    l = study/'实据校核_20261225'
    src = base.op.gate.quota.limits
    if t.mode=='near':
        rec, arr = src.load(l/('仓量'+version), (6, 'near', base.op.gate.quota.P['size']))
        key = t.position_source
    else:
        rec, arr = src.base.load(l/('双标尺'+version)/str(6%(5 if version=='A' else 4)), 6)
        key = t.artifact
    require(rec['artifact']==key and np.array_equal(t.policy, arr['G']) and np.array_equal(t.h, arr['h']),
            'Linear targets and transition share same coefficients')
    return projector(arr['T'])


def cash(t, z, f):
    """Consumption reconciliation under fixed inherited positions and bonds."""
    m, p = t.m, t.m.p
    blank = np.zeros(len(f['q']))
    def values(w=blank, i=blank, d=blank, g=blank):
        return np.column_stack((w,i,d,g))
    settlement = z['h']*(f['spot']-z['forward'])[:,None]
    advance = f['earmarked']+f['client']
    custody = p.storage_linear*advance
    invoice = (f['spot']*f['ds']+f['point_price']*(1.-m.e)*f['due']
               +f['advance_price']*advance-custody)
    return dict(next_debt=-f['bond_price'][:,None]*f['next_bonds'],
                old_futures=values(blank,*settlement.T),
                labor=values(f['w']*f['nw'], -f['w']*f['q']/p.al, -f['w']*f['nd']),
                invoice=values(i=invoice, d=-invoice), production=values(i=-f['cq']),
                construction=values(i=-f['cj']), stock=values(i=-f['storage']-f['adjustment'], d=-custody),
                dispatch=values(i=-f['extra']), receipts=values(d=f['pb']*f['yb']),
                contracts=values(d=-f['ac']))


def ledgers(t, z, a, b):
    p = t.m.p
    old, fresh = cash(t,z,a), cash(t,z,b)
    delta = {k:fresh[k]-v for k, v in old.items()}
    x, y = a['consumption'], b['consumption']
    delta['roundoff'] = y-x-sum(delta.values())
    require(PEAK(delta['roundoff']) <= T['raw'], 'Child budgets')
    # Divided difference of -M(c) with its continuous limit at equality.
    g = np.asarray(p.gamma)
    m0 = p.beta*(z['consumption']/x)**g
    m1 = p.beta*(z['consumption']/y)**g
    rate = np.divide(-m0*np.expm1(-g*np.log1p((y-x)/x)), y-x, out=g*m0/x, where=y!=x)
    terms = {k:(rate*v).mean(0) for k, v in delta.items()}
    np.testing.assert_allclose(sum(terms.values()), (m0-m1).mean(0), rtol=1.e-10, atol=1.e-11)
    return dict(gap={k:v.tolist() for k,v in terms.items()},
                consumption={k:v.mean(0).tolist() for k,v in delta.items()},
                relative=(y/x-1).mean(0).tolist())


def horizon(t, z, states, controls, credit_rule, proj):
    """Iterate each household's Euler along the *same* d dates, not to the newly added date."""
    m, p = t.m, t.m.p
    x = states
    prev = t.allocation(x, controls[0])
    n = len(controls[-1])
    price, binding, numerical = [np.zeros((n,4)) for _ in range(3)]
    g = np.asarray(p.gamma)
    for u in controls[1:]:
        x = t.move(x, prev).reshape(-1,t.ns)
        f = t.allocation(x, u)
        q = prev['bond_price'][:,None]
        factor = p.beta*(prev['consumption'][:,None,:]/f['consumption'].reshape(-1,8,4))**g
        em = factor.mean(1)
        ratio = np.log(q/em)
        mark = np.zeros_like(em, dtype=bool)
        if credit_rule:
            mark[:,2] = abs(credit.check.slack(m,prev))<=T['raw']
        require(PEAK((q-em)[~mark]) <= T['raw'], 'Bond Euler on common continuation')
        def expand(a):
            return np.repeat(a, n//len(a), axis=0)
        price += expand(np.log(p.beta/q))
        binding += expand(np.where(mark,ratio,0.))
        numerical += expand(np.where(mark,0.,ratio))
        prev = f
    # The displaced original end date is now interior on the replanned tree.
    logged = np.log(prev['consumption']/m.positive_anchor[7:11])
    cash_state = (x-t.center)/m.scale
    cash_state[:,12:14] += (x[:,14:16]-t.h[:2])*(prev['spot']-x[:,16])[:,None]/m.scale[12:14]
    G = t.policy[7:11]
    target = cash_state@G.T
    unit = cash_state@proj.T@G.T
    deviation = logged-target
    pieces = dict(bond_price=price, credit=binding, numerical=numerical,
                  unit=-g*unit, transient=-g*(target-unit), deviation=-g*deviation)
    value = np.exp(sum(pieces.values()))*p.beta*(z['consumption']/m.positive_anchor[7:11])**g
    return value, pieces, deviation


def endpoints(t, z, states, old, new, credit_rule, proj):
    u, a, da = horizon(t,z,states,old,credit_rule,proj)
    v, b, db = horizon(t,z,states,new,credit_rule,proj)
    require(PEAK(da[:,[1,3]]) <= T['raw'] and
            (PEAK(da[:,2]) <= T['raw'] if not credit_rule else da[:,2].max() <= T['raw']),
            'Worker closure and optional D ceiling')
    # Avoid an unstable quotient of two nearly equal logs.
    r = sum(b.values())-sum(a.values())
    w = u*np.divide(np.expm1(r),r,out=np.ones_like(r),where=r!=0.)
    parts = {k: (w*(a[k]-b[k])).mean(0) for k in a}
    np.testing.assert_allclose(sum(parts.values()), (u-v).mean(0), atol=1.e-11, rtol=1.e-10)
    return dict(gap={k:v.tolist() for k,v in parts.items()},
                old_mean=da.mean(0).tolist(), new_mean=db.mean(0).tolist(),
                old_max=abs(da).max(0).tolist(), new_max=abs(db).max(0).tolist())


def replay(study, source, idx, version):
    op = credit if source == 413 else base
    if op is credit:
        t, ref, draws, _ = credit.build(study, idx, version)
    else:
        t, ref, draws, _ = base.prepare(study, idx, version)
        t.sources = fingerprints(base.FILES)
        audit = base.check_tree(t, t.state(ref), ref)
        require(not audit['bad'] and not audit['failed'], 'Accepted starting policy')
    folder = study/'实据校核_20261225'/('借款约束A' if source == 413 else '逐月延续A')/f'c{idx}'
    require(len(draws['modal']) == 2 and folder.is_dir(), 'Missing modal archive')
    proj, linear = local(t, study, version)
    tape_rows, nodes, used = [], [], {}
    for tape, series in enumerate(draws['modal']):
        require(len(series) == 16, 'Full calendar')
        t.s = t.center.copy()
        v, chain, witness = ref, '', t.origin
        stop = None
        for k, j in enumerate(series):
            mark = k in P['checkpoints']
            if stop is not None:
                if mark:
                    nodes.append(dict(tape=tape, step=k, status='unreached', stop=stop))
                continue
            root = t.s.copy()
            visited = {}
            revisions, states, choices = {}, [], []
            selected = None
            for h in range(8) if mark else [j]:
                t.s = root.copy()
                prefix = chain+str(h)
                if tape and h != j and not any((folder/prefix).glob('*/audit.json')):
                    visited[h] = 'not_requested'
                    continue
                u, checks = op.step(t, v, ref, h, folder, idx, prefix, witness, False)
                keys = [r['audit'] for r in checks]
                require(used.setdefault(prefix, keys) == keys, 'Inconsistent witness')
                visited[h] = 'ok' if u is not None else 'rejected'
                if u is not None and mark:
                    states.append(t.s.copy())
                    choices.append(u[:-1])
                    revisions[h] = revision(t, t.s, v[1][h], u[0][0])
                if h == j and u is not None:
                    selected = t.s.copy(), u, checks[-1]['artifact']
                del u
            if mark:
                n = dict(tape=tape, step=k, state=stamp(root), controls=stamp(v[0]), prefix=chain,
                         selected=j, visited=visited, revisions=revisions, realized=revisions.get(j))
                if len(states)==8:
                    plans = [np.concatenate(a) for a in zip(*choices, strict=True)]
                    n.update(status='complete', **compare(t, source, root[None], v, np.stack(states), plans, proj))
                else:
                    n.update(status='rejected' if 'rejected' in visited.values() else 'missing_siblings')
                nodes.append(n)
            if selected is None:
                stop = k+1
            else:
                t.s, v, witness = selected
                chain += str(j)
        tape_rows.append(dict(tape=tape, steps=len(chain), stop=stop, signs=series))
    require(len(nodes) == len(P['checkpoints'])*2, 'Calendar accounting')
    return dict(source=source, index=idx, mode=t.mode, horizon=len(ref)-1, origin=t.origin,
                tapes=tape_rows, witnesses=used, nodes=nodes, linear=linear)


def unique(nodes):
    seen = {}
    for r in nodes:
        if r['status'] == 'complete':
            k = r['prefix']
            if k in seen:
                require(all(r[a] == seen[k][a] for a in ['state', 'controls', 'rows', 'changes', 'flows', 'tail']),
                        'Nonunique common history')
            else:
                seen[k] = r
    return list(seen.values())


def aggregates(c):
    nodes = c['nodes']
    full = unique(nodes)
    info = dict(source=c['source'], index=c['index'], mode=c['mode'], depth=c['horizon'],
                steps=[t['steps'] for t in c['tapes']], unique=len(full),
                status=[dict(Counter(n['status'] for n in nodes if n['tape']==j)) for j in (0, 1)],
                realized=sum(n.get('realized') is not None for n in nodes),
                consistent=sum(not n['after']['failures'] for n in full))
    if not full:
        return info
    def maximum(key):
        return max(n['after'][key] for n in full)
    info.update(raw=maximum('raw'), scaled=maximum('scaled'), linear=c['linear'],
                before=max(n['before']['raw'] for n in full),
                root_D_hits=sum(n['parent']['credit_hits'] for n in full),
                planned_D_hits=sum(n['planned']['credit_hits'] for n in full),
                replanned_D_hits=sum(n['replanned']['credit_hits'] for n in full),
                max_parent_h_Q=max(n['parent']['position_q'] for n in full),
                max_revision={k:max(abs(a[k]) for n in full for a in n['revisions'].values())
                              for k in full[0]['realized']},
                failures=dict(Counter(k for n in full for k in n['after']['failures'])))
    if c['mode'] == 'near':
        info['parent_h_hits'] = sum(n['parent']['position_hits'] for n in full)
    for section in ('tail', 'flows'):
        info[section+'_mean_gap'] = {
            k:np.mean([n[section]['gap'][k] for n in full], axis=0).tolist() for k in full[0][section]['gap']}
    for name in ('raw', 'scaled'):
        info[name+'_dominant'] = dict(Counter(str(n[name+'_peak']) for n in full))
        peak = np.array([[abs(e[name]) for e in n['rows']] for n in full])
        info[name+'_max'] = peak.max(0).tolist()
        info[name+'_failed'] = (peak>T[name]).sum(0).tolist()
    return info


def matchup(a, b):
    require(a['source']==411 and b['source']==413 and a['index']==b['index'] and
            a['origin']==b['origin'] and all(x['signs']==y['signs'] for x, y in
            zip(a['tapes'], b['tapes'], strict=True)), 'Paired case, initial policy and innovations')
    out = []
    for x, y in zip(a['nodes'], b['nodes'], strict=True):
        require(x['step']==y['step'] and x['tape']==y['tape'], 'Calendar mismatch')
        row = dict(index=a['index'], step=x['step'], tape=x['tape'], old=x['status'], new=y['status'])
        if 'prefix' in x and 'prefix' in y:
            require(x['prefix']==y['prefix'], 'Same shocks')
            row.update(same_state=x['state']==y['state'], same_action=x['controls']==y['controls'])
        if x['status']==y['status']=='complete':
            for k in ['raw', 'scaled']:
                row[k+'_difference'] = y['after'][k]-x['after'][k]
                row[k+'_max_component_change'] = max(abs(v[k]-u[k]) for u, v in zip(x['rows'], y['rows'], strict=True))
        out.append(row)
    return out


def compute(study, dest, version, only, match=None, publish=False):
    require(P['cases']==base.P['cases'] and P['checkpoints']==base.P['checkpoints']==credit.P['checkpoints'],
            'Frozen design')
    require(version in ('A','B') and only and set(only)<=set(REQUEST) and len(only)==len(set(only)),
            'Unique subset of the fixed eight cases')
    require(not publish or (version=='B' and match and set(only)==set(REQUEST)), 'Need full matched A/B')
    require(not dest.resolve().is_relative_to(ROOT), 'Private folder outside repository')
    private_directory(dest)
    cases, files = {}, {}
    for name in only:
        src, idx = map(int, name.split(':'))
        c = replay(study, src, idx, version)
        f = dest/f'ledger_{src}_c{idx}.json'
        write_json(f, c)
        files[f.name] = digest(f)
        cases[name] = c
        print(name, 'steps', [a['steps'] for a in c['tapes']], 'k,raw_index,peak,scaled_index,peak',
              [(a['step'], a['raw_peak'], '%.3g'%a['after']['raw'], a['scaled_peak'],
                '%.3g'%a['after']['scaled']) for a in unique(c['nodes'])], flush=True)
    pairs = []
    records, equations, parts, decisions = [], [], [], []
    bonds = []
    for name in REQUEST:
        if name not in cases:
            continue
        c = cases[name]
        records.append(aggregates(c))
        if c['source']==413 and '411:'+name[-1] in cases:
            pairs.extend(matchup(cases['411:'+name[-1]], c))
        for node in c['nodes']:
            ids = dict(source=c['source'], index=c['index'], tape=node['tape'], step=node['step'])
            for j, row in node.get('revisions', {}).items():
                decisions.append(dict(**ids, branch=j, realized=int(j==node['selected']), **row))
            if node['status']=='complete':
                equations.extend(dict(**ids, **r) for r in node['rows'])
                for section in ('tail', 'flows'):
                    for term, v in node[section]['gap'].items():
                        bonds.append(dict(**ids, section=section, term=term, **dict(zip('WIDF',v,strict=True))))
                parts.extend(dict(**ids, term=key, **r) for key, r in node['changes'].items())
    for filename, table in [('bonds.csv', bonds), ('equations.csv', equations), ('terms.csv', parts), ('revisions.csv', decisions)]:
        if table:
            write_csv(dest/filename, table)
            files[filename] = digest(dest/filename)
    write_json(dest/'matched.json', pairs)
    files['matched.json'] = digest(dest/'matched.json')
    main = [r for r in pairs if r['old']==r['new']=='complete' and (not r['tape'] or r['step'])]
    cert = dict(id=414, sha256_lf=fingerprints(FILES), local_sha256=files, cases=records,
                labels={k:labels(k) for k in ('free','near')}, paired=len(main),
                same_states=sum(r['same_state'] for r in main),
                same_controls=sum(r['same_action'] for r in main))
    matched = False
    if match:
        prev = read(match/'audit.json')
        require(version=='B' and prev['version']=='A' and prev['record']==cert and
                all(digest(match/k)==v for k,v in files.items()), 'Independent A/B replay differs')
        matched = True
    write_json(dest/'audit.json', dict(version=version, matched=matched, record=cert))
    if publish:
        write_json(OUT, dict(**cert, matched=matched))
    return cert


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--version', choices=['A','B'], required=True)
    p.add_argument('--only', nargs='+', choices=REQUEST, default=REQUEST)
    p.add_argument('--match', type=Path)
    p.add_argument('--public', action='store_true')
    args = p.parse_args()
    compute(args.study, args.dest, args.version, args.only, args.match, args.public)
