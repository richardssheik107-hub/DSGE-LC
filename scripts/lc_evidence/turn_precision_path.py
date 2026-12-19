"""Check only the two locked suffixes and immutable upstream files used by event 1013."""
from dataclasses import replace
from pathlib import Path
import numpy as np

from model.dsge.state import Branch, next_state
from model.dsge.shocks import kernel
from . import stress_tail as tail, suffix_stress as prior
from .record import HERE, check_hashes, digest, read, require

SCOPE = HERE/'turn_precision_scope.json'
PLAN = read(SCOPE)
FILES = [*tail.FILES, *prior.FILES, SCOPE, Path(__file__).resolve()]
ct, sm, rp = tail.path, prior.sm, prior.rp
ARMS = dict(zip(PLAN['arms'], PLAN['opening'], strict=True))
TAPE = [PLAN['sign']]*PLAN['cut'] + PLAN['after']
DATES = range(PLAN['cut'], len(TAPE)+1)


def sources(root, lab):
    paths = dict(B_freeze=root/'统一冻结/freeze.json', C_freeze=lab/'扩展训练/freeze.json',
        C_training=lab/'扩展配点/index.json', B_tree=lab/'三期复核/联立/index.json',
        C_tree=lab/'扩展重解/联立/index.json', B_design=lab/'持货路径/design.json',
        C_design=lab/'扩展重解/验证/design.json', tail=lab/'切换末端/design.json')
    for arm in ARMS:
        for folder, key in [('切换末端', f'switch{arm:02d}_0_1013'), ('持货路径', f'stress{arm:02d}_0_0005')]:
            paths[key] = lab/folder/key/'audit.json'
    require({k: digest(v) for k, v in paths.items()} == PLAN['input'], 'Source bytes')
    for name, expected in PLAN['policy'].items():
        require(digest(paths[name+'_freeze'].with_name('weights.npy')) == expected, 'Policy bytes')
    for k in paths:
        if k.startswith(('stress', 'switch')):
            audit = read(paths[k])
            for file, key in [('history.npz', 'history'), ('failures.json', 'bad')]:
                require(digest(paths[k].with_name(file)) == audit[key], 'Archive member')
    return paths


def register(base, root, lab):
    paths = sources(root, lab)
    b, bi = rp.policy.load(base, root)
    c, ci = tail.joint.new.trainer.load(base, lab)
    require(b.p == c.p and np.array_equal(b.eps, c.eps) and b.variant == bi['winner'] == 'B'
            and c.variant == 'C' and ci['training'] == 19000 and ci['plan']['label'] == 'C69'
            and ci['derivatives'] == [bi['nodes'], PLAN['input']['C_training']]
            and ci['parent'] == bi['parent'] and np.array_equal(b.base, c.base)
            and PLAN['policy'] == dict(B=bi['weights'], C=ci['weights']), 'Matched rules')
    meta = {k: read(paths[k]) for k in ('B_design', 'C_design', 'B_tree', 'C_tree', 'tail')}
    for key, files in [('B_design', ct.FILES), ('B_tree', ct.t.FILES), ('C_design', tail.joint.FILES),
                       ('C_tree', tail.joint.new.FILES), ('tail', tail.FILES)]:
        check_hashes(meta[key], files)
    require(meta['tail']['source'] == PLAN['input']['C_design'] and meta['tail']['plan'] == tail.PLAN
            and meta['C_design']['weights'] == tail.PLAN['weights'] == ci['weights']
            and meta['C_design']['freeze'] == PLAN['input']['C_freeze']
            and meta['B_design']['policy'] == bi['weights'] and meta['B_design']['plan'] == ct.PLAN
            and all(PLAN[k] == sm.PLAN[k] == tail.PLAN[k] for k in ('raw', 'settlement'))
            and all(PLAN[k] == sm.PLAN[k] for k in ('digits', 'decimal_match', 'scalar_match',
                                                   'support_guard')), 'Design')
    expected = [(mode, arm, pair, seed, tape.tolist()) for mode, arm, k, pair, seed, tape
                in tail.tasks() if k == PLAN['event'] and arm in ARMS]
    require(expected == [('switch', a, 85, PLAN['seed'], [TAPE[2:]]) for a in ARMS], 'Tape')
    return dict(B=b, C=c), bi, paths, meta


def bridge(m, arm, paths, meta):
    """Reconstruct h0..2 and each conditional block at the realized parent."""
    name, ratio = m.variant, ARMS[arm]
    cfg = meta[name+'_design']
    tree = name+'_tree'
    rule = cfg['rules'][arm]
    file = paths[tree].with_name(ct.d.name(None, ratio))
    record = read(file)
    require(rule['arm'] == arm and rule['ratio'] == record['ratio'] == ratio and record['target']
            and record['policy'] == meta[tree]['policy'] == PLAN['policy'][name]
            and digest(file) == rule['solution'] == meta[tree]['files'][file.name], 'Solved controls')
    if name == 'C':
        require(record['arm'] == arm and record['seed'] == meta['B_design']['rules'][arm]['solution']
                and rule['scaled'] <= tail.joint.PLAN['scaled'], 'Re-solved C')
    last = record['trials'][-1]
    levels, flags = (ct.t.layers(np.array(last[k])) for k in ('controls', 'start_active'))
    state = replace(m.unpack_state(m.base), inventory_prev=ratio*m.c0.q)
    prefix = cfg['cases'][f'{arm}_85']
    audit = []
    for h in range(3):
        key = tuple(TAPE[:h])
        c = ct.check.choice(m, state, key, levels, flags)
        children = []
        for j, (prob, eps) in enumerate(kernel(m.p)):
            s = next_state(state, c, eps, m.p)
            v = ct.check.choice(m, s, key+(j,), levels, flags) if h < 2 else m.choice(None, s)
            children.append(Branch(prob, eps, s, v))
        raw = ct.check.audit.raw_node(m, state, c, children, bool(flags[h][ct.check.key(key)]), False)
        require(raw['passed'] and len(children) == 16 and prefix['pair'] == [5, 5] and
                all(prefix['levels'][k][h] == getattr(c, a) for k, a in ct.KEYS.items()), 'Bridge')
        audit.append(dict(path=name, arm=arm, h=h, raw=raw['peak'], opening=state.inventory_prev,
                          end=c.inventory, cI=c.consumption[1], bI=state.bonds[1], E24=raw['E24']))
        state = children[TAPE[h]].state
    initial = np.array(prefix['state'])
    initial[:4] = initial[:4]*m.p.shock_persistence + m.eps[TAPE[2]]*m.p.shock_scales
    require(np.array_equal(m.pack_state(state), initial) and state.inventory_prev == 0, 'Handoff')
    return state, prefix, audit


def archive(m, arm, prefix, paths):
    if m.variant == 'B':
        tag = f'stress{arm:02d}_0_0005'
        seq = np.full((2, 66), 5)
        seq[1, 32:] = 10
        data, _, _ = prior.read_block(m, paths[tag].parents[1], prefix, arm, 5, tag, seq)
        return data[:61], {}
    tag = f'switch{arm:02d}_0_1013'
    folder = paths[tag].parent
    a = read(paths[tag])
    require(a['spec'] == dict(tag=tag, kind=tag[:-5], group=PLAN['event'], seed=PLAN['seed'],
            weights=PLAN['policy']['C'], code=digest(Path(tail.__file__))) and
            a['paths'] == 1 and a['planned'] == 66, 'C replay identity')
    seq = np.array([TAPE[2:]])
    with np.load(folder/'history.npz', allow_pickle=False) as z:
        rows, worst = z['data'], z['worst']
        require(tuple(z['fields']) == rp.FIELDS and np.array_equal(z['seq'], seq)
                and len(rows) == len(worst) == 66 and not z['archive'].size, 'C replay tape')
    require(a['stats'] == rp.describe(rows) and not a['stats']['domain'] and
            sm.au.timeline(m, rows, seq, prefix['state']) < PLAN['settlement'], 'C gates')
    acct, premium = sm.au.checks(m, rows)
    require(acct < PLAN['settlement'] and premium < PLAN['raw'], 'C identities')
    failures = {}
    v = sm.au.table(rows)
    for j, f in zip(np.flatnonzero(v['accepted'] == 0), read(folder/'failures.json'), strict=True):
        require(f['h'] == j and f['prefix'] == prefix and f['index'] == 0 and f['branch'] == -1
                and f['sequence'] == TAPE[2:j+3] and not f['domain'] and len(f['errors']) == 431
                and f['worst'] == worst[j] == sm.I_EULER and f['settlement'] == v['settlement'][j]
                and f['errors'][sm.I_EULER] == v['raw_max'][j], 'Failed state references')
        failures[int(j)+3] = f
    return rows, failures


def replay(m, arm, paths, meta):
    state, prefix, bridge_rows = bridge(m, arm, paths, meta)
    rows, failures = archive(m, arm, prefix, paths)
    tab = sm.au.table(rows)
    checks, log = {}, []
    rejected = False
    for h, draw in enumerate(TAPE[2:], 3):
        c, v, raw = rp.ck.sample.observe(m, state, False)
        e = raw['residuals']
        require(not raw['domain_errors'] and len(e) == 431 and raw['branch_count'] == 16, 'Gate')
        j = h-3
        gap = None
        if j < len(rows):
            metrics = {k: v[k] for k in v if k in tab and k not in ('independent', 'domain')}
            metrics.update({k: e[k] for k in rp.E35}, J_choice=c.investment, output=c.output,
                           bond_price=1/c.gross_rate, wealth_I=state.bonds[1], wealth_F=state.bonds[3])
            gap = max(abs(float(y)-tab[k][j]) for k, y in metrics.items())
            require(gap < PLAN['scalar_match'] and v['accepted'] == tab['accepted'][j], 'Path replay')
        row = dict(path=m.variant, arm=arm, h=h, draw=draw, prior_rejection=rejected, ok=v['accepted'],
                   raw=v['raw_max'], worst=v['worst'], e35=e[sm.I_EULER], match=gap,
                   cI=c.consumption[1], cI_ratio=1+v['cI_rel'], bI=state.bonds[1],
                   netI=state.bonds[1]+state.old_positions[0]*(c.spot-state.old_forward),
                   nextI=c.next_bonds[1], settlement=v['settlement'], **{k: v[k] for k in rp.MARGINS})
        log.append(row)
        rejected = rejected or not v['accepted']
        if h in DATES:
            checks[h] = state, e, failures.get(h)
        if h < len(TAPE):
            state = next_state(state, c, m.eps[TAPE[h]], m.p)
    bad = [r['h'] for r in log if not r['ok']]
    if m.variant == 'C':
        require(bad == list(failures), 'All failed C points')
    return log, checks, bridge_rows, dict(path=m.variant, arm=arm, n=len(log), archived=len(rows),
        first=min(bad), rejected=bad, peak=max(r['raw'] for r in log), before=max(r['raw'] for r in log
        if r['h'] < min(bad)), min_cI_ratio=min(r['cI_ratio'] for r in log),
        match=max(r['match'] for r in log if r['match'] is not None))
