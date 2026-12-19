"""Frozen D validation on original, previously failed and new histories. Never refit here."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from itertools import islice
from pathlib import Path

if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

from model.dsge.state import next_state
from . import stress_tail as tail, turn_joint as new
from .record import HERE, check_hashes, digest, fingerprints, private_directory, read, require, write_json

SCOPE = HERE/'turn_replay_scope.json'
PLAN = read(SCOPE)
FILES = list(dict.fromkeys([*new.FILES, *tail.FILES, SCOPE, Path(__file__).resolve()]))
joint, path, st = tail.joint, tail.path, tail.st
EXPECTED = dict(stress=32, known=3, iid=32, switch=80)
MARGINS = ('collateral', 'consumption', 'wealth', 'capacity', 'debt', 'next_wealth', 'J')
FIELDS = ('code', 'h', 'passed', 'peak', 'settlement', *MARGINS, 'E24', 'carry_error', 'variance')


def historical():
    """Recreate the original C stream ordering, including skipped cohorts."""
    source = {}
    for origin in (joint, joint.old):
        for mode, k, pair, seed, tape in origin.streams():
            if mode == 'switch' and k in PLAN['known_ids']:
                require(k not in source and k//16 in origin.PLAN['lengths'], 'C history key')
                source[k] = ('known', k, pair, seed, tape)
    return [source[k] for k in PLAN['known_ids']]


def prior_evidence(lab):
    locations = [lab/'扩展重解/验证', lab/'切换末端']
    prior = []
    for p, key in zip(locations, ('C_joint', 'C_tail'), strict=True):
        require(digest(p/'index.json') == PLAN[key], 'C archive identity')
        prior.append(read(p/'index.json')['parts'])
    records = []
    for _, k, pair, seed, tape in historical():
        which = int(k == 1013)
        for arm in range(7):
            tag = f'switch{arm:02d}_0_{k:04d}'
            src = locations[which]/tag
            item = prior[which][tag]
            require(read(src/'audit.json') == item and item['history'] == digest(src/'history.npz')
                    and item['bad'] == digest(src/'failures.json') and item['spec']['weights'] == PLAN['C_policy']
                    and item['spec']['seed'] == seed and item['spec']['group'] == k, 'C block')
            with np.load(src/'history.npz', allow_pickle=False) as z:
                require(np.array_equal(tape, z['seq']) and pair == (k % 16)*17, 'C replay signs')
            stats = item['stats']
            records.append(dict(arm=arm, event=k, history=item['history'], peak=stats['peak'],
                failures=stats['failed'], first=None if stats['first'] is None else stats['first']+3))
    return records


def streams():
    yield from historical()
    yield from islice(path.streams(), 16)
    iid = np.random.default_rng(PLAN['seed'])
    for k, row in enumerate(iid.integers(16, size=(PLAN['iid'], PLAN['h']))):
        yield 'iid', k, int(row[0]*16+row[1]), PLAN['seed'], row[None, 2:]
    rng = np.random.default_rng(PLAN['seed_release'])
    for length in PLAN['lengths']:
        for i in range(16):
            seq = np.r_[np.full(length, i), rng.integers(16, size=PLAN['h']-length)]
            yield 'switch', length*16+i, 17*i, PLAN['seed_release'], seq[None, 2:]


def tasks():
    for mode, k, pair, seed, tape in streams():
        for arm in range(7):
            yield mode, arm, k, pair, seed, tape


def check_model(m, meta):
    require(list(new.GRID) == PLAN['opening'] and meta['weights'] not in
            (PLAN['C_policy'], path.run.PLAN['weights']) and m.branch_count == 16 and
            np.all(m.prob == 1/16) and len(np.unique(m.eps, axis=0)) == 16 and
            np.all(abs(m.eps) == 1) and m.p.shock_persistence[3] > 0 and m.p.shock_scales[3] > 0 and
            np.array_equal(m.eps[1::2, :3], m.eps[::2, :3]) and np.all(m.eps[1::2, 3] == 1) and
            np.all(m.eps[::2, 3] == -1), 'D identity, kernel and collateral order')
    require(all(PLAN[k] == path.check.audit.PLAN[k] == st.rp.PLAN[k] == tail.PLAN[k]
                for k in ('raw', 'settlement')) and st.rp.PLAN['record_count'] == 431, 'Original tolerances')


def design(base, lab):
    m, meta = new.trainer.load(base, lab)
    check_model(m, meta)
    rules, cases = new.reconstructed(m, lab)
    require(len(rules) == 7 and [r['ratio'] for r in rules] == PLAN['opening']
            and len(cases) == 7*256 and all(cases[f'{a}_{p}']['pair'] == list(divmod(p, 16))
            for a in range(7) for p in range(256)), 'All D arms and starting pairs')
    return m, meta, dict(sha256_lf=fingerprints(FILES), weights=meta['weights'], plan=PLAN,
        freeze=digest(lab/'转向训练/freeze.json'), joint=digest(lab/'转向重解/联立/index.json'),
        rules=rules, cases=cases, prior=prior_evidence(lab))


def init(base, lab, out, sig):
    global model, source, archive, folder
    model, meta = new.trainer.load(base, lab)
    check_model(model, meta)
    new.match(model, lab)
    folder, source = out, lab/'转向重解'
    archive = read(folder/'design.json')
    require(sig == fingerprints(FILES) == archive['sha256_lf'] and archive['weights'] == meta['weights']
            and archive['freeze'] == digest(lab/'转向训练/freeze.json')
            and archive['joint'] == digest(source/'联立/index.json'), 'D worker identity')
    # Private process context of the common, unmodified path evaluator.
    st.model, st.info, st.sig = model, meta, digest(Path(__file__))


def work(task):
    mode, arm, k, pair, seed, tape = task
    st.starts = [archive['cases'][f'{arm}_{pair}']]
    return st.track((folder, f'{mode}{arm:02d}_0', k, seed, tape))


def bridge(arm):
    p = folder/f'tree{arm}.json'
    rule = archive['rules'][arm]
    if not p.exists():
        value = joint.old.audit_entry(model, source, rule)
        path.d.dump(p, value)
    else:
        value = read(p)
    require(value['rule'] == rule and value['arm'] == arm, 'D bridge')
    print('D bridge', arm, value['bad'], flush=True)
    return p.name, digest(p)


def node(m, state, arm, h, code, failures):
    # As in stress_tail.inspect, plus an explicit record of all primal slack fields.
    c, r, err = path.s.frozen.at_point(m, state)
    v = path.check.audit.inspect(m, state, c, r, False, False, err)
    if r['domain_errors'] or c.collateral_multiplier != 0 or v['margin']['collateral'] <= 0:
        path.d.dump(folder/f'blocked{arm}.json', dict(arm=arm, h=h, code=code, check=v,
                    state=state.as_dict(), decision=c.as_dict(), earlier=failures))
        raise ValueError('Cannot collapse collateral signs. No tail certificate.')
    if not v['passed']:
        failures.append(dict(arm=arm, h=h, tail=code, check=v))
    data = [code, h, v['passed'], v['peak'], err, *(v['margin'][k] for k in MARGINS),
            v['E24'], abs(v['parity']-v['E24']), v['variance']]
    return c, data


def tree(arm):
    target = folder/f'arm{arm}.npz'
    loss = folder/f'loss{arm}.json'
    stamp = folder/f'arm{arm}.json'
    if stamp.exists():
        done = read(stamp)
        require(digest(target) == done['tape'] and digest(loss) == done['bad']
                and done['design'] == digest(folder/'design.json'), 'D tail restart')
        return str(arm), done
    prefix, failed, rows, first = [], [], [], []
    x = np.array(archive['cases'][f'{arm}_85']['state'])
    x[:4] = x[:4]*model.p.shock_persistence + model.eps[PLAN['fixed']]*model.p.shock_scales
    s = model.unpack_state(x)
    start = 99
    for h in range(3, PLAN['cut']+2):
        if h > 3:
            i = PLAN['fixed'] if h <= PLAN['cut'] else PLAN['turn']
            s = next_state(s, c, model.eps[i], model.p)
        c, v = node(model, s, arm, h, -1, failed)
        prefix.append(v)
        if not v[2]:
            start = min(start, h)

    def expand(parent, choice, code, h, first_bad):
        for j in range(1, 16, 2):
            child = next_state(parent, choice, model.eps[j], model.p)
            key = 8*code+j//2
            z, record = node(model, child, arm, h, key, failed)
            rows.append(record)
            bad = first_bad if record[2] else min(first_bad, h)
            if h == PLAN['h']:
                first.append(bad)
            else:
                expand(child, z, key, h+1, bad)

    expand(s, c, 0, PLAN['cut']+2, start)
    require((len(prefix), len(rows), len(first)) == (62, 4680, 4096), 'Tail coverage')
    with target.open('xb') as f:
        np.savez(f, fields=np.array(FIELDS), prefix=np.array(prefix), rows=np.array(rows), first=np.array(first))
    path.d.dump(loss, failed)
    done = dict(tape=digest(target), bad=digest(loss), design=digest(folder/'design.json'),
                failed=len(failed), lost=sum(v < 99 for v in first))
    write_json(stamp, done)
    print('D tail', arm, done['failed'], done['lost'], flush=True)
    return str(arm), done


def run(base, lab, out, workers):
    tic = datetime.now().astimezone().isoformat()
    sig = fingerprints(FILES)
    _, _, config = design(base, lab)
    if not (out/'design.json').exists():
        private_directory(out)
        write_json(out/'design.json', config)
    require(read(out/'design.json') == config and config['sha256_lf'] == sig and
            not (out/'index.json').exists(), 'D replay restart or input drift')
    parts, trees, tails = {}, {}, {}
    jobs = list(tasks())
    require(len(jobs) == 917 and sum(task[-1].size for task in jobs) == 67914, 'Design counts')
    print('D begin', tic, config['weights'], len(jobs), flush=True)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base, lab, out, sig)) as pool:
        pending = {pool.submit(work, job): parts for job in jobs[:21]}
        for arm in range(7):
            pending[pool.submit(bridge, arm)] = trees
            pending[pool.submit(tree, arm)] = tails
        pending.update({pool.submit(work, job): parts for job in jobs[21:]})
        for task in as_completed(pending):
            group = pending[task]
            tag, data = task.result()
            require(tag not in group, 'Duplicate block')
            group[tag] = data
            if group is parts and (data['stats']['failed'] or len(parts) % 64 == 0 or len(parts) == 21):
                print('D path', tag, len(parts), data['stats']['failed'], datetime.now().isoformat(), flush=True)
    def order(data):
        return dict(sorted(data.items()))
    n = sum(z['stats']['n'] for z in parts.values())
    failed = sum(z['stats']['failed'] for z in parts.values())
    require(len(parts) == 917 and len(trees) == len(tails) == 7 and sig == fingerprints(FILES)
            and config == read(out/'design.json'), 'Missing files or changed source')
    write_json(out/'index.json', dict(design=digest(out/'design.json'), trees=order(trees), tails=order(tails),
               parts=order(parts), n=n, failed=failed, start=tic, end=datetime.now().astimezone().isoformat()))
    print('D paths', n, failed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'lab', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    run(**vars(parser.parse_args()))
