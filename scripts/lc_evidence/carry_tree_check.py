"""Validate every original equation on the full 16-way three-date carry tree."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import Branch, next_state
from . import carry_tree as t, carry_choice_check as audit
from .record import check_hashes, digest, fingerprints, private_directory, read, require

FILES = list(dict.fromkeys([*t.FILES, *audit.FILES, Path(__file__).resolve()]))
d, s, PLAN = t.d, t.s, t.PLAN


def key(path):
    num = 0
    for i in path:
        num = t.B*num+i//2
    return num


def choice(m, st, path, policies, masks):
    k = key(path)
    h = len(path)
    y = policies[h][k]
    end = y[t.K]*m.c0.q if masks[h][k] else 0.
    return audit.unpack(m, st, y[:t.K], end)


def check(m, row):
    if not row.get('trials'):
        return dict(passed=False, error='No trial')
    record = row['trials'][-1]
    u = np.asarray(record['controls'])
    mask = np.asarray(record['start_active'])
    x, _ = s.initial(m, row.get('draw'))
    before = row['ratio']*m.c0.q
    fn = t.Tree(m,x,before,mask)
    scaled = t.peak(fn(u))
    requested, _ = fn.update(u)
    require(abs(scaled-record['history'][-1]['size']) < PLAN['transition'] and
            np.array_equal(requested, record['requested']) and
            (not row['target'] or (scaled <= PLAN['target'] and np.array_equal(mask,requested))),
            'Three-date solve mismatch')
    if mask.any() and np.min(u[mask,t.K]) <= 0:
        return dict(passed=False, error='Negative trial carry')
    law = kernel(m.p)
    cases = [{}, {}, {}, {}]
    worst = dict(peak=-1.)
    masks, layers = t.layers(mask), t.layers(u)
    peak_link = 0.
    approx = fn.current(u)
    # No state merging here. Walk every sign history including both collateral signs.
    def visit(st, path):
        nonlocal peak_link
        h = len(path)
        name = '_'.join(map(str,path)) or 'root'
        if h == 3:
            require(st.inventory_prev == 0, 'B called outside its inventory domain')
            z, raw, err = s.frozen.at_point(m, st)
            item = audit.inspect(m,st,z,raw,False,False,err)
            if item.get('peak', -1.) > worst['peak']:
                worst.update(peak=item['peak'], name=name, state=st)
        else:
            i = key(path)
            decision = choice(m,st,path,layers,masks)
            # Verify every non-collateral state coordinate. Collateral is separately
            # validated in the original evaluator on each path, not folded away.
            state_x = m.pack_state(replace(st,inventory_prev=0.))
            diff = state_x-approx[h][0][i]
            peak_link = max(peak_link,t.peak(np.delete(diff,3)))
            branches = []
            for j,(prob,e) in enumerate(law):
                nxt = next_state(st,decision,e,m.p)
                require(nxt.inventory_prev == decision.inventory, 'Inventory transition')
                y = visit(nxt,path+(j,))
                branches.append(Branch(prob,e,nxt,y))
            item = audit.raw_node(m,st,decision,branches,bool(masks[h][i]),h<=1)
            z = decision
        cases[h][name] = item
        return z
    root = replace(m.unpack_state(x[0]),inventory_prev=before)
    visit(root, ())
    require(peak_link < PLAN['transition'] and [len(z) for z in cases] == [1,16,256,4096],
            'Full tree coverage')
    if 'state' not in worst:
        return dict(passed=False, error='No defined t3 state', rejected=cases)
    probe, _ = s.au.wealth_cross.scalar(m, worst['state'])
    require(abs(probe['max_raw']-worst['peak']) < PLAN['transition'], 'Scalar continuation')
    counts = [sum(not v['passed'] for v in lev.values()) for lev in cases]
    return dict(passed=row['target'] and sum(counts)==0, scaled=scaled, failures=counts,
                probe=dict(node=worst['name'], **probe), link=peak_link, nodes=cases)


def run(base, root, source, solves, out):
    m, meta = d.header(base,root,source)
    sig = fingerprints(FILES)
    idx = read(solves/'index.json')
    check_hashes(idx,t.FILES)
    require(idx['policy'] == meta['policy'] and idx['files'].keys() ==
            {d.name(None,v) for _,v in PLAN['grid']}, 'Tree archive')
    target = private_directory(out)
    files = {}
    start = monotonic()
    for name, value in idx['files'].items():
        require(digest(solves/name) == value, 'Tree solution')
        rec = read(solves/name)
        check_hashes(rec, t.FILES)
        try:
            ans = check(m,rec)
        except (ValueError, OverflowError, FloatingPointError, ZeroDivisionError) as ex:
            ans = dict(passed=False, error=str(ex))
        d.dump(target/name, dict(ratio=rec['ratio'], solution=value, **ans))
        files[name] = digest(target/name)
        print(name, round(monotonic()-start,1), ans['passed'], ans.get('failures'), ans.get('error'),
              flush=True)
    require(sig == fingerprints(FILES), 'Tree audit inputs')
    d.dump(target/'index.json', dict(sha256_lf=sig, policy=idx['policy'], files=files,
                                    solves=digest(solves/'index.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','root','source','solves','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    run(**vars(parser.parse_args()))
