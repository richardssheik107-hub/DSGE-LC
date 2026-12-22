"""Audit all fresh rows, then contrast small-window statistics on the common random panel."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_window_run as wr, feed_outcomes as fo
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, rows, write_json)

fw = wr.fw
OUT = VERIFY / "lc_evidence_feed_window_read_20261223.json"
FILES = [*wr.FILES, *fo.FILES, fw.OUT, Path(__file__).resolve()]
PLAN = dict(tapes=wr.PLAN, windows=fw.PLAN, comparison="Use every path, compare signed first window "
            "and signed increments. Sample frequencies are not tests under an estimated null.")


def repack(path, key, ref):
    v = read(path/'audit.json')
    check_hashes(v, wr.FILES)
    require(v['plan'] == wr.PLAN and v['key'] == key and v['policy'] == ref['policy']
            and v['correction'] == ref['frozen'], 'Identical policies')
    panels = wr.tape().reshape(-1,69)
    raw = rows(path/'rows.csv', v['local_sha256']['rows.csv'])
    raw.sort(key=lambda r:(int(r['path']),int(r['t'])))
    require(len(raw) == panels.size and all(
        (int(r['path']),int(r['t']))==divmod(i,69) and int(r['sign'])==panels.flat[i]
        for i,r in enumerate(raw)), 'Fixed panel')
    ledger = max(float(r['ledger']) for r in raw)
    floor = min(float(r['floor']) for r in raw)
    require([p['t'] for p in v['checks']] == wr.PLAN['probes'] and
            all(len(p['rows'])==4 for p in v['checks']), 'Fixed branch sample')
    probes = [r for p in v['checks'] for r in p['rows']]
    peak = max(max(abs(x) for x in r['raw'].values()) for r in probes)
    floor = min(floor,min(r['floor'] for r in probes))
    fee = max(abs(r['settlement']) for r in probes)
    out = dict(archive=digest(path/'audit.json'), rows=v['local_sha256']['rows.csv'],
               peak=peak, ledger=ledger, floor=floor, settlement=fee, total=panels.size, probes=len(probes))
    out['valid'] = accepted(out)
    z = np.array([[float(r[k]) for k in fo.pc.KEYS] for r in raw])
    return out, z.reshape(-1,69,z.shape[-1])


def accepted(u):
    return (u['probes']==20 and u['floor']>0. and max(u['peak'],u['ledger'])<=fo.fd.PLAN['limits'][0]
            and u['settlement']<=fo.fd.PLAN['limits'][1])


def describe(z, ref):
    a, _, c = fw.PLAN['window']
    p = z[:,a:c,0]
    quotes, windows = {}, {}
    for k, col in [('forward', 4),]:
        f = z[:,a:c,col]
        mat = fw.blocks((f-p)/p, (z[:, a+1:c+1,0]-f)/p)
        x, y = fw.ratios(mat)
        quotes[k] = dict(fw.summary(mat, ref), short=int(sum(x >= ref['ratio'][0])),
                         highest=float(x.max()), lowest=float(x.min()),
                         by_batch=[int(sum(u >= ref['ratio'][0])) for u in np.split(x,4)])
    flags = []
    for w, dates in fo.PLAN['calendars'].items():
        q, per = fo.pc.table(np.log(z), dates)
        flags.append(fo.pc.four(per))
        windows[w] = dict(cor=q['cor'], hits=q['count'], pooled=bool(fo.pc.four(q['cor'])))
    return dict(quotes=quotes, windows=windows, both_windows=int(sum(flags[0] & flags[1])))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == list(fw.inputs()), 'Rules')
    n = len(wr.tape().reshape(-1,69))
    for key, u in v['cases'].items():
        require(u['total'] == n*69 and u['valid'] == accepted(u), 'Count')
        if not u['valid']:
            require('economics' not in u, 'No selection')
            continue
        require(u['peak'] <= fo.fd.PLAN['limits'][0], 'Tolerance')
        d = u['economics']
        for quote in ['forward']:
            q = d['quotes'][quote]
            require(q['n'] == n and q['short'] == sum(q['by_batch']) and
                    0 <= q['both'] <= min(q['short'], q['signed']) and
                    q['signed'] <= q['size'] <= q['above_one'] <= n, 'Comparison')
            np.testing.assert_allclose(fw.ratios(np.array(q['sums'])),q['pooled'],atol=1.e-12)
        for w in fo.PLAN['calendars']:
            q = d['windows'][w]
            require(q['pooled'] == bool(fo.pc.four(q['cor'])) and
                    0 <= d['both_windows'] <= q['hits'] <= n, 'History counts')
    return v


def run(src, out):
    private_directory(out)
    ref = fw.threshold()
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), cases={})
    table = []
    for key, pair in fw.inputs().items():
        u, z = repack(src/key, key, pair[0])
        if u['valid']:
            u['economics'] = describe(z, ref)
        result['cases'][key] = u
        table.append(dict(key=key, valid=u['valid'], total=u['total'], peak=u['peak']))
    return finish(out, validate(result), {'tally.csv':table})


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--src', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    cfg = cli.parse_args()
    report = run(cfg.src, cfg.out)
    if cfg.publish:
        write_json(OUT, report)
