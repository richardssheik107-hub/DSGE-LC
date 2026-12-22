"""Paired finite histories against the tenth-slot shift diagnostics. No path selection."""
import argparse
import csv
from pathlib import Path

import numpy as np

from . import feed_shift as sh, feed_centering as ce
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

stream = ce.stream
FILES = list(dict.fromkeys([*sh.FILES, sh.OUT, *ce.FILES, ce.OUT, Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_feed_shift_paths_20261223.json'
METRICS = ['two', 'one', 'centered']
PLAN = dict(windows=sh.qa.PERIODS, slot=10, rules=stream.fs.RULES, metrics=METRICS,
            formulas=['FF-LL-BB', 'FF-PP', '(BB-FB)^2-c^2*(BB-FF+PP)*(FF+BB-2FB)'],
            units='Divide each product by that path and window PP before forming each statistic.',
            criterion='Signed >= market. Both windows must use the same corner before grouping mothers. '
                      '16 parent histories, each with 8 sign flips. Not a sampling probability or p-value.')


def scores(pp, bb, ff, ll, fb, c):
    require(np.min(pp) > 0., 'Positive current variance')
    b, f, l, h = (x/pp for x in (bb, ff, ll, fb))
    return dict(two=f-l-b, one=f-1., centered=(b-h)**2-c*c*(b-f+1.)*(f+b-2*h))


def targets():
    v = read(sh.OUT)
    check_hashes(v, sh.FILES)
    out = {}
    for w, d in v['windows'].items():
        z = d['slots'][PLAN['slot']-1]
        out[w] = scores(z['pp'], z['bb'], z['ff'], z['ll'], z['fb'], d['bound'])
    return out


def calculations(p, h, dates):
    lo, hi = dates
    change = np.diff(p, axis=1)
    l, r, f = (change[:, lo+i:hi+i] for i in (-2, -1, 0))
    b = h[:, lo:hi]-p[:, lo:hi]
    def center(x):
        return x-x.mean(1, keepdims=True)
    def dot(x,y):
        return np.sum(center(x)*center(y), axis=1)
    pp, bb, ff, ll, fb = dot(r,r), dot(b,b), dot(f,f), dot(l,l), dot(b,f)
    out = scores(pp, bb, ff, ll, fb, sh.envelope(hi-lo))
    require(np.isfinite(list(out.values())).all(), 'All paths')
    return out, ce.ratio(bb, fb, ff)


def counts(mask):
    require(mask.shape == (128,) and mask.dtype == bool, 'Paired sample')
    return dict(paths=int(mask.sum()), parents=int(mask.reshape(16,8).any(1).sum()))


def summarize(actual, thresholds):
    masks, report = {}, {}
    for w, v in actual.items():
        masks[w] = {k:v[k] >= thresholds[w][k] for k in METRICS}
        masks[w]['all'] = np.logical_and.reduce(list(masks[w].values()))
        masks[w]['two_and_centered'] = masks[w]['two'] & masks[w]['centered']
        report[w] = dict(hits={k:counts(a) for k,a in masks[w].items()},
                         ranges={k:[float(a.min()), float(np.median(a)), float(a.max())] for k,a in v.items()})
    report['both'] = {k:counts(masks['short'][k] & masks['extended'][k]) for k in masks['short']}
    return report


def levels(root, key, group):
    folder = root/'成组反号'/key
    require(group['passed'] and digest(folder/'audit.json') == group['archive'], 'Frozen audit')
    file = folder/'rows.csv'
    require(digest(file) == group['local']['rows.csv'], 'Recorded path file')
    grid = {}
    with file.open(encoding='utf-8-sig', newline='') as handle:
        for r in csv.DictReader(handle):
            idx = (r['tag'], int(r['path']), int(r['t']), int(r['sign']))
            require(idx not in grid and r['valid']=='True' and not r['error'], 'Unique valid point')
            grid[idx] = (float(r['spot']), float(r['forward']))
    order = [(tag,i,j,int(k)) for tag,tape in stream.fs.tapes() for i,row in enumerate(tape)
             for j,k in enumerate(row)]
    require(sorted(grid)==order and len(grid)==128*69, 'Every signed observation')
    levels = np.array([grid[k] for k in order])
    require(levels.min()>0. and np.isfinite(levels).all(), 'Prices')
    return np.log(levels).T.reshape(2,128,69)


def references():
    ref, control = read(stream.OUT), read(ce.OUT)
    check_hashes(ref, stream.FILES)
    check_hashes(control, ce.FILES)
    return ref['cases'], control['cases']


def validate(v):
    check_hashes(v, FILES)
    refs, _ = references()
    require(v['plan']==PLAN and list(v['cases'])==list(refs) and v['targets']==targets(), 'Scope')
    names = set(METRICS) | {'all','two_and_centered'}
    for key, case in v['cases'].items():
        require(refs[key]['passed'] and set(case)=={'short','extended','both'}, 'Paired windows')
        sets = [case[w]['hits'] for w in PLAN['windows']] + [case['both']]
        for group in sets:
            require(set(group)==names, 'Counts')
            for k, c in group.items():
                require(0<=c['parents']<=16 and c['parents']<=c['paths']<=8*c['parents'], 'Parent support')
                for unit in ('paths','parents'):
                    require(group['all'][unit]<=c[unit] and case['both'][k][unit]<=c[unit], 'Intersections')
        for w in PLAN['windows']:
            for k in METRICS:
                low, mid, high = case[w]['ranges'][k]
                n = case[w]['hits'][k]['paths']
                require(low<=mid<=high and (n==0)==(high<v['targets'][w][k])
                        and (n==128)==(low>=v['targets'][w][k]), 'Range')
    return v


def run(root, out):
    private_directory(out)
    refs, control = references()
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), targets=targets(), cases={})
    trace = []
    for key, group in refs.items():
        p, h = levels(root, key, group)
        actual = {}
        for w, dates in PLAN['windows'].items():
            actual[w], ratio = calculations(p,h,dates)
            old = control[key][w]
            for u, r in zip([min(ratio),np.median(ratio),max(ratio)], ['low','median','high'], strict=True):
                close(u, old[r], 1.e-11)
            trace.extend(dict(case=key,window=w,path=i,parent=i//8,**{k:z[i] for k,z in actual[w].items()})
                         for i in range(len(p)))
        v['cases'][key] = summarize(actual, v['targets'])
        print(key, v['cases'][key]['both'], flush=True)
    return finish(out, validate(v), {'paths.csv':trace})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for a in ('root', 'out'):
        p.add_argument('--'+a, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    record = run(args.root, args.out)
    if args.publish:
        write_json(OUT, record)
