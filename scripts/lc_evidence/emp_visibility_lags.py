"""Secondary #337 diagnostic. Keep all 21 contemporaneous terms, exhaust all lag subsets."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_visibility as v
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

DOC = ROOT/'references/lc_evidence_emp_visibility_lags_20261225.json'
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*v.FILES, v.OUT, DOC, Path(__file__).resolve()]))
PLAN = read(DOC)


def weights(mask):
    require(mask in PLAN['masks'] and PLAN['fields']==v.e.LABELS[21:], 'Lag ordering')
    return np.r_[np.ones(21), [(mask >> j) & 1 for j in range(4)]]


def minimal(cases):
    return [k for k in PLAN['masks'] if cases[k]=='separated'
            and all(cases[j]=='overlap' for j in PLAN['masks'] if j!=k and (j & k)==j)]


def run(folder, src, out):
    private_directory(out)
    require(digest(v.DOC, True)==PLAN['main_lf'] and digest(v.e.OUT, True)==PLAN['span_lf'],
            'Unchanged support')
    v.validate(read(v.OUT))
    res, witness, logs, minimal_sets = [], [], [], {}
    models = [v.e.S.sp.load(folder, i) for i in range(37)]
    prior = v.e.S.validate(read(v.e.S.OUT))
    require([z['artifact'] for z, _ in models]==[z['artifact'] for z in prior['records']],
            'Unchanged responses')
    for key in PLAN['periods']:
        data = v.source(src, key)
        pool, _ = v.population([z for _, z in models], data, v.PLAN['periods'][key])
        ops, _ = v.tools(pool, 'dynamic', 'free')
        cases = {}
        for mask in PLAN['masks']:
            # Zero-out the same coordinates on both sides. All six diagonal
            # moments and hence all normalizations and all lifts are unchanged.
            use = weights(mask)
            projected = {k:data[k]*use for k in ('M', 'wide')}
            groups = {d:(tags, A*use[None, :, None, None], B)
                      for d, (tags, A, B) in ops.items()}
            r, w, steps = v.search(groups, projected, 'dynamic', 'wide')
            tag = dict(period=key, block='dynamic', share='free', target='wide', mask=mask)
            res.append(dict(tag, **r))
            witness.append(dict(tag, **w))
            logs.extend([dict(tag, **item) for item in steps])
            cases[mask] = r['result']
            print(key, mask, r['result'], r['lower'], r['upper'], flush=True)
        minimal_sets[key] = minimal(cases)
    file = out/'witness.json'
    write_json(file, witness)
    info = dict(plan=PLAN, sha256_lf=fingerprints(FILES), reports=res, minimal=minimal_sets,
                witness=digest(file), structural_estimation=False, follow_up=True)
    return finish(out, info, {'iterations.csv':logs})


def validate(cert):
    check_hashes(cert, FILES)
    ref = v.validate(read(v.OUT))
    require(cert['plan']==PLAN and cert['follow_up'] and not cert['structural_estimation']
            and len(cert['witness'])==64 and len(cert['reports'])==32, 'Scope')
    for key in PLAN['periods']:
        boxes = [r for r in cert['reports'] if r['period']==key]
        require([r['mask'] for r in boxes]==list(range(16)), 'All subsets')
        require(cert['minimal'][key]==minimal([r['result'] for r in boxes]), 'Minimality')
        for mask, r in enumerate(boxes):
            lo, hi = r['lower'], r['upper']
            w = np.array(r['weight'])
            require((r['block'], r['target'], r['share'])==('dynamic', 'wide', 'free')
                    and lo<=hi+v.TOL and 0<=hi and np.isfinite([lo, hi]).all()
                    and r['result']==v.outcome(lo, hi) and np.linalg.norm(w, 1)<=1.+v.TOL
                    and abs(w*(1.-weights(mask))).max()<v.TOL
                    and abs(lo+r['empirical']-min(r['report'], r['spectral']))<v.TOL,
                    'Lag subset bound')
            for a in boxes:
                if (mask & a['mask'])==mask:
                    require(lo<=a['upper']+v.TOL, 'Nested restrictions')
        for mask, scope in [(0, 'all'), (15, 'dynamic')]:
            b, = [s for s in ref['reports'] if s['period']==key and s['target']=='wide'
                  and s['share']=='free' and s['block']==scope]
            a = boxes[mask]
            require(max(a['lower'], b['lower'])<=min(a['upper'], b['upper'])+v.TOL,
                    'Endpoint agreement')
    return cert


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('folder','src','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    cert = validate(run(args.folder, args.src, args.out))
    if args.publish:
        write_json(OUT, cert)
    else:
        require(cert==read(OUT), 'Replication')
