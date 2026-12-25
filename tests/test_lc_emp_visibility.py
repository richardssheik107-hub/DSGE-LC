"""Independent replay of primal combinations and lower bounds for both #337 exercises.

The local check never calls the execution-time projection, compressed Gram
operators or search. It works on dated responses and uncompressed samples.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations_with_replacement
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_visibility as v, emp_visibility_lags as lag
from scripts.lc_evidence.record import VERIFY, digest, read, require

PAIRS = list(combinations_with_replacement(range(6), 2))
DIAGONAL = [PAIRS.index((j, j)) for j in range(6)]
LAGS = [(2, 1), (0, 0), (3, 0), (1, 1)]
AGES = [20, 42, 64, 86]


def columns(record):
    block = record['block']
    count = 4 if block=='market' else 6
    use = [j for j, (a, b) in enumerate(PAIRS) if max(a, b)<count]
    if block=='dynamic':
        use.extend([21, 22, 23, 24])
    mask = np.ones(len(use))
    if 'mask' in record:
        mask[21:] = [int(bool(record['mask'] & b)) for b in [1, 2, 4, 8]]
    return count, use, mask


def normalized(record, data):
    k, use, mask = columns(record)
    denominator = data[:, DIAGONAL[:k]].mean(axis=1)
    live = denominator>1.e-24
    require(np.max(abs(data[~live][:, use]), initial=0.)<1.e-20, 'Discarded null terms')
    return data[live][:, use]*mask/denominator[live, None], np.flatnonzero(live)


def signals(rule, n):
    """Move the observation rows instead of propagating the shock columns."""
    z = rule['M']
    rows = []
    for _ in range(n+max(AGES)):
        rows.append(z@rule['W'])
        z = z@rule['T']
    H = np.array(rows)
    require(np.max(abs(H[:, :, 3]))<1.e-12, 'Null collateral')
    return np.delete(H, 3, axis=2)


def levels(H, n, t, stock, sd):
    """Forecast observations using a full diagonal tape; suppress the impact before differencing."""
    out = []
    for omit in (False, True):
        k = H.copy()
        if omit:
            k[0, 5:7] = 0.
        z = np.stack([k[:, 5], k[:, 4], k[:, 7+stock], k[:, 6]-k[:, 5],
                      k[:, 0]-k[:, 3], k[:, 1]-k[:, 2]], axis=1)
        path = np.zeros((n, n+t, 6, H.shape[-1]))
        for i in range(n):
            age = t+i
            path[i, :age+1] = z[age::-1]
        x = np.diff(path, axis=0)
        x[:, :, 3] = path[1:, :, 3]
        out.append(x/sd[:, None])
    return out


def centered(x):
    return (x-x.mean(axis=0))/np.sqrt(len(x)-1)


def point(x, a, direction):
    """Direct finite-sample moment of a physical direction, without a lifting matrix."""
    y, z = (r@direction for r in x)
    block = np.concatenate([np.sqrt(1.-a)*y, np.sqrt(a)*z], axis=1)
    same = centered(block).reshape(-1, 6)
    left, right = [centered(q).reshape(-1, 6) for q in (block[:-1], block[1:])]
    f, g = same.T@same, left.T@right
    return np.array([f[u] for u in PAIRS]+[g[u] for u in LAGS])


def operators(x, k, a):
    """Uncompressed direct QR on the dated early / late observation rows."""
    parts = [np.sqrt(c)*z[:, :, :k] for c, z in zip((1.-a, a), x, strict=True) if c>0.]
    X = np.concatenate(parts, axis=1)
    d = X.shape[-1]
    Y = centered(X)
    upper = np.linalg.qr(Y.reshape(-1, d), mode='r')
    lift = np.linalg.solve(upper, np.sqrt(k)*np.eye(d))
    ZZ = (Y@lift).reshape(-1, k*d)
    full = (ZZ.T@ZZ).reshape(k, d, k, d).transpose(0, 2, 1, 3)
    gap = np.max(abs(sum(full[i,i] for i in range(k))/k-np.eye(d)))
    require(gap<1.e-8, 'Independent QR normalization')
    result = [full[i,j] for i,j in PAIRS if i<k and j<k]
    if k==6:
        L, R = [(centered(z)@lift).reshape(-1, k*d) for z in (X[:-1], X[1:])]
        lead = (L.T@R).reshape(k,d,k,d).transpose(0,2,1,3)
        result.extend(lead[i,j] for i,j in LAGS)
    M = np.stack(result)
    return .5*(M+M.transpose(0,2,1)), float(gap)


def read_results(root, mod):
    cert = mod.validate(read(mod.OUT))
    require(read(root/'audit.json')==cert and digest(root/'witness.json')==cert['witness']
            and all(digest(root/name)==sha for name, sha in cert['local_sha256'].items()),
            'Unmodified files')
    witness = read(root/'witness.json')
    return list(zip(cert['reports'], witness, strict=True))


def restore(records, data):
    """Primal inputs. Store physical rays for evaluation against the corresponding policy only."""
    rays = defaultdict(list)
    model, observed, lower, test_mats = [], [], [], defaultdict(list)
    err = 0.
    for j, (r, w) in enumerate(records):
        require(all(w.get(k)==r.get(k) for k in ('period','block','share','target','mask')),
                'Same design index')
        k, use, mask = columns(r)
        truth, iv = normalized(r, data[r['target']])
        require(len(iv)==(1 if r['target']=='primary' else
                (644 if r['period']=='prior' else 540)), 'Exact quote support')
        price = np.asarray(r['weight'])
        err = max(err, abs(np.max(truth@price)-r['empirical']))
        errors, ix = normalized(r, data['M'][-6:])
        err = max(err, abs(np.min(errors@price)-r['report']))
        lower.append(np.inf)
        masses = np.array([p['mass'] for p in w['model']])
        y = np.array(w['market'])
        require(len(masses)==r['sources'] and len(y)==r['records'] and
                min(masses.min(), y[:,1].min())>=0 and (y[:,0]>=0).all() and
                (y[:,0]<len(truth)).all() and np.all(y[:,0]==y[:,0].astype(int)) and
                max(abs(masses.sum()-1.), abs(y[:,1].sum()-1.))<1.e-10, 'Positive convex weights')
        # Retain the four excluded lag terms in a copy of each feasible
        # mixture. Only declared terms participate in its discrepancy.
        if 'mask' in r:
            full = dict(r, mask=15)
            truth, _ = normalized(full, data[r['target']])
            errors, ix = normalized(full, data['M'][-6:])
        model.append(np.zeros(len(use)))
        observed.append(y[:,1]@truth[y[:,0].astype(int)])
        angles = [0., 1.] if r['share']=='free' else [r['share']]
        for p in w['model']:
            if 'report' in p:
                pos, = np.flatnonzero(ix==p['report'])
                model[j] += p['mass']*errors[pos]
            else:
                i, stock, t, a = p['group']
                direction = np.array(p['direction'])
                require(a in angles and abs(direction@direction-1.)<1.e-10, 'Raw directions')
                rays[i,stock,t].append((j, p['mass'], direction, a))
        for a in angles:
            coeff = np.zeros(10 if k==4 else 25)
            coeff[:len(use)] = price*mask
            test_mats[k,a].append((j, coeff))
    return rays, model, observed, np.array(lower), test_mats, err


def recompute(folder, src, records):
    pre = v.e.validate(read(v.e.OUT))
    models = [v.e.S.sp.load(folder,i)[1] for i in range(37)]
    checks = []
    for key, n in (('prior',22), ('extended',26)):
        cases = [(r,w) for r,w in records if r['period']==key]
        f = src/(key+'.npz')
        require(digest(f)==pre['archive'][key], 'Original 333 data')
        with np.load(f, allow_pickle=False) as arrays:
            data = dict(arrays)
        rays, model, truth, bounds, groups, worst = restore(cases, data)
        factor_error = 0.
        batches = {}
        for tag, entries in groups.items():
            rows, coeff = zip(*entries, strict=True)
            batches[tag] = np.array(rows), np.stack(coeff)
        for index, rule in enumerate(models):
            H = signals(rule, n)
            for stock in range(3):
                for t in AGES:
                    x = levels(H, n, t, stock, data['sd'])
                    for j, mass, direct, late in rays.pop((index,stock,t), []):
                        rec = cases[j][0]
                        if 'mask' in rec:
                            rec = dict(rec, mask=15)
                        u, active = normalized(rec, point(x, late, direct)[None])
                        require(len(active)==1, 'Positive physical direction')
                        model[j] += mass*u[0]
                    for (k, late), (offsets, W) in batches.items():
                        operators_, error = operators(x, k, late)
                        factor_error = max(factor_error, error)
                        mats = np.einsum('sa,abc->sbc', W, operators_)
                        bounds[offsets] = np.minimum(bounds[offsets], np.linalg.eigvalsh(mats)[:,0])
            if index in (0,12,24,36):
                print('Independent QR and market mixtures', key, index+1, flush=True)
        require(not rays and len(cases)==52, 'Full replay')
        for j, (res, _) in enumerate(cases):
            gap = np.max(abs((truth[j]-model[j])*columns(res)[2]))
            error = max(abs(bounds[j]-res['spectral']), abs(gap-res['upper']),
                        abs(min(bounds[j], res['report'])-res['empirical']-res['lower']))
            worst = max(worst, error)
            require(error<1.e-7, 'Raw replay '+str((key, j, error)))
        require(worst<1.e-7, 'Independent market / support checks')
        # Conditional direction of each missing lag. A lower certificate
        # and a concrete proper-subset witness use different convex mixtures.
        subset = {r['mask']:j for j,(r,_) in enumerate(cases) if 'mask' in r}
        for m in lag.minimal({s:cases[j][0]['result'] for s,j in subset.items()}):
            rec = cases[subset[m]][0]
            for bit in range(4):
                if not (m & (1<<bit)):
                    continue
                left = subset[m^(1<<bit)]
                omitted = 21+bit
                delta = model[left]-truth[left]
                w = np.asarray(rec['weight'])
                q = w[omitted]
                require(abs(q)>1.e-10 and q*delta[omitted]>=rec['lower']-1.e-7,
                        'Sign and gap implied by the separating weight')
                print(key, 'minimal mask', m, 'term', lag.PLAN['fields'][bit],
                      'signed bound', rec['lower']/q, 'omission witness', delta[omitted],
                      'remaining gap', np.max(abs(delta*columns(cases[left][0])[2])), flush=True)
        checks.append((key, worst, factor_error))
    print('Verified 104 bounds', checks)


def local(folder, src, root, subset):
    records = read_results(root, v)+read_results(subset, lag)
    recompute(folder, src, records)


class Visibility(unittest.TestCase):
    def test_certificates(self):
        result = v.validate(read(v.OUT))
        extra = lag.validate(read(lag.OUT))
        self.assertEqual(len(result['reports'])+len(extra['reports']), 104)
        for r in result['reports']:
            if r['share']=='free' and r['target']=='wide':
                self.assertEqual(r['result'], 'separated' if r['block']=='dynamic' else 'overlap')
        self.assertEqual(extra['minimal'], {'prior':[2], 'extended':[14]})

    def test_reject_mutation(self):
        cert = deepcopy(read(v.OUT))
        cert['reports'][0]['share'] = 0.
        with self.assertRaises(ValueError):
            v.validate(cert)
        cert = deepcopy(read(lag.OUT))
        cert['reports'][0]['weight'][-1] = .3
        with self.assertRaises(ValueError):
            lag.validate(cert)

    def test_compare_335(self):
        before = read(VERIFY/'lc_evidence_emp_covariance_20261225.json')
        baseline = [r for r in read(v.OUT)['reports'] if r['share']==0.]
        self.assertEqual(len(baseline), 12)
        for r in baseline:
            other, = [s for s in before['reports'] if all(s[k]==r[k]
                      for k in ('period', 'target', 'block'))]
            self.assertLessEqual(max(r['lower'], other['lower']),
                                 min(r['upper'], other['upper'])+1.e-7)

    def test_quote_timing(self):
        h = np.zeros((9,17,3))
        h[0,5,0], h[0,6,0], h[0,4,0] = 2., 2.5, .7
        h[1,5,0], h[1,6,0] = 1.3, 1.6
        early, late = v.projected(h, 2, 7, np.ones(6), 0)
        self.assertEqual(early[0,3,0,0], 2.)
        self.assertEqual(late[0,3,0,0], 0.)
        self.assertEqual(early[1,3,0,0], 1.3-2.)
        self.assertEqual(late[1,3,0,0], 1.3)
        self.assertEqual(late[0,3,3,0], 0.)
        self.assertEqual(late[1,3,3,0], 1.6-1.3)
        self.assertEqual(late[0,3,1,0], .7)

    def test_mix_before_normalizing(self):
        rng = np.random.default_rng(173)
        h = rng.normal(size=(19,17,5))
        h[0,5:7] *= 20.
        sd = rng.uniform(.25, 2., size=6)
        x = levels(h, 5, 14, 1, sd)
        early, late = v.projected(h, 14, 5, sd, 1)
        np.testing.assert_allclose(early, x[0])
        np.testing.assert_allclose(late, x[1])
        direction = rng.normal(size=5)
        for a in [0., .25, .5, .75, 1.]:
            p = point(x, a, direction)
            m = p/p[DIAGONAL].mean()
            M, lift, _ = v.normalize(v.raw_maps(early), v.raw_maps(late), 'dynamic', a)
            u = np.linalg.solve(lift, direction)
            np.testing.assert_allclose((u@M)@u/(u@u), m, rtol=1.e-10, atol=1.e-10)
            N, _ = operators(x, 6, a)
            w = rng.normal(size=25)
            np.testing.assert_allclose(np.linalg.eigvalsh(np.einsum('k,kab->ab', w, N)),
                np.linalg.eigvalsh(np.einsum('k,kab->ab', w, M)), atol=1.e-10)

    def test_rank_and_partial_results(self):
        p = v.raw_maps(np.ones((5, 8, 6, 3)))
        with self.assertRaises(ValueError):
            v.normalize(p, p, 'dynamic', .5)
        self.assertEqual(v.outcome(0., 1.), 'unresolved')
        # An inconclusive proper subset cannot justify minimality.
        labels = ['overlap']*16
        labels[1], labels[3] = 'unresolved', 'separated'
        self.assertEqual(lag.minimal(labels), [])


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path, sys.argv[2:]))
    else:
        unittest.main()
