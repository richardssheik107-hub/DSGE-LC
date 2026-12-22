"""Endpoint turnover in same-slot monthly returns. No trimming or recalibration."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_link as link
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months, private_directory,
                     read, require, write_json)

st, fr, qa = link.st, link.fr, link.qa
FILES = [*link.FILES, link.OUT, Path(__file__).resolve()]
OUT = VERIFY / 'lc_evidence_feed_shift_20261223.json'
PLAN = dict(windows=qa.PERIODS, slots=list(range(1, 11)), year_month='2024-06', focus=10,
            returns='Real log spot changes at a fixed trading-day slot. Shift both endpoints, no deletion.',
            models='Deterministic start, causal time-invariant first-order responses, equal iid arrivals each '
                   'date. Expected centered sample products only. Not a pathwise or statistical rejection.',
            anchor='Common stationary point, same arrival law back through the first simulation date.',
            units='Divide all second moments by same-window current-return variance PP.')


def envelope(n):
    """Project the centered innovation columns on the available centered basis lags."""
    require(n >= 2, 'Window')
    # Arrival j (1..n) surprises return row j-1. It only enters basis rows j or later.
    t = np.arange(n)[:, None]
    j = np.arange(1, n+1)[None]
    e = (t == j-1).astype(float)
    x = (t[:, :, None]-j[:, :, None] == np.arange(n-1)).astype(float)
    x = (x-x.mean(0)).reshape(-1, n-1)
    e = (e-e.mean(0)).ravel()
    q, r = np.linalg.qr(x)
    require(np.min(abs(np.diag(r))) > 1.e-10, 'Design rank')
    return float(np.linalg.norm(q.T@e)/np.linalg.norm(e))


def measure(row, n):
    """FF-PP consumes the first column of BB. FF-LL consumes the first two."""
    pp, bb, ff, ll, fb = np.asarray(row)[[qa.P, qa.B, qa.F, qa.L, qa.FB]]
    err = ff+bb-2*fb
    require(min(pp, bb, ff, ll, err) > 0., 'Variance')
    c = envelope(n)
    d = bb-ff+pp
    d2 = bb-ff+ll
    bound = None
    if d >= 0. and ff-bb+c*c*d >= 0.:
        bound = float((bb-c*c*d-c*np.sqrt(d*(ff-bb+c*c*d)))/np.sqrt(bb*ff))
    return dict(pp=float(pp), bb=float(bb), ff=float(ff), ll=float(ll), fb=float(fb),
                current_shift=float(pp-ll), forward_shift=float(ff-pp), both_shift=float(ff-ll),
                remaining_one=float(d), remaining_two=float(d2),
                nondecreasing=bool(min(pp-ll, ff-pp) >= -1.e-10),
                within_two=bool(d2 >= -1.e-10), corr=float(fb/np.sqrt(bb*ff)),
                corr_lower=bound, ratio=float(abs(bb-fb)/np.sqrt(d*err)) if d > 0. else None,
                within_one=bool(ff >= pp-1.e-10 and d >= -1.e-10
                                and (bb-fb)**2 <= c*c*d*err+1.e-10))


def endpoints(returns):
    """Attribute the shift using a common centered core. Contributions are not individual returns."""
    n = len(returns)-2
    pp = returns[1:-1].var(ddof=1)
    require(n > 2 and pp > 0., 'Rolling sample')
    # For R of length n-2 and pair A, SS(R+A)=SS(R)+SS(A)+2(n-2)/n*(mean(A)-mean(R))^2.
    core = returns[2:-2]
    factor = (n-1)*pp
    shared = ((core-core.mean())**2).sum()/factor
    def increment(y):
        dispersion = .5*(y[1]-y[0])**2
        shift = 2*(n-2)/n*(y.mean()-core.mean())**2
        return float((dispersion+shift)/factor)
    out, inc = increment(returns[:2]), increment(returns[-2:])
    close(shared+out, returns[:-2].var(ddof=1)/pp, 1.e-11)
    close(shared+inc, returns[2:].var(ddof=1)/pp, 1.e-11)
    # A second exact accounting: two consecutive replacements with each n-1 core held fixed.
    detail = []
    for j in (0, 1):
        mid = returns[j+1:j+n].mean()
        drop = (returns[j]-mid)**2/(n*pp)
        add = (returns[j+n]-mid)**2/(n*pp)
        detail.append((float(drop), float(add)))
    close(sum(v-u for u, v in detail), inc-out, 1.e-11)
    return dict(shared=float(shared), leaving=out, entering=inc,
                entering_fraction=float(inc/(shared+inc)), leaving_fraction=float(out/(shared+out))), detail


def maximum_linked(forms):
    """A single arrival has one scalar return surprise, even with three types of news."""
    B, F, P, H = (forms[:, k] for k in (qa.B, qa.F, qa.P, qa.FB))
    D, E, S = B-F+P, F+B-2*H, B-H
    lam, vec = np.linalg.eigh(E)
    e = vec[:, :, -1:]*np.sqrt(lam[:, -1:, None])
    # S = sym(a e'). Therefore |x'Sx|/sqrt(x'Dx*x'Ex) = |a'x|/sqrt(x'Dx)
    # wherever e'x != 0. Its supremum includes directions approaching the null plane.
    require(np.all(lam[:, -1] > 0.), 'Positive innovation')
    T = e.swapaxes(1, 2)
    a = (2*S@e-(T@S@e)/(T@e)*e)/(T@e)
    close(abs(E-e@T).max(), 0., 1.e-12)
    close(abs(S-(a@T+e@a.swapaxes(1, 2))/2).max(), 0., 1.e-12)
    require(np.linalg.eigvalsh(D).min() > 0., 'Positive shift')
    return float(np.sqrt((a.swapaxes(1, 2)@np.linalg.solve(D, a)).max()))


def model_checks(native, stages, links, w):
    """Test all independent columns and the linked quadratic forms. Rebuild the initial columns."""
    lo, hi = qa.PERIODS[w]
    n, cols, cases = hi-lo, 0, 0
    c = envelope(n)
    worst, linked_max, mismatch = 0., 0., 0.
    for k in fr.CASES:
        new = stages['cases'][k]
        v = np.vstack([p['cases'][k]['windows'][w]['moments'] for p in (native, stages)])
        cols += len(v)
        p, b, f, l, fb = v[:, [qa.P, qa.B, qa.F, qa.L, qa.FB]].T
        d, e = b-f+p, f+b-2*fb
        require(min(d.min(), e.min()) > 0., 'Positive projected basis and error variance')
        worst = max(worst, float(np.max(abs(b-fb)/np.sqrt(d*e))))
        require(min((p-l).min(), (f-p).min(), (b-f+l).min()) >= -1.e-12, 'Lag ordering')
        # Column 0 from the log-spot impulse is diff(price)[lo:hi]. Column 1 lags it one date.
        price = np.array(new['responses'])[:, :, fr.POINTS.index('spot')]
        delta = np.diff(price, axis=1)
        for offset, observed in [(0, f-p), (1, p-l)]:
            piece = delta[:, lo-offset:hi-offset].var(axis=1, ddof=1)
            mismatch = max(mismatch, float(max(abs(piece-observed[-len(piece):]))))
        forms = np.asarray(links['cases'][k]['windows'][w]['forms'])
        cases += len(forms)
        linked_max = max(linked_max, maximum_linked(forms))
        P, B, F, L = [forms[:, i] for i in (qa.P, qa.B, qa.F, qa.L)]
        for matrix in (F-P, P-L, B-F+L):
            require(np.linalg.eigvalsh(matrix).min() >= -1.e-12, 'Shift PSD')
    require(max(worst, linked_max) <= c+1.e-10 and mismatch < 1.e-12, 'First-order shift')
    return dict(columns=cols, triples=cases, maximum=worst, linked=linked_max, first_columns_error=mismatch)


def sources():
    checked = []
    for module in (qa, fr, st, link):
        v = read(module.OUT)
        check_hashes(v, module.FILES)
        checked.append(v)
    return checked


def validate(report):
    check_hashes(report, FILES)
    stock, native, stages, links = sources()
    require(report['plan'] == PLAN and list(report['windows']) == list(qa.PERIODS), 'Scope')
    for w, (lo, hi) in qa.PERIODS.items():
        rec, n = report['windows'][w], hi-lo
        close(rec['bound'], envelope(n), 1.e-13)
        require(len(rec['slots']) == 10, 'Ten calendar slots')
        for got, row in zip(rec['slots'], stock['sessions'][w]['common_last'], strict=True):
            for key, wanted in measure(row, n).items():
                if type(wanted) is float:
                    close(got[key], wanted, 1.e-11)
                else:
                    require(got[key] == wanted, 'Slot status')
        actual = model_checks(native, stages, links, w)
        for k, val in actual.items():
            close(rec['verification'][k], val, 1.e-12)
        dates = months('2024-05', '2025-09')[:n+2]
        require(rec['leaving'] == dates[:2] and rec['entering'] == dates[-2:], 'Rolling dates')
        pair = rec['pair']
        focus = rec['slots'][PLAN['focus']-1]
        close(pair['entering']+pair['shared'], focus['ff'], 1.e-10)
        close(pair['leaving']+pair['shared'], focus['ll'], 1.e-10)
        close(pair['entering_fraction'], pair['entering']/focus['ff'], 1.e-10)
        close(pair['leaving_fraction'], pair['leaving']/focus['ll'], 1.e-10)
    return report


def run(base, out):
    private_directory(out)
    stock, native, stages, links = sources()
    bridge = qa.bridge
    price, spread, _ = bridge.load(base, base/'排产时点_20261220/库存口径/正式',
                                    bridge.tp.validate(read(bridge.tp.OUT)))
    v = dict(plan=PLAN, windows={}, sha256_lf=fingerprints(FILES))
    private = []
    for w, (lo, hi) in qa.PERIODS.items():
        n = hi-lo
        calendar = months('2024-05', '2025-09')[:n+2]
        slots = []
        for slot, row in enumerate(stock['sessions'][w]['common_last']):
            series = np.diff(price[4:7+n, slot])
            lag, p, f = series[:-2], series[1:-1], series[2:]
            b = spread[5:5+n, slot]
            cov = np.cov([p, b, f, lag])
            cov /= cov[0, 0]
            for (i, j), col in zip([(0,0),(1,1),(2,2),(3,3),(2,1)], [qa.P,qa.B,qa.F,qa.L,qa.FB], strict=True):
                close(cov[i,j], row[col], 1.e-10)
            z = measure(row, n)
            slots.append(z)
            pair, details = endpoints(series)
            for j, (drop, add) in enumerate(details):
                close(add-drop, z[['current_shift','forward_shift'][j]], 1.e-10)
                private.append(dict(window=w, slot=slot+1, from_month=calendar[j], to_month=calendar[j+n],
                                    old=drop, new=add, difference=add-drop))
            if slot+1 == PLAN['focus']:
                focus = pair
        v['windows'][w] = dict(slots=slots, bound=envelope(n), pair=focus,
                               leaving=calendar[:2], entering=calendar[-2:],
                               verification=model_checks(native, stages, links, w))
        print(w, slots[-1], focus, flush=True)
    return finish(out, validate(v), {'replacements.csv': private})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = run(args.base, args.out)
    if args.publish:
        write_json(OUT, result)
