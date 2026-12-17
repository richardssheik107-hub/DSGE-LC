"""One common offline correction to the frozen R7C expansion.
Linearize the full equilibrium operator, including feedback through tomorrow's
settled wealth and all controls. No time or path index enters the policy.
"""
from pathlib import Path

from .record import HERE, audit, digest, fingerprints, private_directory, read, rows, write_json
from . import domains

import numpy as np

from . import collocate, rational
from .rational import js, st
from .record import require

# Today's Q,C,J change tomorrow's Q-,C- and last construction stock.
# Settlement, bonds and old contracts change only the final three coordinates.
DIMS = [3, 4, 7, 10, 11, 12]
K = 8


def slopes(m):
    """Exact derivatives of the four homogeneous numerator tables."""
    for n, table in zip((7, 5, 3, 1), m.tables, strict=True):
        loc = js.addresses(1, n-1)[DIMS]
        mult = np.array([1 + (js.indices(n-1) == d).sum(1) for d in DIMS])
        yield (table[:, loc] * mult).reshape(m.nu * len(DIMS), -1)


def parent(m, x, diff):
    """Recover reduced state and derivative of pre-settlement decisions."""
    z = np.ones((len(x), m.dim))
    z[:, :-1] = ((x - m.base) / m.widths)[:, st.KEEP]
    ke = x[:, 6] + x[:, 9:11] @ m.p.ramp_weights
    z[:, 5] = m.k0 * (1 - m.k0 / ke) / m.widths[6]
    w = m.widths[12:14]
    orig = z[:, 11:13] + m.base[m.hslice] * (m.base[m.findex] - x[:, m.findex, None]) / w
    extra = (x[:, m.hslice] - m.base[m.hslice]) / w
    z[:, 11:13] = orig
    for _ in range(2):
        pr = m.c0.spot * (1 + m.evaluate(z, True)[:, 0])
        z[:, 11:13] = orig + extra * (pr - x[:, m.findex])[:, None]
    for j, n in enumerate((7, 5, 3, 1)):
        y = rational.evaluate_table(z, m.tables[j], n)
        grad = (st.eval_matrix(z, diff[j], n-1) if n > 1 else
                np.broadcast_to(diff[j].T, (len(x), diff[j].shape[0])))
        grad = grad.reshape(len(x), m.nu, -1)
        if j == 0:
            det = 1 + y[:, rational.OWNERS]
            require(det.min() > 0, "Consumption denominator")
            d = det.prod(1, keepdims=True)
            log_d = (grad[:, rational.OWNERS] / det[:, :, None]).sum(axis=1)
            val, g = y, grad
        else:
            power = 2*j-1
            val += y / d**power
            g += (grad - power*y[:, :, None]*log_d[:, None, :]) / d[:, :, None]**power
    val += m.offset / d**7
    g -= 7*(m.offset/d**7)[:, :, None]*log_d[:, None, :]
    # Implicit derivative through P in the settlement coordinates (the
    # actual policy still uses exactly two substitutions, checked ex post).
    a = (g[:, :, -2:] @ extra[:, :, None])[:, :, 0] * m.c0.spot
    a /= (1 - a[:, 4:5])
    return val, z, det, g + a[:, :, None]*g[:, 4:5, :], a


def recover(m, x, y):
    h = y[:, -2:] + m.base[m.hslice]
    pos = m.positive_anchor * (1+y[:, :-2])
    return m.recover(x, pos, np.c_[h, -h.sum(axis=1)])


def kernel(m, x, diff):
    n = len(x)
    v, z, det, _, a = parent(m, x, diff)
    data = recover(m, x, v)
    nx = m.successors(x, data)[:, ::2, :].reshape(-1, m.ns)
    u, zp, dp, g, ap = parent(m, nx, diff)
    eps = 1e-20

    def equations(now, future):
        curr = recover(m, x, v + now + a*now[:, 4:5])
        new = m.successors(x.astype(now.dtype), curr)[:, ::2].reshape(-1, m.ns)
        delta = (new - nx)[:, [4,5,8,11,12,13]]
        delta[:, -2:] += (
            (new[:, m.hslice] - nx[:, m.hslice]) *
            (m.c0.spot*(1+u[:, 4:5])-nx[:, m.findex, None])
            - nx[:, m.hslice]*(new[:, m.findex, None]-nx[:, m.findex, None])
        )
        delta /= m.widths[[4,5,8,11,12,13]]
        y = u + np.einsum("nuk,nk->nu", g, delta) + future + ap*future[:, 4:5]
        nxt = recover(m, new, y)
        f = {k: val.reshape((n,K)+val.shape[1:]) for k, val in nxt.items()}
        return m.conditions(x, curr, f, scaled=False, probabilities=m.prob[::2]*2).reshape(n, m.nu)

    zero = np.zeros_like(v)
    blank = np.zeros_like(u)
    raw = equations(zero, blank)
    d = np.zeros((n, m.nu, K+1, m.nu))
    for j, col in enumerate(np.eye(m.nu)*1j*eps):
        d[:, :, 0, j] = equations(col[None], blank).imag / eps
        # Holdings chosen tomorrow do not enter current optimality conditions.
        if j < m.npositive:
            for b in range(K):
                change = blank.astype(complex)
                change[b::K] = col
                d[:, :, b+1, j] = equations(zero, change).imag / eps
    def paired(t, tp):
        return np.concatenate((t[:, None], tp.reshape(n,K,-1)), axis=1)
    return raw, d, paired(z,zp), paired(det,dp)


def linearize(m, x):
    diff = list(slopes(m))
    blocks = [kernel(m, x[i:i+12], diff) for i in range(0, len(x), 12)]
    return tuple(np.concatenate(rr) for rr in zip(*blocks, strict=True))

def basis(z, det):
    i, d, f = det.T
    u = i*d*f
    v = 1/u**5
    factors = np.stack([v*u**k for k in [-2,0,2,3]], axis=1)
    other = np.column_stack([np.ones(len(z)),z[:,:11],(1-f)*8, (1-d)*10,
        z[:,0]*z[:,1],z[:,0]*z[:,2],z[:,1]*z[:,2],z[:,:3]**2,z[:,:3]*z[:,5:6],
        z[:,:3]*(1-f[:,None]),z[:,:3]*(1-d[:,None]), (1-f)**2,(1-d)**2,(1-f)*(1-d)])
    return (factors[:, :, None]*other[:, None,:]).reshape(len(z),-1)


def enrich(z, det):
    i, d, f = det.T
    u = i*d*f
    y = np.column_stack([z[:,:10],1-d,1-f])
    p,q = np.triu_indices(y.shape[1])
    # Cross-products not already in the common basis.
    keep = ((p < 3) & (np.isin(q,[0,1,2,5,10,11]))) | (p>=10)
    sq = y[:,p[~keep]]*y[:,q[~keep]]
    return np.hstack([sq / u[:,None]**k for k in (3,5,7)])


class Candidate(rational.Rational):
    def __init__(self, m, weights):
        super().__init__(m, m.tables, m.offset)
        self.weights = weights
        self.weights.setflags(write=False)

    def evaluate(self, z, only_price=False):
        det = rational.evaluate_table(z, self.price_only if only_price else self.tables[0], 7)
        levels = 1 + (det[:, 1:] if only_price else det[:, rational.OWNERS])
        require(np.min(levels) > 0, "Nonpositive denominator")
        d = levels.prod(axis=1, keepdims=True)
        idx = slice(4, 5) if only_price else slice(None)
        output = det[:, :1].copy() if only_price else det
        for j, u in enumerate(rational.POWERS, 1):
            output += rational.evaluate_table(z, self.tables[j][idx], 7 - 2*j) / d**u
        shift = basis(z, levels) @ self.weights[:128, idx]
        if not only_price:
            shift[:, [8,10]] += enrich(z, levels) @ self.weights[128:, [8,10]]
        return output + self.offset[idx]/d**7 + shift

def matrix(lin):
    raw, d, z, det = lin
    b = basis(z.reshape(-1,14), det.reshape(-1,3)).reshape(*z.shape[:2], -1)
    j = np.einsum('nevj,nvk->nekj',d,b,optimize=True).reshape(len(raw),18,-1)
    add = enrich(z.reshape(-1,14),det.reshape(-1,3)).reshape(*z.shape[:2],-1)
    e=np.einsum('nevj,nvk->nekj',d[:,:,:, [8,10]],add,optimize=True).reshape(len(raw),18,-1)
    return np.concatenate([j,e], axis=-1).reshape(len(raw)*18, -1)


def unroll(coef):
    extra = coef[128*18:].reshape(-1,2)
    w = np.zeros((128+len(extra), 18))
    w[:128] = coef[:128*18].reshape(-1,18)
    w[128:, [8,10]] = extra
    return w


def train(lin, ridge):
    from scipy.linalg import cho_factor, cho_solve
    mat = matrix(lin)
    scale = np.linalg.norm(mat,axis=0)
    scale[:128*18].reshape(-1,18)[:,16:] *= 1e5
    mat /= scale
    gram = mat.T @ mat
    gram.flat[::len(gram)+1] += ridge
    left = cho_factor(gram)

    def update(raw):
        w = cho_solve(left, -mat.T@raw.ravel())
        err = raw + (mat @ w).reshape(raw.shape)
        return unroll(w/scale), float(abs(err).max())
    return update
def branches(m,x):
    return np.concatenate([m.successors(xx, m.controls(None,xx))[:,::2].reshape(-1,m.ns)
                           for xx in np.array_split(x, max(1,len(x)//20))])

def additional(m,x):
    return branches(m,x.reshape(8,69,-1)[:,[17,28,39,49,56,62,66,68]].reshape(-1,m.ns))

def continuation(m, x):
    start = x.reshape(8,69,-1)[:,[26,40,52,60,65,68]]
    # Four independent continuations per development node, keep months 2,5,9
    points = np.repeat(start.reshape(-1,m.ns), 4, axis=0)
    gen = np.random.default_rng(2026121791)
    add = []
    for h in range(1,10):
        ids = gen.integers(m.branch_count,size=len(points))
        a = m.controls(None,points)
        pts = m.successors(points,a)
        points = pts[np.arange(len(points)),ids]
        if h in (2,5,9):
            add.append(points)
    return np.vstack(add)
def turnback(m,x):
    points=x.reshape(8,69,-1)[:,[22,35,47,55,60,64]].reshape(-1,17)
    add=[]
    for h in range(1,21):
        ids = 15-2*np.repeat(np.arange(8),6)
        points=m.successors(points,m.controls(None,points))[np.arange(len(points)),ids]
        if h in (2,4,7,12,20):
            add.append(points)
    rnd=np.random.default_rng(2026121701)
    points=np.tile(m.base,(8,1))
    points[:,:4]=m.eps[rnd.integers(16,size=8)] * .01
    for h in range(69):
        if h%3==0:
            add.append(points)
        points=m.successors(points,m.controls(None,points))[np.arange(8),rnd.integers(16,size=8)]
    return np.vstack(add)

def reduced(m, x):
    """All 16 draws in the nonlinear re-evaluation. Exploit slack kappa pairs."""
    blocks = []
    for start in range(0, len(x), 16):
        xx = x[start:start+16]
        a = m.controls(None, xx)
        nx = m.successors(xx, a)
        levels, h, _ = m.adjusted(nx[:, ::2].reshape(-1,m.ns))
        b = m.recover(nx.reshape(-1,m.ns), levels.repeat(2,axis=0), h.repeat(2,axis=0))
        f = {k: val.reshape((len(xx),16)+val.shape[1:]) for k,val in b.items()}
        blocks.append(m.conditions(xx, a, f, scaled=False).reshape(-1,18))
    return np.vstack(blocks)


def nodes(m, history):
    parent_info = domains.verify()["parts"]["corners"]
    records = rows(history, parent_info["local_sha256"]["history.csv"])
    x = np.array([[float(row[f'state{j}']) for j in range(17)]
                  for row in records if int(row["innovation"])%2 == 0])
    return np.vstack([m.base, x[2::3], additional(m,x), continuation(m,x), turnback(m,x)])


FILES = [*domains.FILES, audit("domains"), Path(__file__).resolve(),
         *(HERE.parents[1]/"model/dsge"/f for f in ("local_projection.py","residuals.py",
             "state.py","parameters.py","steady_state.py","economy.py","shocks.py"))]


def original(src, pol):
    m, rec = collocate.load(src, pol)
    parent = domains.verify()
    require(rec == parent["policy"] and digest(pol/"policy.json") == parent["parts"]["corners"]["policy"],
            "Wrong parent")
    require(m.branch_count == 16 and np.all(m.prob == 1/16)
            and tuple(m.p.shock_scales) == (0.01,)*4, "Wrong shock law")
    return m


def freeze(src, pol, history, output):
    import scipy
    folder = private_directory(output)
    hashes = fingerprints(FILES)
    m = original(src, pol)
    x = nodes(m, history)
    print("Projection nodes", len(x), flush=True)
    lin = linearize(m,x)
    ridge = 1e-9
    update = train(lin, ridge)
    raw = lin[0]
    record = []
    for step in range(2):
        delta, linear = update(raw)
        weights = delta if step == 0 else weights + delta
        new = reduced(Candidate(m, weights), x)
        record.append(dict(initial=float(np.max(abs(raw))),linear=linear,
                           actual=float(np.max(abs(new))), max_weight=float(abs(weights).max())))
        print(record[-1], flush=True)
        raw = new
    require(hashes == fingerprints(FILES) and np.isfinite(raw).all(), "Freeze failed")
    with (folder/"weights.npy").open("xb") as f:
        np.save(f, weights, allow_pickle=False)
    info = dict(sha256_lf=hashes, parent=digest(pol/"policy.json"), history=digest(history),
                weights=digest(folder/"weights.npy"), points=len(x), steps=record, ridge=ridge,
                numpy=np.__version__, scipy=scipy.__version__,
                no_online_fit=True, economic_changes=False, raw_gate_checked_separately=True)
    write_json(folder/"freeze.json", info)
    return info


def load(src, pol, folder):
    m = original(src, pol)
    info = read(folder/"freeze.json")
    weights = np.load(folder/"weights.npy", allow_pickle=False)
    require(info["parent"] == digest(pol/"policy.json") and info["sha256_lf"] == fingerprints(FILES)
            and digest(folder/"weights.npy") == info["weights"]
            and np.isfinite(weights).all(), "Changed weights or solver")
    return Candidate(m, weights), info


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("frozen","policy","history","out"):
        cli.add_argument("--"+flag, type=Path, required=True)
    args = cli.parse_args()
    freeze(args.frozen,args.policy,args.history,args.out)
