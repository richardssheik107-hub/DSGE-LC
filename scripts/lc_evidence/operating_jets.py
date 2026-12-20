"""Isolated operating-line expansion, derived from reserved_jets and batch_jets.

17 economic exponents and one risk amplitude. At fixed total degree <= 8
the risk exponent follows from the other 17. Radix nine fits in int64.
No module state in the reference solvers is modified.
"""
import argparse
import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import reserved as op, batch_jets as core, start_rigidity as sr
from .record import digest, fingerprints, private_directory, read, require, write_json

spec = importlib.util.spec_from_file_location('operating_series', core.ENGINE)
js = importlib.util.module_from_spec(spec)
spec.loader.exec_module(js)
KEEP = np.r_[0:3, 4:14, 17:21]
js.DIM = len(KEEP)+1
CASE = dict(advance=.25,schedule='current',norm='energy',scale=1,elasticity=.75,
            lag=0,friction=4,project=1,known=[],ratio=1.)
FILES = list(dict.fromkeys([*core.FILES,*op.FILES,*sr.FILES,Path(__file__).resolve()]))
BASE = np.r_[9**np.arange(js.DIM-1,dtype=np.int64),0]


def key(part):
    return BASE[part].sum(axis=1)


@lru_cache(None)
def digits(n):
    require(0<=n<=8,'Degree for radix nine')
    return key(js.indices(n))


@lru_cache(None)
def rolling(n):
    last = js.indices(n)[:,-1]
    return js.locate(digits(n-1),digits(n)-BASE[last]),last


@lru_cache(None)
def stubs(n):
    parent,last = rolling(n+1)
    return tuple((parent[last==j],np.flatnonzero(last==j)) for j in range(js.DIM))


js.digits,js.rolling,js.stubs = digits,rolling,stubs


def check_keys(n):
    require(9**17 < np.iinfo(np.int64).max and js.DIM==18 and n<=8,'Key domain')
    for k in range(n+1):
        keys = digits(k)
        require(len(keys)==len(np.unique(keys)) and keys[-1]==0,'Monomial collision')
        if k:
            parent,last = rolling(k)
            require(np.array_equal(digits(k-1)[parent]+BASE[last],keys) and
                    np.array_equal(js.addresses(1,k-1)[-1],js.locate(keys,digits(k-1))),
                    'Implicit exponent')


def coefs(stack, n):
    """Expand the current polynomial, padding unsolved higher orders with zeros."""
    vals = np.zeros((len(stack[0]), js.count(n)))
    for d, t in enumerate(stack, 1):
        if d <= n:
            vals[:, js.block(d)] = t
    return [js.Series(n, row) for row in vals]


def next_controls(m, n, context, eps, portfolio):
    nxt = list(context["nxt"])
    for j in range(3):
        nxt[j] = nxt[j] + nxt[-1] * (eps[j] * m.risk_scale / m.widths[j])
    # The price loading on a transfer between I,D,F vanishes at degree one.
    # Each pass gains two orders because h-H is centered, too.
    old = nxt[11:13]
    if m.hedges:
        for k in range(1, n + 1, 2):
            last = min(k, n - 1)
            if k == 1:
                price = sum(val * arg.resize(1) for val, arg in zip(m.real[0][4], nxt))
            else:
                price = js.compose([a[4:5] for a in m.real], nxt, last)[0]
            gap = (m.c0.spot * (1 + price)).resize(n) - context["f"]
            gap.v[0] = 0.0
            for i in range(2):
                nxt[11 + i] = old[i] + context["h"][i] * gap / m.widths[12 + i]
    cols = [4, 8, 9, 10] if portfolio else [0, 2, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19]
    return dict(zip(cols, js.compose([a[cols] for a in m.real], nxt, n), strict=True))


@lru_cache(None)
def joined(n):
    left = n // 2
    keys = js.indices(n)

    def group(k, part):
        sub = js.indices(k)
        return sub, js.locate(js.digits(k), key(part))

    return group(left, keys[:, :left]), group(n - left, keys[:, left:])


def monomial(z, keys):
    a = z[:, keys[:, 0]]
    for i in range(1, keys.shape[1]):
        a *= z[:, keys[:, i]]
    return a


def eval_matrix(z, table, n):
    (u, ix), (v, iy) = joined(n)
    f = monomial(z, u)
    g = monomial(z, v)
    terms = f[:, ix]
    terms *= g[:, iy]
    return terms @ table.T


def prepare(self):
    n = len(self.real)
    mat = np.zeros((self.nu, len(js.indices(n))))
    for stack, i in ((self.real, 0), (self.hedges, self.npositive)):
        for k, b in enumerate(stack, 1):
            # s=1 on evaluation; multiplying by s^(n-k) preserves every term.
            cols = js.addresses(k, n - k)[:, -1]
            mat[i : i + len(b), cols] += b
    mat.setflags(write=False)
    self.prepared = mat

class Coordinates:
    def __init__(self):
        m = sr.Starts(CASE)
        require(m.interior, 'Need interior stock')
        result = op.b.op.re.select_portfolio(m)
        self.check = m.stationary_check(result['solution'])
        require(result['portfolio_scaled_residual'] < 1e-7 and
                result['solution']['linear_equation_max_residual'] < 1e-8, 'Initial solution')
        self.policy = m
        require(m.carry and not m.notice and m.ns==21 and m.npositive==20 and m.l==2 and not m.delayed and
                m.risk_scale==0.01 and len(set(m.p.shock_scales))==1, 'Design')
        sol = result['solution']
        d, g = sol['derivatives'], sol['policy']
        self.b = d['fy'] + (d['fxp'] + d['fyp'] @ g) @ d['ty']
        self.d = d['fyp']
        expo = -np.asarray(m.p.gamma)[:, None]*g[7:11, 12:14]/m.scale[12:14]
        var = result['pricing']['conditional_spot_variance']
        self.portfolio = (expo[2:] - expo[1])*var/(m.risk_scale**2*m.c0.spot)
        unit = np.array([2.,2.,2.,2.,2.,2.,4.,45.,45.,45.,45.,10.,8.,8.,2.,2.,1.5,2.,1.,2.,2.])
        m.base = m.moving_center(result['coefficients'])
        m.widths = m.scale*unit
        m.k0 = m.base[6]+m.base[9:11]@m.p.ramp_weights
        m.dim = js.DIM
        m.prepared = None
        m.hedges = []
        pi = np.eye(m.ns)[KEEP]
        pi[5, 9:11] = m.p.ramp_weights * m.widths[9:11] / m.widths[6]
        pi[11:13, m.findex] = -m.base[m.hslice] * m.widths[m.findex] / m.widths[m.bslice][1:]
        inj = np.eye(m.ns)[:, KEEP]
        inj[6, 8:10] = -pi[5, 9:11]
        require(abs(pi @ inj - np.eye(len(KEEP))).max() < 1e-12, "injection into state space")
        self.trans = np.eye(js.DIM)
        self.trans[:-1, :-1] = pi @ (sol['transition']*unit[None,:]/unit[:,None]) @ inj
        self.shock = np.zeros(js.DIM)
        self.shock[:3] = m.risk_scale/m.widths[:3]
        g = g*unit[None,:]
        require(np.max(abs(g - g @ inj @ pi)) < 1.0e-10, "first-order state identity")
        m.real = [np.column_stack((g @ inj, np.zeros(m.npositive)))]
        require(abs(m.real[0][4, 11:13]).max()<1e-12, "transfer affects spot at first order")
        require(np.all(m.eps[::2,:3]==m.eps[1::2,:3]) and len(np.unique(m.eps[::2,:3],axis=0))==8,
                "unexpected collateral order")


def state_terms(m, n, price_only=False):
    p = m.p
    v = js.variables(n)
    x = [js.Series.constant(n, b) for b in m.base]
    for i, k in enumerate(KEEP):
        x[k] = x[k] + v[i] * m.widths[k]
    k = m.k0 / (1 - v[5] * (m.widths[6] / m.k0))
    x[6] = k - p.ramp_weights[0] * x[9] - p.ramp_weights[1] * x[10]
    y = coefs(m.real, n)
    u = [base * (1 + val) for base, val in zip(m.positive_anchor, y)]
    q, j, c, w, spot, f, bond = u[:7]
    cs = u[7:11]
    shadow = u[11:16]
    plan, goods = u[16], u[17]-m.qref
    h = coefs(m.hedges, n) if m.hedges else [js.Series.constant(n, 0.0)] * 2
    inherited = p.inventory_survival*x[18]
    delivery = q + inherited - goods
    due = x[19]
    next_due = (1-m.late)*c + m.late*x[5]
    E = m.e*next_due/p.inventory_survival
    batch = (1-m.e)*due+E
    toll = m.tau*batch
    mismatch = toll - m.theta*q
    charge = m.xi*mismatch
    ds = delivery - batch
    early = m.share*(delivery-E) - inherited
    saved = m.share*m.u*early
    cost = (m.u*early**2 + m.k*(q-x[17])**2)/2
    cost += p.storage_linear*goods + p.storage_quadratic*goods**2/2
    income_b = spot * ds / p.alpha_s
    nd = p.labor_share * income_b / w
    yb = p.ab * p.fixed_factor**p.phi * nd**p.labor_share * ds**p.alpha_s * due ** p.alpha_c
    pb = income_b / yb
    p0 = w / p.a0
    omega = 1 / (1 + (1 / p.omega_bar - 1) * (-x[0]).exp())
    material = p.m_bar * x[1].exp()
    pj = p.pj_bar * x[2].exp()
    output = yb * pb**p.epsilon / omega
    y0 = (1 - omega) * p0 ** (-p.epsilon) * output
    nw = nd + y0 / p.a0 + q / p.al
    active = u[19]
    change = active-x[20]
    line = active/k
    run = q/active
    marginal = p.alpha_q*run**m.b
    expense = marginal*q/(1+m.b) + m.cscale*k*line**m.eta/m.eta + .5*m.chi*change**2/k
    cq = material*q + expense + p.adjustment_q/2*(q-x[4])**2
    cj = pj * j + p.chi_j / 2 * j**2 + p.congestion * j * (x[7] + x[8])
    dj = m.change*(j-x[8])
    cj += .5*dj*(j-x[8])
    ac = p.adjustment_c / 2 * (c - x[5]) ** 2
    incomes = [
        w * nw,
        spot * delivery - saved*E + charge*toll - charge*mismatch/2 - cost - w * q / p.al - cq - cj + x[14] * (spot - x[16]),
        income_b - w * nd - spot * (ds + batch) + (saved-m.charge_store)*E - charge*toll - ac + x[15] * (spot - x[16]),
        -(x[14] + x[15]) * (spot - x[16]),
    ]
    held = x[11:14] + [-sum(x[11:14])]
    inverse_bond = bond**-1
    next_b = [(a + b - d) * inverse_bond for a, b, d in zip(held, incomes, cs)]
    nxt = [p.shock_persistence[i] * v[i] for i in range(3)]
    nxt += [(q - m.base[4]) / m.widths[4], (c - m.base[5]) / m.widths[5]]
    dep = 1 - p.depreciation
    kplus = dep * (x[6] + x[10]) + p.ramp_weights[0] * x[7] + p.ramp_weights[1] * dep * x[9]
    nxt += [(1 - m.k0 / kplus) * (m.k0 / m.widths[6])]
    nxt += [(value - m.base[i]) / m.widths[i] for i, value in enumerate([x[8], j, x[7], dep * x[9]], 7)]
    nxt.append((next_b[0] - m.base[11]) / m.widths[11])
    for i in (1, 2):
        nxt.append((next_b[i] + x[13 + i] * (m.c0.spot - f) - m.base[11 + i]) / m.widths[11 + i])
    nxt.extend([(plan-m.base[17])/m.widths[17], (goods-m.base[18])/m.widths[18],
                (next_due-m.base[19])/m.widths[19], (active-m.A)/m.widths[20], v[-1]])
    # The expansion point solves the original zero-risk equations. Remove machine
    # roundoff at degree zero only, never edit the evaluated policy or observations.
    for arg in nxt:
        require(abs(arg.v[0]) < 1e-10, "off-center transition")
        arg.v[0] = 0.0
    values = {"f": f, "h": h, "nxt": nxt}
    if price_only:
        return values
    rent = m.cscale*(1-1/m.eta)*line**m.eta+.5*m.chi*(change/k)**2
    static = [
        (1 - omega) * p0 ** (1 - p.epsilon) + omega * pb ** (1 - p.epsilon) - 1,
        w - p.labor_weight * nw**p.labor_elasticity_power * cs[0] ** p.gamma[0],
        sum(next_b),
        spot + m.theta*charge - m.u*m.share*early - m.k*(q-x[17]) - w / p.al - material - marginal - p.adjustment_q * (q - x[4]),
        pj + p.chi_j * j + p.congestion * (x[7] + x[8]) + dj,
        p.adjustment_c * (c - x[5]) - (1-m.late)*m.pref*y[18],
        *([bond] * 4),
        js.Series.constant(n, 0.0),
        shadow[0] - rent,
        shadow[1] + p.congestion * j,
        shadow[2] + p.congestion * j - dj,
        shadow[3] - p.ramp_weights[0] * rent,
        shadow[4] - p.ramp_weights[1] * rent,
        js.Series.constant(n, 0.0),
        spot - m.u*m.share*early + p.storage_linear + p.storage_quadratic*goods,
        m.pref*y[18]+m.e/p.inventory_survival*(spot-saved+m.tau*charge+m.charge_store),
        m.cscale*(line**(m.eta-1)-run**(1+m.b)) + m.chi*change/k,
    ]
    return dict(**values, static=static, plan=plan, goods=goods, c=c, q=q, next_due=next_due, current_c=y[7:11], active=active, kplus=kplus)


def quantities(m, n):
    """Reduced conditions in original order, excluding the two redundant leading price rows.

    Terms involving price_b times output_b use the outstanding flexible
    purchases and their exact revenue identity in the existing model.
    """
    p = m.p
    context = state_terms(m, n)
    out = context["static"]
    factor = [p.beta * (1 + v) ** g for v, g in zip(context["current_c"], p.gamma)]
    c = context["c"]
    q = context["q"]
    dep = 1 - p.depreciation
    alpha = p.alpha_c / p.alpha_s
    # The pair differs only in the slack collateral variable. Both signs
    # are evaluated independently in the original sixteen-branch gate.
    for eps in m.eps[::2]:
        plus = next_controls(m, n, context, eps, False)

        def at(i, plus=plus):
            return m.positive_anchor[i] * (1 + plus[i])

        sdf = [a * (1 + plus[k + 7]) ** (-p.gamma[k]) * 0.125 for k, a in enumerate(factor)]
        inv = sdf[1]
        out[3] += inv * (at(0) - q) * p.adjustment_q
        out[4] -= inv * at(13)
        out[19] -= inv*m.chi*(at(19)-context['active'])/context['kplus']
        inherited = p.inventory_survival*context["goods"]
        delivered = at(0)+inherited-(at(17)-m.qref)
        L = context["next_due"]
        E = m.e*((1-m.late)*at(2)+m.late*c)/p.inventory_survival
        marginal = m.u*(m.share*(delivered-E)-inherited)
        out[16] += inv*(context["plan"]-at(0))
        out[17] -= inv*p.inventory_survival*(at(4)+(1-m.share)*marginal)
        batch = (1-m.e)*L+E
        charge = m.xi*(m.tau*batch-m.theta*at(0))
        out[5] -= sdf[2]*(m.late*m.pref*plus[18] + p.adjustment_c*(at(2)-c))
        out[18] -= sdf[2]*(at(4)*alpha*(delivered-batch)/L - (1-m.e)*(at(4)+m.tau*charge))
        for k in range(4):
            out[6 + k] -= sdf[k]
        out[10] += inv * (at(4) - context["f"])
        for i, index in enumerate([11, 14, 12, 15, 11]):
            out[11 + i] -= inv * at(index) * (dep if i in (0, 3, 4) else 1.0)
    scales = np.r_[
        1,
        m.c0.wage,
        m.c0.output,
        m.c0.spot,
        p.pj_bar,
        m.c0.spot,
        np.full(4, p.beta),
        m.c0.spot,
        m.positive_anchor[11:16], m.qref, m.pref, m.pref, m.marginal_scale,
    ]
    return np.array([v.v[js.block(n)] / c for v, c in zip(out, scales, strict=True)])


def positions(m, n):
    # Covariance differences in E22 of order n+1 require innovations only through n.
    context = state_terms(m, n, True)
    scenarios = [next_controls(m, n, context, eps, True) for eps in m.eps[::2]]
    spot = [s[4] * m.c0.spot for s in scenarios]
    ep = sum(spot) / 8.0
    f = [(p - ep).resize(n + 1) for p in spot]
    means = []
    cov = []
    for j in range(1, 4):
        u = [(1 + s[7 + j]) ** (-m.p.gamma[j]) for s in scenarios]
        mu = sum(u) / 8.0
        means.append(mu.resize(n + 1))
        cov.append(sum((a - mu).resize(n + 1) * b for a, b in zip(u, f)) / 8.0)
    gaps = [cov[j] * means[0] - cov[0] * means[j] for j in (1, 2)]
    return np.array([g.v[js.block(n + 1)][js.addresses(2, n - 1)[-1]] for g in gaps]) / (
        m.risk_scale**2 * m.c0.spot
    )


class Jets(Coordinates):
    def extend(self):
        m = self.policy
        n = len(m.real) + 1
        rhs = quantities(m, n)
        y, error = js.solve(rhs, self.b, self.d, self.trans, self.shock, n)
        odd = (js.indices(n) == js.DIM - 1).sum(axis=1) % 2 == 1
        parity = float(np.max(abs(y[:, odd])))
        y[:, odd] = 0.0
        m.real.append(y)
        g = positions(m, n)
        h = -np.linalg.solve(self.portfolio, g)
        ho = (js.indices(n - 1) == js.DIM - 1).sum(axis=1) % 2 == 1
        hodd = float(np.max(abs(h[:, ho])))
        h[:, ho] = 0.0
        m.hedges.append(h)
        m.prepared = None
        require(max(error, parity, hodd) < 1.0e-11, "coefficient solver tolerance")
        return {
            "degree": n,
            "linear_solve_error": error,
            "wrong_parity": parity,
            "portfolio_parity": hodd,
            "largest_control": float(abs(y).max()),
            "largest_position": float(abs(h).max()),
        }


def freeze(m, out, stats):
    fields = {f'y{i}':v for i,v in enumerate(m.real,1)}
    fields.update({f'h{i}':v for i,v in enumerate(m.hedges,1)})
    file = out/f'order{len(stats)+1}.npz'
    with file.open('xb') as f:
        np.savez_compressed(f, base=m.base, widths=m.widths, **fields)
    write_json(file.with_suffix('.json'),dict(case=CASE,order=len(stats)+1,sha256_lf=fingerprints(FILES),
                                             policy_sha256=digest(file),history=stats))


def load(file):
    rec = read(file.with_suffix('.json'))
    require(rec['case']==CASE and rec['policy_sha256']==digest(file)
            and rec['sha256_lf']==fingerprints(FILES),'Frozen policy')
    m = sr.Starts(CASE)
    n = rec['order']
    with np.load(file, allow_pickle=False) as data:
        m.base, m.widths = data['base'], data['widths']
        m.real = [data[f'y{i}'] for i in range(1,n+1)]
        m.hedges = [data[f'h{i}'] for i in range(1,n)]
    for k,arr in [(m.npositive,m.real),(2,m.hedges)]:
        for i,a in enumerate(arr,1):
            require(a.shape==(k,len(js.indices(i))) and np.isfinite(a).all(),'Coefficients')
            a.setflags(write=False)
    m.dim = js.DIM
    m.k0 = m.base[6]+m.base[9:11]@m.p.ramp_weights
    m.prepared = None
    prepare(m)
    return m


def solve(out, order, resume=False):
    require(2<=order<=7, 'degree')
    check_keys(order+1)
    a = Jets()
    m = a.policy
    stats = []
    if resume:
        seq = sorted(out.glob('order*.npz'))
        prev = load(seq[-1])
        require(np.array_equal(m.base,prev.base) and np.array_equal(prev.real[0],m.real[0])
                and np.array_equal(prev.widths,m.widths), 'Resume mismatch')
        m.real,m.hedges = prev.real,prev.hedges
        stats = read(seq[-1].with_suffix('.json'))['history']
    else:
        private_directory(out)
    while len(m.real)<order:
        stats.append(a.extend())
        freeze(m,out,stats)
        saved = load(out/f'order{len(m.real)}.npz')
        require(all(np.array_equal(x,y) for x,y in zip([*m.real,*m.hedges],
                    [*saved.real,*saved.hedges],strict=True)), 'Policy mismatch')
        print(stats[-1],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--order',type=int,required=True)
    cli.add_argument('--resume',action='store_true')
    solve(**vars(cli.parse_args()))
