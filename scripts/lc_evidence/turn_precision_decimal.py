"""60-digit reevaluation of frozen C at fixed current states, including next budgets."""
from decimal import Decimal, localcontext
from itertools import combinations_with_replacement

from .euler_precision import dec, discount, terms
from .record import require

ONE = Decimal(1)
FULL = (*range(11), 16, 17)
PAIR = [p for p in combinations_with_replacement(range(12), 2)
        if p[0] < 10 and not (p[0] < 3 and p[1] in (0, 1, 2, 5, 10, 11))]
TRIPLE = list(combinations_with_replacement(range(12), 3))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def basis(z, det):
    """Common 128, owner-pair 180 and each cubic 364 in stored column order."""
    _, d, f = det
    x, w = 1-d, 1-f
    b = [ONE, *z[:11], 8*w, 10*x, z[0]*z[1], z[0]*z[2], z[1]*z[2],
         *(a*a for a in z[:3]), *(a*z[5] for a in z[:3]), *(a*w for a in z[:3]),
         *(a*x for a in z[:3]), w*w, x*x, x*w]
    u = det[0]*d*f
    return [a/u**k for k in (7, 5, 3, 2) for a in b], u, [*z[:10], x, w]


def enrich(y, u):
    pair = [y[i]*y[j] for i, j in PAIR]
    triple = [y[i]*y[j]*y[k] for i, j, k in TRIPLE]
    return ([a/u**k for k in (3, 5, 7) for a in pair],
            {k: [a/u**k for a in triple] for k in (3, 5, 7, 9)})


class Reprice:
    """No binary policy calls after importing the fitted coefficients and constants."""

    def __init__(self, m):
        require(m.variant == 'C' and m.extra.shape == (1820,) and m.weights.shape == (308, 18)
                and m.l == m.r == 2 and m.p.gamma[1] == m.p.nu_q == 2
                and list(m.prob) == [1/16]*16 and m.c0.spot == m.positive_anchor[4],
                'Expected C69')
        self.p = m.p
        self.eps = [list(map(dec, eps)) for eps in m.eps]
        self.x0 = list(map(dec, m.base))
        self.widths = list(map(dec, m.widths))
        self.anchor = list(map(dec, m.positive_anchor))
        self.offset = list(map(dec, m.offset))
        self.k0 = dec(m.k0)
        self.a, self.b = map(dec, m.p.ramp_weights)
        self.table = [{i: list(map(dec, row[i])) for i in FULL} for row in m.tables]
        self.common = {i: list(map(dec, m.weights[:128, i])) for i in FULL}
        self.pair = {i: list(map(dec, m.weights[128:, i])) for i in (8, 10)}
        self.add = list(map(dec, m.extra))

    def project(self, z, rows):
        y = {}
        for j, n in enumerate((7, 5, 3, 1)):
            t = terms(z, n)
            if not j:
                raw = {i: dot(self.table[j][i], t) for i in sorted(set(rows) | {8, 9, 10})}
                det = [1+raw[i] for i in (8, 9, 10)]
                require(min(det) > 0, 'Invalid denominator')
                common, u, active = basis(z, det)
                y = {i: raw[i] for i in rows}
            else:
                for i in rows:
                    y[i] += dot(self.table[j][i], t)/u**(2*j-1)
        for i in rows:
            y[i] += self.offset[i]/u**7 + dot(self.common[i], common)
        if 8 in rows:
            sq, cubic = enrich(active, u)
            y[8] += dot(self.pair[8], sq) + dot(self.add[:-364], sum(cubic.values(), []))
            if 10 in rows:
                y[10] += dot(self.pair[10], sq) + dot(self.add[-364:], cubic[5])
        return {i: (self.anchor[i]*(1+y[i]) if i < 16 else self.x0[i-2]+y[i]) for i in rows}

    def policy(self, x, rows):
        b, w = self.x0, self.widths
        z = [(x[i]-b[i])/w[i] for i in (0, 1, 2, *range(4, 14))]+[ONE]
        ke = x[6]+self.a*x[9]+self.b*x[10]
        z[5] = self.k0*(1-self.k0/ke)/w[6]
        old = [z[11+i]+b[14+i]*(b[16]-x[16])/w[12+i] for i in range(2)]
        z[11:13] = old
        for _ in range(2):
            price = self.project(z, (4,))[4]
            z[11:13] = [old[i]+(x[14+i]-b[14+i])*(price-x[16])/w[12+i] for i in range(2)]
        y = self.project(z, rows)
        err = max(abs((z[11+i]-old[i])*w[12+i]-(x[14+i]-b[14+i])*(y[4]-x[16]))
                  for i in range(2))
        return y, err

    def successors(self, x, y):
        """Use no inherited/end inventory and the realized shock for each child."""
        p = self.p
        q, j, c, w, spot, forward, bond = [y[k] for k in range(7)]
        a, l, e = map(dec, (p.alpha_s, p.labor_share, p.epsilon))
        omega = 1/(1+(1/dec(p.omega_bar)-1)*(-x[0]).exp())
        cap = x[6]+self.a*x[9]+self.b*x[10]
        ds = q-x[5]
        income = spot*ds/a
        nd = l*income/w
        yb = dec(p.ab)*dec(p.fixed_factor)**dec(p.phi)*nd**l*ds**a*x[5]**dec(p.alpha_c)
        total = yb*(income/yb)**e/omega
        n0 = (1-omega)*(w/dec(p.a0))**(-e)*total/dec(p.a0)
        cq = dec(p.m_bar)*x[1].exp()*q+dec(p.alpha_q)*q**3/(3*cap**2)+dec(p.adjustment_q)*(q-x[4])**2/2
        cj = dec(p.pj_bar)*x[2].exp()*j+dec(p.chi_j)*j*j/2+dec(p.congestion)*j*(x[7]+x[8])
        ac = dec(p.adjustment_c)*(c-x[5])**2/2
        b = [(x[11]+w*(nd+n0+q/dec(p.al))-y[7])/bond,
             (x[12]+spot*q-w*q/dec(p.al)-cq-cj+x[14]*(spot-x[16])-y[8])/bond,
             (x[13]+income-w*nd-spot*q-ac+x[15]*(spot-x[16])-y[9])/bond]
        r = 1-dec(p.depreciation)
        end = [q, c, r*(x[6]+x[10]), x[8], j, x[7], r*x[9], *b, y[16], y[17], forward]
        for eps in self.eps:
            shocks = [dec(p.shock_persistence[i])*x[i]+dec(p.shock_scales[i])*eps[i] for i in range(4)]
            yield shocks+end

    def check(self, trace, digits):
        """Start at the archived binary state, not an already-rounded next consumption."""
        with localcontext() as ctx:
            ctx.prec = digits
            x = list(map(dec, trace[0][0]))
            c = trace[0][1]
            y, err = self.policy(x, FULL)
            original = [c.q, c.investment, c.commitment, c.wage, c.spot, c.forward, 1/c.gross_rate,
                        *c.consumption, *c.positions[:2]]
            controls = max(abs(y[i]-dec(t)) for i, t in zip(FULL, original, strict=True))
            future, children = [], []
            for i, (s, (t, u, _)) in enumerate(zip(self.successors(x, y), trace[1:], strict=True)):
                v, e = self.policy(s, (4, 8))
                err = max(err, e)
                future.append(v[8])
                children.append(dict(branch=i, state=[str(a) for a in s], cI=str(v[8]), price=str(v[4]),
                    state_gap=float(max(abs(a-dec(b)) for a, b in zip(s, t, strict=True))),
                    cI_gap=float(abs(v[8]-dec(u.consumption[1]))), price_gap=float(abs(v[4]-dec(u.spot)))))
            value = discount(y[6], dec(self.p.beta), y[8], future, 2)
            return dict(e35=str(value), cI=str(y[8]), bond=str(y[6]), settlement=float(err),
                        control_gap=float(controls), state_gap=max(k['state_gap'] for k in children),
                        future_gap=max(max(k['cI_gap'], k['price_gap']) for k in children)), children
