"""Policy-free necessary conditions for an inherited commitment and output pair."""
from fractions import Fraction
from math import isfinite

from model.dsge.parameters import Parameters

from .record import HERE, read, require

SCOPE = HERE/'pre_state_scope.json'
PLAN = read(SCOPE)
BOX = PLAN['box']


def rat(x):
    return Fraction(str(x))


def certify():
    """Rational comparisons only. Output floats display certified inequalities."""
    p = Parameters().validate()
    require((p.epsilon,p.phi,p.alpha_s,p.alpha_c,p.labor_share,p.a0,p.al,p.ab,p.fixed_factor,
             p.labor_weight,p.labor_elasticity_power,p.gamma[0],p.beta,p.adjustment_c,p.debt_floors,
             p.omega_bar,p.m_bar,p.shock_persistence,p.shock_scales,p.inventory_survival)
            ==(1.5,.15,.15,.10,.60,1.5,5.,1.8,1.,1.,1.,1.,.99,.15,(-.5,-.5,-.5),
                .35,.20,(.8,.75,.70,.80),(.01,)*4,.99),'Re-derive inequalities after parameter changes')
    require(all(x>=0 for x in (p.alpha_q,p.adjustment_q,p.chi_j,p.congestion,p.storage_linear,
              p.storage_quadratic,p.adjustment_c,p.pj_bar)) and p.nu_q>0,'Other costs nonnegative')
    s, h, A, a0, wgt, scale = map(rat,(p.alpha_s,p.labor_share,p.ab,p.a0,p.omega_bar,p.shock_scales[0]))
    om, op = map(rat,BOX['omega'])
    w0, w1 = map(rat,BOX['w0'])
    m = rat(BOX['input_lower'])
    C = rat(BOX['C_max'])
    F0, F1 = map(rat,BOX['F'])
    U = rat(BOX['available_max'])
    q = rat(BOX['discount_floor'])
    low, high = map(rat,BOX['worker_old_bonds'])
    require((low,high,rat(BOX['buyer_old_bonds_min']))==(rat(-.5),0,rat(-.5)), 'Portfolio support')
    # All positive gaps are evaluated in exact fractions, independently of printed rounding.
    proof = {}
    def gt(key, lhs, rhs):
        require(isinstance(lhs-rhs,Fraction) and lhs>rhs, 'Failed inequality '+key)
        proof[key] = float(lhs-rhs)

    z = scale/(1-rat(p.shock_persistence[0]))
    u = scale/(1-rat(p.shock_persistence[1]))
    ex = 1+z+z*z/2/(1-z/3)  # geometric majorant after the linear term
    odds = wgt/(1-wgt)
    gt('omega_floor', odds/ex, om/(1-om))
    gt('omega_ceiling', op/(1-op), odds*ex)
    gt('cost_floor', rat(p.m_bar)*(1-u), m)
    gt('labor_price_floor', a0*(1-op)**2, w0)
    gt('labor_price_scale', w1, a0*(1-om)**2)
    # v=Y/w. From w=N*cW, N<=Q/al+v and cW<=Y, v>.93.
    v0, x = rat(.93), rat(.60)
    gt('v_initial',1,v0*(U/rat(p.al)+v0))
    # x=theta/(1-theta), theta is the B spending share. Since x^6/(1+x)
    # increases, it cannot reach x=.6. Power 8 clears all fractional powers.
    gt('x_ceiling_pow8',(v0*w0*x**6/(1+x))**8,
       (A*op**2)**20*(h/w0)**12 * C**2 * U**3)
    w = rat(1.70)
    gt('wage_ceiling',w,w1*(1+x)**2)
    f = 1-(1-h)*x/(1+x)
    gt('cw_ceiling',rat(1.85)**2 * f, w*w)
    gt('cw_previous_floor',w0*w0,rat(.4)*(rat(.4)-low))
    gt('discount_floor',rat(p.beta)*rat(.4)/rat(1.85),q)
    # After removing at least m*Q from aggregate resources:
    # 1 <= f*v^2 + (1/al - f*m/w)*Q*v <= f*v^2 + .08*v.
    g = rat(.08)
    gt('linear_ceiling',g,max(rat(0),(1/rat(p.al)-f*m/w)*U))
    a, b = rat(.955), rat(.2)
    # Value of f*v^2+g*v at v=a+b*theta. Omit the nonpositive cubic and
    # bound the remaining concave quadratic at its unconstrained maximum.
    k0 = a*a + g*a
    k1 = 2*a*b + g*b - (1-h)*a*a
    k2 = b*b - 2*(1-h)*a*b
    gt('quadratic_concavity',-k2,0)
    gt('v_affine_floor',1,k0-k1*k1/(4*k2))
    # R=Pd. Multiply R>=s*w0*x*(a+(a+b)x) to power 25 by the exact
    # identity for R in powers of P to power 5. The resulting product
    # R^30 P^3 / C^2 is bounded uniformly for all x>0 and all omega.
    gt('omega_monotonicity',40*(1-op),26*op)
    def derivative(t):
        return 26*(a+b)*t*t+(a+10*(a+b))*t-15*a
    l,r = rat(.51316),rat(.51317)
    gt('x_optimum_left',-derivative(l),0)
    gt('x_optimum_right',derivative(r),0)
    factor = (a+(a+b)*l)**25*(1+l)**16/r**15
    independent = s**33 * A**20 * h**12 * om**40 * (a0*(1-om)**2)**13 * factor
    L = rat('1.01e-34')
    gt('product_ratio', independent/L,1)
    # Jensen bound for E_lambda(P*d)/(F*C). The lower bound decreases
    # with C,F. The upper bound increases with C but decreases with F.
    lo30 = L/(C**28 * F1**33)
    hi = s/rat(p.alpha_c) * (1+rat(p.adjustment_c)*C/F0*(1+1/q))
    gt('normalized_contradiction_pow30',lo30,hi**30)
    gt('rounded_lower_pow30',lo30,rat(1.676)**30)
    gt('rounded_upper',rat(1.664),hi)
    return dict(gaps=proof,L=float(L),lower=float(lo30)**(1/30),upper=float(hi),
                supply=float(U),max_C=float(C),z_omega=float(z),z_m=float(u))


def static_bounds(commitment, previous_F):
    """Inequalities in units of flexible consumption. Subject to the other hypotheses."""
    require(0<commitment<=.09 and BOX['F'][0]<=previous_F<=BOX['F'][1],
            'Static inequality hypotheses')
    # The uniform product proof used C<=.07. For larger C only the
    # mechanical screen is evaluated, without applying this inequality.
    if commitment>BOX['C_max']:
        return None, None
    l = (1.01e-34*commitment**2/previous_F**33)**(1/30)
    u = 1.5*commitment*(1+.15*commitment/previous_F*(1+1/BOX['discount_floor']))
    require(isfinite(l) and isfinite(u) and l>u,'Separated normalized expectations')
    return l, u


def weight_ceiling(commitment, previous_F, spot, flexible, new_C, discount=None):
    """Necessary weight on one known branch; no inferred probability, no imputed siblings."""
    require(min(commitment, previous_F, spot, flexible)>0 and new_C>=0,'Domain')
    bound = min(1., previous_F/spot)
    if discount is None:
        return bound
    # q must be supplied (or separately bounded below using sibling assumptions).
    require(discount>0,'Positive price of the previous bond')
    value = (2/3)*spot*flexible/commitment + .15*new_C
    return min(bound, (previous_F+.15*commitment*(1+1/discount))/value)


def predecessor_capacity(mature, late_ramp, p):
    """Backwards physical envelope. Unknown late ramp one month earlier only tightens it."""
    require(p.ramp_length==2 and min(mature, late_ramp)>=0 and 0<p.depreciation<1,'Timing')
    return (mature+p.ramp_weights[0]*late_ramp)/(1-p.depreciation)
