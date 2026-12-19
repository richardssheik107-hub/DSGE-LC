"""38b. Is a high lagged output compatible with the inherited balance sheet?

No policy or simulated control enters the inequalities. Each certificate uses
rational arithmetic. A local run checks separately that the actual archived
pre-decision coordinates lie inside the certified set.
"""
import argparse
from fractions import Fraction
from pathlib import Path

from model.dsge.parameters import Parameters
from . import pre_capacity as pc
from .record import (HERE, VERIFY, check_hashes, digest, finish, fingerprints,
                     private_directory, read, require)

r = pc.r
SCOPE = HERE/'pre_wealth_scope.json'
PLAN = read(SCOPE)
OUT = VERIFY/'lc_evidence_pre_wealth_20261220.json'
FILES = [*pc.FILES,pc.OUT,SCOPE,Path(__file__).resolve()]
B,CUT = PLAN['box'],PLAN['cutoffs']
Q0 = r(B['Q_min'])
C0,C1 = map(r,B['C'])
F0,F1 = map(r,B['F'])
K,K1 = map(r,B['K'])
LOW,HIGH = map(r,B['h_I'])
A,H,S = map(r,(CUT['current_product'],CUT['augmented'],CUT['worker_consumption']))
LAMBDA = 3*A/(31*F1)
beta = r(.99)
s = r(.15)
u = r(1.5)
om0,om1 = map(r,(.3453,.3547))
op0,op1 = map(r,(.347,.353))


def w0(omega):
    return u*(1-omega)**2


def f(x):
    return (1+r(.6)*x)/(1+x)


def price_product(omega,c,x):
    """P^3 T^5 with T=P*d. The value is increasing in omega and c, decreasing in x."""
    return pc.price8(omega,w0(omega),c,r(1),x)


def line(p):
    return H-LAMBDA*(p-F1)


class Proof:
    """Record the smallest exact positive gap for every family of comparisons."""
    def __init__(self):
        self.gaps = {}

    def gt(self,key,a,b=0):
        d = a-b
        require(type(d) is Fraction and d>0,f'{key}: {float(d)}')
        self.gaps[key] = min(d,self.gaps.get(key,d))

    def summary(self):
        return {k:float(v) for k,v in self.gaps.items()}


def environment(t):
    p = Parameters().validate()
    pc.conditions()
    require((p.storage_quadratic,p.pj_bar,p.anchor_bonds)==(.05,.4,(-.05,-.10,-.05,.20)),
            'Storage and anchor')
    require((Q0,K,K1,B['I'],B['M_max'],B['late_ramp_max'])==
            (r(.545),r(.686),r(.69),0,.65954,.02040),'Production and timing')
    # One realized date-t omega and operating-cost coordinate close to zero
    # implies a small date-(t-1) value, and bounds every date-t sibling.
    z = r(B['z_actual_max'])
    def major(x):
        return 1+x+x*x/2/(1-x/3)
    odds = r(.35)/r(.65)
    for d,lo,hi in [((z+r(.01))/r(.8),op0,op1),(z+r(.02),om0,om1)]:
        t.gt('omega_low',odds/major(d),lo/(1-lo))
        t.gt('omega_high',hi/(1-hi),odds*major(d))
    t.gt('input_previous',r(.2)*(1-(z+r(.01))/r(.75)),r(.197))
    t.gt('input_current',r(.2)*(1-z-r(.02)),r(.195))
    t.gt('input_investment',r(.4)*(1-r(.01)/r(.3)),r(.36))
    t.gt('two_period_capacity',r(.702),r(B['M_max'])/r(.97)**2)
    require(B['b_W'][1]<=0 and B['b_W'][0]>-.5 and B['b_D_strict_min']==-.5
            and HIGH>=LOW>0 and B['h_F_max']<0 and 0<C0<C1 and 0<F0<F1,
            'Debt and exposure assumptions')
    t.gt('trader_spot_cap',-r(B['h_F_max'])*(r(5.46)-F1),r(B['b_F_max']))
    # E39 utility guard. X = total capacity including unfinished projects plus inventory.
    # Y <= 4*(1+N+X) and 1+X' <= 14*(1+N)*(1+X).
    t.gt('log_growth',r(14),2+4/r(.36))
    t.gt('tail_growth',r(.61)**2*r(1.63)**2+(1-beta)*r(1.63),1)
    t.gt('tail_labor',r(2.614),1+beta*r(1.63))
    t.gt('current_labor',r(1.66)**2+r(B['b_W'][0])*r(1.66)/r(.61),r(2.614))


def worker(t):
    # At t, N<=1.66 and P<=5.46. Low x would imply a larger N
    # by production, labor and the CES share identity.
    wage = r(9)
    for k in range(20):
        lo = om0+(om1-om0)*k/20
        hi = om0+(om1-om0)*(k+1)/20
        # A lower bound on x in this whole omega cell.
        a,b = r(.2),r(.6)
        def gap(x):
            z = s*w0(lo)*x*(1+x)*r(1.66)/f(x)
            return price_product(lo,C0,x)-r(5.46)**3*z**5
        for _ in range(15):
            m = (a+b)/2
            if gap(m)>0:
                a = m
            else:
                b = m
        t.gt('worker_share',gap(a))
        wage = min(wage,w0(hi)*(1+a)**2)
    t.gt('worker_c',wage*wage,r(2.614)*S*S-r(B['b_W'][0])*S)
    return wage


def quantity_cost(q):
    return r(.195)*q+r(.8)/3*q**3/K**2+s/2*max(0,Q0-q)**2


def quantity_derivative(q):
    return r(.195)+r(.8)*(q/K)**2-s*max(0,Q0-q)


def labor_test(v,xlo,xhi,extra=None):
    """Upper envelope of N*(v-resource_cost/w); concave in Q."""
    w = w0(om0)*(1+xhi)**2
    def test(q):
        cost = quantity_cost(q)
        slope = quantity_derivative(q)
        if extra is not None:
            cost += r(.02)*(q-extra)
            slope += r(.02)
        a = q/5+f(xlo)*v
        b = v-cost/w
        return a*b,b/5-a*slope/w
    return test


def rounded_root(value,n):
    """Strict upper n-th root on a decimal grid. The caller verifies the result."""
    a,b = 0,200000
    while a+1<b:
        m = (a+b)//2
        if m**n*value.denominator<=value.numerator*100000**n:
            a = m
        else:
            b = m
    return Fraction(b,100000)


def product_bound(t):
    # If x>=.19 split by x, using only endpoints and upper supporting
    # tangents of the concave resource test, not pointwise samples.
    # T^31 P^3 >= base*(1+x)^42/x^14 * v^26.
    base = s**34*r(1.8)**20*r(.6)**12*om0**40*w0(om0)**14*C0**2
    t.gt('omega_product',40*(1-om1),28*om1)
    t.gt('v_coarse',r(1),(K/5+r(.93))*r(.93))
    t.gt('current_share_cap',(s*w0(om1)*r(.6)*r(1.6)*r(.93))**8,
         price_product(om1,C1,r(.6))*K**3)
    t.gt('cost_increasing',quantity_derivative(r(0)))
    def threshold(x):
        return A**31*F1**3*x**14/(base*(1+x)**42)
    t.gt('very_small_x',r(.93)**26,threshold(r(.19)))
    for j in range(76,240):
        lo,hi = Fraction(j,400),Fraction(j+1,400)
        # threshold increases until x=1/2, then decreases.
        peak = min(hi,max(lo,r(.5)))
        bound = threshold(peak)
        v = rounded_root(bound,26)
        t.gt('v_root',v**26,bound)
        test = labor_test(v,lo,hi)
        a,b = r(0),K
        for _ in range(10):
            m = (a+b)/2
            if test(m)[1]>0:
                a = m
            else:
                b = m
        q = (a+b)/2
        y,dy = test(q)
        t.gt('resource_upper',r(1),y+max(-q*dy,(K-q)*dy))

def next_share(t):
    # Extension of 37b's algebra to the next period. K, not total available
    # supply, bounds labor requirements, operating costs and output Q.
    t.gt('following_available',r(1.25),K1+beta*r(.56))
    x = r(.6)
    t.gt('following_share_cap',(s*r(.61)*x*(1+x)*r(.93))**8,
         price_product(r(.362),r(.032),x)*r(1.25)**3)
    t.gt('following_labor',r(1),(K1/5+r(.93))*r(.93))
    # The remaining labor, product and price-index bounds of 37b used
    # only Q<=.70, w<1.70, x<.60, m>.19 and .338<=omega<=.362.
    require(pc.ec.certify()['L']==1.01e-34 and K1<=r(.70),'Prior product proof')


def low_receipt(t):
    """If T falls below the affine target, show that I cannot be at the debt floor."""
    next_share(t)
    p0,p1,p2 = map(r,CUT['spot'])
    require((p0,p1,p2)==(r(.35),r(.70),r(.84)) and p0<F1<p1,'Price slices')
    # Outside the window, or with a sufficient plan, the tangent alone suffices.
    c,d = map(r,CUT['plan'])
    require(0<d<c<=r(.032) and c<C0,'Plan windows')
    t.gt('central_tangent',A+r(.225)*C0*c,H)
    for p,m in [(p0,0),(p2,0),(p1,d)]:
        t.gt('outside_tangent',A**31*F1**3,(line(p)-r(.225)*C0*m)**31*p**3)
    t.gt('price_monotone',3*line(p2),5*LAMBDA*p2)
    t.gt('omega_scale',1-om1,r(1.4)*om1)
    for j in range(35,84):
        a,b = Fraction(j,100),Fraction(j+1,100)
        # x0(omega) solves price_product(omega,C0,x0)=b^3*line(b)^5.
        # x >= x0, w0*x0*(1+x0) increases with omega.
        l,h = r(.2),r(.6)
        z = line(b)**5*b**3
        for _ in range(16):
            m = (l+h)/2
            if price_product(om0,C0,m)>z:
                l = m
            else:
                h = m
        t.gt('local_share',price_product(om0,C0,l),z)
        v = line(a)/(s*w0(om0)*l*(1+l))
        q = r(.56)
        bound,der = labor_test(v,l,r(.6),C1+line(a)/a)(q)
        t.gt('local_quantity',r(1),bound)
        t.gt('local_quantity_slope',-der)
        n = q/5+f(l)*v
        w = w0(om1)*(1+l)**2
        t.gt('local_bond_price',beta*w/(n*r(1.85)),r(.67))
        # q_t b'_W + q_t b'_D + q_t b'_F < q_t/2.
        cash = -r(B['b_I_min'])+max(LOW*(F1-a),HIGH*(F1-a))+r(5)*line(a)/3-a*C0
        factor = (1+beta/(2*r(1.85)))/n-n
        t.gt('local_wage_sign',factor)
        t.gt('industry_interior',w*factor,cash)
    quotes = []
    for p,cap in [(p1,c),(p2,d)]:
        forward = (p+r(.02)+r(.05)*r(.56))/(beta*r(.67))
        # E23 at t would have to be negative. After weighting by M_D that would
        # contradict the next-month lower bound for E(P'd'), even if D binds.
        t.gt('further_plan',r('1.01e-34')/(cap**28*forward**3),(u*(forward+s*cap))**30)
        quotes.append(float(forward))
    return quotes


def prior_limits(t):
    """At t-1 compute bounds from E09, E22, E23, E24 and worker finances."""
    qmax,cmax = map(r,(CUT['prior_discount'],CUT['prior_commitment']))
    slope = (F1+s*C1-H/(u*C1))/s
    t.gt('prior_slope',slope)
    t.gt('adjustment_factor',r(.04),s*(K-Q0)/(beta*F0))
    def production(w):
        return (w/5+r(.197)+r(.8)*(Q0/r(.69))**2+s*(Q0-r(.702))-r(.02)*r(.04))/r(1.04)
    x = r(.51)
    w = w0(op1)*(1+x)**2
    hi = w0(op0)*(1+x)**2
    # x>=.51: the upper bound on prior C grows at most as (1+x)^(5/2);
    # the lower bound grows at least as (1+x)^17.
    t.gt('high_share_v',r(1),(r(.69)/5+f(x)*r(.995))*r(.995))
    disc = r(2.2)
    t.gt('high_share_discount',(disc*S)**2*f(x),(beta*hi)**2)
    receipt = s*w0(op1)*x*(1+x)*r(.995)
    t.gt('high_share_separation',receipt**5*production(w)**3,price_product(op1,C1+slope*disc,x))
    # x<=.51: resource feasibility and labor imply cW^2*f+cW*(wQ/5+f*cost)<=w^2.
    cost = r(.197)*Q0+r(.8)/3*Q0**3/r(.69)**2
    worker_limit = r(1.39)
    for edge in (w0(op1),hi):
        t.gt('prior_worker',worker_limit**2*f(x)+worker_limit*(edge*Q0/5+f(x)*cost),edge**2)
    t.gt('prior_bond',qmax,beta*worker_limit/S)
    t.gt('prior_delivery',cmax,C1+slope*qmax)
    # A high production decision requires a larger inherited delivery.
    x = r(.493)
    d = Q0-cmax
    w = w0(op1)*(1+x)**2
    t.gt('supply_demand_high',production(w)**8*d**5,price_product(op1,cmax,x))
    coefficient = s*x/((1+r(.60)*x)*d)
    for edge in (w0(op1),w0(op0)*(1+x)**2):
        y = production(edge)/coefficient+edge*Q0/5-r(.25)
        t.gt('supply_sign',y)
        t.gt('supply_demand_low',y**2,edge**2+r(.25)**2)
    return dict(slope=float(slope),prior_upper=float(C1+slope*qmax),excluded_at=float(cmax),
                finite_discount_min=float((cmax-C1)/slope))


def certify():
    t = Proof()
    environment(t)
    wage = worker(t)
    product_bound(t)
    quotes = low_receipt(t)
    answer = prior_limits(t)
    return dict(wage_min=float(wage),price_bounds=quotes,previous=answer,margins=t.summary())


def check_coordinates(z,anchor,src):
    """Check archived inputs only, not response decisions or future prices."""
    W,I,D,F = z['bonds']
    hI,hD,hF = z['positions']
    require(z['bonds']==list(Parameters().anchor_bonds) and z['positions']==anchor['old_positions']
            and W==anchor['W'] and D==anchor['D'] and abs(hI+hD+hF)<1e-14,
            'Actual old positions and bonds')
    require(B['b_W'][0]<=W<=B['b_W'][1] and I>=B['b_I_min'] and D>B['b_D_strict_min']
            and F<=B['b_F_max'] and LOW<=r(hI)<=HIGH and hF<=B['h_F_max'],
            'Financial box')
    require(z['inventory']==B['I'] and z['z']==[0.]*4 and z['mature']==src['mature']
            and z['late']==src['late'] and F0<=r(anchor['F'])<=F1 and z['K']==anchor['K'],
            'Exact inherited state')
    require(z['K']<=float(K) and z['Knext']<=float(K1) and z['mature']<=B['M_max']
            and z['late']<=B['late_ramp_max'] and
            abs(z['Knext']-(.97*(z['mature']+z['late'])+.45*z['first_project']
                  +.80*.97*z['early']))<1e-14,'Predetermined plant')
    hits = []
    for j,(a,b) in enumerate(pc.prev.PLAN['ratios']):
        if r(a)*r(anchor['Q'])>=Q0 and C0<=r(b)*r(anchor['C'])<=C1:
            hits.append(j)
    require(hits==[5,6],'Design coverage')
    return hits


def validate(rec):
    check_hashes(rec,FILES)
    src = pc.validate(read(pc.OUT))
    h = read(pc.prev.OUT)['summary']['anchor']
    z = rec['summary']
    require(rec['scope']==PLAN and z['policy']==src['policy'] and z['index']==src['signature'],
            'Archive signatures')
    require(z['excluded']==check_coordinates(z['coordinates'],h,src) and z['proof']==certify(),
            'Coordinate classification and exact inequalities')
    return z


def run(base,root,out):
    sig = fingerprints(FILES)
    src = pc.validate(read(pc.OUT))
    m,info,_ = pc.au.header(base,root,pc.rp.HB)
    h = pc.prev.header(m)
    require(h==read(pc.prev.OUT)['summary']['anchor'] and src['policy']==info['weights'] and
            digest(root/pc.rp.HB/'index.json')==src['signature'],'Original starting coordinates')
    state = m.unpack_state(m.base)
    mature = float(state.mature)
    early,late = map(float,state.ramp)
    project = float(state.construction[0])
    capacity = .97*(mature+late)+.45*project+.80*.97*early
    coordinates = dict(bonds=state.bonds.tolist(),positions=state.old_positions.tolist(),
                       inventory=float(state.inventory_prev),z=state.z.tolist(),
                       mature=mature,late=late,early=early,first_project=project,K=h['K'],Knext=capacity)
    excluded = check_coordinates(coordinates,h,src)
    z = dict(policy=src['policy'],index=src['signature'],proof=certify(),coordinates=coordinates,
             excluded=excluded)
    rec = dict(summary=z,scope=PLAN,sha256_lf=sig)
    validate(rec)
    rows = [dict(inequality=k,minimum_gap=v) for k,v in z['proof']['margins'].items()]
    return finish(private_directory(out),rec,{'checks.csv':rows})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','out'):
        cli.add_argument('--'+key,type=Path)
    args = vars(cli.parse_args())
    require(all(args.values()) or not any(args.values()),'Full inputs or none')
    z = validate(run(**args) if args['base'] else read(OUT))
    print(z['proof']['previous'],z['excluded'])
