"""40b: certify a lagged-output exclusion using the inherited financial and plant states."""
import argparse
from fractions import Fraction
from pathlib import Path

from model.dsge.parameters import Parameters
from . import pre_wealth as m
from .record import (HERE, VERIFY, check_hashes, digest, finish, fingerprints,
                     private_directory, read, require)

SCOPE = HERE/'pre_limit_scope.json'
OUT = VERIFY/'lc_evidence_pre_limit_20261220.json'
FILES = [*m.FILES,m.OUT,SCOPE,Path(__file__).resolve()]
PLAN = read(SCOPE)
r,w0,f,power = m.r,m.w0,m.f,m.price_product
s,K,C0,C1,F0,F1,beta = m.s,m.K,m.C0,m.C1,m.F0,m.F1,m.beta
om0,om1,op0,op1 = m.om0,m.om1,m.op0,m.op1
Q = r(PLAN['Qmin'])
B = PLAN['bound']
A,H,a,S,L,X,V,qmin,cmax,Gmin = [r(B[k]) for k in (
    'T','H','steepness','worker','current_Q','next_x','next_worker',
    'current_discount_min','current_C_max','earlier_C_min')]
J,Z = map(r,(PLAN['plant']['starts_min'],PLAN['plant']['unfinished_min']))
M = (F1+s*C1-H/(r(1.5)*C1))/s


def start(t):
    m.environment(t)
    wage = m.worker(t)
    t.gt('worker_finer_bound',wage**2,r(2.614)*S**2-r(m.B['b_W'][0])*S)
    p = Parameters().validate()
    require((p.chi_j,p.congestion,p.ramp_weights,p.construction_lag,p.pj_bar)
            ==(.2,.05,(.45,.80),3,.40),'Construction timing')
    t.gt('charge_direction',r(.195),s*Q)
    t.gt('upper_margin',M)
    t.gt('discount_denominator',r(.054),s*(K-Q)/(beta*F0))
    # The actual demand shock at t reveals two disjoint intervals for z(t-1).
    z = r(m.B['z_actual_max'])
    lo,hi = (r(.01)-z)/r(.80),(r(.01)+z)/r(.80)
    odds = r(.35)/r(.65)
    require(len(B['omega'])==2 and 0<lo<hi<1,'Shock coordinates')
    for (lower,upper),(u,v) in zip(B['omega'],[(-hi,-lo),(lo,hi)],strict=True):
        left,right = r(lower),r(upper)
        require(op0<=left<right<=op1,'Previous omega')
        # e^u >= 1+u and e^v <= 1/(1-v), also for small negative arguments.
        t.gt('weight_left',odds*(1+u),left/(1-left))
        t.gt('weight_right',right/(1-right),odds/(1-v))


def cost(q):
    return r(.195)*q+r(.8)*q**3/(3*K**2)+s/2*max(Q-q,0)**2


def cost_slope(q):
    return r(.195)+r(.8)*(q/K)**2-s*max(Q-q,0)


def resource(v,lo,hi,q,stock=None):
    """Envelope of the labor-resource inequality, concave in output."""
    w = w0(om0)*(1+hi)**2
    terms,deriv = cost(q),cost_slope(q)
    if stock is not None:
        terms += r(.02)*(q-stock)
        deriv += r(.02)
    n = q/5+f(lo)*v
    gap = v-terms/w
    return n*gap,gap/5-n*deriv/w


def universal(t):
    # Same identity as 38b, but a smaller inherited Q and a finer subdivision.
    t.gt('share_limit',(s*w0(om1)*r(.6)*r(1.6)*r(.93))**8,power(om1,C1,r(.6))*K**3)
    t.gt('labor_coarse',r(1),(K/5+r(.93))*r(.93))
    base = s**34*r(1.8)**20*r(.6)**12*om0**40*w0(om0)**14*C0**2
    t.gt('omega_degree',40*(1-om1),28*om1)
    def required(x):
        return A**31*F1**3*x**14/(base*(1+x)**42)
    t.gt('lower_share',r(.93)**26,required(r(.19)))
    for i in range(190,600):
        lo,hi = Fraction(i,1000),Fraction(i+1,1000)
        bad = required(max(lo,min(hi,r(.5))))
        v = m.rounded_root(bad,26)
        t.gt('strict_round',v**26,bad)
        left,right = r(0),K
        for _ in range(9):
            q = (left+right)/2
            if resource(v,lo,hi,q)[1]>0:
                left = q
            else:
                right = q
        q = (left+right)/2
        z,dz = resource(v,lo,hi,q)
        t.gt('resource_all',r(1),z+max(-q*dz,(K-q)*dz))


def line(p):
    return H-a*(p-F1)


def root_floor(p):
    """L <= A*(F1/p)^(3/31), obtained by integer bisection."""
    target = A**31*F1**3/p**3
    scale = 10**8
    l,u = 0,scale
    while l+1<u:
        j = (l+u)//2
        if j**31*target.denominator<=target.numerator*scale**31:
            l = j
        else:
            u = j
    v = Fraction(l,scale)
    require(v>0 and v**31<=target,'Root direction')
    return v


def plan_bound(lo,hi):
    # A tangent at hi bounds the convex curve throughout the price cell.
    v = root_floor(hi)
    def lower(p):
        return v*(1+Fraction(3,31)*(1-p/hi))
    return max(line(p)-lower(p) for p in (lo,hi))/(r(.225)*C0)


def low_price_check(t,l,u):
    """Only a low T and a low C at this price could violate the affine bound."""
    cap = plan_bound(l,u)
    if cap<=0:
        return None
    t.gt('small_commitment',cmax,cap)
    z = line(u)**5*u**3
    low,high = r(.2),r(.6)
    for _ in range(16):
        mid = (low+high)/2
        if power(om0,C0,mid)>z:
            low = mid
        else:
            high = mid
    t.gt('cell_share',power(om0,C0,low),z)
    v = line(l)/(s*w0(om0)*low*(1+low))
    y,dy = resource(v,low,r(.60),L,C1+line(l)/l)
    t.gt('cell_quantity',r(1),y)
    t.gt('cell_derivative',-dy)
    n = L/5+f(low)*v
    w = w0(om1)*(1+low)**2
    t.gt('cell_price',beta*w/(n*V),qmin)
    cash = -r(m.B['b_I_min'])+max(m.LOW*(F1-l),m.HIGH*(F1-l))+r(5)*line(l)/3-l*C0
    factor = (1+beta/(2*V))/n-n
    t.gt('labor_sign',factor)
    t.gt('slack_industry',w*factor,cash)
    forward = (u+r(.02)+r(.05)*L)/(beta*qmin)
    t.gt('plan_contradiction',r('1.01e-34')/(cap**28*forward**3),
         (r(1.5)*(forward+s*cap))**30)
    return dict(low=float(l),high=float(u),cap=float(cap),quote_max=float(forward))


def consumption(t):
    # The v', x' and wage bounds used in 37b's conditional moment inequality.
    t.gt('small_relative_to_old',C0,cmax)
    t.gt('plan_available',r(1.27),m.K1+beta*L)
    t.gt('labor_next',r(1),(m.K1/5+r(.93))*r(.93))
    t.gt('share_next',(s*r(.61)*X*(1+X)*r(.93))**8,power(r(.362),cmax,X)*r(1.27)**3)
    t.gt('share_vs_previous',r(.6),X)
    t.gt('consumption_next',V*V*f(X),(r(.658)*(1+X)**2)**2)
    require(m.pc.ec.certify()['L']==1.01e-34 and m.K1<=r(.70),'37b product certificate')
    left,right = map(r,B['spot'])
    require((left,right)==(r(.28),r(.82)) and left<F1<right,'Spot partition')
    for p in (left,right):
        t.gt('global_tail',A**31*F1**3,line(p)**31*p**3)
    # On each exterior ray, T_lower-line is positive and grows outward.
    t.gt('left_slope',3*root_floor(left),31*a*left)
    t.gt('right_slope',31*a*right,3*A)
    t.gt('monotone_price',3*line(right),5*a*right)
    t.gt('omega_scale',1-om1,r(1.4)*om1)
    rows = []
    for j in range(56,164):
        row = low_price_check(t,Fraction(j,200),Fraction(j+1,200))
        if row:
            rows.append(row)
    return rows


def production_floor(w):
    return (w/5+r(.197)+r(.80)*(Q/r(.69))**2+s*(Q-r(.702))-r(.02)*r(.054))/r(1.054)


def lag_cost():
    # J(-1) = B_t(2) and unfinished(-1) = ramp_t(1)+B_t(1).
    return (r(.197)*Q+r(.80)/3*Q**3/r(.69)**2+s/2*(Gmin-C1)**2+
            r(.36)*J+r(.1)*J**2+r(.05)*J*Z)


def initial_strip(t):
    # As in 38b, derive G > Gmin from actual production and the lower output cutoff.
    d = Q-Gmin
    split = r(.49)
    w = w0(op1)*(1+split)**2
    t.gt('early_flexible',d)
    t.gt('early_above',production_floor(w)**8*d**5,power(op1,Gmin,split))
    k = s*split/((1+r(.60)*split)*d)
    for edge in [w0(op1),w0(op0)*(1+split)**2]:
        v = production_floor(edge)/k+edge*Q/5-r(.25)
        t.gt('early_sign',v)
        t.gt('early_below',v**2,edge**2+r(.25)**2)
    lower,upper = map(r,B['safe_rate_price'])
    require((lower,upper)==(r(1.6),r(1.93)) and Gmin>C1,'Prior bond interval')
    t.gt('finite_discount',(Gmin-C1)/M,lower)
    # Very large x cannot support a prior plan high enough for (1) in 38b.
    x = r(.515)
    wmin,wmax = w0(op1)*(1+x)**2,w0(op0)*(1+x)**2
    t.gt('high_share_v',r(1),(r(.69)/5+f(x)*r(.995))*r(.995))
    t.gt('high_share_bond',(r(2.2)*S)**2*f(x),(beta*wmax)**2)
    low = s*w0(op1)*x*(1+x)*r(.995)
    t.gt('high_share_demand',low**5*production_floor(wmin)**3,power(op1,C1+r(2.2)*M,x))
    # x<.515. q(-1) >= upper requires cW(-1) >= upper*S/beta.
    c = upper*S/beta
    for edge in [w0(op1),wmax]:
        t.gt('coarse_discount',f(x)*c*c+c*(Q*edge/5+f(x)*lag_cost()),edge**2)


def prior_cell(t,left,right,lo,hi):
    """A full omega x bond-price rectangle, including both endpoints."""
    # The industrial owner's date-t inherited bI is strictly above the floor.
    floor = beta*F0*lo-r(.02)
    upper = C1+M*hi
    d = Q-upper
    t.gt('price_or_delivery',min(d,floor))
    # Because P^8 d^5 decreases in the share variable x for fixed omega and G,
    # a decreasing-price envelope gives a uniform upper bound for x.
    a0,a1 = r(.1),r(.515)
    for _ in range(15):
        x = (a0+a1)/2
        if power(right,upper,x)>=floor**8*d**5:
            a0 = x
        else:
            a1 = x
    x = a1
    t.gt('previous_share',floor**8*d**5,power(right,upper,x))
    wage = w0(left)*(1+x)**2
    consumption_min = lo*S/beta
    labor_min = Q/5+f(x)*floor*d/(s*w0(left)*x*(1+x))
    # Contradiction 1: w=N*c does not permit both the minimum N and c.
    labor_gap = consumption_min*labor_min-wage
    # Contradiction 2: the worker's minimum consumption and known real costs
    # overrun available output. Concavity in w makes the endpoints sufficient.
    resource_gap = min(f(x)*consumption_min**2+consumption_min*(Q*edge/5+f(x)*lag_cost())-edge**2
                       for edge in (w0(right),wage))
    mechanism = 'both' if min(labor_gap,resource_gap)>0 else ('labor' if labor_gap>0 else 'resources')
    # Check signs separately. The two gaps have different units.
    if labor_gap>0:
        t.gt('labor_positive',labor_gap)
    if resource_gap>0:
        t.gt('resources_positive',resource_gap)
    require(labor_gap>0 or resource_gap>0,f'Undecided {left} {lo} {labor_gap} {resource_gap}')
    return dict(omega_left=float(left),omega_right=float(right),q_left=float(lo),q_right=float(hi),
                x_max=float(x),G_max=float(upper),P_min=float(floor),c_min=float(consumption_min),
                wage_max=float(wage),labor_min=float(labor_min),labor_gap=float(labor_gap),
                resource_gap=float(resource_gap),exclusion=mechanism)


def previous(t):
    require(r(m.B['b_I_min'])>r(Parameters().debt_floors[1]),'E35.I prior slack')
    initial_strip(t)
    rows = []
    bands = []
    for left,right in B['omega']:
        band = [prior_cell(t,r(left),r(right),Fraction(j,200),Fraction(j+1,200))
                for j in range(320,386)]
        rows.extend(band)
        counts = {k:sum(x['exclusion']==k for x in band) for k in ('labor','resources','both')}
        bands.append(dict(omega=[left,right],intervals=len(band),exclusion=counts))
    return rows,bands


def prove():
    t = m.Proof()
    start(t)
    universal(t)
    today = consumption(t)
    cells,bands = previous(t)
    report = dict(output_floor=float(Q),positive_plan_checks=len(today),bands=bands,
                  finite_bond_min=float((Gmin-C1)/M),slope=float(M),cost_floor=float(lag_cost()),
                  plan_ceiling=max(x['cap'] for x in today),margins=t.summary())
    return report,today,cells


def inherited(first,second,early):
    """Earlier starts and unfinished projects from E10 and E11, not today's investment."""
    require(min(first,second,early)>=0,'Nonnegative queues')
    return second,first+early


def coverage(plant,z,anchor):
    now = z['coordinates']
    require(plant['first']==now['first_project'] and plant['early']==now['early'],
            'Original construction queue and first ramp')
    new,built = inherited(*[r(plant[k]) for k in ('first','second','early')])
    require(new>=J and built>=Z,'Prior costs cannot be inferred from this queue')
    tests = []
    for j,(v,u) in enumerate(m.pc.prev.PLAN['ratios']):
        lag = r(v)*r(anchor['Q'])
        plan = r(u)*r(anchor['C'])
        if lag>=Q and C0<=plan<=C1:
            tests.append(dict(index=j,ratio=v,lagged=float(lag)))
    require([p['index'] for p in tests]==[3,4,5,6],'Archived synthetic stress grid')
    return dict(new=float(new),unfinished=float(built),excluded=tests)


def validate(rec):
    check_hashes(rec,FILES)
    z = m.validate(read(m.OUT))
    h = read(m.pc.prev.OUT)['summary']['anchor']
    out = rec['summary']
    require(rec['scope']==PLAN and z['policy']==out['policy'] and z['index']==out['index'],
            'Original records')
    require(out['coverage']==coverage(out['plant'],z,h) and out['proof']==prove()[0],
            'Domain, proof or coverage mismatch')
    return out


def run(base,root,out):
    sig = fingerprints(FILES)
    z = m.validate(read(m.OUT))
    model,info,_ = m.pc.au.header(base,root,m.pc.rp.HB)
    h = m.pc.prev.header(model)
    require(h==read(m.pc.prev.OUT)['summary']['anchor'] and info['weights']==z['policy']
            and digest(root/m.pc.rp.HB/'index.json')==z['index'],'Original archive')
    st = model.unpack_state(model.base)
    require(st.bonds.tolist()==z['coordinates']['bonds'] and st.inventory_prev==0.
            and st.mature==z['coordinates']['mature'] and st.ramp[1]==z['coordinates']['late'],
            'Older physical and financial coordinates')
    plant = dict(first=float(st.construction[0]),second=float(st.construction[1]),
                 early=float(st.ramp[0]))
    checks = coverage(plant,z,h)
    proof,prices,decisions = prove()
    summary = dict(policy=z['policy'],index=z['index'],plant=plant,coverage=checks,proof=proof)
    rec = dict(scope=PLAN,sha256_lf=sig,summary=summary)
    validate(rec)
    return finish(private_directory(out),rec,{'price_windows.csv':prices,'prior_rectangles.csv':decisions})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','out'):
        parser.add_argument('--'+key,type=Path)
    args = vars(parser.parse_args())
    require(all(args.values()) or not any(args.values()),'Full inputs or none')
    result = validate(run(**args) if args['base'] else read(OUT))
    print(result['coverage'],result['proof']['bands'])
