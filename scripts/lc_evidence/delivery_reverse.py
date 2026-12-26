"""#494. Necessary prices and preceding free-stock bounds from signed successors."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from . import delivery_parent_optimum as parent
from . import live_arrival_report as original
from . import live_deep_verify as direct
from .record import ROOT, finish, fingerprints, private_directory, read, require


DOC = ROOT/'references/lc_evidence_delivery_reverse_20261226.json'
P = read(DOC)
FILES = list(dict.fromkeys([*parent.FILES, *original.FILES, original.s.OUT,
                           *[ROOT/name for name in P['sources']], DOC, Path(__file__).resolve()]))
EPS, STATE = P['tolerance'], P['state_tolerance']
SIGNS = np.array(list(product((-1., 1.), repeat=4)))
FIELDS = ('status','reason','producer_debt','downstream_debt','stock_branch','z1_minus','z2_minus',
          'material_minus','pj_minus','queue_first','queue_last','previous_start','start','order','due',
          'old_order','free_stock','project_cost','project_value','bond_price','order_shadow',
          'order_gain','order_continuation','advance_price','advance_margin','stock_return',
          'net_spot_upper','stock_raw_lower','stock_lower','stock_upper','stock_lower_closed',
          'algebraic_error')
OUTCOMES = ('incomplete','ineligible','ambiguous','contradicted','compatible')


def check(actual, expected, tol, message):
    require(np.allclose(actual,expected,atol=tol,rtol=0.),message)


def debt_branch(face, floor):
    slack = face-floor
    if slack < -EPS:
        return 'below_floor'
    if slack > EPS:
        return 'interior'
    return 'at_floor' if abs(slack)<=STATE else 'ambiguous'


def stock_window(stock, advance_margin, current_cost, future_value, curvature, share_toll):
    """Return the open upper endpoint, and the lower endpoint with its inclusion flag."""
    if stock < -EPS:
        return dict(status='contradicted',reason='negative_free_stock')
    if -EPS <= stock < -STATE or STATE < stock <= EPS:
        return dict(status='ambiguous',reason='near_free_stock_corner')
    branch = 'corner' if abs(stock)<=STATE else 'interior'
    if advance_margin < -EPS:
        return dict(status='contradicted',reason='negative_advance_margin',stock_branch=branch)
    if advance_margin <= EPS:
        return dict(status='ambiguous',reason='near_advance_margin_boundary',stock_branch=branch)
    nmax = advance_margin/(1.-share_toll)
    lo = stock+(current_cost-future_value)/curvature
    hi = lo+nmax/curvature
    raw_lo = lo if branch=='interior' else None
    lower = max(0.,lo) if raw_lo is not None else 0.
    values = dict(stock_branch=branch,net_spot_upper=nmax,stock_raw_lower=raw_lo,
                  stock_upper=hi,stock_lower=lower,stock_lower_closed=raw_lo is None or lo<0.)
    if hi < -EPS:
        return dict(status='contradicted',reason='empty_nonnegative_stock',**values)
    if hi-lower <= EPS:
        return dict(status='ambiguous',reason='near_zero_stock_interval',**values)
    return dict(status='compatible',reason='necessary_only',**values)


def roots(t, x, u):
    """Recover scored quantities and normalized SDF weights from complete, ordered support."""
    m, p = t.m, t.m.p
    require(m.link==0. and m.l==2 and x.shape==(16,27) and u.shape==(16,32) and
            np.isfinite(x).all() and np.isfinite(u).all(), 'Complete root layout and restriction vintage')
    require(np.array_equal(m.eps,SIGNS) and np.array_equal(m.prob,np.full(16,1./16)) and
            0.<m.late<1. and m.e>0. and 0.<m.tau<1. and m.kI>0. and p.inventory_survival>0. and
            p.shock_persistence[1]!=0. and p.shock_persistence[2]!=0., 'Original shock law and model domain')
    check(x[:,4:],x[:1,4:],STATE,'Common inherited coordinates')
    shock = SIGNS*np.asarray(p.shock_scales)
    check(x[:,:4]-x[:,:4].mean(axis=0),shock,STATE,'Prescribed first innovation order')
    check(u[::2],u[1::2],STATE,'Verified tied collateral controls')
    missing_shocks = (x[:,1:3]-shock[:,1:3])/np.asarray(p.shock_persistence[1:3])
    check(missing_shocks,missing_shocks[:1],STATE,'Common predecessor material and start shocks')
    z = t.allocation(x,u)
    levels = m.positive_anchor*np.exp(u[:,:24])
    cons = levels[:,7:11]
    revenue = levels[:,4]*z['ds']/p.alpha_s
    pairs = [(levels[:,4],z['spot']), (cons,z['consumption']),
             (levels[:,13],z['shadow'][:,2]),(levels[:,18]-m.pref,z['shadow_due']),
             (levels[:,17]-m.qref,z['inv']),(revenue,z['pb']*z['yb']),
             (z['spot']+m.tau*z['charge'],z['point_price']),(levels[:,2],z['c'])]
    for actual, expected in pairs:
        check(actual,expected,EPS,'Direct level or marginal price from root controls')
    require((cons>0.).all(), 'Strictly positive conditional consumption')
    # The probability factors cancel between the numerator and denominator of W.
    log_mass = -np.log(cons[:,1:3])*np.asarray(p.gamma[1:3])
    mass = np.exp(log_mass-log_mass.max(axis=0))
    weight = mass/mass.sum(axis=0)
    gross = np.array([float(p.m_bar*np.exp(missing_shocks[0,0])),
                      float(p.pj_bar*np.exp(missing_shocks[0,1]))])
    require(np.isfinite(gross).all() and (gross>0.).all(), 'Positive predecessor marginal costs')
    return z, levels, revenue, weight, missing_shocks[0], gross


def reconstruct(t, x, u):
    """Independent necessary inversion, with no point estimate at a binding D floor."""
    m, p = t.m, t.m.p
    z, levels, revenue, weights, lag, prices = roots(t,x,u)
    wi, wd = weights.T
    state = x[0]
    c, due, stock = state[[5,19,18]]
    first, last, j = state[[9,7,8]]
    late, a, e = m.late, p.inventory_survival, m.e
    k, material, pj = p.adjustment_c, *prices
    old_c = (due-(1.-late)*c)/late
    check((1.-late)*c+late*old_c,due,STATE,'Two-batch arithmetic re-expansion')
    gates = [debt_branch(state[12+i], p.debt_floors[1+i]) for i in range(2)]
    result = dict.fromkeys(FIELDS)
    result.update(producer_debt=gates[0],downstream_debt=gates[1],z1_minus=float(lag[0]),
                  z2_minus=float(lag[1]),material_minus=float(material),pj_minus=float(pj),
                  queue_first=float(first),queue_last=float(last),previous_start=float(last),
                  start=float(j),order=float(c),due=float(due),old_order=float(old_c),free_stock=float(stock))

    def stop(status, reason):
        return dict(result,status=status,reason=reason)

    if 'below_floor' in gates:
        return stop('contradicted','inherited_debt_below_floor')
    if min(c,due,old_c,stock,j,first,last)<-EPS:
        return stop('contradicted','negative_inherited_quantity')
    if min(c,due,old_c)<=EPS:
        return stop('ambiguous','near_nonpositive_order')
    if j < -STATE:
        return stop('ambiguous','near_start_or_producer_debt_boundary')
    if j<=STATE:
        return stop('ineligible','no_strictly_interior_project_start')
    if j<=EPS or gates[0]=='ambiguous':
        return stop('ambiguous','near_start_or_producer_debt_boundary')
    if gates[0]!='interior':
        return stop('ineligible','binding_producer_debt_floor')
    project_cost = pj+p.chi_j*j+p.congestion*(first+last)+m.change*(j-last)
    project_value = wi@levels[:,13]
    result.update(project_cost=float(project_cost),project_value=float(project_value))
    if min(project_cost, project_value)<-EPS:
        return stop('contradicted','negative_project_cost_or_value')
    if min(project_cost,project_value)<=EPS:
        return stop('ambiguous','near_nonpositive_project_cost_or_value')
    q = project_cost/project_value
    require(np.isfinite(q) and q>0., 'Positive finite predecessor bond price')
    result['bond_price'] = float(q)
    # E35 can identify the producer discount even when the downstream one is an inequality.
    if gates[1]!='interior':
        status = 'ambiguous' if gates[1]=='ambiguous' else 'ineligible'
        return stop(status,'downstream_debt_'+gates[1])
    gain = wd@(p.alpha_c*revenue/due-(1.-e)*z['point_price'])
    continuation = wd@(late*z['shadow_due']+k*(z['c']-c))
    shadow = (k*(c-old_c)-q*continuation)/(1.-late)
    advance = (a/e)*(q*gain-shadow)
    margin = advance-p.storage_linear-m.tau*material/2.
    stock_return = wi@(a*(z['spot']+(1.-m.share)*z['U'])+m.kI*(z['inv']-stock))
    error = max(abs(shadow+(e/a)*advance-q*gain),
                abs(k*(c-old_c)-(1.-late)*shadow-q*continuation),
                abs(advance-(a/e)*(q*(gain+continuation/(1.-late))-k*(c-old_c)/(1.-late))))
    require(error<=EPS and np.isfinite([advance,stock_return,margin]).all(), 'Reconstructed algebraic identities')
    result.update(order_shadow=float(shadow),order_gain=float(gain),order_continuation=float(continuation),
                  advance_price=float(advance),advance_margin=float(margin),stock_return=float(stock_return),
                  algebraic_error=float(error))
    window = stock_window(stock,margin,p.storage_linear+p.storage_quadratic*stock,
                          q*stock_return,m.kI,m.tau)
    return dict(result,**window)


def positive(t, x, u, xminus, uminus):
    """Check inversion against a known parent and re-evaluate the actual E24 inequality."""
    m,p = t.m,t.m.p
    result = reconstruct(t,x,u)
    current = t.allocation(xminus,uminus)
    independent = direct.independent(m,xminus,uminus)
    future = direct.independent(m,x,u)
    stock, earlier, q = float(current['inv'][0]),float(xminus[0,18]),float(current['bond_price'][0])
    state_errors = [np.abs(xminus[0,1:3]-[result['z1_minus'],result['z2_minus']]).max(),
                    np.abs(xminus[0,7:9]-[result['queue_first'],result['queue_last']]).max(),
                    abs(xminus[0,5]-result['old_order']), abs(current['j'][0]-result['start']),
                    abs(current['c'][0]-result['order']),abs(stock-result['free_stock']),
                    abs((1.-m.late)*current['c'][0]+m.late*xminus[0,5]-result['due'])]
    state_error = max(state_errors)
    require(state_error <= STATE and result['producer_debt']=='interior', 'Replayed predecessor state')
    discount = p.beta*((current['consumption'][0,1:3]/future['cons'][:,1:3])**p.gamma[1:3]).mean(axis=0)
    i_euler = abs(q-discount[0])
    bond_error = abs(q-result['bond_price'])
    net_spot = float(independent['margins']['net_spot'][0])
    net_fee = float(independent['margins']['net_fee'][0])
    require(min(net_spot,net_fee)>0.,'Parent net spot and processing fee')
    advance = float(current['advance_price'][0])
    shadow = float(current['shadow_due'][0])
    margin = advance-p.storage_linear-m.tau*p.m_bar*np.exp(xminus[0,1])/2.
    price_errors = [abs((1.-m.tau)*net_spot+m.tau*net_fee-margin),
                    abs(advance-independent['advance'][0]),abs(shadow-independent['shadow'][0])]
    if result['downstream_debt']=='interior':
        require(result['status']=='compatible', 'Known predecessor satisfies necessary inequalities')
        price_errors.extend((abs(advance-result['advance_price']),abs(shadow-result['order_shadow']),
                             abs(margin-result['advance_margin']),abs(q-discount[1])))
        # A closed interval with tolerance is solely for verifying the numeric witness.
        # The reported necessary endpoints remain strictly open where the model requires it.
        require(result['stock_lower']-EPS<=earlier<=result['stock_upper']+EPS and
                -EPS<net_spot<result['net_spot_upper']+EPS,'Actual predecessor satisfies the reported stock bound')
    else:
        require(discount[1]<=q+EPS and result['advance_price'] is None and
                result['stock_upper'] is None, 'Do not invert a constrained downstream discount')
    sdf_i = (p.beta/16.)*(current['consumption'][0,1]/future['cons'][:,1])**p.gamma[1]
    receipts = p.inventory_survival*(future['spot']+(1.-m.share)*future['price'])+m.kI*(future['inv']-stock)
    gap = net_spot+p.storage_linear+p.storage_quadratic*stock+m.kI*(stock-earlier)-sdf_i@receipts
    e24 = max(0.,-stock,-gap,abs(stock*gap),abs(gap) if stock>EPS else 0.)
    price_error = max(price_errors)
    require(max(float(i_euler),bond_error,price_error,e24)<=EPS, 'Replayed predecessor prices and stock KKT')
    return dict(result,state_error=float(state_error),bond_error=float(bond_error),
                price_error=float(price_error),e24_error=float(e24))


def controls(study,version,ix,mode,cert):
    engine = original.s
    t = engine.system(study,ix,mode,version)
    archive = study/'实据校核_20261225'/'提前兑现A'
    receipt,states,choices = engine.read_solution(t,engine.folder(archive,ix,mode,5),5)
    match = next(z for z in cert['cases'] if (z['ix'],z['mode'],z['depth'])==(ix,mode,5))
    require(match['passed'] and receipt['artifact']==match['artifact'], 'Certified dynamic #441 source')
    result = []
    for layer in (0,1):
        for node in range(8**layer):
            current, choice = states[layer][[node]],choices[layer][[node]]
            descendants = slice(8*node,8*(node+1))
            alloc = t.allocation(current,choice)
            signed = original.verify.timed.transition(t,current,alloc)[0]
            check(signed[1::2],states[layer+1][descendants],STATE,'Saved compressed children')
            check(signed,t.m.successors(current,alloc)[0],STATE,'Both checked collateral signs')
            trial = positive(t,signed,np.repeat(choices[layer+1][descendants],2,axis=0),current,choice)
            result.append(dict(ix=ix,mode=mode,layer=layer,node=node,**trial))
    return result


def run(study,version,dest,base=None):
    cert = original.validate(read(original.s.OUT))
    recognized = parent.r.validate() if base else None
    audit, trials, fingerprints_used = [],[],FILES.copy()
    for ix,mode in parent.r.keys():
        verified = controls(study,version,ix,mode,cert)
        require(len(verified)==9,'One root and eight dynamic parents')
        audit.extend(verified)
        if base is not None:
            archive = base/'首月创新A'
            t,info = parent.a.setup(study,base,version,ix,mode)
            indices = parent.indices_for(t,archive,recognized)
            for month, source in info.items():
                values = parent.signed_roots(t,archive,month,source,indices)
                row = (dict(dict.fromkeys(FIELDS),status='incomplete',reason='missing_first_pair')
                       if values is None else reconstruct(t,*values))
                trials.append(dict(ix=ix,mode=mode,opening=month,**row))
    control = dict(n=len(audit),status=dict(Counter(z['status'] for z in audit)),
                   nonzero_predecessor_shocks=sum(abs(z['z1_minus'])>STATE or abs(z['z2_minus'])>STATE for z in audit),
                   stock_branches=dict(Counter(z['stock_branch'] for z in audit)),
                   maxima={k:max(z[k] for z in audit) for k in ('state_error','bond_error','price_error','e24_error')})
    tally = Counter(z['status'] for z in trials)
    summary = dict(id=P['id'],controls=control,attempted=len(trials),
                   outcomes={code:tally[code] for code in OUTCOMES})
    files = {'controls.csv':audit}
    if base is not None:
        require(len(trials)==104,'All 26 openings in each of four policy rules')
        fingerprints_used.append(parent.a.OUT)
        files['restrictions.csv'] = trials
    summary['sha256_lf'] = fingerprints(fingerprints_used)
    return finish(private_directory(dest),summary,files)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',required=True,type=Path)
    cli.add_argument('--dest',required=True,type=Path)
    cli.add_argument('--version',required=True,choices=['A','B'])
    cli.add_argument('--base',type=Path,help='Optional completed #489 archive. Otherwise controls only.')
    args = cli.parse_args()
    report = run(**vars(args))
    print('Positive controls',report['controls'],'#489 attempted',report['attempted'])
