"""#907. Necessary two-transition E35 test at fixed endpoint consumption and root bond price."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import argparse
import math

import numpy as np

from . import dispatch_industry_parent_step as old, live_credit
from .record import ROOT, VERIFY, read, write_json, require, digest, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_hours_bond_bridge_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [old.PUBLIC, REG, Path(__file__).resolve(), Path(live_credit.__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_hours_bond_bridge.py']
canonical = old.patch.canonical
OWNERS = ('W','I','D','F')
FREE = (0,1,3)
TOL = 1.e-8
GAMMA = (1,2,2,2)
UNITS = ('raw','scaled')


def peak(*arrays):
    return max(map(old.peak,arrays))


def ratio_rows(a):
    """Five one-sided deviations from the ratio to W. D only has an upper bound."""
    w,i,d,f = a
    return (i/w-1,1-i/w,f/w-1,1-f/w,d/w-1)


def common(points, upper, lower):
    """Find an exact separating witness OR a feasible convex mix for the relaxed box.

    Normalized weights refer to p_j A_Wj/(q'_j + eps), not physical probabilities.
    Small float systems propose supports only. Rational checks decide both verdicts.
    """
    dev = [ratio_rows(a) for a in points]
    caps = (upper-1,1-lower,upper-1,1-lower,upper-1)
    B = [[x-y for x,y in zip(r,caps,strict=True)] for r in dev]
    A = np.asarray(B,float)
    for n in range(1,min(len(points),5)+1):
        for ii in combinations(range(5),n):
            for jj in combinations(range(len(points)),n):
                matrix = A[np.ix_(jj,ii)]
                for dual,m in ((True,matrix),(False,matrix.T)):
                    system = np.ones((n+1,n+1))
                    system[:n,:n] = m
                    system[n,n] = 0.
                    try:
                        v = np.linalg.solve(system,np.eye(n+1)[-1])[:n]
                    except np.linalg.LinAlgError:
                        continue
                    if not np.isfinite(v).all() or min(v)<-1.e-10:
                        continue
                    weights = [F(max(float(x),0.)) for x in v]
                    total = sum(weights)
                    if total<=0:
                        continue
                    weights = [w/total for w in weights]
                    if dual:
                        bound = min(sum(w*b[i] for w,i in zip(weights,ii,strict=True)) for b in B)
                    else:
                        bound = max(sum(w*B[j][i] for w,j in zip(weights,jj,strict=True))
                                    for i in range(5))
                    if (dual and bound>0) or (not dual and bound<=0):
                        return dict(status='excluded' if dual else 'not_excluded',
                                    bound=float(bound),support=list(ii if dual else jj),
                                    weights=list(map(str,weights)))
    return dict(status='unresolved',bound=None,support=[],weights=[])


def envelopes(A,prob,q,eps):
    require(len(A)==len(prob)>0 and q>eps>0 and all(p>0 for p in prob)
            and sum(prob)==1 and all(len(a)==4 and min(a)>0 for a in A),'Positive E35 moments')
    b = q+eps
    L = min(p*max(a) for p,a in zip(prob,A,strict=True))/b
    require(L>2*eps,'Positive common lower bound for intermediate debt price')
    a = (1-2*eps/L)*(q-eps)
    return a,b,L


def lower_shift(ratio,gi,gl,q,eps,L,gmax):
    """If all endpoint consumption factors lie in [1/s,s], how small can s be?

    The power bound and dyadic bisection are rational. 1-1/s <= log(s).
    """
    def excludes(s):
        return (ratio*(q-eps)*(1-2*eps*s**(2*gmax)/L) >
                (q+eps)*s**(2*(gi+gl)))
    lo,hi = F(1),F(2)
    if excludes(lo):
        for _ in range(50):
            mid = (lo+hi)/2
            if excludes(mid):
                lo = mid
            else:
                hi = mid
    return 1-1/lo



def robust_witness(A,price,eps,L,weight):
    """A short two-inequality certificate. All ratio bounds are outward.

    This uses W, F and D only. W gamma=1, F and D gamma=2. Perturbing all
    endpoints by factors in [1/s,s] lowers L at worst by s**4 and can
    move each ratio to W by factors s**(+/-6).
    """
    require(0<=weight<=1 and L>2*eps and price>eps>0,'Positive normalized certificate')

    def margin(s):
        if L<=2*eps*s**4:
            return F(-1)
        high = (price+eps)/((1-2*eps*s**4/L)*(price-eps))
        return min(weight*(1/high-s**6*f/w) + (1-weight)*(d/(w*s**6)-high)
                   for w,i,d,f in A)

    base = margin(F(1))
    lo,hi = F(1),F(2)
    if base>0:
        for _ in range(45):
            mid = (lo+hi)/2
            if margin(mid)>0:
                lo = mid
            else:
                hi = mid
    # Lower rounded figures only. For s>=1, log(s)>=1-1/s.
    return dict(margin=float(base),positive=bool(base>0),
                gap_floor_1e9=math.floor(base*10**9),
                log_floor_1e9=math.floor((1-1/lo)*10**9),
                factor=str(lo),at_factor_positive=bool(margin(lo)>0))

def bound(c,c2,q,beta,gamma,prob):
    """Original 16-branch cutoff, even when consumption is identical on each pair."""
    require(tuple(gamma)==GAMMA and c.shape==(4,) and c2.shape==(16,16,4)
            and len(prob)==16 and min(c)>0 and c2.min()>0 and beta>0,
            'Locked exponents and both transitions with positive consumption')
    b,price = F(float(beta)),F(float(q))
    eps = F(1,10**8)*min(b,F(1))
    p = [F(float(u)) for u in prob]
    A = [[b*b*sum(p[k]*(F(float(c[i]))/F(float(c2[j,k,i])))**g for k in range(16))
          for i,g in enumerate(GAMMA)] for j in range(16)]
    low,high,L = envelopes(A,p,price,eps)
    # Removing repeated points is valid for convex-hull membership, not for L.
    distinct = list(dict.fromkeys(tuple(a) for a in A))
    ratios = []
    for i in range(4):
        for l in FREE:
            if i==l:
                continue
            R = min(a[i]/a[l] for a in A)
            gap = R-high/low
            motion = lower_shift(R,GAMMA[i],GAMMA[l],price,eps,L,max(GAMMA))
            ratios.append(dict(pair=OWNERS[i]+'/'+OWNERS[l],minimum=float(R),gap=float(gap),
                               excluded=bool(gap>0),log_floor=float(motion)))
    hull = common(distinct,high/low,low/high)
    require(not any(x['excluded'] for x in ratios) or hull['status']!='not_excluded',
            'Ordered ratio and common-weight tests compatible')
    return dict(eps=float(eps),L=float(L),ratio_allowance=float(high/low-1),
                distinct=len(distinct),ratios=ratios,hull=hull,
                short=robust_witness(distinct,price,eps,L,F(21,100)),
                moments=[[float(v) for v in row] for row in A])


def e35(t,x,v,w):
    """Audit all raw and scaled rows 6..9 and the borrowing projection independently."""
    z = t.allocation(x,v)
    model = t.m
    p = model.p
    n = len(x)
    y = model.successors(x,z).reshape(-1,27)
    full = np.repeat(w,2,axis=0)
    c = z['consumption']
    c1 = t.allocation(y,full)['consumption'].reshape(n,16,4)
    require(min(c.min(),c1.min(),z['bond_price'].min())>0., 'Strictly positive levels')
    r = p.beta*(c[:,None,:]/c1)**np.array(p.gamma)
    total = np.einsum('j,ijk->ik',model.prob,r)
    gap = z['bond_price'][:,None]-total
    slack = z['next_bonds'][:,2]-p.debt_floors[2]
    scaled_slack = slack/model.c0.output
    branch = scaled_slack<gap[:,2]/p.beta
    absolute = gap.copy()
    absolute[:,2] = np.where(branch,slack,gap[:,2])
    scaled = gap/p.beta
    scaled[:,2] = np.minimum(scaled_slack,scaled[:,2])
    err = peak(gap-old.bonds(t,x,v,w),c1[:,::2]-c1[:,1::2],
                   total-np.einsum('j,ijk->ik',t.prob,r[:,1::2]))
    for norm,row in ((False,absolute),(True,scaled)):
        submitted = t.residual(x,v,w,norm)[:,old.E35]
        direct = live_credit.euler(slack,gap[:,2]/(p.beta if norm else 1.),model.c0.output,p.beta,norm)
        err = max(err,peak(row-submitted,row[:,2]-direct))
    require(err<1.e-11,'Independent two-scale E35 replay')
    return z,y,full,c1,r,total,dict(error=err,raw=peak(absolute),scaled=peak(scaled),
                                    projected=int(sum(branch)),slack=float(slack.min()))


def evaluate(t,x,v,w,u,expected,original):
    z,y,full,c1,r,_,outer = e35(t,x,v,w)
    inner_z,_,_,c2,_,s,inner = e35(t,y,full,np.repeat(u.reshape(8,8,32),2,axis=0).reshape(-1,32))
    require(max(inner['raw'],inner['scaled'])<=TOL and all(
            abs(outer[n]-peak(np.asarray(expected[n+'_rows'])[old.E35]))<1.e-11 for n in UNITS),
            'Original child E35 and signed parent E35')
    require((max(outer['raw'],outer['scaled'])<=TOL)==original,'Retain original parent failure')
    m = t.m
    c,q = z['consumption'][0],z['bond_price'][0]
    calc = bound(c,c2,q,m.p.beta,m.p.gamma,m.prob)
    A = np.array(calc['moments'])
    exact = peak(r[0]*s-A,A[::2]-A[1::2],c1[0]-inner_z['consumption'])
    require(exact<1.e-11,'Consumption cancellation and collateral equivalence')
    if original:
        require(not any(k['excluded'] for k in calc['ratios']) and calc['hull']['status']=='not_excluded',
                'Original solution is a positive control')
    return dict(parent=outer,child=inner,cancellation=exact,**calc)


def pair(lab,edition):
    t,x,v,y,w,u,_,proof,_,seal = old.archive(lab,edition)
    require(seal==read(old.PUBLIC)['controls'],'Same parent and eight-solution signature')
    home = lab.parent.parent/'交付与货权_20261227/runs654/pair4'
    parent = read(lab.parent.parent/'交付与货权_20261227/runs670/child0/registration.json')['initial']['parent']
    file = home/'tree.npz'
    require(digest(file)==parent['source']['warm_tree'],'Original positive control')
    with np.load(file,allow_pickle=False) as f:
        W,U,Y2 = f['v1'],f['v2'],f['x2']
    result = []
    with old.prior.six.d5.model.installed(t,'both'),old.prior.parent.solve.tp.terminal(t):
        require(np.array_equal(t.m.prob,np.full(16,1/16)) and np.array_equal(t.prob,np.full(8,1/8))
                and t.m.p.beta==.99 and tuple(t.m.p.gamma)==GAMMA,'Fixed utility and original support')
        require(peak(old.advance(t,y,W)-Y2)<1.e-12,'Original inherited state through second transition')
        for i,sign in enumerate(old.SIGNS):
            ctx = old.patch.renew._context(t,x,y,v,sign)
            row = {}
            for label,a,b in (('original',W,U),('renewed',w,u)):
                report = old.patch.renew._evaluate(t,ctx,v,a,sign)
                require(report==proof[label][i],'Original #722 vectors and signing threshold')
                row[label] = evaluate(t,ctx[0],v,a,b,report,label=='original')
            result.append(row)
    require(result[0]==result[1],'Same two signed comparisons')
    return dict(seal=seal,cases=result)

def registration():
    plan = read(REG)
    old.verify(read(old.PUBLIC))
    require(plan['id']==907 and plan['case']==dict(pair=4,arm='both',rule='i1_near',
            signs=list(old.SIGNS),editions=['A','B'],owners=list(OWNERS),
            e35=list(range(6,10)),tolerance=TOL) and old.E35==slice(6,10) and
            plan['posthoc']['utility_gamma']==list(GAMMA) and plan['posthoc']['beta']==.99 and
            plan['posthoc']['weight_F_lower']==[21,100] and plan['posthoc']['weight_D_upper']==[79,100],
            'Two transitions, same probabilities, endpoints and debt test')
    return plan


def aggregate(item):
    require(len(item['cases'])==2 and item['cases'][0]==item['cases'][1],'Two matching signs')
    results = {}
    for label,r in item['cases'][0].items():
        ratios = r['ratios']
        require(len(ratios)==9 and len(r['moments'])==16 and r['distinct']==8,
                'All ordered comparisons and both collateral members')
        results[label] = dict(
            raw=max(r['parent']['raw'],r['child']['raw']),
            scaled=max(r['parent']['scaled'],r['child']['scaled']),
            child_peak=max(r['child'][k] for k in UNITS),
            identity=max(r['parent']['error'],r['child']['error'],r['cancellation']),
            observed_D_projections=r['parent']['projected']+r['child']['projected'],
            L=r['L'],ratio_allowance=r['ratio_allowance'],epsilon=r['eps'],
            pair_excluded=sum(z['excluded'] for z in ratios),
            hull=r['hull']['status'],hull_bound=r['hull']['bound'],
            short_gap_floor_1e9=r['short']['gap_floor_1e9'],
            log_floor_1e9=r['short']['log_floor_1e9'])
    return results


def replay(lab):
    plan = registration()
    source = fingerprints(FILES)
    lab = lab.resolve()
    path = (lab/'结构续验_20261230'/'融资消元').resolve()
    require(not lab.is_relative_to(ROOT) and not path.is_relative_to(ROOT),'Private archives only')
    prior = plan['prior']
    checks = {'登记.json':'registration','bridge.py':'calculation',
              '见证说明.md':'short_plan','proof.py':'short_code'}
    require(all(digest(path/name)==prior[key] for name,key in checks.items()) and
            read(path/'登记.json')=={k:v for k,v in plan.items() if k not in ('prior','posthoc')},
            'Original plan and compact witness registration')
    trials = []
    for ed in 'AB':
        before = path/f'{ed}.json'
        after = path/f'proof{ed}.json'
        require(digest(before)==prior['replay'] and digest(after)==prior['short_replay'],
                'Both original private checksums')
        r = pair(lab,ed)
        initial = read(before)
        require(r==read(after) and r['seal']==initial['seal'] and
                all({k:v for k,v in case.items() if k!='short'}==initial['cases'][i][label]
                    for i,rows in enumerate(r['cases']) for label,case in rows.items()),
                'Earlier private checks and exact witness reconstruction')
        trials.append(r)
    require(trials[0]==trials[1] and fingerprints(FILES)==source and registration()==plan,
            'Both archives and unchanged sources')
    report = aggregate(trials[0])
    return dict(id=907,sha256_lf=source,prior=prior,archive=trials[0]['seal'],
                editions=2,signs=2,transitions=2,nonlinear_solves=0,
                aggregate=report,aggregate_sha256=canonical(report))


def verify(result):
    plan = registration()
    require(set(result)=={'id','sha256_lf','prior','archive','editions','signs','transitions',
                          'nonlinear_solves','aggregate','aggregate_sha256'} and
            result['id']==907 and result['prior']==plan['prior'] and
            result['sha256_lf']==fingerprints(FILES) and
            result['archive']==read(old.PUBLIC)['controls'] and
            result['editions']==result['signs']==result['transitions']==2 and
            result['nonlinear_solves']==0,'Original archives and source fingerprints')
    a = result['aggregate']
    require(set(a)=={'original','renewed'} and canonical(a)==result['aggregate_sha256'],
            'Ordered comparison and aggregate fingerprint')
    for k,r in a.items():
        require(set(r)=={'raw','scaled','child_peak','identity','observed_D_projections','L',
                         'ratio_allowance','epsilon','pair_excluded','hull','hull_bound',
                         'short_gap_floor_1e9','log_floor_1e9'} and
                all(type(v) in (float,int) and math.isfinite(v) for key,v in r.items() if key!='hull')
                and r['L']>2*r['epsilon'] and 0<r['ratio_allowance']<1.e-6 and
                r['epsilon']==9.9e-9 and 0<=r['identity']<1.e-11 and 0<=r['child_peak']<=TOL and
                r['pair_excluded']==r['observed_D_projections']==0 and
                type(r['short_gap_floor_1e9']) is int and type(r['log_floor_1e9']) is int,
                'Aggregates only, original two-scale replay and fixed tolerance')
        if k=='original':
            require(0<=min(r['raw'],r['scaled'])<=max(r['raw'],r['scaled'])<=TOL and
                    r['hull']=='not_excluded' and r['hull_bound']<=0 and
                    r['short_gap_floor_1e9']<=0 and r['log_floor_1e9']==0,'Positive control')
        else:
            require(min(r['raw'],r['scaled'])>TOL and r['hull']=='excluded' and
                    r['hull_bound']>0 and r['short_gap_floor_1e9']>0 and r['log_floor_1e9']>0,
                    'Original rejection and strict two-constraint separation')
    return dict(id=907,screen=a['renewed']['hull'],
                short_gap_floor_1e9=a['renewed']['short_gap_floor_1e9'],
                endpoint_log_floor_1e9=a['renewed']['log_floor_1e9'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab is not None or not args.publish,'Publication requires both archives')
    body = replay(args.lab) if args.lab is not None else read(PUBLIC)
    print(verify(body))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if args.lab is not None:
        require(body==read(PUBLIC),'Same published aggregates')

