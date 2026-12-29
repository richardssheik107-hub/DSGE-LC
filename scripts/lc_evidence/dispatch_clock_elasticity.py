"""#932. Conditional absorption with one common coefficient vector."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.spatial import ConvexHull

from . import (dispatch_industry_archive as archive, dispatch_recipe_identity as original,
               dispatch_recipe_numeraire as units, live_demand as prices, usage)
from .record import ROOT, VERIFY, digest, fingerprints, read, require


REG = ROOT/'references/lc_evidence_dispatch_clock_elasticity_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*units.FILES,units.PUBLIC,units.d.PUBLIC,*archive.FILES,*usage.FILES,
                           prices.OUT,REG,Path(__file__).resolve(),
                           ROOT/'tests/test_lc_dispatch_clock_elasticity.py']))
canonical,seal = units.marks.canonical,units.marks.seal
EPS = 1.e-10
CAP,DEPTH = 8192,42
FLOORS = (.28,.2864)
ANCHORS = ('use_fixed','use_hold','production_outer_hold')
GROUPS = ('all','early','late','strict','strict_early','strict_late')
COUNTS = (20,7,13,10,1,9)
TINY = np.finfo(float).tiny


def signature():
    plan = read(REG)
    require(plan['id']==932 and tuple(plan['anchors'])==ANCHORS and tuple(plan['share_floors'])==FLOORS,
            'Original scope and both conditional share floors')
    return canonical(fingerprints(FILES))


def _private(lab, directory):
    require(lab.is_absolute() and lab.resolve()==lab and not lab.is_relative_to(ROOT),'Authorized study')
    return lab/'结构续验_20261230'/'需求取舍'/directory


def _history(lab):
    home = _private(lab,'弹性证伪')
    plan = read(REG)['screening_receipts']
    names = {'registration':'登记.json','first':'A.json','second':'精确端点登记.md','exact':'精确端点.json'}
    require({k:digest(home/v) for k,v in names.items()}==plan and digest(home/'B.json')==plan['first'],
            'Prior screening provenance and two editions unchanged')
    return read(home/'A.json'),read(home/'精确端点.json')


def necessary_share(rate, quote, f, L):
    """Gross product quote and a zero receiving surcharge give a necessary share."""
    require(rate>0. and quote>0. and np.all(f>0.) and np.all(L>0.),'Positive matched valuation inputs')
    return rate*quote*f/(f+L)


def share_floor(lab, ed, panel):
    """Read the common #931 primitives and independently build its zero-fee floor."""
    proof = _private(lab,'结构份额')/'签收.json'
    receipt = read(REG)['private_receipt_931']
    require(digest(proof)==receipt,'First #931 signature')
    report = read(proof)['report']
    study = lab.parent.parent
    snapshot,record = archive.load(study,ed)
    require(record['sha256']==report['archive'],'Same monthly quotation source edition')
    company,_ = usage.firm_rows()
    rates = [row['input']/row['output'] for row in company
             if row['firm']=='YN' and row['product']=='LFP' and row['input_type']=='LC']
    require(len(rates)==3,'Three distinct company utilization rates')
    rate = min(rates)
    src = prices.SRC['smm']
    path = study.parent.parent/'IC-DSGE'/'data'/src['file']
    require(digest(path)==src['sha256']==report['workbook'],'Original common SMM workbook')
    calendar = list(snapshot['month'])
    with path.open('rb') as fh:
        workbook = load_workbook(fh,read_only=True,data_only=False)
        try:
            quotes = prices.cells(workbook[src['price_sheet']],3,
                                  {1:'日期',2:'碳酸锂（99.5%电池级/国产,元/吨）',16:'磷酸铁锂（动力型,元/吨）'},
                                  4,2139,1,[2,16],calendar)
        finally:
            workbook.close()
    address = {}
    for i,(m,_) in enumerate(panel['month']):
        x = panel['x'][panel['offset'][i]:panel['offset'][i+1]]
        require(np.array_equal(np.repeat(x[::8,0],8,axis=0),x[:,0]),'Native repeated first endpoints')
        address[m] = x[::8,0]
    for i,(_,m) in enumerate(panel['month']):
        address.setdefault(m,panel['x'][panel['offset'][i]:panel['offset'][i+1],1])
    keys = [m for m in calendar if m>'2024-07' and m in address]
    require(len(keys)==13 and set(keys)==set(report['panel']),'Same common months and original address choice')
    minima,addresses = [],0
    for m in keys:
        a,b = np.array([x for _,x in quotes[m]],dtype=float).mean(0)
        require(abs(a-snapshot['p'][calendar.index(m)])<1.e-6,'Unchanged carbonate monthly quote')
        f,L = address[m][:,:2].T
        floor = float(necessary_share(rate,a/b,f,L).min())
        require(abs(floor-report['panel'][m]['min_implied_s_no_urgency'])<=EPS,
                'Independent raw zero-fee floor by month')
        minima.append(floor)
        addresses += len(f)
    require(addresses==1280 and min(minima)>=FLOORS[1],'Rounded #931 bound is conservative')
    return dict(source=receipt,months=len(keys),addresses=addresses,minimum=min(minima),
                most_restrictive_month=max(minima))


def _read(lab, ed):
    source = read(original.PUBLIC)
    units.d.verify(read(units.d.PUBLIC))
    original.verify(source)
    unit_proof = read(units.PUBLIC)
    units.verify(unit_proof)
    original.previous(lab)
    p = dict(source['parameters'])
    p['c'] = 1.-p['phi']-p['n']-p['s']
    require(abs(p['c']-.10)<EPS,'Contract share implied by the signed original')
    panel = original.load(lab,ed)
    prior = _private(lab,'结构份额').parents[1]/'独立需求'/'量尺分离'/f'{ed}.json'
    archive_rows = read(prior)
    require(canonical(archive_rows)==unit_proof['private'],'Two signed #927 archive editions')
    forecast = units.marks.forecast.load(lab.parent.parent,ed)
    windows,by_group = {k:{} for k in ANCHORS},{g:[] for g in GROUPS}
    identity_peak,addresses = 0.,0
    for i,(m,after) in enumerate(panel['month']):
        d = np.asarray(panel['x'][panel['offset'][i]:panel['offset'][i+1]])
        chosen = forecast['dates'].index(m)
        require(forecast['dates'][chosen+1]==after,'Original adjacent endpoint')
        start_yield, precision = (float(forecast['production'][k][chosen]) for k in ('q1','q1_half'))
        f,L,P,pi = d[:,:,0].T,d[:,:,1].T,d[:,:,2].T,d[:,:,3].T
        dz = d[:,1,4]-d[:,0,4]+np.log(d[:,1,6]/d[:,0,6])
        wage = np.log(d[:,1,5]/d[:,0,5])
        target = original.identity(d,p)[2]
        raw = 1.2*(np.log(pi[1]/pi[0])-wage)+1.125*np.log(f[1]/f[0])-.05*np.log(L[1]/L[0])-dz
        identity_peak = max(identity_peak,float(np.abs(raw).max()))
        require(np.abs(raw+target).max()<=EPS,'Independent conditional identity and native row order')
        by_group['all'].append(m)
        group = 'early' if i<7 else 'late'
        by_group[group].append(m)
        if bool(panel['strict'][i].all()):
            by_group['strict'].append(m)
            by_group['strict_'+group].append(m)
        # Save inputs from #926 separately from the audited physical split.
        real_price = panel['real_spot'][i]
        for k in ANCHORS:
            windows[k][m] = dict(f=f[0],L=L[0],P=P[0],L2=L[1],dz=dz,wage=wage,
                use=panel['use_t'][i], price=float(np.log(real_price[1]/real_price[0])),
                yield_center=start_yield, print_half=precision)
        addresses += len(d)
    for m,z in units.d.book.load(lab,ed):
        r = units.d.pair(z)
        Q = np.broadcast_to(z['Q1'][:,:,None],z['Q2'].shape).ravel()
        for name in ANCHORS:
            a = windows[name][m]
            require(max(np.abs(a[k]-v).max() for k,v in zip(('L','L2','P','f'),(r[0],r[1],r[4],r[5]),strict=True))<=EPS,
                    'Signed quantities match every continuous path')
            a.update(hold=r[2]*(0. if name=='use_fixed' else units.d.R),k=r[6],star=r[3],Q=Q)
            windows[name][m] = _endpoints(a,name)
            h,_ = windows[name][m]
            lo,hi = interval(h,(.5,.5*p['s'],.5*p['c']))[:2]
            m0 = 'print_outer' if name=='production_outer_hold' else 'use_first'
            m1 = 'fixed' if name=='use_fixed' else 'vary'
            ref = np.asarray(archive_rows[m][m0][m1])
            native = (lo<=EPS) & (hi>=-EPS)
            require(np.array_equal(native,(ref[:,0]<=.5)&(ref[:,1]>=.5)), 'Original #925/#927 support mask')
    require(addresses==13824 and tuple(map(len,by_group.values()))==COUNTS and identity_peak<=EPS,
            'Original model identity and month roster')
    return p,panel,windows,by_group,identity_peak


def _endpoints(a, name):
    """Columnar, same-address mass, prices, left side and fixed buyer wages."""
    u,v = a['use']
    if name=='production_outer_hold':
        factor_low = a['Q']/(a['yield_center']+a['print_half'])
        factor_high = a['Q']/(a['yield_center']-a['print_half'])
        first_low,first_high = factor_low*(u-.5)-a['L'],factor_high*(u+.5)-a['L']
        Ulo,Uhi = factor_low*(v-.5),factor_high*(v+.5)
    else:
        first_low = first_high = a['f']
        total = a['f']+a['L']
        Ulo,Uhi = total*(v-.5)/(u+.5),total*(v+.5)/(u-.5)
    Llo,Lhi = a['L2']-a['hold'],a['L2']+a['hold']
    Plo,Phi = a['P']*np.exp([a['price']-.01,a['price']+.01])[:,None]
    require(min(first_high.min(),Llo.min(),Plo.min(),a['k'].min(),a['star'].min())>0.,'Positive native receipts')
    return np.column_stack((first_low,first_high,a['L'],a['P'],Ulo,Uhi,Llo,Lhi,Plo,Phi,
                            a['k'],a['star'],a['wage'],a['dz'])),np.arange(len(Ulo))


def interval(rows, point, method='algebraic'):
    """Infimum and upper bounds in actual receipts for each native address.

    The third result is attained at a physical receipt or approached at an
    input endpoint. Positive witness margins rule out endpoint-only fits.
    """
    e,a,b = point
    D = max(0.,1.+.15*e+a+b)
    B = max(0.,D-a)
    first_lo,first_hi,L,P,Ulo,Uhi,Llo,Lhi,Plo,Phi,k,star,wage,dz = rows.T

    def value(f,l,p):
        return (D*np.log(p+k*np.maximum(f-star,0.))+B*np.log(np.maximum(f,TINY))-b*np.log(l))

    first_lo_val = value(first_lo,L,P)+D*wage+dz
    first_hi_val = value(first_hi,L,P)+D*wage+dz
    if e>=0. or np.all(Llo==Lhi):
        lower = value(Ulo-Lhi,Lhi,Plo)-first_hi_val
        upper = value(Uhi-Llo,Llo,Phi)-first_lo_val
        supported = upper.copy()
    else:
        kink = np.clip(Ulo-star,Llo,Lhi)
        lower = np.minimum.reduce([value(Ulo-x,x,Plo) for x in (Llo,kink,Lhi)])-first_hi_val
        top = np.maximum(Llo,np.minimum(Uhi,Lhi))
        kinks = Uhi-star
        lo_inactive = np.clip(kinks,Llo,top)
        inactive = np.clip((-b)*Uhi/max(B-b,TINY),lo_inactive,top)
        bare = value(Uhi-inactive,inactive,Phi)
        end = np.maximum(Llo,np.minimum(top,kinks))
        left,right = Llo.copy(),end.copy()
        if method=='bracket':
            for _ in range(42):
                mid = (left+right)/2.
                x = Uhi-mid
                diff = (-b)/mid-B/np.maximum(x,TINY)-D*k/(Phi+k*np.maximum(x-star,0.))
                left = np.where(diff>=0.,mid,left)
                right = np.where(diff<=0.,mid,right)
            active = (left+right)/2.
        else:
            # On the surcharge section the derivative has a positive
            # denominator. Its numerator is a quadratic; the lower root
            # is the unique stationary candidate in this section.
            q = Phi+k*(Uhi-star)
            q_safe = np.where(end>Llo,q,Phi+k*Uhi)
            C = (-b)*Uhi*q_safe
            N = (-b)*(Uhi*k+q_safe)+B*q_safe+D*k*Uhi
            square = np.maximum(0.,N*N-4.*k*(D+B-b)*C)
            active = np.clip(2.*C/np.maximum(N+np.sqrt(square),TINY),Llo,end)
            left = np.maximum(Llo,active-EPS*.01)
            right = np.minimum(end,active+EPS*.01)
        # Use a feasible stationary point for a witness, and opposite
        # sides of its bracket for the independently verified outer test.
        supported = np.maximum(bare,value(Uhi-active,active,Phi))-first_lo_val
        flex_hi = Uhi-left
        active_upper = (D*np.log(Phi+k*np.maximum(flex_hi-star,0.))+
                        B*np.log(np.maximum(flex_hi,TINY))-b*np.log(right))
        upper = np.maximum(np.maximum(bare,active_upper)-first_lo_val,supported)
    lower = np.where(Ulo>Lhi,lower,-np.inf)
    upper = np.where(first_lo>0.,upper,np.inf)
    supported = np.where(first_lo>0.,supported,np.inf)
    return lower,np.where(Uhi>Llo,upper,-np.inf),np.where(Uhi>Llo,supported,-np.inf)


def cells(sign, floor=0., fixed=False, weak=False):
    e = .5 if sign>0 else -1.
    if fixed:
        return [np.array([[0.,0.,0.],[e,e*.15,e*.10]])]
    rest = .85
    raw = np.array([[0.,0.,0.],[e,e*floor,0.],[e,e*rest,0.],[e,e*floor,e*(rest-floor)]])
    if not weak or sign<0:
        return [raw]
    # 16*a<=D is an affine halfspace. Keep all interior vertices and cut edges.
    val = raw@np.array([-.15,15.,-1.])-1.
    pts = [x for x,r in zip(raw,val,strict=True) if r<=0.]
    for i,j in combinations(range(4),2):
        if val[i]*val[j]<0.:
            pts.append(raw[i]+(raw[j]-raw[i])*val[i]/(val[i]-val[j]))
    hull = np.unique(pts,axis=0)
    if len(hull)==4:
        return [hull]
    return [np.vstack((hull.mean(0),hull[edge])) for edge in ConvexHull(hull).simplices]


def _mask(rows, vertices, method):
    lo,hi = zip(*(interval(rows,v,method)[:2] for v in vertices),strict=True)
    return (np.min(lo,axis=0)<=EPS)&(np.max(hi,axis=0)>=-EPS)


def witness(panels, point, floor):
    e,a,b = point
    if abs(e)<=EPS or e<=-1.+EPS or e>.5+EPS:
        return None
    s,c = a/e,b/e
    n = .85-s-c
    if min(s,c,n)<=EPS or s<floor-EPS:
        return None
    smallest = np.inf
    for rows,ix in panels.values():
        lo,_,high = interval(rows,point)
        adj_l,_,adj_h = interval(rows,point,'bracket')
        gap = np.minimum.reduce((-lo,high,-adj_l,adj_h))
        if len(ix)==0 or gap.max()<=EPS:
            return None
        smallest = min(smallest,float(gap.max()))
    return dict(epsilon=1.+float(e),shares=[float(s),float(c),float(n)],margin=smallest)


def search(panels, simplexes, floor=0., seed=None):
    """Cover the chosen simplex union and independently recheck each cut."""
    tests = checked = 0
    if seed is not None:
        proof = witness(panels,np.asarray(seed,float),floor)
        if proof:
            return dict(result='feasible',witness=proof,nodes=0,cuts=0,unresolved=0)
    queue = [(v,panels,0) for v in simplexes]
    unresolved = 0
    while queue and tests<CAP:
        vertices,group,depth = queue.pop()
        tests += 1
        remaining = {}
        for day,(rows,ix) in group.items():
            mask = _mask(rows,vertices,'algebraic')
            # Only remove an address if both methods exclude it. Every cut
            # then has a proof on every still-admissible native address.
            if not mask.all():
                mask |= _mask(rows,vertices,'bracket')
            if not mask.any():
                checked += 1
                break
            remaining[day] = rows[mask],ix[mask]
        if len(remaining)<len(group):
            continue
        for p in (vertices.mean(0),*vertices):
            proof = witness(remaining,p,floor)
            if proof:
                require(witness(panels,p,floor)==proof,'Unreduced same-coefficient witness')
                return dict(result='feasible',witness=proof,nodes=tests,cuts=checked,unresolved=unresolved)
        if depth==DEPTH:
            unresolved += 1
            continue
        i,j = max(combinations(range(len(vertices)),2),key=lambda q:np.linalg.norm(vertices[q[0]]-vertices[q[1]]))
        middle = (vertices[i]+vertices[j])/2.
        left,right = vertices.copy(),vertices.copy()
        left[i],right[j] = middle,middle
        queue.extend(((left,remaining,depth+1),(right,remaining,depth+1)))
    return dict(result='unresolved' if (queue or unresolved) else 'excluded',nodes=tests,
                cuts=checked,unresolved=unresolved+len(queue))


def _subset(windows,days):
    return {d:windows[d] for d in days}


def _run(lab, ed):
    p,panel,samples,groups,raw = _read(lab,ed)
    require(abs(p['phi']-.15)<=EPS,'Original factor exponent')
    history,exact = _history(lab)
    positive,fixed,conditional = {},{},{}
    for anchor,windows in samples.items():
        positive[anchor],fixed[anchor] = {},{}
        for name,days in groups.items():
            w = _subset(windows,days)
            designs = [('ces_substitutes_weak',(1,),positive),('shares_fixed',(1,-1),fixed)]
            if anchor=='use_fixed':
                designs.append(('all_weak',(1,-1),conditional))
            for scenario,signs,parts in designs:
                output = {}
                for i,direction in enumerate(signs):
                    old = history['results'][anchor][scenario][name][('eps_ge_1','eps_le_1')[i]]
                    simplex = cells(direction,fixed=scenario=='shares_fixed',weak=scenario!='shares_fixed')
                    seed = old.get('witness',{}).get('point') if old['status']=='feasible' else None
                    ans = search(w,simplex,seed=seed)
                    require(old['status']=='outer_witness' or ans['result']==old['status'],
                            'Formal proof rechecks the original screening decision')
                    output[str(direction)] = ans
                parts.setdefault(anchor,{})[name] = output
    negative = {}
    for name,days in groups.items():
        w = _subset(samples['use_hold'],days)
        seed = exact[ed]['checks'][name]['witness']['point']
        proof = search(w,cells(-1),seed=seed)
        require(proof['result']=='feasible' and proof['nodes']==0,'Independent exact endpoint witness')
        negative[name] = {'unchanged':proof}
        for floor in FLOORS:
            negative[name][str(floor)] = search(w,cells(-1,floor))
    share = share_floor(lab,ed,panel)
    return dict(groups={g:len(days) for g,days in groups.items()},identity=raw,valuation=share,
                positive=positive,fixed=fixed,fixed_receipt=conditional['use_fixed'],negative=negative)


def build(lab):
    code = signature()
    a,b = (_run(lab,ed) for ed in 'AB')
    require(a==b and code==signature(),'Independent input editions and certificate parity')
    sources = {str(read(m.PUBLIC)['id']):digest(m.PUBLIC) for m in (units.d,original,units)}
    return dict(id=932,source=code,upstream=sources,editions=2,**a)


def verify(report):
    sources = {str(read(m.PUBLIC)['id']):digest(m.PUBLIC) for m in (units.d,original,units)}
    require(report['id']==932 and report['source']==signature() and report['editions']==2 and
            report['upstream']==sources and report['groups']==dict(zip(GROUPS,COUNTS,strict=True)) and
            0.<=report['identity']<=EPS,'Portable evidence and original groups')
    share = report['valuation']
    require(share['source']==read(REG)['private_receipt_931'] and (share['months'],share['addresses'])==(13,1280)
            and FLOORS[1]<=share['minimum']<=share['most_restrictive_month'],'Conservative verified share floor')
    require(set(report['negative'])==set(GROUPS),'Every negative-epsilon period is reported')
    for part in (*report['positive'].values(),*report['fixed'].values(),report['fixed_receipt'],report['negative']):
        require(set(part)==set(GROUPS),'All predetermined windows')
        for group in part.values():
            for row in group.values():
                require(row['result'] in ('feasible','excluded','unresolved') and
                        0<=row['cuts']<=row['nodes']<=CAP and row['unresolved']>=0,'Complete certificate status')
                if row['result']=='feasible':
                    found = row['witness']
                    require(0.<found['epsilon']<=1.5+EPS and min(found['shares'])>0. and
                            abs(sum(found['shares'])-.85)<=EPS and found['margin']>EPS,'Valid interior certificate')
                elif row['result']=='excluded':
                    require(row['unresolved']==0 and row['cuts']>0,'No unresolved simplex in a rejection')
    for key,z in report['negative'].items():
        require(set(z)=={'unchanged',*map(str,FLOORS)} and z['unchanged']['result']=='feasible','Prior exact witnesses')
        for h in FLOORS:
            if z[str(h)]['result']=='feasible':
                require(z[str(h)]['witness']['shares'][0]>=h-EPS,'Witness meets conditional floor')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda x:Path(x).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(not args.publish or args.lab,'Publish only a complete authorized replay')
    result = build(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish:
        require(not PUBLIC.exists(),'Initial explicit release only')
        seal(PUBLIC,result)
    require(result==read(PUBLIC),'Same signed aggregate')
    print(result['id'],{k:{i:a['result'] for i,a in v.items()} for k,v in result['negative'].items()})


if __name__=='__main__':
    main()
