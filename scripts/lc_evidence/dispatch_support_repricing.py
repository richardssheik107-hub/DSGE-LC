"""#991. Lower bounds on the real spot return and two consecutive same-contract accounts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import brentq,linprog

from . import dispatch_hours_common as calendar, dispatch_support_parent as debt
from .record import ROOT, VERIFY, require, read, digest, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_repricing_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*calendar.FILES,calendar.PUBLIC,*debt.FILES,debt.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_support_repricing.py']))
EPS,E,SEAL,use = debt.EPS,debt.E,debt.SEAL,debt.use
fees,prev,B = debt.fees,use.prev,calendar.BAND
MARKS = ('close','settle')


def signature():
    r = read(REG)
    require(r['id']==991 and r['records']==prev.ELIGIBLE and r['focus']==64 and
            r['threshold']==EPS and r['identity']==E and r['band']==B==.01 and
            tuple(calendar.spot.MARKS)==MARKS, 'Two contracts and one parent')
    debt.verify(read(debt.PUBLIC))
    calendar.verify(read(calendar.PUBLIC))
    return SEAL(fingerprints(FILES))


def implied(first,second):
    """January H/P, J/P in logs using real spot and unchanged contract identifiers."""
    p,b,r,s = first[0],first[3],first[4],first[5]
    return np.array([p+b-r,p+second[0]+second[3]-s-second[4]])


def price_ranges(first,second,prior,check=True):
    # p = A + r1 - basis = B + r2 + r1' - basis' - p'.
    p = first[0]
    center = p+np.asarray(prior)-implied(first,second)
    width = np.array([2.*B,4.*B])
    bounds = np.array([max(center-width),min(center+width)])
    if check:
        # Independent LP in [p, r1, basis, r2, r1', basis', p'].
        M = np.array([[1.,-1.,1.,0.,0.,0.,0.],[1.,0.,0.,-1.,-1.,1.,1.]])
        obs = [first[4],first[3],first[5],second[4],second[3],second[0]]
        limits = [(None,None)]+[(x-B,x+B) for x in obs]
        for direction,y in ((1.,bounds[0]),(-1.,bounds[1])):
            r = linprog([direction]+[0.]*6,A_eq=M,b_eq=prior,bounds=limits,method='highs-ds')
            require((r.success and abs(r.x[0]-y)<E) or
                    (r.status==2 and bounds[0]>bounds[1]), 'Price identity and LP')
    return bounds


def update(q0,v,level,earlier,real,p,H,rate):
    """Impose only joint Q, workers, the material bill and one prior complete state."""
    w,material,fixed = earlier
    qlo,qhi = v*q0+np.array([-EPS,EPS])
    fhi = level[5,1]*q0+EPS
    xlo = level[6,0]*q0-EPS
    dmax = fhi+(rate*H[0,1]-H[1,0])*q0+EPS
    P0,observed = real
    def margin(z,draw):
        market = fees.buyer(fhi,draw,xlo,P0*np.exp(z),w,p)
        y,pay,n0 = market
        q = np.clip(5.*(np.sqrt(pay/(5.*material))-n0),qlo,qhi)
        rem = y-pay/(n0+q/5.)-material*q
        # Direct CES levels using actual receipts for the marginal acquisition cost.
        pi = use.wt.effective(P0*np.exp(z),fhi,p)
        audit = use.remaining(draw,pi,xlo,q,w,p)-material*q
        require(abs(audit-rem)<E, 'Common material volume and worker consumption')
        return float(rem-fixed+EPS)
    upper = observed+B
    need = brentq(lambda z:margin(z,dmax),observed-2.,observed+2.,xtol=1.e-14)
    volume = brentq(lambda d:margin(upper,d),dmax*.25,dmax*4.,xtol=1.e-14)
    require(margin(need-EPS,dmax)<0.<margin(need+EPS,dmax) and
            margin(upper,volume-EPS)<0.<margin(upper,volume+EPS), 'Conservative conditional roots')
    return float(need-EPS),float(max(0.,(volume-EPS-dmax)/q0))


def january(t,x,v):
    a,b = [calendar.ledger.audit(t,x,v,j) for j in (1,2)]
    require(a['passed'] and b['passed'],'Unchanged marginal quote support')
    q = [t.allocation(x[h],v[h]) for h in (0,1,2)]
    P = float(q[0]['spot'][0])
    pri = np.log(np.array([np.asarray(a['opening'][k]).item() for k in ('H','J')])/P)
    first,second = [np.asarray(r['repricing']) for r in (a,b)]
    ma = 0.
    for i in range(64):
        u = i//8
        feb = [np.log(q[1]['spot'][u]/P),0.,0.,
               np.log(np.ravel(a['exit']['F'])[u]/q[1]['spot'][u]),*first[u]]
        mar = [np.log(q[2]['spot'][i]/q[1]['spot'][u]),0.,0.,
               np.log(np.ravel(b['exit']['F'])[i]/q[2]['spot'][i]),*second[i]]
        ma = max(ma,float(max(abs(implied(feb,mar)-pri))))
    require(ma<E,'Back to both original entry quotes')
    p = t.m.p
    require(p.beta==debt.BETA and tuple(p.gamma)==(1.,2.,2.,2.) and p.m_bar==.2 and
            np.array_equal(t.m.prob,np.full(16,debt.ATOM)), 'D kernel')
    price = float(q[0]['bond_price'][0])
    c = q[0]['consumption'][0]
    slack = q[0]['next_bonds'][0,2]-p.debt_floors[2]
    err = debt.budget(price,c,q[1]['consumption'],slack)
    floor = debt.floor(price,sum(c[1:]),[0.,0.,0.])['lower']
    return np.column_stack([q[1]['omega'],p.m_bar*np.exp(x[1][:,1]),np.full(8,floor),
                            np.full(8,P),np.full(8,q[0]['q'][0]),np.tile(pri,(8,1))]),max(ma,err)


def inputs(lab,ed):
    base,root = (lab.parent.parent/d for d in ('交付与存量_20261226','交付与货权_20261227'))
    ref = use.ref
    book = ref.book(lab,ed)
    require(ref.canonical([book[k] for k in ref.PAIRS])==read(ref.PUBLIC)['reference'],'Original controls')
    obs = calendar.targets(lab,ed)[2]
    output = {k:[] for k in use.feb.TREE}
    peak = 0.
    for d,k,j,t,(x,v),seal,_,key in use.feb.book.b.old.dated.stream(base,root,ed,0,1):
        if d not in output:
            continue
        require(j==use.feb.TREE.index(d)+1 and len(output[d])==k and key['sign']==2*k+1 and
                ref.canonical(seal)==book[d,k]['inputs']['seal'],'Signed opening')
        saved = t.s
        try:
            t.s = x[0][0].copy()
            with ref.control.model.installed(t,'both'):
                val,err = january(t,x,v)
                peak = max(peak,err)
                output[d].append(val)
        finally:
            t.s = saved
    out = {key:np.vstack(rows) for key,rows in output.items()}
    january_data = calendar.spot.c.clock.actual_forward_quotes(lab,ed)['levels']['10']['2026-01']
    opening_data = calendar.spot.c.clock.clock._market_rows(lab.parent.parent,ed)[0]['2026-01']
    require(january_data['day']==opening_data['day'] and
            tuple(g['code'] for g in january_data['legs'][1:])==('LC2603','LC2604'),
            'Two original January delivery codes')
    for mark in MARKS:
        f,s = [m[mark] for m in obs]
        quote = [calendar.spot.c.clock.select_quote(january_data,i,mark) for i in (1,2)]
        require(all(price>0. and why is None for price,why in quote),'Original D10 quotes')
        direct = np.log(np.array([price for price,_ in quote])/float(opening_data['spot']))
        calendar.match(direct,implied(f,s))
        prices = price_ranges(f,s,direct)
        calendar.match(prices,f[0]+np.array([-2.,2.])*B)
        out[mark] = np.stack((f,s))
    return out,peak

def intersection(outcome,interval,d):
    """j indexes the 64 original February nodes under the tree's eight roots."""
    p,shortage,j = outcome.T
    left,right = interval[j.astype(int)].T
    lo,hi = d-B,d+B
    quotes = left<=right+E
    joint_lo,joint_hi = np.maximum(left,lo),np.minimum(right,hi)
    all_quotes = joint_lo<=joint_hi+E
    stats = dict(n=len(p),quote_only=int(sum(quotes)),quote_spot=int(sum(all_quotes)),
                 resources_spot=int(sum(p<=hi+E)),resources_quote=int(sum(np.maximum(p,left)<=right+E)),
                 all=int(sum(np.maximum(p,joint_lo)<=joint_hi+E)),
                 spot_gap=float(min(p-hi)),input_gap=float(min(shortage)),
                 min_log=float(min(p)),observed_open=int(sum(p<=d+2.*B+E)))
    # Report a physical price shortfall only on nonempty quoted intervals.
    stats['quote_gap'] = float(min((p-right)[quotes])) if quotes.any() else None
    stats['separation'] = float(min(np.maximum(0.,joint_lo-joint_hi)))
    stats['above'] = int(np.sum(quotes & (left>hi+E)))
    stats['below'] = int(np.sum(quotes & (right<lo-E)))
    return stats


def openings(interval,ids,d):
    """Count distinct January roots separately from histories selected on quantities."""
    require(interval.shape==(64,2) and np.array_equal(interval,interval[::8].repeat(8,axis=0)),
            'Eight February siblings per entering price')
    left,right = interval[::8].T
    keep = np.bincount(np.asarray(ids,dtype=int)//512,minlength=8)>0
    quoted = np.maximum(left,d-B)<=np.minimum(right,d+B)+E
    together = keep & quoted
    return dict(total=8,quoted=int(quoted.sum()),physical=int(keep.sum()),both=int(together.sum()),
                price_only=int((quoted & ~keep).sum()),physical_only=int((keep & ~quoted).sum()),
                neither=int((~quoted & ~keep).sum()))


def compute(lab,publish):
    code = signature()
    home = prev.home(lab)
    cov = read(home.parent/'coverage988.json')
    inventory = read(home.parent/'usage987.json')
    expenses = read(home.parent/'expenses989.json')
    require(SEAL(cov)==read(fees.cap.PUBLIC)['private'] and SEAL(inventory)==read(use.PUBLIC)['private']
            and SEAL(expenses)==read(fees.PUBLIC)['private'], 'Linked earlier data')
    require(SEAL([digest(home/'prices.npz')]+[digest(home/(t+'_'+k+'.npz')) for t,k in prev.GROUPS])
            ==read(prev.PUBLIC)['private'],'Frozen physical levels')
    q,h = fees.cap.denominator(lab)
    require(cov['initial']==[q,h],'January steel scale')
    H = {k:use.bounds(inventory['levels'][s],w)*inventory['levels'][s][0]/(q-h)
         for k,(s,w) in use.MAPS.items()}
    for a in fees.cap.RATES.values():
        require(all(a*H['Dwide'][0,1]-H['Dwide'][1,0]>=a*row[0,1]-row[1,0]
                    for row in H.values()), 'Most generous earlier stock draw')
    results,ids = prev.proof_inputs(lab)
    data,e = inputs(lab,'A')
    twin,b = inputs(lab,'B')
    require(use.feb.route.hash_inputs(data)==use.feb.route.hash_inputs(twin) and e==b,
            'Opening prices, observations and minimum consumption')
    with np.load(home/'prices.npz',allow_pickle=False) as f:
        prices = dict(f.items())
    actual = float(prices['spot'][0])
    for label in MARKS:
        calendar.match(prices['spot'][:2],data[label][:,0])
    par = read(use.feb.demand.buyer.PUBLIC)['parameters']
    levels,private,roots = {},{},{}
    for t,k in prev.GROUPS:
        name = t+'_'+k
        basis = data[t]
        calendar.match(basis[:,3],prices[t][::64,1])
        calendar.match(basis[:,4],prices[t][::64,0])
        ranges = {label:np.repeat(np.stack([price_ranges(*data[label],row[5:])
                                           for row in basis[::8]]),8,axis=0) for label in MARKS}
        with np.load(home/(name+'.npz'),allow_pickle=False) as f:
            idx = f['address']
            limits = f['levels']
        require(np.array_equal(idx,ids[name]), 'No loss of histories')
        levels[name] = {}
        roots[name] = {mark:openings(ranges[mark],idx,actual) for mark in MARKS}
        private[name] = dict(address=idx.tolist(),intervals={key:y.tolist() for key,y in ranges.items()})
        for case,a in fees.cap.RATES.items():
            records = []
            for pos,i in enumerate(idx):
                j = int(i)//64
                row = basis[j]
                need,gap = update(row[4],results[k][0,:,0],limits[pos],row[:3],
                                  (row[3],actual),par,H['Dwide'],a)
                records.append([need,gap,j])
            z = np.asarray(records)
            private[name][case] = records
            levels[name][case] = {label:intersection(z,ranges[label],actual) for label in MARKS}
            if name==fees.LABEL:
                focus = np.array([str(i) in expenses['Dwide'] for i in idx])
                require(focus.sum()==64 and np.array_equal(focus,np.array(
                        [r['shared'] for r in cov[name]['material_lossless_Dwide']])), 'Same stress set')
                levels.setdefault('focus',{})[case] = {
                    label:intersection(z[focus],ranges[label],actual) for label in MARKS}
    path = home.parent/'repricing991.json'
    if publish and not path.exists():
        write_json(path,private)
    require(private==read(path) and signature()==code,'Both zero-holding quotes and resource roots')
    out = dict(id=991,code=code,results=levels,original=e,roots=roots,private=SEAL(private))
    return dict(out,sha=SEAL(out))


def verify(r):
    require(r['id']==991 and r['code']==signature() and 0.<=r['original']<=EPS and
            len(r['private'])==64 and SEAL({k:v for k,v in r.items() if k!='sha'})==r['sha'],
            'Parent and quote comparison')
    labels = [t+'_'+k for t,k in prev.GROUPS]+['focus']
    for name,n in zip(labels,[*prev.ELIGIBLE,64],strict=True):
        group = r['results'][name]
        if name!='focus':
            for mark in MARKS:
                z = r['roots'][name][mark]
                require(z['total']==8==sum(z[k] for k in ('both','price_only','physical_only','neither'))
                        and z['both']+z['price_only']==z['quoted']
                        and z['both']+z['physical_only']==z['physical']
                        and (z['both']==0)==(group['original'][mark]['quote_spot']==0),
                        'All initial parents before and after physical screening')
        for case in fees.cap.RATES:
            for price in MARKS:
                row = group[case][price]
                require(row['n']==n and
                        0<=row['all']<=row['quote_spot']<=row['quote_only']<=n and
                        row['all']<=row['resources_spot']<=row['observed_open']<=n and
                        row['all']<=row['resources_quote']<=row['quote_only'] and
                        (row['quote_gap'] is None)==(row['quote_only']==0) and
                        row['above']+row['below']+row['quote_spot']==row['quote_only'] and
                        row['input_gap']>=0. and
                        (row['spot_gap']>E)==(row['resources_spot']==0),'Price band support')
                require(row['min_log']==group[case]['close']['min_log'] and
                        row['min_log']>=group['lossless'][price]['min_log']-E, 'Same spot, nested use')
    return [r['results'][name]['original']['close']['all'] for name in labels]


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(opt.lab or not opt.publish,'Full authorized replay')
    r = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    print(verify(r))
    if opt.publish and not PUBLIC.exists():
        write_json(PUBLIC,r)
    require(r==read(PUBLIC),'Original retrospective summary')
