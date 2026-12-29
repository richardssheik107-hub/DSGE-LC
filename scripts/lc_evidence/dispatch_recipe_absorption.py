"""#925. A stock-free conditional restriction on buyer demand and the spot price."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import (dispatch_hours_demand as use, dispatch_commit_inputs as book,
               dispatch_hours_marks as markets)
from .record import ROOT, VERIFY, read, digest, require, fingerprints, months

REG = ROOT / 'references/lc_evidence_dispatch_recipe_absorption_20261230.json'
PUBLIC = VERIFY / REG.name
FILES = list(dict.fromkeys([*use.FILES,use.PUBLIC,*book.FILES,*markets.FILES,markets.PUBLIC,
                            REG,Path(__file__).resolve()]))
A,B,C = 1.2,1.125,.05
EPS = 1.e-10
R = .09375
BAND = .01
ARMS = {'monthly':(False,BAND),'center_price':(False,0.),'daily':(True,BAND)}
GROUPS = ('early','late','all','dated_early','dated_late','dated')


def signature():
    r = read(REG)
    require(r['id']==925 and r['dates']==list(use.PERIODS.values()) and
            len(book.DAYS)==r['two_months']==20 and r['band']==BAND and r['epsilon']==EPS
            and r['tons']==.5 and r['points']==[0.,R,2*R],'Original non-gap windows')
    s,c,n = r['alpha']
    e = r['elasticity']
    require([e-(e-1)*k for k in (n,n+s)]==[A,B] and (e-1)*c==C,
            'Closed form derived from E03 E04 E37')
    return markets.canonical(fingerprints(FILES))


def ratio(p,f,l):
    require(np.minimum(np.minimum(p,f),l).min()>0,'Strictly positive quantities')
    return A*np.log(p)+B*np.log(f)-C*np.log(l)


def free_units(logprice,usage,L1,L2,star,low):
    """Closed bound at a given observation ratio and actual contract volume."""
    ell = L2/L1
    hurdle = (star+L2)/(star+L1)
    bound = np.log(usage)
    if low:
        face = (usage>=ell) & (usage>=hurdle)
        price = np.minimum(logprice,bound)
    else:
        face = (usage<=ell) & (usage<=hurdle)
        price = np.maximum(logprice,bound)
    residual = A*price+B*bound-C*np.log(ell)
    return np.where(face,residual,-np.inf if low else np.inf)


def reference(logprice,usage,L1,L2,star,P1,f1,k,Z1):
    """The positive mapping set by use and real spot in the first month."""
    f2 = (f1+L1)*usage-L2
    pi2 = P1*np.exp(logprice)+k*np.maximum(f2-star,0.)
    return np.where(f2>0.,ratio(pi2,np.where(f2>0.,f2,1.),L2)-Z1,-np.inf)


def gap(lo,hi):
    require((lo<=hi).all(),'Ordered outer bounds')
    return np.maximum(0.,np.maximum(lo,-hi))


def intersection(intervals):
    """Intersection of unions over complete original addresses."""
    current = [(-np.inf,np.inf)]
    for entries in intervals:
        joined = []
        for lo,hi in sorted(entries):
            if hi==-np.inf or lo==np.inf:
                continue
            if not joined or lo>joined[-1][1]+EPS:
                joined.append((lo,hi))
            else:
                joined[-1]=(joined[-1][0],max(joined[-1][1],hi))
        nxt = []
        for a,b in current:
            for x,y in joined:
                low,high = max(a,x),min(b,y)
                if low<=high:
                    nxt.append((low,high))
        current = nxt
    return current


def group(intervals):
    require(intervals,'Nonempty set of dated windows')
    common=intersection(intervals)
    zero=sum(any(a<=EPS and b>=-EPS for a,b in q) for q in intervals)
    values=[min(max(0.,a,-b) for a,b in q) for q in intervals]
    require(max(values)<np.inf,'At least one positive allocation per month pair')
    return dict(windows=len(intervals),possible=zero,parts=len(common),
                net_lower=sum(all(a>EPS for a,b in q) for q in intervals),
                net_upper=sum(all(b< -EPS for a,b in q) for q in intervals),
                min_radius=float(max(values)),same_zero=zero==len(intervals),
                common=[[a if a!=-np.inf else None,b if b!=np.inf else None] for a,b in common])


def pair(z):
    shape = z['P2'].shape
    require(shape in ((8,8,8),(64,8,8)) and np.all(z['pickup_r']==R) and
            np.all(z['alpha_c']==.10) and np.all(z['alpha_s']==.15) and
            np.all(z['late']==.25) and np.all(z['advance_share']==.25),
            'Preserve two-lot timing and full support')
    def col(k):
        a = z[k]
        return np.broadcast_to(a.reshape(a.shape+(1,)*(3-a.ndim)),shape).reshape(-1)
    k,star,L1,L2,f1,f2,p1,p2,comm = (col(s) for s in
            ('flex_k','flex_star','picked1','picked2','flex1','flex2','P1','P2','Cprev2'))
    require(k.min()>0 and star.min()>0 and np.array_equal(comm,col('C1')) and
            np.all(L2>R*comm),'Previous order is inherited exactly once')
    pi1,pi2 = col('flex_price1'),col('flex_price2')
    Z1 = ratio(pi1,f1,L1)
    dZ = ratio(pi2,f2,L2)-Z1
    base = reference(np.log(p2/p1),(f2+L2)/(f1+L1),L1,L2,star,p1,f1,k,Z1)
    markets.same(base,dZ,'Identity at the archived inputs')
    return L1,L2,comm,star,p1,f1,k,Z1,dZ


def options(path,volume,price,band,clock):
    L1,L2,comm,star,p1,f1,k,Z1,dZ = path
    a,b = volume
    require(min(a,b)>.5 and clock>0,'Positive levels including rounding')
    out = {}
    for vary in (False,True):
        mode = 'vary' if vary else 'fixed'
        x,y = [],[]
        for side in (-1,1):
            pp = price+side*band
            h = clock*(b+side*.5)/(a-side*.5)
            pickup = L2-side*comm*(R if vary else 0.)
            x.append(free_units(pp,h,L1,pickup,star,side==-1)-dZ)
            y.append(reference(pp,h,L1,pickup,star,p1,f1,k,Z1)-dZ)
        # A support check with a first-period anchor is nested in the free scale case.
        require(np.all(x[0]<=y[0]+EPS) and np.all(x[1]>=y[1]-EPS),'Containment of anchored image')
        for label,hull in (('free',x),('anchor',y)):
            key = label+'_'+mode
            gap(*hull)
            out[key] = np.column_stack(hull)
            if vary:
                z = out[label+'_fixed']
                require(np.all(z[:,0]+EPS>=hull[0]) and np.all(z[:,1]-EPS<=hull[1]),
                        'Batch flexibility cannot remove the original witness')
    return out


def edition(lab,ed):
    use.verify(read(use.PUBLIC))
    _,files = use.sealed(lab,use.plan())
    core,receipt,valid,_ = use.clocks(files,ed)
    _,obs,_ = markets.archive(lab,ed)
    paths = {k:{} for k in ARMS}
    details, samples = {},{}
    n = 0
    all_inputs = [digest(book.directory(lab,ed)/'manifest.json')]
    for day,z in book.load(lab,ed):
        d = markets.roll.clock.strip.src.src.shift(day,1)
        require(day in obs and d in obs and d!='2025-04','Same observed adjacent months')
        i,j = core[day],core[d]
        price = np.log((float(j['spot'])/float(i['spot']))*(float(i['cpi'])/float(j['cpi'])))
        for m in markets.MARKS:
            markets.same(price,obs[d][m][0][0],'Real D10 spot change by date')
        volume = (int(receipt[day]['value']),int(receipt[d]['value']))
        dated = day in valid and d in valid
        part = 'early' if day<'2025-04' else 'late'
        samples[day]=(part,'all')+(('dated_'+part,'dated') if dated else ())
        row = pair(z)
        n += len(row[0])
        details[day] = {'vol':list(volume),'price':float(price),'dated':dated,'cases':{}}
        for arm,(daily,band) in ARMS.items():
            clk = use.duration(day)/use.duration(d) if daily else 1.
            result = options(row,volume,price,band,clk)
            paths[arm][day] = {k:[tuple(a) for a in h.tolist()] for k,h in result.items()}
            details[day]['cases'][arm] = {k:dict(pairs=int((gap(*h.T)<=EPS).sum()),
                    min_abs=float(gap(*h.T).min()),sha=markets.canonical(h.astype('<f8').tobytes().hex()))
                    for k,h in result.items()}
    require(n==13824 and len(samples)==20,'Native 20 windows and all two-step addresses')
    table = {}
    for arm,mapping in paths.items():
        table[arm] = {g:{k:group([x[k] for d,x in mapping.items() if g in samples[d]])
                         for k in next(iter(mapping.values()))} for g in GROUPS}
    return dict(windows=20,addresses=n,details=details,table=table),all_inputs


def compute(lab):
    base = lab/'结构续验_20261230'/'独立需求'/'使用边界'
    require(lab.is_absolute() and not base.resolve().is_relative_to(ROOT),'External private replay')
    base.mkdir(parents=True,exist_ok=True)
    source = signature()
    a,x = edition(lab,'A')
    b,y = edition(lab,'B')
    require(a==b,'Independent signed editions and date rules')
    for ed,row in zip('AB',(a,b)):
        path = base/(ed+'.json')
        if not path.exists():
            markets.seal(path,row)
        require(read(path)==row,'Reuse completed output')
    return dict(id=925,source=source,private=markets.canonical([a,x,y]),
                table=a['table'],stamp=markets.canonical(a['table']))


def verify(z):
    require(z['id']==925 and z['source']==signature() and len(z['private'])==64 and
            z['stamp']==markets.canonical(z['table']) and set(z['table'])==set(ARMS),'#925 and file set')
    for arm,panel in z['table'].items():
        require(set(panel)==set(GROUPS),'All samples')
        for g,n in zip(GROUPS,(7,13,20,1,9,10),strict=True):
            data = panel[g]
            require(set(data)=={'free_fixed','free_vary','anchor_fixed','anchor_vary'},'Both scales and rights')
            for r in data.values():
                require(r['windows']==n and 0<=r['possible']<=n and
                        r['same_zero']==(r['possible']==n) and
                        r['parts']==len(r['common']) and 0<=r['min_radius']<np.inf and
                        r['net_lower']+r['net_upper']+r['possible']<=n,'Counts, common set and radius')
            for a,b in (('free_fixed','anchor_fixed'),('free_vary','anchor_vary'),
                        ('free_vary','free_fixed'),('anchor_vary','anchor_fixed')):
                require(data[a]['possible']>=data[b]['possible'] and
                        data[a]['min_radius']<=data[b]['min_radius']+EPS,'Ordered sensitivities')
    for g in GROUPS:
        for k,r in z['table']['monthly'][g].items():
            require(z['table']['center_price'][g][k]['possible']<=r['possible'],'Tighter price band')


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda x:Path(x).resolve())
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    z = compute(a.lab) if a.lab else read(PUBLIC)
    verify(z)
    if a.publish:
        require(a.lab and not PUBLIC.exists(),'First authorized summary')
        markets.seal(PUBLIC,z)
    require(z==read(PUBLIC),'Same signed result')
    print(z['table']['monthly']['dated'])


if __name__=='__main__':
    main()
