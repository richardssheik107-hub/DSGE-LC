"""#899. Finite substitution of #895 directions, with no correction or nonlinear solve."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import math

import numpy as np

from . import dispatch_hours_local as H, dispatch_hours_review as review
from . import dispatch_local_observables as obs
from .record import ROOT, VERIFY, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_hours_faces_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [review.PUBLIC, REG, Path(obs.__file__).resolve(), Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_hours_faces.py']
ref = H.ref
canonical = review.canonical

SCALES = tuple(sorted(H.STEPS))+(.01,.05)
PERS = (0,1)
TOL = H.TOL
PAIRS = tuple(range(8))+(None,)
UNITS = ('raw','scaled','transition')
P = ('spot','bond_price','forward','consumption','q','plant_stock','planned','c','picked',
     'flex_price','w','j','ds','raw_buy','net_fee')
FLAGS = ('flex','rush','stock','debt_D','debt_W','debt_I','collateral','H_I','H_D','H_F',*obs.CELLS)


def schedule(branch,rho):
    """An amplitude of one, used only as the direction. No h=0 evaluation."""
    require(branch in PAIRS and rho in PERS,'Fixed tests')
    d = np.ones(8) if branch is None else np.eye(8)[branch]
    return np.stack([d,rho*d,(rho*rho)*d])


def combine(block,policy):
    require(block.shape[0]==24 and policy.shape==(3,8),'Fixed pulse order')
    return np.einsum('i,ink->nk',policy.ravel(),block)


def shift(values,derivatives,scale):
    return [a+scale*b for a,b in zip(values,derivatives,strict=True)]


def evaluate(t,x,v,s):
    """Every equation uses its own address's candidate allocation. Preserve independent x."""
    z = [H.allocate(t,a,b,j,s) for j,(a,b) in enumerate(zip(x,v,strict=True))]
    r = {}
    for name,scaled in (('raw',False),('scaled',True)):
        eq = [t.equations(x[j],z[j],z[j+1],scaled) for j in range(4)]
        eq.append(t.residual(x[4],v[4],scaled=scaled))
        r[name] = eq
    r['transition'] = [x[j+1]-t.move(x[j],z[j]).reshape(-1,t.ns) for j in range(4)]
    require(all(np.isfinite(a).all() for series in r.values() for a in series),'Finite substitution')
    return r,z


def face(t,x,v,z):
    return [obs._layer(t,x[j],v[j],z[j],z[j+1] if j<4 else None) for j in range(5)]


def switched(initial,actual):
    result = []
    for j,(a,b) in enumerate(zip(initial,actual,strict=True)):
        require(a.keys()==b.keys(),'Unchanged flags')
        for flag in a:
            require(a[flag].shape==b[flag].shape,'No lost nodes')
            diff = np.flatnonzero(a[flag]!=b[flag])
            if diff.size:
                i = int(diff[0])
                result.append([j,flag,int(diff.size),i,int(a[flag][i]),int(b[flag][i])])
    return result


def positive(t,x,z):
    """Domain checks and physical limits are separate from complementary slackness."""
    low = {k:np.inf for k in P}
    low.update(dict(own=np.inf,toll=np.inf,collateral=np.inf,active=np.inf,unused=np.inf))
    gaps = dict(volume=0.,debt=0.,stock=0.,slots=0.,multiplier=0.)
    for a,b in zip(x,z,strict=True):
        for k in P:
            item = b['fee']-t.m.share*b['U'] if k=='net_fee' else b[k]
            low[k] = min(low[k],float(np.min(item)))
        coll = b['bond_price']*b['next_bonds'][:,3]-b['collateral']*b['spot']*abs(b['h'][:,2])
        low['collateral'] = min(low['collateral'],float(np.min(coll)))
        for q in H.h.ROUTES:
            low['own'] = min(low['own'],float(np.min(b['q_'+q]-b['toll_'+q])))
            low['toll'] = min(low['toll'],float(np.min(b['toll_'+q])))
            low['active'] = min(low['active'],float(np.min(b['a_'+q])))
            low['unused'] = min(low['unused'],float(np.min(b['capacity']-b['a_'+q])))
        gaps['volume'] = max(gaps['volume'],float(np.max(abs(b['h']))-t.volume))
        gaps['debt'] = max(gaps['debt'],float(np.max(np.array(t.m.p.debt_floors)-b['next_bonds'][:,:3])))
        for k,key in (('stock','inv'),('slots','space'),('multiplier','mult')):
            gaps[k] = max(gaps[k],float(-np.min(b[key])))
    require(np.isfinite(list(low.values())+list(gaps.values())).all(),'Finite domains and limits')
    return dict(minimum=min(low.values()),failed=[k for k,v in low.items() if v<=0.],gaps=gaps)


def location(series):
    choice = max(range(len(series)),key=lambda j:float(abs(series[j]).max()))
    i,k = np.unravel_index(abs(series[choice]).argmax(),series[choice].shape)
    return [float(abs(series[choice][i,k])),choice,int(i),int(k)]


def compare(r,base,slope,amount):
    out = {}
    for kind in UNITS:
        change = [a-b for a,b in zip(r[kind],base[kind],strict=True)]
        err = [a-amount*b for a,b in zip(change,slope[kind],strict=True)]
        out[kind] = dict(level=location(r[kind]),change=location(change),remainder=location(err))
    return out


def audit(t,x,v,columns):
    """Return 72 finite endpoints, with all nodes, for one signed opening."""
    H.tan._layout(t,x,v)
    for arr,width in zip(columns,(27,32),strict=True):
        require(len(arr)==5 and all(vv.shape==(24,8**j,width) and np.isfinite(vv).all()
                for j,vv in enumerate(arr)),'Exact signed directions')
    require(not columns[0][0].any(),'Fixed root')
    b,z = evaluate(t,x,v,np.zeros((3,8)))
    initial = face(t,x,v,z)
    start = {k:location(b[k]) for k in UNITS}
    domain = positive(t,x,z)
    require(max(a[0] for a in start.values())<=TOL and not domain['failed']
            and max(domain['gaps'].values())<=TOL,'Original domain and residual')
    del z
    eps = H.tan.STEP
    results = []
    for rho in PERS:
        for child in PAIRS:
            policy = schedule(child,rho)
            dx,dv = [[combine(a,policy) for a in group] for group in columns]
            dr,extras = evaluate(t,shift(x,dx,1j*eps),shift(v,dv,1j*eps),1j*eps*policy)
            slope = {k:[a.imag/eps for a in dr[k]] for k in UNITS}
            del extras,dr
            linear = max(location(arr)[0] for arr in slope.values())
            require(linear<=TOL,'Original partial derivatives and saved total direction')
            for a in SCALES:
                ident = dict(rho=rho,child=child,scale=a,linear=linear)
                profile = H.h.exposure(a*policy[0],rho)
                require(np.array_equal(a*policy,profile),'Loss path in original order')
                X,V = shift(x,dx,a),shift(v,dv,a)
                try:
                    r,z = evaluate(t,X,V,profile)
                    sw = switched(initial,face(t,X,V,z))
                    rows = compare(r,b,slope,a)
                    lo = positive(t,X,z)
                    results.append(dict(**ident,switches=sw,residuals=rows,domain=lo))
                    del r,z
                except (ArithmeticError,RuntimeWarning,ValueError) as exc:
                    results.append(dict(**ident,error=type(exc).__name__,message=str(exc)[:140]))
    require(len(results)==72,'No missing endpoints')
    return dict(start=start,domain=domain,results=results)


def registration():
    cfg = read(REG)
    signed = read(review.PUBLIC)
    review.verify(signed)
    require(cfg['id']==899 and cfg['dates']==list(ref.NEW) and cfg['pairs_per_date']==8 and
            cfg['editions']==['A','B'] and cfg['signs_per_pair']==2 and
            cfg['persistence']==list(PERS) and cfg['scales']==list(SCALES) and
            cfg['tolerance']==TOL==1.e-8 and
            digest(review.PUBLIC,True)==cfg['prior']['local_public_sha256_lf'] and
            signed['directions']==cfg['prior']['directions'], 'Original #895 catalogue and settings')
    return cfg


def pair(lab, day, k, ed, row, stamp):
    """Read the archived #875 solution. Independently recover both collateral roots."""
    t,x,v,key,checks = ref.case.load(lab,day,k,ed,ref.folder(lab),stamp)
    require(key['sign']==2*k+1 and key['layer']==1 and ref.verify_checks(checks) and
            row['linear']<=TOL, 'Existing #875 checks and #895 tangent')
    name = 'pilot' if (day,k)==ref.PILOT else f'{day}_{k}'
    archive = H.folder(lab)/(name+'.npz')
    require(digest(archive)==row['directions'], 'Frozen #895 columns')
    with np.load(archive,allow_pickle=False) as f:
        require(len(f.files)==10,'Five state and control levels')
        columns = [[f[p+str(j)] for j in range(5)] for p in ('x','v')]
    D = ref.case.case.original
    signs = [key['sign'],key['sign']-1]
    cases = []
    with D.model.installed(t,'both'), H.tan.parallel._single_thread(), \
            np.errstate(all='raise',under='ignore'):
        for sign in signs:
            root = D.screen.old.root(t,key['cover'],sign,key['ratio'],key['delta'])
            t.s = D.model.opening(t.m,root)
            X = D.screen.arrival.b.states(t,v)
            for j,(current,old) in enumerate(zip(X,x,strict=True)):
                diff = np.zeros_like(old)
                if sign!=signs[0]:
                    diff[:,3] = -2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                require(np.max(abs(current-old-diff))<1.e-11,'Signed history')
            original = H.observe(t,X,v,np.zeros((3,8)))
            require(np.max(abs(original-row['base']))<=1.e-10,'Same unperturbed observations')
            cases.append(audit(t,X,v,columns))
    require(cases[0]==cases[1],'All signs, faces and results equal')
    return dict(day=day,k=k,signs=signs,directions=row['directions'],cases=cases)


def private_day(task):
    lab,day,edition,stamp = task
    rows,receipt = review.check_rows(lab,day,edition,stamp)
    require(receipt==read(review.PUBLIC)['cases'][day]['receipt'], 'Signed local #895 input')
    home = H.folder(lab).parent
    prior = home/'换面'
    require(digest(prior/'summary.json')==read(REG)['prior']['private_summary'], 'Earlier private results')
    sources = read(prior/'summary.json')['sources']
    out = home/'换面899'
    require(not out.resolve().is_relative_to(ROOT),'No private files in repository')
    records = []
    for k,row in enumerate(rows):
        old = prior/f'{day}_{k}.json'
        require(digest(old)==sources[old.name],'Earlier private pair')
        previous = read(old)
        new = pair(lab,day,k,edition,row,stamp)
        require(all(v==previous[key] for key,v in new.items()),'Full private substitution replay')
        path = out/f'{day}_{k}{edition}.json'
        ref.save(path,new)
        records.append(digest(path,True))
        print(day,k,edition,'checked',flush=True)
    return receipt,records


def summarize(cases):
    order = list(product(PERS,PAIRS,SCALES))
    grouped = {d:[] for d in SCALES}
    for case in cases:
        entries = case['results']
        require([(r['rho'],r['child'],r['scale']) for r in entries]==order,
                'One endpoint per direction and loss magnitude')
        for r in entries:
            grouped[r['scale']].append(r)
    out = []
    for scale,rows in grouped.items():
        ok = [r for r in rows if 'error' not in r]
        require(len(ok)==len(rows)>0, 'Retain errors privately, never publish an incomplete grid')
        flags = Counter(f for r in rows for f in {s[1] for s in r['switches']})
        own = sum(bool(r['switches']) and r['child'] is not None for r in rows)
        common = sum(bool(r['switches']) and r['child'] is None for r in rows)
        residuals = {}
        failed = set()
        for unit in UNITS:
            values = [r['residuals'][unit] for r in rows]
            over = {i for i,v in enumerate(values) if v['level'][0]>TOL}
            failed.update(over)
            residuals[unit] = dict(over=len(over),peak=max(v['level'][0] for v in values),
                                  remainder=max(v['remainder'][0] for v in values))
        gaps = [max(r['domain']['gaps'].values()) for r in rows]
        out.append(dict(scale=scale,tested=len(rows),own=own,common=common,by_flag=dict(flags),
                        over=len(failed),over_same_face=sum(not rows[i]['switches'] for i in failed),
                        nonpositive=sum(bool(r['domain']['failed']) for r in rows),
                        positive_min=min(r['domain']['minimum'] for r in rows),
                        outside=sum(x>TOL for x in gaps),gap=max(gaps),residuals=residuals,
                        linear=max(r['linear'] for r in rows)))
    return out


def replay(lab,workers=1):
    plan = registration()
    source = fingerprints(FILES)
    lab = lab.resolve()
    stamp = ref.signature()
    jobs = [(lab,d,e,stamp) for e,d in product('AB',ref.NEW)]
    if workers==1:
        receipts = list(map(private_day,jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            receipts = list(pool.map(private_day,jobs))
    require(receipts[:2]==receipts[2:] and
            canonical([r[0] for r in receipts[:2]])==plan['prior']['directions'],
            'Two editions and original local receipts')
    pairs = []
    for di,d in enumerate(ref.NEW):
        for k in range(8):
            path = H.folder(lab).parent/'换面899'/f'{d}_{k}A.json'
            require(digest(path,True)==receipts[di][1][k],'Private endpoint receipt')
            detail = read(path)
            require((detail['day'],detail['k'])==(d,k) and detail['signs']==[2*k+1,2*k] and
                    detail['cases'][0]==detail['cases'][1],'Same physical history counted once')
            pairs.append(detail['cases'][0])
    data = summarize(pairs)
    require(source==fingerprints(FILES) and registration()==plan,'Unchanged software and input receipts')
    return dict(id=899,sha256_lf=source,prior=plan['prior'],private=canonical(receipts),
                aggregate=data,aggregate_sha256=canonical(data),editions=2,roots=16,
                signed_substitutions=2*2*16*len(PERS)*len(PAIRS)*len(SCALES),nonlinear_solves=0)


def verify(body):
    plan = registration()
    require(set(body)=={'id','sha256_lf','prior','private','aggregate','aggregate_sha256',
                        'editions','roots','signed_substitutions','nonlinear_solves'}
            and body['id']==899 and body['sha256_lf']==fingerprints(FILES) and
            body['prior']==plan['prior'] and body['editions']==2 and body['roots']==16 and
            body['signed_substitutions']==4608 and body['nonlinear_solves']==0 and
            len(body['private'])==64 and all(c in '0123456789abcdef' for c in body['private']),
            'Source fingerprints, full replay and fixed denominator')
    rows = body['aggregate']
    require(canonical(rows)==body['aggregate_sha256'] and [r['scale'] for r in rows]==list(SCALES),
            'Aggregate receipt and scale order')
    count = lambda x,limit: type(x) is int and 0<=x<=limit
    for r in rows:
        require(set(r)=={'scale','tested','own','common','by_flag','over','over_same_face',
                         'nonpositive','positive_min','outside','gap','residuals','linear'} and
                r['tested']==288 and count(r['own'],256) and count(r['common'],32) and
                count(r['over'],288) and count(r['outside'],288) and count(r['nonpositive'],288),
                'Aggregate-only fields and denominators')
        hits = r['own']+r['common']
        require(set(r['by_flag'])<=set(FLAGS) and all(count(n,hits) for n in r['by_flag'].values())
                and hits<=sum(r['by_flag'].values()) and count(r['over_same_face'],288-hits)
                and 0<=r['over']-r['over_same_face']<=hits, 'Overlapping flags and same-face trials')
        require(set(r['residuals'])==set(UNITS) and 0<=r['linear']<=TOL and
                math.isfinite(r['positive_min']) and (r['positive_min']<=0)==bool(r['nonpositive']) and
                math.isfinite(r['gap']) and r['gap']>=0 and (r['gap']>TOL)==bool(r['outside']),
                'Positive fields and weak feasibility are distinct')
        total = 0
        for v in r['residuals'].values():
            require(set(v)=={'over','peak','remainder'} and count(v['over'],r['over'])
                    and all(math.isfinite(v[k]) and v[k]>=0 for k in ('peak','remainder'))
                    and bool(v['over'])==(v['peak']>TOL)
                    and abs(v['remainder']-v['peak'])<=(1+r['scale'])*TOL,
                    'Original row units, endpoint level and directional remainder')
            total += v['over']
        require(r['over']<=total,'Union cannot exceed the component sum')
    return dict(id=899,switched=[r['own']+r['common'] for r in rows],
                over=[r['over'] for r in rows],nonlinear_solves=0)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--workers',type=int,choices=range(1,5),default=1)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.lab is not None,'Publishing requires both private replays')
    result = replay(args.lab,args.workers) if args.lab is not None else read(PUBLIC)
    summary = verify(result)
    if args.publish:
        ref.save(PUBLIC,result)
    elif args.lab is not None:
        require(result==read(PUBLIC),'Original public receipt')
    print(summary)

