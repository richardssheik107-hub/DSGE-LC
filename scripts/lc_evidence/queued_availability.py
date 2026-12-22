"""Joint installment / equipment experiment on expected centered cross-products.

All reachability statements keep the solved local response columns intact.
Bounds apply to sums with nonnegative independent variance coefficients, not
to individual histories or the result of fitting a new risk distribution.
"""
import argparse
from pathlib import Path

import numpy as np

from . import queued_availability_path as path, target_precision_bridge as bridge
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

am,pr = path.am,path.pr
geom = am.geom
OUT = VERIFY/'lc_evidence_queued_availability_20261223.json'
FILES = list(dict.fromkeys([*am.FILES,am.OUT,*pr.FILES,*bridge.FILES,bridge.OUT,
                            Path(path.__file__).resolve(),Path(__file__).resolve()]))
KEYS = pr.pq.KEYS
PERIODS = am.PLAN['calendar']
SOURCES = am.PLAN['source']
P,Q,S,B,F,L,R,PQ,PS,PB,FB,LQ,QS,PR,QR = range(15)
FIELDS = dict(total=[Q],two=[Q,R],three=[Q,R,PQ],routes=[Q,R,PQ,PR,QR],
              basis=[Q,R,PQ,PB],price_stock=[Q,R,PQ,PS],quantity_stock=[Q,R,PQ,QS])
# Exploratory integer separators simplified after inspecting the two samples.
# Certify their arithmetic directly, without an optimality claim.
CUTS = dict(
    forward=dict(period='short',models='all',coeff=dict(fb=1.,pq=-.125)),
    scale=dict(period='extended',models='joint',coeff=dict(qq=1.,pq=-1.)),
    routes=dict(period='extended',models='all',coeff=dict(rr=.1,pr=1.4,qr=1.)))
PLAN = dict(cases=KEYS,families=path.FAMILIES,dates=PERIODS,surveys=SOURCES,
            effects=am.SHOCKS,outputs=am.OUTPUT,scale=path.SCALE,terms=am.TERMS,
            pairs=[list(k) for k in am.jd.PAIRS],errors=path.ERRORS,fields=FIELDS,
            step=path.STEP,cuts=CUTS,guard=geom.GUARD,tolerance=geom.TOL,
            reading='First order. One signed 1:2:1 demand message; 48 separate equipment '
                    'arrivals have known duration, no foresight of future arrivals. '
                    'Calculate normalized expected centered cross-products. Each observed '
                    'session is a sensitivity target for the same monthly columns. '
                    'Post-inspection contrasts, no significance test or calibration.')


def empirical(base):
    """Observe p and b at the same monthly trading-day slot. Vary f's endpoint."""
    price,b,physical = bridge.load(base,base/'排产时点_20261220/库存口径/正式',
                                   bridge.tp.validate(read(bridge.tp.OUT)))
    ref = {}
    for period,(lo,hi) in PERIODS.items():
        n = hi-lo
        a = price[5:n+7]
        p = np.diff(a,axis=0)
        lag = np.diff(price[4:n+5],axis=0)
        quote = b[5:n+5]
        end = a[2:,-1:]-a[1:-1]
        q,r,s,m = [np.repeat(z[:n,None],10,axis=1) for z in physical]
        def terms(stock,forward):
            x = np.stack([p[:-1],q,stock,quote,forward,lag,r])
            x -= x.mean(1,keepdims=True)
            h = np.einsum('atj,btj->jab',x,x)
            a = [(k,k) for k in range(7)]+am.jd.PAIRS
            return np.stack([h[:,i,j]/h[:,0,0] for i,j in a],axis=1)
        x = terms(s,p[1:])
        alt = terms(s,end)
        ref[period] = dict(common_last=x.tolist(),monthly=terms(m,p[1:]).tolist(),
                           to_expiry=alt[:,FB].tolist(),expiry_var=alt[:,F].tolist())
    return ref


def targets(published,reference,table):
    require(list(table)==list(PERIODS),'Empirical dates')
    for period,a in table.items():
        require(list(a)==[*SOURCES,'to_expiry','expiry_var'] and len(a['to_expiry'])==10
                and len(a['expiry_var'])==10 and min(a['expiry_var'])>0.,'Endpoints')
        old = reference['joint']['core' if period=='short' else period]
        for i,source in enumerate(SOURCES):
            x = np.array(a[source])
            require(x.shape==(10,15) and np.isfinite(x).all() and (x[:,:7]>0.).all() and
                    (x[:,P]==1.).all(),'Session moments')
            for j,row in enumerate(x):
                z = old[str(j+1)]
                u = am.profile(row)
                for slot,label in [(0,'pq'),(1,source),(2,'now'),(3,'earlier_endpoint'),
                                   (6,'rise'),(7,'output')]:
                    close(u[slot],z[label],1.e-10)
                close(a['to_expiry'][j]/np.sqrt(row[B]*a['expiry_var'][j]),z['future'],1.e-10)
                if j==9:
                    close(path.gap(u-published['targets'][period][source]),0.,1.e-10)
                    close(row[FB],a['to_expiry'][j],1.e-11)
                    close(row[F],a['expiry_var'][j],1.e-11)
                if i:
                    sel = [k for k in range(15) if k not in [S,PS,QS]]
                    close(path.gap(row[sel]-np.array(a['common_last'][j])[sel]),0.,1.e-12)
            # Monthly quantity and route series must not change with the price slot.
            for j in [R,QR,S,QS]:
                close(float(np.ptp(x[:,j]/x[:,Q])),0.,1.e-10)


def formula(g,n):
    """Finite-window covariance correction for the one-period surprise.

    orig[h] is the level impulse. Spot innovation next month is orig[0].
    Each lagged effect on b telescopes to orig[h]-orig[0].
    """
    orig = g[:n,0]
    return -orig[0]*(orig[1:]-orig[0]).sum(0)/(n*(n-1))


def matrix(h,t,cols):
    eq = (h[:,cols]-t[cols]).T
    return np.vstack([eq,-eq])


def grouping(g):
    h = am.normalized(g)
    fixed = np.vstack([g[:3].sum(0)/g[:3,P].sum(),h[3:]])
    return dict(free=h,fixed=fixed)


def problems(h,t):
    # All expressions are scaled only by the same spot variance.
    for name,cols in FIELDS.items():
        yield name,matrix(h,t,cols)


def extrema(h,t,detail):
    yield 'upper',h[:,Q],[],[h[:,PQ]]
    yield 'neg_lower',-h[:,Q],[],[h[:,PQ]]
    if detail:
        # Only the staged, short case has verified feasibility for all three.
        eq = [h[:,i]-t[i] for i in FIELDS['three']]
        for k in [PS,QS,PB,B,FB]:
            yield 'neg_'+am.TERMS[k],-h[:,k],eq,[]
        yield 'pq_with_destocking',h[:,PQ],eq[:2],[-h[:,PS]]


def positive(h,t):
    """Strict directional witness matching qq, rr and pq with all native types."""
    eq = [h[:,i]-t[i] for i in FIELDS['three']]
    m = np.vstack([h[:,PR],-h[:,QR],h[:,PB],h[:,QS],np.eye(len(h))[:3]])
    result = geom.linprog(np.r_[np.zeros(len(h)),-1.],A_eq=np.c_[np.vstack([h[:,P],*eq]),np.zeros(4)],
                          b_eq=[1.,0.,0.,0.],A_ub=np.c_[-m,np.ones(len(m))],
                          b_ub=np.zeros(len(m)),method='highs-ds',options=geom.OPT)
    require(result.success and result.x[-1]>1.e-7,'No positive sign example')
    return geom.simplex(result.x[:-1])


def positive_check(h,t,w):
    share = geom.weights(w,len(h))
    y = share@h
    close(path.gap((y-t)[FIELDS['three']]),0.,1.e-9)
    require(min(y[PR],-y[QR],y[PB],y[QS],min(share[:3]))>1.e-7,'Witness signs')
    return am.profile(y)


def study(g,t,detail):
    h = am.normalized(g)
    feasible = {kind:{name:geom.maximin(mat) for name,mat in problems(x,t)}
                for kind,x in grouping(g).items()}
    support = {key:geom.support(c,eq,ge) for key,c,eq,ge in extrema(h,t,detail)}
    return dict(moments=g.tolist(),distance=feasible,support=support,
                example=positive(h,t) if detail else None)


def verify_one(item,t,detail):
    g = np.array(item['moments'])
    h = am.normalized(g)
    require(list(item['distance'])==['free','fixed'],'Independent variance regimes')
    for kind,x in grouping(g).items():
        table = item['distance'][kind]
        require(list(table)==list(FIELDS),'Projection fields')
        for name,mat in problems(x,t):
            cert = table[name]
            lo,hi = geom.check_maximin(mat,cert)
            require(hi<0. or max(abs(lo),abs(hi))<geom.TOL,'Projection unresolved')
            if name!='total':
                src = 'two' if name=='three' else ('total' if name=='two' else 'three')
                require(hi<=table[src]['bounds'][0]+geom.TOL,'Nested fields')
            if kind=='fixed':
                require(hi<=item['distance']['free'][name]['bounds'][0]+geom.TOL,
                        'Nested variance families')
    checks = list(extrema(h,t,detail))
    require(list(item['support'])==[v[0] for v in checks],'Projection coverage')
    for name,c,eq,ge in checks:
        geom.support_check(c,eq,ge,item['support'][name])
    if detail:
        positive_check(h,t,item['example'])
    else:
        require(item['example'] is None,'Extra example')
    return h


def cut_records(v,published):
    result = {}
    for name,design in CUTS.items():
        period = design['period']
        w = np.array([design['coeff'].get(k,0.) for k in am.TERMS])
        obs = v['sessions'][period]
        normal = np.array(obs['common_last'])
        expiry = normal.copy()
        expiry[:,FB] = obs['to_expiry']
        models = {}
        for family in path.FAMILIES:
            if design['models'] in ['all',family]:
                for key,case in v['cases'].items():
                    moments = case[family]['periods'][period]['moments']
                    models[key+'/'+family] = am.normalized(np.array(moments))
        if design['models']=='all':
            for key,case in published['cases'].items():
                moments = case['periods'][period]['moments']
                models['135/'+key] = am.normalized(np.array(moments))
        a = np.array([h@w for h in models.values()])
        i,j = np.unravel_index(np.argmin(a),a.shape)
        bound = float(a[i,j]-geom.GUARD)
        x,y = normal@w,expiry@w
        require(max(max(x),max(y))<bound,'Separator no longer holds')
        result[name] = dict(lower=bound,case=list(models)[i],message=am.SHOCKS[j],
                            by_case={k:float(min(h@w)-geom.GUARD) for k,h in models.items()},
                            same_day=x.tolist(),to_expiry=y.tolist())
    return result


def source():
    earlier = am.validate(read(am.OUT))
    session = bridge.validate(read(bridge.OUT))
    require(PERIODS=={'short':[53,64],'extended':[53,68]} and
            KEYS==[f'{name}_peak_{h}' for h in [4,1] for name in ['same_all','214_buffer']]
            and am.TERMS==['pp','qq','ss','bb','ff','ll','rr','pq','ps','pb','fb','lq','qs','pr','qr'],
            'Coordinate order')
    return earlier,session


def validate(v):
    check_hashes(v,FILES)
    published,session = source()
    require(v['plan']==PLAN and list(v['cases'])==KEYS and
            len(bytes.fromhex(v['columns_sha256']))==32,'Plan')
    targets(published,session,v['sessions'])
    for key,pair in v['cases'].items():
        require(list(pair)==[*path.FAMILIES,'other_error','demand_change'] and
                0.<=pair['other_error']<1.e-10 and pair['demand_change']>.001,'Timing pair')
        for family in path.FAMILIES:
            item = pair[family]
            stats,errors = item['quality'],item['errors']
            require(stats['slack']>0. and stats['neutral']==3 and stats['radius']<1.00002 and
                    max(stats[k] for k in ['steady','linear','hedge'])<1.e-7 and
                    1.<=stats['condition']<1.e6,'Tangent solution')
            require(list(errors)==path.ERRORS and 0.<=min(errors.values())<=max(errors.values())<1.e-8
                    and errors['prefix']==0. and errors['margin']<1.e-12,'Reconstruction checks')
            require(list(item['periods'])==list(PERIODS) and
                    np.array(item['demand']).shape==(5,13),'Date coverage')
            for period,(lo,hi) in PERIODS.items():
                case = item['periods'][period]
                t = np.array(v['sessions'][period]['common_last'][-1])
                h = verify_one(case,t,period=='short' and family=='joint')
                m = np.array(case['moments'])
                correction = np.array(case['correction'])
                require(correction.shape==(51,) and min(h[:,FB])>0.,'Forecast support')
                close(path.gap((m[:,FB]-m[:,B]-correction)/m[:,P]),0.,1.e-10)
                if family=='plants' and key.endswith('_1'):
                    previous = published['cases'][pr.pq.CASES[key]['name']]['periods'][period]
                    close(path.gap(h-am.normalized(np.array(previous['moments']))),0.,1.e-8)
                if family=='joint':
                    old = np.array(pair['plants']['periods'][period]['moments'])
                    close(path.gap((h-am.normalized(old))[1:]),0.,1.e-8)
    require(v['cuts']==cut_records(v,published),'Contrast mismatch')
    if 'local_sha256' in v:
        require(list(v['local_sha256'])==['checks.csv','examples.csv','normalized.csv'] and
                all(len(bytes.fromhex(z))==32 for z in v['local_sha256'].values()),'Private hashes')
    return v


def traces(v):
    summary,examples,slopes = [],[],[]
    for key,pair in v['cases'].items():
        for family in path.FAMILIES:
            for p,item in pair[family]['periods'].items():
                tags = dict(design=key,family=family,period=p)
                t = np.array(v['sessions'][p]['common_last'][-1])
                g = np.array(item['moments'])
                h = am.normalized(g)
                b = item['support']
                limits = {kind+'_'+name:max(0.,-cert['bounds'][1])
                          for kind,rows in item['distance'].items() for name,cert in rows.items()}
                summary.append(dict(**tags,hq_min=np.sqrt(-b['neg_lower']['upper']),
                                    hq_max=np.sqrt(b['upper']['upper']),**limits))
                if item['example'] is not None:
                    vals = positive_check(h,t,item['example'])
                    for j,weight in item['example']:
                        examples.append(dict(**tags,channel=am.SHOCKS[j],price_share=weight,
                                             **dict(zip(am.PROFILES,vals,strict=True))))
                for i,row in enumerate(h):
                    slopes.append(dict(**tags,channel=am.SHOCKS[i],fb_beta=row[FB]/row[B],
                                       **dict(zip(am.TERMS,row,strict=True))))
    return {'checks.csv':summary,'examples.csv':examples,'normalized.csv':slopes}


def solve_group(family,g,solver,sessions):
    periods = {}
    for period,dates in PERIODS.items():
        m = am.moments(g,dates)
        solver.check[period] = am.date_check(g,dates,m)
        target = np.array(sessions[period]['common_last'][-1])
        item = study(m,target,period=='short' and family=='joint')
        item['correction'] = formula(g,dates[1]-dates[0]).tolist()
        periods[period] = item
    return dict(errors=solver.check,quality=solver.quality,periods=periods,
                demand=g[:5,:,0].tolist())


def run(base,out):
    out = private_directory(out)
    published,session = source()
    sessions = empirical(base)
    targets(published,session,sessions)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),sessions=sessions,cases={})
    raw = {}
    for key in KEYS:
        pair = v['cases'][key] = {}
        for family in path.FAMILIES:
            solver = path.Tangent(key,family)
            g = raw[key+family] = solver.responses(key)
            pair[family] = solve_group(family,g,solver,sessions)
            print(key,family,max(solver.check.values()),flush=True)
        diff = raw[key+'plants']-raw[key+'joint']
        pair.update(other_error=path.gap(diff[:,:,1:]),demand_change=path.gap(diff[:,:,0]))
    v['cuts'] = cut_records(v,published)
    with (out/'columns.npz').open('xb') as f:
        np.savez(f,**raw)
    v['columns_sha256'] = digest(out/'columns.npz')
    validate(v)
    verify_columns(v,out)
    return finish(out,v,traces(v))


def verify_columns(v,out):
    require(v['columns_sha256']==digest(out/'columns.npz'),'Column fingerprint')
    with np.load(out/'columns.npz',allow_pickle=False) as z:
        require(z.files==[k+f for k in KEYS for f in path.FAMILIES],'Column archive')
        for k,pair in v['cases'].items():
            diff = z[k+'plants']-z[k+'joint']
            close(path.gap(diff[:,:,1:]),pair['other_error'],1.e-14)
            close(path.gap(diff[:,:,0]),pair['demand_change'],1.e-14)
            for f in path.FAMILIES:
                g = z[k+f]
                require(g.shape==(69,13,51) and np.isfinite(g).all(),'Column grid')
                close(path.gap(g[:5,:,0]-np.array(pair[f]['demand'])),0.,1.e-14)
                for period,dates in PERIODS.items():
                    a = pair[f]['periods'][period]
                    close(path.gap(am.moments(g,dates)-np.array(a['moments'])),0.,1.e-14)
                    close(path.gap(formula(g,dates[1]-dates[0])-np.array(a['correction'])),0.,1.e-14)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for field in ['base','out','archive']:
        cli.add_argument('--'+field,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is not None:
        require(args.base and not args.archive,'Need the research folder and fresh destination')
        result = run(args.base,args.out)
        if args.publish:
            write_json(OUT,result)
    else:
        require(not args.base and not args.publish,'Need --out for a full run')
        result = validate(read(OUT))
        if args.archive:
            require(read(args.archive/'audit.json')==result,'Audit mismatch')
            verify_columns(result,args.archive)
            for k,sha in result['local_sha256'].items():
                require(digest(args.archive/k)==sha,'Private table digest')
        print('Certificates checked. No raw sessions or responses regenerated.')
