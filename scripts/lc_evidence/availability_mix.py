"""Frozen first-order plant news with independent, date-invariant variance weights.

No realized shock dates, no fitted stochastic law, no change to the decision rule.
All comparisons are of centered expected cross-products, not sampling quantiles.
"""
import argparse
from pathlib import Path

import numpy as np

from . import availability_mix_geometry as geom,joint_distance as jd,outage_study as study
from .record import VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,require,rows,write_json

OUT = VERIFY/'lc_evidence_availability_mix_20261223.json'
FILES = list(dict.fromkeys([*study.FILES,study.OUT,*jd.FILES,jd.OUT,Path(geom.__file__).resolve(),
                            Path(__file__).resolve()]))
news = study.on
BASE = ['z_omega','z_m','z_pj']
SHOCKS = BASE+[f'{r}/{l}/{d}' for r,l,d in study.SCENARIOS]
OUTPUT = ['spot','q','physical','capacity','forward','inv','c','planned','due','active',
          'q_sc','q_mica','q_salt']
TERMS = ['pp','qq','ss','bb','ff','ll','rr','pq','ps','pb','fb','lq','qs','pr','qr']
P,Q,S,B,F,L,R,PQ,PS,PB,FB,LQ,QS,PR,QR = range(len(TERMS))
PROFILES = ['pq','ps','pb','fb','lq','qs','pr','qr','q_p','s_p','r_p','b_p']
BLOCKS = dict(production=[0,6,7],aggregate=[0,1,2,5],routes=[0,1,2,5,6,7],
              directions=[0,1,2,5,6,7,3,4])
KINDS = ['native_fixed','native_free']
CASES = study.PLAN['cases']
METRICS = dict(quantity=Q,relative=R,inventory=S,spread=B)
PLAN = dict(cases=CASES,source=jd.PLAN['sources'],calendar=jd.PLAN['calendar'],clock='tenth',
            innovations=SHOCKS,fields=TERMS,pairs=[list(k) for k in jd.PAIRS],
            statistics=PROFILES,blocks=BLOCKS,native=KINDS,availability_scale=.01,
            guard=geom.GUARD,tolerance=geom.TOL,
            meaning='Independent messages, common variance over dates. One announcement '
                    'describes the full known path on a single technology. Use seven '
                    'contemporaneous-demand separate-activation tangents. Price shares '
                    'are mathematical witnesses, not inferred causes or measured variances. '
                    'Do not read an expected cross-product bound as a short-sample test.')


def references():
    earlier = study.validate(read(study.OUT))
    audit = jd.validate(read(jd.OUT))
    require(CASES==jd.KEYS['p'] and len(CASES)==7 and len(SHOCKS)==51 and
            list(PLAN['calendar'])==['short','extended'] and PLAN['clock']==jd.PLAN['clock']
            and PLAN['source']==['common_last','monthly'],'Design changed')
    for k in CASES:
        ref = earlier['cases'][k]['quality']
        for key,value in audit['cases']['p'][k]['quality'].items():
            close(value,ref[key],1.e-9)
    target = {}
    for period,observations in audit['targets'].items():
        target[period] = {}
        for name,v in observations.items():
            x = np.array(v)
            x[8:] = np.exp(x[8:])
            require(x.shape==(12,) and (abs(x[:8])>1.e-7).all() and
                    (x[8:]>0.).all(),'Undefined direction or scale')
            target[period][name] = x.tolist()
        first,second = [target[period][name] for name in PLAN['source']]
        for j in [0,2,3,4,6,7,8,10,11]:
            close(first[j],second[j],1.e-11)
    return target


def archived(folder):
    """The signed 121 files are optional for a fresh public reconstruction."""
    saved = read(study.OUT)
    require(read(folder/'audit.json')==saved,'Unmatched upstream audit')
    output = {k:np.full((69,len(OUTPUT),52),np.nan) for k in CASES}
    for name in ('impulse.csv','linear.csv'):
        for row in rows(folder/name,saved['local_sha256'][name]):
            h = int(row['h'])
            if name=='impulse.csv':
                j = [*BASE,'z_kappa'].index(row['innovation'])
            else:
                j = 1+SHOCKS.index('/'.join(row[k] for k in ['route','lead','duration']))
            a = output[row['case']]
            require(0<=h<69 and np.isnan(a[h,:,j]).all(),'Duplicate or invalid response')
            a[h,:,j] = [float(row[k]) for k in OUTPUT]
    for a in output.values():
        require(np.isfinite(a).all(),'Missing 121 columns')
    return output


def columns(name,original=None):
    """Exactly one set of plant rules for all announcements and original columns."""
    s = news.News(name)
    require(list(s.m.p.shock_names)==[*BASE,'z_kappa'],'Shock order')
    where = [news.NAMES.index(k) for k in OUTPUT]
    native = s.innovations(68)[:,where,:]
    # Independently obtain 133's original columns from the standard observation map.
    g,_ = jd.pc.ms.response(jd.pc.instance('p',name))
    errors = dict(origin=float(abs(native-g[:,:13,:]).max()),
                  margin=float(abs(native[:,:,3]).max()),stacked=0.)
    responses = []
    for entry in study.SCENARIOS:
        d = news.shock(*entry,68)
        v,y = s.linear(d)
        errors['stacked'] = max(errors['stacked'],float(abs(v-s.stacked(d)).max()))
        responses.append(y[:,where])
    extra = np.stack(responses,axis=2)
    if original is not None:
        errors['archive'] = float(abs(np.concatenate([native,extra],axis=2)-original).max())
        close(errors['archive'],0.,1.e-9)
    out = np.concatenate([native[:,:,:3],PLAN['availability_scale']*extra],axis=2)
    errors['martingale'] = float(abs(out[:-1,4]-out[1:,0]).max())
    # Log changes of the total are share-weighted changes of the three technologies.
    share = np.array([s.anchor['q_'+k][0]/s.anchor['q'][0] for k in news.ROUTES])
    errors['routes'] = float(abs(np.einsum('i,tij->tj',share,out[:,10:])-out[:,1]).max())
    require(max(errors.values())<1.e-8 and errors['margin']<1.e-12,'Frozen inputs')
    return out,errors


def moments(g,interval):
    """One row per independent arrival type, each active in every month from t=0."""
    lo,hi = interval
    n = hi-lo
    require(g.ndim==3 and g.shape[:2]==(69,13) and 2<=lo<hi<=68 and n>=2,'Time support')
    age = np.arange(lo,hi)[:,None]-np.arange(69)
    def at(i,offset=0):
        index = age+offset
        return np.where((index>=0)[:,:,None],g[index,i,:],0.)
    def change(i,offset=0):
        return at(i,offset)-at(i,offset-1)
    x = np.stack([change(0),change(1),change(2),at(4)-at(0),change(0,1),
                  change(0,-1),change(11)-change(10)])
    x -= x.mean(1,keepdims=True)
    gram = np.einsum('itak,jtak->kij',x,x)/(n-1)
    return np.stack([gram[:,i,j] for i,j in [(h,h) for h in range(7)]+jd.PAIRS],axis=1)


def profile(a):
    """Standardize AFTER adding the cross-products. Includes no logs of ratios."""
    require(a.shape==(len(TERMS),) and min(a[:7])>0.,'Degenerate statistic')
    v = np.sqrt(a[:7])
    cor = [a[7+k]/(v[i]*v[j]) for k,(i,j) in enumerate(jd.PAIRS)]
    return np.r_[cor,v[[Q,S,R,B]]/v[P]]


def date_check(g,interval,v):
    """Compare two other clock implementations including the t+1 endpoint."""
    x = jd.pr.contrast(g,interval)
    ref = profile(v.sum(0))
    labels = ['pq','ps','now','future','lag','qs','relative','relative_q']
    y = np.array([x['cor'][k] for k in labels])
    sd = np.array([x['sd'][k] for k in ['p','q','s','b','f','lag','mix']])
    errors = [max(abs(ref[:8]-y)),max(abs(np.sqrt(v[:,:7].sum(0))-sd))]
    # Section 133 is exactly the four-original-innovation special case.
    raw = np.concatenate([g[:,:,:3],np.zeros_like(g[:,:,:1])],axis=2)
    c = jd.weights(raw).reshape(69,4,7,15)[:,:,:,:interval[1]-interval[0]]
    c = c-c.mean(-1,keepdims=True)
    h = np.einsum('nkit,nkjt->kij',c,c)/(c.shape[-1]-1)
    packed = np.stack([h[:,i,j] for i,j in [(d,d) for d in range(7)]+jd.PAIRS],axis=1)
    errors.append(abs(packed[:3]-v[:3]).max())
    return float(max(errors))


def normalized(g):
    require(np.isfinite(g).all() and g.shape==(51,15) and g[:,:7].min()>0.,'Undefined variance')
    for i,j in enumerate(jd.PAIRS):
        a,b = j
        require((abs(g[:,7+i])<=np.sqrt(g[:,a]*g[:,b])*(1.+1.e-9)).all(),'Invalid covariance')
    return g/g[:,P,None]


def amplitude(g,level):
    """All attainable ranges by type, and fixed-native/one-extra-column witnesses."""
    h = normalized(g)
    masks = dict(native=np.arange(3),all=np.arange(len(h)))
    for i,name in enumerate(news.ROUTES):
        masks[name] = np.r_[0:3,3+16*i:19+16*i]
    windows = {name:[float(np.sqrt(f(h[idx,R]))) for f in [min,max]]
               for name,idx in masks.items()}
    fixed = g[:3].sum(0)
    fixed /= fixed[P]
    # Keep relative native variances untouched. Never interpret a price
    # variance share as an estimated primitive shock variance.
    sample = []
    for j in range(3,len(h)):
        excess = h[j,R]-fixed[R]
        if excess<=0. or h[j,R]<level*level:
            continue
        share = (level*level-fixed[R])/excess
        require(0.<share<1.,'Interior witness required')
        achieved = profile((1-share)*fixed+share*h[j])
        close(achieved[10],level,1.e-11)
        sample.append((j,float(share),achieved))
    return windows,profile(fixed).tolist(),sample


def direction(g,target,kind,scope):
    """Positive margin means all requested signs and a strictly larger mix ratio.

    A negative upper bound rules out even weak inequalities. Scaling each
    row by a positive constant is immaterial to both statements.
    """
    a = g if kind=='native_free' else np.vstack([g[:3].sum(0),g[3:]])
    v = a/a[:,P,None]
    ratio = v[:,R]-target[10]**2
    sign = np.sign(target[:8])
    conditions = np.array([sign[i]*v[:,7+i] for i in BLOCKS[scope]])
    matrix = np.vstack([conditions,ratio])
    return matrix/abs(matrix).max(1,keepdims=True)


def direction_check(g,target,kind,scope,cert):
    A = direction(g,target,kind,scope)
    lower,upper = geom.check_maximin(A,cert)
    require(lower>0. or upper<0.,'Ambiguous signs')
    if upper<0.:
        return None
    # Preserve all original innovations in a strict positive witness even
    # when the LP happens to return a solution on the boundary.
    w = geom.weights(cert['w'],A.shape[1])
    nominal = g[:3,P]/g[:3,P].sum()
    prior = np.r_[nominal if kind=='native_free' else [1.],np.zeros(48)]
    delta = min(.001,lower/4.)
    w = (1.-delta)*w+delta*prior
    require(min(A@w)>0.,'Nominal perturbation')
    if kind=='native_fixed':
        w = np.r_[nominal*w[0],w[1:]]
    require(min(w[:3])>0.,'Missing native message')
    result = profile(w@(g/g[:,P,None]))
    keep = BLOCKS[scope]
    require(result[10]>target[10] and min(result[keep]*np.array(target)[keep])>0.,'Direction witness')
    return w,result


def support_tasks(h,y):
    """Every row is an affine support bound, not a chosen data tolerance."""
    q0,r0 = y[8],y[10]
    q,r = h[:,Q]-q0*q0,h[:,R]-r0*r0
    for label,eq in [('total',[q]),('total_relative',[q,r])]:
        a = dict(pq_high=h[:,PQ]/q0,pq_low=-h[:,PQ]/q0,
                 spread_beta=h[:,PB],quantity_stock_beta=h[:,QS]/q0**2)
        if label=='total_relative':
            a.update(relative_price_high=h[:,PR]/r0,relative_price_low=-h[:,PR]/r0,
                     quantity_relative_high=h[:,QR]/(q0*r0),quantity_relative_low=-h[:,QR]/(q0*r0))
        for key,c in a.items():
            yield label+'_'+key,c,eq,[]
    # Price-share minima under weak signs of pq, pr, qr and the relative
    # volatility floor. Optimize each separately; do not add their minimizers.
    restrictions = [np.sign(y[i])*h[:,7+i] for i in BLOCKS['production']]+[r]
    for tag in [*BASE,*news.ROUTES]:
        flags = [label.split('/')[0]==tag for label in SHOCKS]
        yield 'need_'+tag,-np.array(flags,dtype=float),[],restrictions
    for suffix,ge in [('any',[]),('relative_floor',[r])]:
        for key,col,sign in [('same_direction',PQ,1.),('positive_spread',PB,-1.),
                             ('positive_quantity_stock',QS,-1.)]:
            yield 'break_'+key+'_'+suffix,sign*h[:,Q],[],[h[:,col],*ge]


def stock_tasks(h,y):
    for label,eq in [('total',[Q]),('total_relative',[Q,R])]:
        forecast = {Q:y[8],R:y[10]}
        yield label,h[:,PS],h[:,S],[h[:,i]-forecast[i]**2 for i in eq]


def study_window(g,observations):
    h = normalized(g)
    y = observations['common_last']
    ranges,base,single = amplitude(g,y[10])
    signs = {source:{kind:{scope:geom.maximin(direction(g,target,kind,scope))
                            for scope in BLOCKS} for kind in KINDS}
             for source,target in observations.items()}
    support = {key:geom.support(c,eq,ge) for key,c,eq,ge in support_tasks(h,y)}
    stock = {key:geom.negative_corr(c,v,eq) for key,c,v,eq in stock_tasks(h,y)}
    return dict(moments=g.tolist(),ranges=ranges,native=base,attainable=[j for j,_,_ in single],
                signs=signs,support=support,stock=stock)


def bounds(item):
    a,b = item['support'],item['stock']
    results = {}
    for key,cert in a.items():
        value = cert['upper']
        if key.startswith('break_'):
            if key.startswith('break_same_direction'):
                results[key] = float(np.sqrt(value))
            else:
                results[key] = float(np.sqrt(-value))
        else:
            results[key] = -value if key.endswith('_low') or key.startswith('need_') else value
    results.update({k+'_ps_high':v['upper'] for k,v in b.items()})
    return results


def check_window(item,observations):
    g = np.array(item['moments'])
    h = normalized(g)
    y = observations['common_last']
    ranges,base,single = amplitude(g,y[10])
    require(list(ranges)==list(item['ranges']) and item['attainable']==[j for j,_,_ in single],
            'Column selection')
    for key,span in ranges.items():
        close(max(abs(np.subtract(item['ranges'][key],span))),0.,1.e-11)
    close(max(abs(np.subtract(item['native'],base))),0.,1.e-11)
    require(list(item['signs'])==PLAN['source'],'All surveys')
    for name,target in observations.items():
        sub = item['signs'][name]
        require(list(sub)==KINDS,'Variance modes')
        for kind in KINDS:
            require(list(sub[kind])==list(BLOCKS),'Sign groups')
            for scope,z in sub[kind].items():
                direction_check(g,target,kind,scope,z)
        for kind in KINDS:
            good = {k:sub[kind][k]['bounds'][0]>0. for k in BLOCKS}
            require((not good['directions'] or good['routes']) and
                    (not good['routes'] or (good['production'] and good['aggregate'])),'Sign inclusion')
        for k in BLOCKS:
            require(sub['native_fixed'][k]['bounds'][1]<0. or sub['native_free'][k]['bounds'][0]>0.,
                    'Fixed-native subset')
    tasks,stocks = list(support_tasks(h,y)),list(stock_tasks(h,y))
    require([x[0] for x in tasks]==list(item['support']) and
            [x[0] for x in stocks]==list(item['stock']),'Incomplete support checks')
    for name,c,eq,ge in tasks:
        geom.support_check(c,eq,ge,item['support'][name])
    for name,c,v,eq in stocks:
        geom.check_negative(c,v,eq,item['stock'][name])
    d = bounds(item)
    for var in ['pq_high','pq_low','spread_beta','quantity_stock_beta']:
        factor = -1 if var.endswith('_low') else 1
        require(factor*(d['total_'+var]-d['total_relative_'+var])>-geom.TOL,'Nested support')
    return g


def check_time_case(m,info):
    a,b = m
    require(list(info)==list(METRICS),'Cross-window profile')
    for name,i in METRICS.items():
        geom.check_time(a[:,P],a[:,i],b[:,P],b[:,i],info[name])


def traces(v):
    """Named rows for local review. The archive retains all failed sign checks."""
    single,signs,extrema = [],[],[]
    for key,case in v['cases'].items():
        for period,item in case['periods'].items():
            label = dict(case=key,period=period)
            g = np.array(item['moments'])
            y = v['targets'][period]
            _,_,witness = amplitude(g,y['common_last'][10])
            for j,price,a in witness:
                single.append(dict(**label,message=SHOCKS[j],share=price,**dict(zip(PROFILES,a,strict=True))))
            for source,z in item['signs'].items():
                for kind,checks in z.items():
                    for scope,cert in checks.items():
                        result = direction_check(g,y[source],kind,scope,cert)
                        values = [None]*len(PROFILES) if result is None else result[1]
                        signs.append(dict(**label,source=source,kind=kind,scope=scope,
                                          lower=cert['bounds'][0],upper=cert['bounds'][1],
                                          **dict(zip(PROFILES,values,strict=True))))
            extrema.append(dict(**label,**bounds(item)))
    return {'one_extra.csv':single,'directions.csv':signs,'envelopes.csv':extrema}


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['targets']==references() and list(v['cases'])==CASES,'Versions')
    for item in v['cases'].values():
        error = item['checks']
        checks = (['origin','margin','stacked']+(['archive'] if v['compared'] else [])+
                  ['martingale','routes','short','extended'])
        require(list(error)==checks and error.get('archive',0.)<=1.e-9 and
                0.<=min(error.values())<=max(error.values())<1.e-8 and error['margin']<1.e-12,
                'Column diagnostics')
        require(list(item['periods'])==list(PLAN['calendar']),'Common clock')
        m = [check_window(item['periods'][k],v['targets'][k]) for k in PLAN['calendar']]
        check_time_case(m,item['time'])
    return v


def run(out,source=None):
    targets = references()
    archive = archived(source) if source else {}
    private_directory(out)
    record = dict(plan=PLAN,sha256_lf=fingerprints(FILES),targets=targets,compared=bool(archive),cases={})
    for key in CASES:
        g,error = columns(key,archive.get(key))
        periods = {}
        for k,interval in PLAN['calendar'].items():
            x = moments(g,interval)
            error[k] = date_check(g,interval,x)
            periods[k] = study_window(x,targets[k])
        a,b = [np.array(h['moments']) for h in periods.values()]
        timing = {name:geom.time_bound(a[:,P],a[:,i],b[:,P],b[:,i]) for name,i in METRICS.items()}
        record['cases'][key] = dict(checks=error,periods=periods,time=timing)
        print(key,max(error.values()),flush=True)
    return finish(out,validate(record),traces(record))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--source',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.out is None:
        require(args.source is None and not args.publish,'Need a new output folder')
        validate(read(OUT))
        print('Rechecked moment geometry, certificates and signatures. Did not regenerate columns.')
    else:
        result = run(args.out,args.source)
        if args.publish:
            write_json(OUT,result)
        print(len(result['cases']),'designs checked')
