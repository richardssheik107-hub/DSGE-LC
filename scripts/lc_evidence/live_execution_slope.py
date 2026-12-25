"""#451. Descriptive execution slopes, release-time splits, and printed-precision bounds."""
import argparse
from itertools import product
from math import ceil, floor, isfinite, log
from pathlib import Path

import numpy as np

from . import live_prequote as previous
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_execution_slope_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = [*previous.FILES,previous.OUT,DOC,Path(__file__).resolve()]
T = P['tol']
WINDOWS,SCOPES,LEGS = (P[k] for k in ('windows','scopes','legs'))
ORIGIN,INTERCEPT = P['variants']
SIGNALS = P['signals']
SAMPLES = [('spot','close'),('wind','close'),('spot','settle'),('wind','settle')]
SLOPES = ['x','z','residual','z_part','residual_part']


def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-11,rtol=0.)


def execution(issue,q):
    """Each steel measurement here occurs once per regression and date."""
    wide = 0
    def level(k,err):
        nonlocal wide
        val,r = float(issue[k]),float(issue[err])
        require(val>r>=0.,'Displayed positive levels')
        wide += int(r/val>.01)
        return np.log([val-r,val,val+r])
    prior = level('prior','prior_half')
    actual = level('reported','actual_half')
    schedule = level('planned','plan_half')
    g = schedule-prior[::-1]
    primary = q-g[::-1]
    survey = actual-schedule[::-1]
    wedge = q-(actual[1]-prior[1])
    equal(primary[1]-survey[1],wedge)
    require(np.all(np.diff(primary)>=0.) and np.all(np.diff(survey)>=0.),'Sharp endpoints')
    return primary,survey,wedge,wide


def read_panel(study,version,archive):
    ref = previous.validate(read(previous.OUT))
    require(dict(read(archive/'audit.json'),replicas=['A','B'])==ref,'Same quote edition')
    for file,h in ref['local_sha256'].items():
        require(digest(archive/file)==h,'Signed quote tables')
    issues,px,_,_ = previous.inputs(study,version)
    panel = []
    marked = set()
    for r in rows(archive/'replay.csv',ref['local_sha256']['replay.csv']):
        spot,quote,t = (r[k] for k in ('spot','quote','month'))
        prev = previous.plan.old.src.shift(t,-1)
        issue = issues[t]
        f,h = px[prev],px[t]
        require((spot,quote) in SAMPLES and t!=previous.P['same_day'] and
                (r['d0'],r['forecast'],r['d'])==(f['day'],issue['forecast'],h['day']) and
                r['d0']<=r['b_day']<r['forecast'][:10]<r['d']<issue['release'][:10]
                and (spot,quote,t) not in marked and r['flags']==issue['flags'],'Earlier calendar')
        marked.add((spot,quote,t))
        q = log(float(h['q'])/float(f['q']))
        x = log(float(h[spot])/float(f[quote+'1']))-log(float(h['cpi'])/float(f['cpi']))
        y,l,w,coarse = execution(issue,q)
        equal([x,q,y[1],l[1]],[float(r['baseline']),float(r['q']),q-float(r['plan']),
                               log(float(issue['reported'])/float(issue['planned']))])
        require(float(issue['prior'])==float(issues[prev]['reported']),'Shared prior')
        example = dict(spot=spot,quote=quote,month=t,prev=prev,stamp=issue['forecast'],
                    early=True,initial=t<=previous.P['initial_end'],extension=t>previous.P['initial_end'],
                    clean=not issue['flags'],prior_flags=issues[prev]['flags'],coarse=coarse,
                    valid=all(r[k+'_ok']=='True' for k in LEGS),x=x,wedge=w)
        for scope,vec in zip(SCOPES,[y,l],strict=True):
            example.update({scope+suffix:float(value) for suffix,value in
                            zip(['_lo','','_hi'],vec,strict=True)})
        for k in LEGS:
            z = float(r[k]) if r[k] else None
            if z is not None:
                equal(z+float(r[k+'_remainder']),x)
            example.update({k:z,k+'_remaining':None if z is None else x-z})
        panel.append(example)
    require(len(panel)==88,'Full calendar')
    return panel


def sign(a):
    return int(a>T)-int(a< -T)


def form(c,y):
    """Exact extrema of c'Y over the printed half-unit intervals."""
    a,b = c*y[:,0],c*y[:,2]
    return [float(np.minimum(a,b).sum()), float(c@y[:,1]), float(np.maximum(a,b).sum())]


def measure(x,z,y,wedge,variant):
    n = len(x)
    require(n>=7 and z.shape==x.shape==wedge.shape==(n,) and y.shape==(n,3)
            and np.all(y[:,0]<=y[:,1]) and np.all(y[:,1]<=y[:,2]) and
            variant in P['variants'],'Moment dimensions')
    d = np.stack([x,z,x-z])
    A = d if variant==ORIGIN else d-d.mean(axis=1,keepdims=True)
    yy = y[:,1]
    U = yy if variant==ORIGIN else yy-yy.mean()
    ss = np.einsum('ij,ij->i',A,A)
    require(min(ss)>T and U@U>T,'Nonconstant sample')
    result = dict(n=n)
    def slope(key,c):
        low,beta,high = form(c,y)
        require(low<=beta+T and beta<=high+T,'Slope order')
        result.update({key:beta,key+'_lo':low,key+'_hi':high})
        return beta
    for i,key in enumerate(SIGNALS):
        beta = slope(key,A[i]/ss[i])
        moment = float(A[i]@U)
        equal(beta,moment/ss[i])
        result[key+'_alignment'] = moment/float(np.sqrt(ss[i]*(U@U)))
        result[key+'_intercept'] = 0. if variant==ORIGIN else float(yy.mean()-beta*d[i].mean())
        result[key+'_scope'] = float(A[i]@wedge/ss[i])
        if variant==ORIGIN:
            # Sign tables compare the raw surprises, never fitted residuals.
            prod = d[i]*yy
            lo,hi = d[i]*y[:,0],d[i]*y[:,2]
            result.update({key+'_same':int(sum(prod>T)),key+'_opposed':int(sum(prod< -T)),
                           key+'_ties':int(sum(abs(prod)<=T)),
                           key+'_certain_plus':int(sum(np.minimum(lo,hi)>T)),
                           key+'_certain_minus':int(sum(np.maximum(lo,hi)< -T)),
                           key+'_threshold':2.*max(0.,beta),
                           key+'_gain':max(0.,moment)**2/float(ss[i]*(yy@yy))})
            equal(result[key+'_gain'],1.-np.linalg.norm(yy-max(0.,beta)*d[i])**2/(yy@yy))
    for i,name in enumerate(SIGNALS[1:],start=1):
        slope(name+'_part',A[i]/ss[0])
        result[name+'_price'] = float(A[i]@A[0]/ss[0])
    equal(result['z_price']+result['residual_price'],1.)
    equal(result['z_part']+result['residual_part'],result['x'])
    require(all(isfinite(v) for v in result.values()),'No omitted undefined slopes')
    return result


def samples(group):
    """A month label always refers to an underlying calendar observation."""
    yield 'full','',group
    for i,row in enumerate(group):
        yield 'change',row['month'],group[:i]+group[i+1:]
    for k in sorted({r[a] for r in group for a in ('prev','month')}):
        subset = [r for r in group if k not in (r['prev'],r['month'])]
        require(1<=len(group)-len(subset)<=2,'No calendar bridging')
        yield 'level',k,subset


def compact(records,window,variant):
    full = records[0]
    require(full['omission']=='full' and full['n']>=9,'Aggregate sizes')
    def rd(v):
        return round(v,3)
    out = dict(n=full['n'])
    for field in SLOPES:
        out[field] = dict(beta=rd(full[field]),direction=sign(full[field]),
                    precision=[rd(full[field+'_lo']),rd(full[field+'_hi'])],
                    rounding_sign=[sign(full[field+'_lo']),sign(full[field+'_hi'])])
    out['price_parts'] = [rd(full[a+'_price']) for a in SIGNALS[1:]]
    out['scope_difference'] = rd(full['x_scope'])
    if variant==ORIGIN:
        for key in SIGNALS:
            out[key].update(signs=[full[key+'_'+k] for k in ('same','opposed','ties')],
                    definite=[full[key+'_certain_'+k] for k in ('plus','minus')],
                    endpoint=rd(full[key+'_threshold']),gain=rd(full[key+'_gain']))
    else:
        for key in SIGNALS:
            out[key]['rho'] = rd(full[key+'_alignment'])
    for label in ['change','level']:
        trials = [r for r in records if r['omission']==label]
        for field in SLOPES:
            low,high = min(t[field] for t in trials),max(t[field] for t in trials)
            bound = [min(t[field+'_lo'] for t in trials),max(t[field+'_hi'] for t in trials)]
            d = dict(both=sign(low)<0<sign(high),precision_both=sign(bound[0])<0<sign(bound[1]))
            if window=='early':
                outwards = lambda a,b:[floor(100*a)/100,ceil(100*b)/100]
                d.update(span=outwards(low,high),wide=outwards(*bound))
            out[field][label] = d
    return out


def run(study,version,archive):
    inputs = read_panel(study,version,archive)
    all_results = {}
    history = {ORIGIN:[],INTERCEPT:[]}
    for spot,quote in SAMPLES:
        tag = spot+'_'+quote
        all_results[tag] = {}
        panel = [r for r in inputs if r['valid'] and r['spot']==spot and r['quote']==quote]
        require(previous.publishable([dict(primary=r['initial'],clean=r['clean']) for r in panel]),
                'No tiny quality residuals')
        for label in WINDOWS:
            group = [r for r in panel if r[label]]
            used = read(previous.OUT)['cases'][quote][spot][label]['n']
            require(len(group)==used,'Identical #449 support')
            block = {}
            all_results[tag][label] = block
            for leg,variant in product(LEGS,P['variants']):
                records = {k:[] for k in SCOPES}
                for deletion,index,subset in samples(group):
                    val = lambda key:np.array([r[key] for r in subset])
                    pair = []
                    for scope in SCOPES:
                        y = np.column_stack([val(scope+k) for k in ('_lo','','_hi')])
                        z = measure(val('x'),val(leg),y,val('wedge'),variant)
                        item = dict(spot=spot,quote=quote,group=label,leg=leg,variant=variant,
                              scope=scope,omission=deletion,removed=index,**z)
                        history[variant].append(item)
                        records[scope].append(item)
                        pair.append(z)
                    for k in SIGNALS:
                        equal(pair[0][k]-pair[1][k],pair[0][k+'_scope'])
                for scope in SCOPES:
                    name = '_'.join((scope,leg,variant))
                    block[name] = compact(records[scope],label,variant)
    report = dict(sha256_lf=fingerprints(FILES),cases=all_results,
                  checks={v:len(g) for v,g in history.items()})
    return report,{'pairs.csv':inputs,**{k+'.csv':v for k,v in history.items()}}


def validate(r):
    check_hashes(r,FILES)
    original = previous.validate(read(previous.OUT))
    require(list(r['cases'])==[a+'_'+b for a,b in SAMPLES]
            and list(r['checks'])==P['variants'] and r['checks'][ORIGIN]==r['checks'][INTERCEPT]
            and r['checks'][ORIGIN]>2000 and set(r['local_sha256'])=={'pairs.csv','origin.csv','intercept.csv'},
            'Fixed score tables')
    for tag,groups in r['cases'].items():
        spot,quote = tag.split('_')
        require(list(groups)==WINDOWS,'Windows')
        for label,summary in groups.items():
            n = original['cases'][quote][spot][label]['n']
            require(len(summary)==len(LEGS)*len(P['variants'])*len(SCOPES) and n>=9,'Cases')
            for scope,leg,variant in product(SCOPES,LEGS,P['variants']):
                c = summary['_'.join((scope,leg,variant))]
                a,b = [summary['_'.join((name,leg,variant))] for name in SCOPES]
                require(c['n']==n and abs(sum(c['price_parts'])-1.)<.0011 and
                        abs(a['x']['beta']-b['x']['beta']-c['scope_difference'])<.0016 and
                        abs(c['z_part']['beta']+c['residual_part']['beta']-c['x']['beta'])<.0016,
                        'Price, time and quantity identities')
                require(summary[scope+'_same_'+variant]['x']==summary[scope+'_next_'+variant]['x'],
                        'Full error must be independent of its split')
                for key in SLOPES:
                    part = c[key]
                    lo,hi = part['precision']
                    require(lo<=part['beta']<=hi and part['rounding_sign'][0]<=part['direction']
                            <=part['rounding_sign'][1],'Printed precision')
                    for trail in ['change','level']:
                        w = part[trail]
                        require(not w['both'] or w['precision_both'],'Sensitivity inclusion')
                        if label=='early':
                            require(w['wide'][0]<=w['span'][0]<=w['span'][1]<=w['wide'][1],'Bounds')
                        else:
                            require(set(w)=={'both','precision_both'},'No near-difference outputs')
                    if key in SIGNALS:
                        if variant==ORIGIN:
                            require(sum(part['signs'])==n and min(*part['signs'],*part['definite'])>=0 and
                                   all(i<=j for i,j in zip(part['definite'],part['signs'][:2],strict=True))
                                   and 0<=part['gain']<=1 and
                                   abs(part['endpoint']-2.*max(0.,part['beta']))<.0016,'Origin check')
                        else:
                            require(abs(part['rho'])<=1.,'Correlation check')
    return r


def execute(study,version,dest,archive=None,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (not publish or version=='B' and match),
            'B after matching A')
    if not archive:
        archive = study/'实据校核_20261225'/('公告前更新'+version)
    report,tables = run(study,version,archive)
    report = validate(finish(private_directory(dest),report,tables))
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==report and
                all(digest(match/f)==h for f,h in report['local_sha256'].items()),'Separate replicas')
    if publish:
        write_json(OUT,dict(report,replicas=['A','B']))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--archive',type=Path)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    args = cli.parse_args()
    execute(args.study,args.version,args.dest,args.archive,args.match,args.public)
