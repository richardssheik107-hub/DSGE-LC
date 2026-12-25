"""#429. Delayed statistical inputs on final-vintage activity denominators."""
import argparse
from pathlib import Path

import numpy as np

from . import live_expansion_net as net
from .live_paired_public import redact
from .record import (ROOT,VERIFY,read,digest,rows,months,require,check_hashes,
                     private_directory,fingerprints,write_json,finish)

DOC = ROOT/'references/lc_evidence_live_scale_decision_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*net.FILES,DOC,Path(__file__).resolve()]
ref,src,same = net.ref,net.src,net.same
names = ['spot','q','stock','basis','operating','utilization','spodumene','receive','free','installed']


def trailing(q,u,ix):
    require(q.shape==u.shape and q.shape[1]==3 and min(ix)>=14 and max(ix)<len(q)
            and min(q.min(),u.min()-.005)>0.,'Available observations')
    def size(du):
        return np.log((q/(u+du)).sum(1))
    x = size(0.)
    top,bottom = size(-.005),size(.005)
    growth = (x[ix-2]-x[ix-14])/12.
    bounds = np.stack([(bottom[ix-2]-top[ix-14])/12.,(top[ix-2]-bottom[ix-14])/12.])
    same(growth,np.array([np.diff(x[i-14:i-1]).mean() for i in ix]))
    require(np.all(bounds[0]<=growth) and np.all(growth<=bounds[1]),'Rounding interval')
    return growth,bounds,np.diff(x)[ix-1]


def inputs(study,version):
    route = net.p.scale
    f = study/'真实校准_20261225'/('工艺'+version)/'routes.csv'
    data = rows(f,read(route.PRIOR['emp_routes'])['local_sha256']['routes.csv'])
    dates = months(*P['dates'])
    require([r['month'] for r in data]==months('2023-01','2026-06') and
            [r['month'] for r in data[-23:]]==dates,'All operating data')
    q,u = [np.array([[float(r[k+s]) for k in route.ROUTES] for r in data]) for s in ['_t','_pct']]
    fixed = net.p.slope(q[:16],u[:16]/100.,np.ones(16))['monthly']
    rolling,bounds,actual = trailing(q,u/100.,np.arange(19,42))
    ratio,targets,windows = ref.plan.inputs(study,version)
    windows.pop('full')
    require([windows[k].sum() for k in ('early','initial','extension','before_month')]==[22,13,9,3],
            'Date groups')
    same(np.diff(np.log(q[18:].sum(1))),targets['spot','close'][:,1])
    masks = {k:v for k,v in windows.items() if int(v.sum())>=3}
    diagnostics = {}
    for label in ('early','initial','extension'):
        ix = masks[label]
        counter = np.stack([np.zeros(len(rolling)),np.full(len(rolling),fixed),rolling])
        e = (counter-actual)[:,ix]
        diagnostics[label] = dict(rms=np.sqrt((e**2).mean(1)).tolist(),
                sign_known=int((bounds[:,ix].prod(0)>0).sum()),
                max_width=float(np.max(bounds[1,ix]-bounds[0,ix])))
    return np.log(ratio),targets,masks,fixed,rolling,diagnostics


def assign(rule,signal,prior,adaptive):
    if rule=='plan_only':
        return 0.,signal,0.
    if rule=='capital_only':
        return adaptive,0.,0.
    if rule=='capital_plan':
        return adaptive,signal,0.
    require(rule in ('rolling_outside','fixed_outside'),'Scale mapping')
    b = prior if rule=='fixed_outside' else adaptive
    return 0.,signal-b,b


def initial(t,g,h):
    s = t.center.copy()
    w = t.m.p.ramp_weights
    original = net.capacity(s,w)
    s[6] += original*np.expm1(g)
    s[17] = s[4]*np.exp(h)
    require(s[6]>0. and s[17]>0.,'Positive inherited quantities')
    same(np.log(net.capacity(s,w)/original),g)
    same(np.log(s[17]/s[4]),h)
    np.testing.assert_array_equal(np.delete(s,[6,17]),np.delete(t.center,[6,17]))
    return s


def physical(t,v):
    m = t.m
    x = t.s[None]
    z = t.allocation(x,v[0])
    (y,r,stock,installed),_ = net.p.scale.allocations(m,x,v[0])
    use = z['raw_use']
    same(z['raw_start']+z['raw_buy']-use,z['raw_end'])
    same(stock,z['physical'])
    same(y.sum(),z['q'][0])
    active = (y/r).sum()
    receipts = z['raw_buy'][0]@m.feed0
    require(min(active,r.min(),stock.min(),installed[0],receipts)>0.,'Observed levels')
    return np.array([z['spot'][0],y.sum(),stock[0],z['forward'][0]/z['spot'][0],active,
                     y.sum()/active,y[0,0],receipts,z['inv'][0],installed[0]])


def values(a,z,external):
    y = np.empty(len(names))
    y[:8] = np.log(z[:8]/a[:8])
    y[3] = np.log(z[3])
    y[8] = (z[8]-a[8])/a[1]
    y[9] = np.log(z[9]/a[9])
    same(y[1],y[4]+y[5])
    y[[1,2,4,6,7,9]] += external
    same(y[1],y[4]+y[5])
    return y


def solve_root(t,base,index,rule,i,path,g,h,solve):
    seed = base
    log = []
    for stage,fraction in (('direct',1.),('half',.5),('retry',1.)):
        t.s = initial(t,g*fraction,h*fraction)
        folder = path/rule/f'm{i:02}'/stage
        meta = dict(index=index,rule=rule,month=i,stage=stage,capital=g*fraction,plan=h*fraction,
                    source=t.origin,policy=t.artifact,sha256_lf=fingerprints(FILES))
        if solve and not (folder/'audit.json').exists():
            r,w = src.solve(t,folder,meta,seed)
        else:
            r,w = src.recover(t,folder,meta,True)
        log.append(dict(audit=digest(folder/'audit.json'),seed=stage,**{k:r[k] for k in
                        ('check','limit','accepted','error') if k in r}))
        if stage=='half':
            if w is None:
                break
            seed = w
        elif w is not None:
            return physical(t,w),log
    return None,log

def compare(y,estimate):
    n = len(y)
    denom = (y**2).sum(0)
    require(n>=3 and denom.min()>0.,'Observable nonzero comparison')
    loss = (estimate[:,:4]-y)**2
    relative = np.sqrt(loss.sum(0)/denom)
    return dict(relative=relative.tolist(),joint=float(np.linalg.norm(relative)/2.),
                agree=((estimate[:,:4]*y)>0).sum(0).tolist(),
                deletion=int((((loss.sum(0)-loss)/(denom-y**2)).mean(1)<1.).sum()))


def summary(targets,windows,control,experiments,plan,rolling):
    out = {}
    for tag,mask in windows.items():
        n = int(mask.sum())
        market = targets['spot','close'][mask]
        info = dict(n=n,bench={},methods={},effects={})
        for name,q in [('notice',plan),('denominator',rolling)]:
            info['bench'][name] = float(np.linalg.norm(market[:,1]-q[mask])/np.linalg.norm(market[:,1]))
        for label,values in experiments.items():
            if not np.isfinite(values[mask]).all():
                continue
            scores = compare(market,values[mask])
            scores['alternatives'] = [compare(targets[k][mask],values[mask])['joint']
                                      for k in ref.panel.SPOTS[1:]]
            out_rows = control[label][mask]
            scores['unannounced'] = compare(market,out_rows)['joint']
            info['methods'][label] = scores
        for base,arm in [('capital_only','capital_plan'),('plan_only','capital_plan'),
                         ('rolling_outside','capital_plan')]:
            if {base,arm}<=info['methods'].keys():
                delta = (experiments[arm]-experiments[base])[mask]
                sign = plan if base=='capital_only' else rolling
                info['effects'][base] = dict(rms=np.sqrt(np.mean(delta**2,axis=0)).tolist(),
                          aligned=(delta*sign[mask,None]>0.).sum(0).tolist())
        out[tag] = info
    return out


def run(study,index,folder,version,solve):
    plan,targets,windows,fixed,rolling,diagnostics = inputs(study,version)
    t,base,_,_ = src.build(study,index,version)
    t.s = t.center.copy()
    a = physical(t,base)
    data,tests,control,results = [],{}, {},{}
    dates = months(*P['dates'])
    for rule in P['rules']:
        calls,rows0,actual = [],[],[]
        for i,given in enumerate(plan):
            g,h,external = assign(rule,given,fixed,rolling[i])
            z,log = solve_root(t,base,index,rule,i,folder,g,h,solve)
            calls.extend(log)
            y = np.full(len(a),np.nan) if z is None else values(a,z,external)
            actual.append(y)
            rows0.append(values(a,a,external))
            if z is not None:
                same(y[-1],g+external)
                same(y[1],np.log(np.exp(external)*z[1]/a[1]))
            data.append(dict(rule=rule,month=dates[i],input=given,rolling=rolling[i],g=g,h=h,
                             scale=external,passed=z is not None,
                             **dict(zip(names,y if z is not None else [None]*len(a),strict=True))))
            print('Scale',index,rule,i,z is not None,flush=True)
        tests[rule] = dict(**ref.panel.archive.stats.summary(calls),
                           targets=sum(np.isfinite(x).all().item() for x in actual))
        control[rule] = np.stack(rows0)
        results[rule] = np.stack(actual)
    scores = summary(targets,windows,control,results,plan,rolling)
    return dict(index=index,diagnostics=diagnostics,tests=tests,scores=scores,training=fixed),data


def validate(obj):
    check_hashes(obj,FILES)
    require([c['index'] for c in obj['cases']]==P['cases'] and obj['variables']==names,'Trading rules')
    for c in obj['cases']:
        require(list(c['tests'])==P['rules'] and
                [c['scores'][z]['n'] for z in ['initial','extension','early','before_month']]==[13,9,22,3],
                'Prespecified groups')
        for k,z in c['tests'].items():
            require(0<=z['targets']<=23<=z['tries'] and z['solved']>=z['targets'] and
                    z['checked']==(z['tries']-z['exceptions'])*1168,'All paths')
            for p in c['scores'].values():
                require(z['targets']<23 or k in p['methods'],'Missing results')
                if k in p['methods']:
                    r = p['methods'][k]
                    if p['n']==3 and set(r)=={'agree'}:
                        require(set(p)=={'n','methods'} and len(r['agree'])==4 and
                                min(r['agree'])>=0 and max(r['agree'])<=3,'Short calendar')
                        continue
                    same(r['joint'],np.linalg.norm(r['relative'])/2.)
                    require(max([*r['agree'],r['deletion']])<=p['n']<=z['targets'],'Panel size')
    return obj


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--index',type=int,choices=P['cases'])
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--solve',action='store_true')
    parser.add_argument('--public',action='store_true')
    a = parser.parse_args()
    require(not a.archive.resolve().is_relative_to(ROOT) and not a.dest.resolve().is_relative_to(ROOT),
            'No private files')
    if a.index is not None:
        d = f'c{a.index}'
        target = private_directory(a.dest/d)
        result,table = run(a.study,a.index,a.archive/d,a.version,a.solve)
        finish(target,dict(sha256_lf=fingerprints(FILES),**result),{'scale.csv':table})
    else:
        cases = []
        for i in P['cases']:
            r = read(a.dest/f'c{i}'/'audit.json')
            check_hashes(r,FILES)
            cases.append({k:v for k,v in r.items() if k!='sha256_lf'})
        obj = validate(dict(sha256_lf=fingerprints(FILES),cases=cases,variables=names))
        write_json(a.dest/'audit.json',obj)
        if a.public:
            write_json(OUT,redact('scale_decision',obj))
