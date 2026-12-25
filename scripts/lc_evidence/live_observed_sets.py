"""#447. Necessary support tests with measurement intervals and custody ambiguity."""
import argparse
import calendar
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import live_stock_channels as stock
from .record import ROOT, VERIFY, read, rows, require, fingerprints, check_hashes, finish, private_directory, write_json

DOC = ROOT/'references/lc_evidence_live_observed_sets_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
e = stock.evidence
m,x,T,EPS = e.m,e.x,e.T,e.lp.EPS
same = stock.same
FILES = [*stock.FILES,stock.OUT,DOC,Path(__file__).resolve()]
METRICS = {k:e.P['subsets'][k] for k in ('pq','market','complete','errors')}
DROP = {'skip_'+k:[j for j in range(6) if j!=i] for i,k in enumerate(P['fields'])}


def fit(A,low,high):
    """Distance to a box. Bound from above by a mixture, from below by a separator."""
    k = A.shape[1]
    require(len(A)>0 and low.shape==high.shape==(k,) and np.isfinite(A).all() and
            np.isfinite([low,high]).all() and np.all(high>=low),'Closed finite interval')
    ids = sorted(set([*A.argmin(0),*A.argmax(0)]))
    cost = np.r_[np.zeros(2*k),-1.]
    for iteration in range(130):
        if iteration==128:
            ids = list(range(len(A)))
        part = A[ids]
        mat = np.vstack([np.column_stack([part-low,high-part,np.ones(len(part))]),
                         np.r_[np.ones(2*k),0.]])
        opt = linprog(cost,mat,np.r_[np.zeros(len(part)),1.],bounds=[(0.,None)]*(2*k)+[(None,None)],
             method='highs-ds',options={'dual_feasibility_tolerance':EPS,'primal_feasibility_tolerance':EPS})
        require(opt.success,'Dual solution')
        n = opt.x[:k]-opt.x[k:-1]
        support = A@n
        j = int(support.argmax())
        floor = low@n.clip(min=0.)+high@n.clip(max=0.)
        if support[j]-floor+opt.x[-1]>10*EPS:
            require(j not in ids,'LP separation failed')
            ids.append(j)
            continue
        weights = -opt.ineqlin.marginals[:-1]
        require(min(weights)>=-T and abs(weights.sum()-1.)<=T and abs(n).sum()<=1.+T,'Witnesses')
        weights = weights.clip(min=0.)
        weights /= weights.sum()
        mix = weights@part
        ub = float(abs(mix-mix.clip(low,high)).max())
        n /= max(1.,abs(n).sum())
        lb = float(max(0.,low@n.clip(min=0.)+high@n.clip(max=0.)-(A@n).max()))
        axis = np.maximum(low-A.max(0),A.min(0)-high).clip(min=0.)
        require(abs(lb-ub)<=T and max(axis)<=ub+T and (ub<=T or lb>T),'Decisive certificate')
        return dict(lower=lb,upper=ub,axes=axis.tolist(),normal=n.tolist(),
                    indices=np.asarray(ids)[weights>0].tolist(),weights=weights[weights>0].tolist())
    raise AssertionError('LP unfinished')


def expanded(raw,h,shift):
    """Surveys expressed as changes against their own bases. No synthetic month."""
    require(raw.shape==(4,8) and np.isfinite(raw).all(),'Four quote combinations')
    lo,hi = raw.min(0),raw.max(0)
    cases = [(raw[0].copy(),raw[0].copy()),(lo.copy(),hi.copy())]
    def interval(name,half):
        a,b = float(h[name]),float(h[half])
        require(a>b>=0.,'Positive printed quantities')
        return np.log([a-b,a+b])
    p = interval('prior','prior_half')
    g = interval('planned','plan_half')
    q = interval('reported','actual_half')
    # An external primary growth rate does not share the survey denominator.
    plan = g-p[::-1]
    for j,diff in [(1,plan),(3,q-p[::-1]),(7,q-g[::-1]),(7,raw[0,3]-plan[::-1])]:
        lo[j] = min(lo[j],diff[0])
        hi[j] = max(hi[j],diff[1])
    cases.append((lo.copy(),hi.copy()))
    lo[[1,3]] += min(shift,0.)
    hi[[1,3]] += max(shift,0.)
    cases.extend([(lo,hi),(lo,hi)])
    for (a,b),(c,d) in zip(cases,cases[1:]):
        require(np.all(c<=a) and np.all(d>=b) and a[4]==b[4],'Nested scope')
    return cases


def observations(study,version):
    dates,masks,tapes = e.observations(study,version)
    base = m.market
    f = study/'实据校核_20261225'/('排产'+version)/'issues.csv'
    issues = {r['target']:r for r in rows(f,read(base.plan.OUT)['local_sha256']['issues.csv'])}
    scope,w = x.pair.data(study,version)
    survey = scope['spot_close_survey'][w['early']]
    panel = []
    for i,month in enumerate(dates):
        k = m.DATES.index(month)
        days = lambda j:calendar.monthrange(*map(int,m.DATES[j].split('-')))[1]
        change = np.log(days(k-1)/days(k))
        choices = expanded(np.stack([z[i] for z in tapes.values()]),issues[month],change)
        same(choices[0][0][1],survey[i,1])
        require(choices[2][0][7]<=survey[i,3]+1.e-12 and choices[2][1][7]>=survey[i,3]-1.e-12,
                'Survey execution in range')
        panel.append(choices)
    scales = np.sqrt(np.mean(tapes['spot_close']**2,axis=0))
    require(min(scales)>0.,'Same #443 normalization')
    return dates,masks,np.asarray(panel).transpose(1,0,2,3)/scales,scales

def histories(study,version,archive):
    cert = stock.validate(read(stock.OUT))
    plan,_ = stock.sources()
    total,producer = {5:[],6:[]},{5:[],6:[]}
    last = None
    for row,(tag,mode,h,j,key,_) in zip(cert['cases'],plan,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,a,v
            t,a,v,original = stock.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(original==key==row['source'],'Exact frozen histories')
        z,k,stats = x.measure(t,a,v,j)
        same(stats['output_stock'],row['scores']['none']['early']['model'])
        old,new = [t.allocation(a[level],v[level]) for level in (j,j+1)]
        def pair(key):
            return np.repeat(old[key],8),new[key]
        b,c = pair('physical')
        r,s = pair('client')
        require(min((b-r).min(),(c-s).min())>0.,'Positive producer stocks')
        for w in (old,new):
            same(w['physical']-w['client'],w['inv']+w['earmarked'])
        d = np.column_stack((k[:,:2],k[:,2:]+k[:,:2],np.log(c/b),
                             np.log(new['forward']/new['spot']),k[:,2:]))
        same(d[:,2:6].reshape(-1,8,4).mean(1),z[:,3:7])
        total[h].append(d)
        producer[h].append(np.log((c-s)/(b-r)))
    return {h:(np.vstack(total[h]),np.concatenate(producer[h])) for h in total}


def panel(results,mask):
    gap = np.asarray([abs(z['lower']-z['upper']) for z in results])
    dist = np.asarray([z['lower'] for z in results])
    axes = np.asarray([z['axes'] for z in results])
    nonzero = (axes[mask]>T)
    invalid = dist[mask]>T
    require((~nonzero.any(1)|invalid).all(),'Projection nesting')
    return dict(outside=int(invalid.sum()),axes=nonzero.sum(0).tolist(),
                singles=int(nonzero.any(1).sum()),gap=float(gap[mask].max()),
                rms=float(np.sqrt(np.mean(dist[mask]**2))))


def run(study,version,archive):
    dates,masks,box,scales = observations(study,version)
    tree = histories(study,version,archive)
    cases,ledger,flags = {},[],{}
    for name,depths in zip(P['models'],[[5],[6],[5,6]],strict=True):
        y = np.vstack([tree[i][0] for i in depths])/scales
        rights = y.copy()
        rights[:,4] = np.concatenate([tree[i][1] for i in depths])/scales[4]
        support = np.vstack([y,rights])
        results = {}
        for k,key in enumerate(P['boxes']):
            methods = dict(METRICS)
            if name=='all' and key=='rights':
                methods.update(DROP)
            output = {}
            for measure,cols in methods.items():
                a = np.ascontiguousarray((support if key=='rights' and 4 in cols else y)[:,cols])
                solves = []
                for t,h in zip(dates,box[k],strict=True):
                    r = fit(a,h[0,cols],h[1,cols])
                    ledger.append(dict(support=name,scope=key,month=t,measure=measure,**r))
                    solves.append(r)
                flags[name,key,measure] = np.array([r['lower']>T for r in solves])
                output[measure] = {lab:panel(solves,idx) for lab,idx in masks.items()}
                if measure in METRICS:
                    z = flags[name,key,measure]
                    if k:
                        require((~z|flags[name,P['boxes'][k-1],measure]).all(),'Larger observation set')
                    if name=='all':
                        require((~z|(flags['five',key,measure]&flags['six',key,measure])).all(),'More states')
                else:
                    require((~flags[name,key,measure]|flags[name,key,'complete']).all(),'Dropping field')
            require((~flags[name,key,'pq']|flags[name,key,'market']).all() and
                    (~flags[name,key,'market']|flags[name,key,'complete']).all(),'Observation subsets')
            results[key] = output
            print('Tested',name,key,len(y),len(ledger),flush=True)
        cases[name] = dict(n=len(y),results=results)
    return dict(sha256_lf=fingerprints(FILES),cases=cases,checks=len(ledger)),ledger


def validate(r):
    check_hashes(r,FILES)
    ref = e.validate(read(e.OUT))['cases']['spot_close']['pooled']
    src = stock.validate(read(stock.OUT))
    n5 = sum(i['parents']*8 for i in src['cases'] if '_5_' in i['name'])
    n6 = sum(i['parents']*8 for i in src['cases'] if '_6_' in i['name'])
    require(n5==24576 and n6>=2*(4096+32768) and list(r['cases'])==P['models']
            and r['checks']==(3*5*4+6)*22,'All tests')
    for tag,n in zip(P['models'],[n5,n6,n5+n6],strict=True):
        run = r['cases'][tag]
        require(run['n']==n and list(run['results'])==P['boxes'],'All models')
        for k,(box,v) in enumerate(run['results'].items()):
            extra = tag=='all' and box=='rights'
            require(list(v)==list(METRICS)+(list(DROP) if extra else []),'All measurements')
            for key,analysis in v.items():
                require(list(analysis)==P['calendars'],'No window selection')
                for w,limit in zip(P['calendars'],[22,13,9,15],strict=True):
                    c = analysis[w]
                    require(0<=max(c['axes'])<=c['singles']<=c['outside']<=limit and
                            c['gap']<=T and c['rms']>=0.,'Sharp bounds')
                    if k and key in METRICS:
                        prev = run['results'][P['boxes'][k-1]][key][w]
                        require(c['outside']<=prev['outside'] and c['rms']<=prev['rms']+T,'Nested scopes')
                    if tag=='five' and not k:
                        prior = ref[w][key]
                        require(c['outside']==prior['outside'] and c['singles']==prior['axes'] and
                                abs(c['rms']-prior['rms'])<=T,'Original point tests')
                    if tag=='all' and key in METRICS:
                        for base in ('five','six'):
                            t = r['cases'][base]['results'][box][key][w]
                            require(c['outside']<=t['outside'] and c['rms']<=t['rms']+T,'Pooling')
                require(analysis['initial']['outside']+analysis['extension']['outside']
                        ==analysis['early']['outside'],'Same split')
    return r


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--study',type=Path,required=True)
    arg.add_argument('--archive',type=Path,required=True)
    arg.add_argument('--dest',type=Path,required=True)
    arg.add_argument('--version',choices=['A','B'],required=True)
    arg.add_argument('--public',action='store_true')
    a = arg.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT),
            'Private histories and observations')
    r,table = run(a.study,a.version,a.archive)
    validate(r)
    finish(private_directory(a.dest),r,{'bounds.csv':table})
    if a.public:
        write_json(OUT,r)
