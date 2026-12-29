"""#823. Historical industrial associations, initially restricted to the first 55 levels.

No equation of the DSGE, latent shocks, or sampling weights are estimated here.
"""
from pathlib import Path
import numpy as np
from .record import ROOT, read, require, months

REG = ROOT/'references/lc_evidence_dispatch_industry_dynamics_20261229.json'
FILES = [REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_industry_dynamics.py']
DATES = tuple(months('2020-01','2025-09'))
Y = ('q','primary','sc','mica','salt','p','relative')
D = ('lfp','install')
TERMS = ('demand','ore')
RULES = ('base','demand','ore','both','zero')
LAGS = (1,0,2)
EPS = 1.e-10


def setup(values,calendar,end,nominal=False):
    require(end in (55,69),'Designated historical prefix')
    def get(key):
        v = np.asarray(values[key][:end],float)
        require(v.shape==(end,) and np.isfinite(v).all() and (v>0.).all(), 'Positive signed levels '+key)
        return v

    days = get('days')
    dates = tuple(values['month'][:end])
    require(dates==DATES[:end] and all(calendar[d]['days']==n for n,d in zip(days,dates,strict=True)),
            'Consecutive monthly calendar')
    work,holiday = (np.array([calendar[d][k] for d in dates]) for k in ('work','spring'))
    require(((work<=days)&(work>0)&(holiday>=0)&(holiday<=days)).all(),'Statutory calendar')
    # Element i of a difference array is the growth ending at level i+1.
    series = {k:np.diff(np.log(get(k)/days)) for k in ('q','primary','sc','salt','mica',*D)}
    series['relative'] = np.diff(np.log(get('sc')/(get('mica')+get('salt'))))
    for k in ('p','ore'):
        series[k] = np.diff(np.log(get(k)/(1. if nominal else get('cpi'))))
    cal = np.column_stack([np.diff(np.log(days)),np.diff(np.log(work/days)),np.diff(holiday/days)])
    return series,cal


def specification(bundle,outcome,demand,lag,drift=True):
    signal,cal = bundle
    require(outcome in Y and demand in D and lag in LAGS,'No ex-post lag search')
    end = len(cal)+1
    t = np.arange(3,end)
    season = 2*np.pi*t/12.
    columns = [np.ones(len(t))]
    if drift:
        columns.append(t/12.)
    columns.extend((np.sin(season),np.cos(season)))
    columns.extend(cal[t-1-k] for k in range(3))
    columns.append(signal[outcome][t-2])
    if outcome!='p':
        columns.append(signal['p'][t-2])
    columns += [signal[demand][t-1-lag],signal['ore'][t-1-lag]]
    return t,np.column_stack(columns),signal[outcome][t-1]


def regression(x,y,keep,extra=2):
    """Column-scaled full-rank SVD. No predictions on an unidentified fit."""
    a,b = x[keep],y[keep]
    n,p = a.shape
    require(len(x)==len(y) and x.ndim==2 and y.ndim==1 and np.isfinite(x).all()
            and np.isfinite(y).all() and 0<=extra<=p,'Common finite design')
    norm = np.linalg.norm(a,axis=0)
    u,s,vh = np.linalg.svd(a/np.where(norm>0,norm,1.),full_matrices=False)
    rank = int((s>EPS*s[0]).sum()) if len(s) else 0
    meta = dict(n=int(n),k=int(p),rank=rank,ok=bool(rank==p and n-p>=5))
    if not meta['ok']:
        return meta,None
    b_scaled = vh.T@((u.T@b)/s)
    coefficients = b_scaled/norm
    fitted = x@coefficients
    residuals = b-fitted[keep]
    rss = residuals@residuals
    require(np.max(abs((a/norm).T@residuals))<=EPS*(1.+np.linalg.norm(b)),'Normal equations')
    meta['condition'] = float(s[0]/s[-1])
    if extra:
        # FWL: unique x length = 1/sqrt(diagonal element of inverse Gram).
        invdiag = np.sum((vh.T/s[None,:])**2,axis=1)/norm**2
        part = coefficients[-extra:]/np.sqrt(invdiag[-extra:])
        length = np.sqrt(rss+part**2)
        if np.min(length)<=EPS:
            return dict(meta,ok=False,reason='constant residualized target'),None
        meta['slope'] = coefficients[-extra:].tolist()
        meta['partial'] = (part/length).tolist()
    return meta,fitted


def suppress(t,lo,hi):
    """Every date uses the four original levels t-3 through t. No reconnection."""
    return (t<lo)|(t-3>hi)


def blocks(end):
    selections = {d:(i,i) for i,d in enumerate(DATES[:end])}
    selections['2020Q1'] = (0,2)
    for j in range(0,end,12):
        selections[DATES[j][:4]] = (j,min(j+11,end-1))
    return selections


def evaluate(predicted,y):
    err = {k:np.array(v)-y for k,v in predicted.items()}
    output = {}
    for name,e in err.items():
        yp = np.asarray(predicted[name])
        x,z = yp-yp.mean(),y-y.mean()
        var1,var2,cov = map(float,(np.mean(x*x),np.mean(z*z),np.mean(x*z)))
        output[name] = dict(mae=float(np.abs(e).mean()),mse=float((e*e).mean()),
                            rmse=float(np.sqrt((e*e).mean())),bias=float(e.mean()),
                            variance=var1,observed_variance=var2,covariance=cov,
                            sign=int(((yp*y>0)&(abs(yp)>EPS)&(abs(y)>EPS)).sum()))
        require(abs(output[name]['mse']-e.mean()**2-var1-var2+2*cov)<EPS,'Variance and mean contributions')
    effects = {}
    for name in RULES:
        if name=='both':
            continue
        gain = abs(err[name])-abs(err['both'])
        squared = err[name]**2-err['both']**2
        def bounds(d):
            v = (d.sum()-d)/(len(d)-1)
            return [float(v.min()),float(v.max())]
        a,b = bounds(gain),bounds(squared)
        effects[name] = dict(mae_gain=float(gain.mean()),mse_gain=float(squared.mean()),
                             wins=int((gain>EPS).sum()),ties=int((abs(gain)<=EPS).sum()),
                             delete_mae=a,delete_mse=b,
                             improved=bool(min(gain.mean(),squared.mean(),a[0],b[0])>EPS))
    return output,effects


def transfer(x,y,t,first,last):
    """Frozen coefficients; use observed past levels as each target month arrives."""
    train,score = t<first,(t>=first)&(t<=last)
    require(np.sum(score)==last-first+1 and not np.any(train&score),'Unbroken historical scoring segment')
    pred,models = {},{}
    for name,features in (('base',x[:,:-2]),('demand',x[:,:-1]),
                          ('ore',np.column_stack((x[:,:-2],x[:,-1]))),('both',x)):
        meta,fitted = regression(features,y,train,0)
        models[name] = meta
        if fitted is not None:
            pred[name] = fitted[score]
    pred['zero'] = np.zeros(int(score.sum()))
    status = dict(ok=set(pred)==set(RULES),train=int(train.sum()),n=int(score.sum()),models=models,
                  dates=[DATES[first],DATES[last]])
    if not status['ok']:
        return status,{}
    status['loss'],status['vs'] = evaluate(pred,y[score])
    tape = {k:v.tolist() for k,v in dict(observed=y[score],**pred).items()}
    return status,tape


def signs(records,i):
    base = records['main']
    if not base['ok']:
        return dict(stable=False,unidentified=list(records))
    values = {k:r['slope'][i] for k,r in records.items() if r['ok']}
    bad = [k for k,r in records.items() if not r['ok']]
    same = min(values.values())>EPS or max(values.values())< -EPS
    return dict(stable=bool(same and not bad),unidentified=bad,
                min=float(min(values.values())),max=float(max(values.values())),
                low_case=min(values,key=values.get),high_case=max(values,key=values.get),
                positive=sum(v>EPS for v in values.values()),negative=sum(v< -EPS for v in values.values()),
                total=len(records))


def analyse(values,calendar,end):
    cfg = read(REG)
    require(cfg['id']==823 and tuple(cfg['outcomes'])==Y and tuple(cfg['demand'])==D
            and tuple(cfg['lags'])==LAGS and end in (55,69),'Same registered regressions')
    bundle = setup(values,calendar,end)
    nominal = setup(values,calendar,end,True)
    private,public = {},{}
    for outcome in Y:
        for source in D:
            label = outcome+'_'+source
            t,x,y = specification(bundle,outcome,source,1)
            use = np.ones(len(t),bool)
            scenarios = {'main':regression(x,y,use)[0]}
            for tag,(lo,hi) in blocks(end).items():
                scenarios[tag] = regression(x,y,suppress(t,lo,hi))[0]
            for tag,data,time in [('no_drift',bundle,False),('nominal',nominal,True)]:
                scenarios[tag] = regression(*specification(data,outcome,source,1,time)[1:],use)[0]
            lags = {'1':scenarios['main']}
            for k in (0,2):
                lags[str(k)] = regression(*specification(bundle,outcome,source,k)[1:],use)[0]
            stability = {name:signs(scenarios,i) for i,name in enumerate(TERMS)}
            first,last = (36,54) if end==55 else (55,68)
            window,tape = transfer(x,y,t,first,last)
            private[label] = dict(perturbations=scenarios,history=tape)
            public[label] = dict(lags=lags,stability=stability,window=window,
                                 controls={k:scenarios[k] for k in ('2020Q1','no_drift','nominal')})
    return private,public
