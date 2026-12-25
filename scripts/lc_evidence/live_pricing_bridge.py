"""#450. Test the forecast content of within-parent innovation slopes after repricing."""
import argparse
from pathlib import Path

import numpy as np

from . import live_prequote as quote, live_stock_channels as sc
from .record import ROOT, VERIFY, require, read, check_hashes, fingerprints, finish, private_directory, write_json

DOC = ROOT/'references/lc_evidence_live_pricing_bridge_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = list(dict.fromkeys([*quote.FILES,quote.OUT,*sc.FILES,sc.OUT,DOC,Path(__file__).resolve()]))
same = sc.same
METHODS = ['plain','plan','quantity','stock','basis','static','all']
LEGS = ['same','next','realized']


def exposure(t,a,v,j):
    z,branches,meta = sc.x.measure(t,a,v,j)
    parent = t.allocation(a[j],v[j])
    child = t.allocation(a[j+1],v[j+1])
    data = np.column_stack((branches[:,2:],np.log(child['physical']/np.repeat(parent['physical'],8)),
                             np.log(child['forward']/child['spot']))).reshape(len(z),8,4)
    means = data.mean(1)
    same(means,np.column_stack([z[:,3]-z[:,2],z[:,4]-z[:,0],z[:,5],z[:,6]]))
    same(means[:,0],z[:,7]-z[:,8])
    centered = data-means[:,None,:]
    cov = (centered[:,:,:1]*centered).mean(1)
    same(cov,(data[:,:,:1]*data).mean(1)-means[:,:1]*means)
    same(cov[:,0],z[:,13])
    require(cov[:,0].min()>0.,'Conditional price variation')
    return z,means,cov


def shift_inputs(study,version,dates,field):
    book = quote.shifts(study,version,field)
    require(list(book)==list(dates),'Same target months')
    keep = []
    shifts = []
    for row in book.values():
        require(row['d0']<=row['b']<row['forecast'][:10]<row['d'],'Quoted before publication')
        ok = all(row[k+'_ok'] for k in LEGS[:2])
        keep.append(ok)
        if ok:
            for k in LEGS[:2]:
                b,f = row[k+'_b'],row[k+'_d0']
                require(b['code']==f['code'] and b['day']==row['b'] and f['day']==row['d0'],
                        'One contract only')
                same(row[k],np.log(b['price']/f['price']))
        shifts.append([row[k] if ok else np.nan for k in LEGS[:2]])
    return np.asarray(keep),np.asarray(shifts)


def predictions(averages,slopes,plan,increment):
    """Only the last leg gets realized surprises. No re-estimation, refit or clipping."""
    adjusted = averages[:,1:]+slopes*(increment-averages[:,0])[:,None]
    baseline = np.column_stack([plan,np.zeros((len(plan),2))])
    static,full = (baseline+y for y in [averages[:,1:],adjusted])
    values = dict(plain=baseline,plan=baseline.copy(),quantity=baseline.copy(),stock=baseline.copy(),
                  basis=baseline.copy(),static=static,all=full)
    values['plan'][:,0] = static[:,0]
    for i,k in enumerate(('quantity','stock','basis')):
        values[k][:,i] = full[:,i]
    same(values['all'],sum(values[k] for k in ('quantity','stock','basis'))-2.*baseline)
    return values


def assess(values,targets,p_resid,indices):
    y = targets[:,1:]
    den = (y*y).sum(0)
    require(len(indices)==len(y)>=6 and min(den)>0. and min(np.diff(indices))>=1,'Calendar sample')
    loss = {k:(f-y)**2 for k,f in values.items()}
    left = np.unique(np.r_[indices,indices-1])[:,None]
    active = (left!=indices[None,:])&(left!=indices[None,:]-1)
    require(min(active.sum(1))>=len(y)-2,'At most two adjacent changes')
    base = loss['plain']
    p = None if p_resid is None else float(np.linalg.norm(p_resid)/np.linalg.norm(targets[:,0]))
    out = {}
    for k,s in loss.items():
        delta = s-base
        change = ((active@delta)/(active@(y*y))).mean(1)
        ratio = s.sum(0)/den
        v = dict(relative=np.sqrt(ratio).tolist(),joint3=float(np.sqrt(ratio.mean())),
                 wins=int(((delta/den).sum(1)<-1.e-14).sum()),linked=[int((change< -1.e-14).sum()),
                     len(change),float(change.min()),float(change.max())])
        if p is not None:
            v['joint4'] = float(np.sqrt((p*p+ratio.sum())/4.))
        out[k] = v
    for k in ('joint3','joint4'):
        if k in out['plain']:
            ref = out['plain'][k]**2
            same(sum(out[method][k]**2-ref for method in ['quantity','stock','basis']),out['all'][k]**2-ref)
    return dict(n=len(y),price=p,metrics=out)


def score(tag,z,means,cov,dates,masks,data,changes,ref,table):
    panels = {}
    for name in P['markets']:
        source,field = name.split('_')
        ok,delta = changes[field]
        w = sc.probabilities(z,data[name][:,1],data[name][:,0],'both')
        mu = w@means
        coef = w@cov
        K = coef[:,1:]/coef[:,:1]
        same(coef[:,1:]-K*coef[:,:1],0.)
        require(np.isfinite(K).all(),'Finite projection')
        eligible = np.flatnonzero(ok)
        y = data[name][ok]
        signals = np.column_stack([delta[ok],y[:,6]])
        fit = {}
        for j,leg in enumerate(LEGS):
            signal = signals[:,j]
            estim = predictions(mu[ok],K[ok],y[:,1],signal)
            residual = None if leg=='realized' else y[:,6]-signal
            fit[leg] = {}
            for key in P['windows']:
                idx = masks[key][ok]
                summary = assess({k:f[idx] for k,f in estim.items()},y[idx,2:6],
                                 None if residual is None else residual[idx],
                                 np.array([sc.m.DATES.index(d) for d in dates[ok][idx]]))
                ref0 = ref['cases'][field][source][key]
                require(summary['n']==ref0['n'],'Same price-quality exclusions')
                simple = summary['metrics']['plain']
                require(abs(simple['relative'][0]-ref0['q'])<1.e-6,'Same production reference')
                if leg!='realized':
                    require(abs(summary['price']-ref0[leg+'_p'])<1.e-6 and
                            abs(simple['joint4']-ref0[leg+'_joint'])<1.e-6,'Same updated forecasts')
                fit[leg][key] = summary
            for i,month in enumerate(dates[ok]):
                table.append(dict(tree=tag,quote=name,leg=leg,month=month,signal=signal[i],
                    **dict(zip(['kq','ku','kb'],K[eligible[i]],strict=True)),
                    **dict(zip(['ex','ey','eu','eb'],mu[eligible[i]],strict=True)),
                    **dict(zip(['q','u','b'],estim['all'][i],strict=True))))
        panels[name] = dict(excluded=int(sum(~ok)),slope=K[ok].mean(0).tolist(),fits=fit)
    return panels

def run(study,version,archive):
    pre = quote.validate(read(quote.OUT))
    record = sc.validate(read(sc.OUT))
    dates,masks,market = sc.evidence.observations(study,version)
    changes = {c:shift_inputs(study,version,dates,c) for c in quote.QUOTES}
    plan,_ = sc.sources()
    cases,ledger = [],[]
    last = None
    for k,(tag,mode,h,j,key,expected) in zip(record['cases'],plan,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,a,v
            t,a,v,frozen = sc.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(frozen==key==k['source'],'Same history')
        z,means,cov = exposure(t,a,v,j)
        results = score(k['name'],z,means,cov,dates,masks,market,changes,pre,ledger)
        cases.append(dict(name=k['name'],source=key,panels=results))
        print('Tested',k['name'],len(ledger),flush=True)
    return dict(sha256_lf=fingerprints(FILES),cases=cases,omitted=record['omitted']),ledger


def public(raw):
    """Round aggregate diagnostics only, leaving local precision and ledgers intact."""
    def project(item):
        if isinstance(item,dict):
            return {k:project(v) for k,v in item.items()}
        if isinstance(item,list):
            return [project(v) for v in item]
        return round(item,5) if isinstance(item,float) else item
    return dict(project(raw),digits=5)


def validate(report):
    published = 'digits' in report
    if published:
        require(report==public(report),'Bounded public precision')
    def score_equal(a,b):
        if published:
            np.testing.assert_allclose(a,b,rtol=0.,atol=1.2e-5)
        else:
            same(a,b)
    check_hashes(report,FILES)
    base = sc.validate(read(sc.OUT))
    source = quote.validate(read(quote.OUT))
    require(base['omitted']==report['omitted'],'All failures')
    for k,v in zip(base['cases'],report['cases'],strict=True):
        require(k['source']==v['source'] and k['name']==v['name'] and
                list(v['panels'])==P['markets'],'Complete tree coverage')
        for label,panel in v['panels'].items():
            spot,field = label.split('_')
            reference = source['cases'][field][spot]
            require(list(panel['fits'])==LEGS and panel['excluded']==22-reference['early']['n']
                    and len(panel['slope'])==3,'Quotes')
            for leg,scores in panel['fits'].items():
                require(list(scores)==P['windows'],'Unselected samples')
                for key,summary in scores.items():
                    n = summary['n']
                    rows = summary['metrics']
                    require(n==reference[key]['n'] and list(rows)==METHODS and
                            (leg=='realized')==(summary['price'] is None),'Common information')
                    if leg!='realized':
                        require(abs(rows['plain']['joint4']-reference[key][leg+'_joint'])<(1.2e-5 if published else 1.e-6),
                                'Published baseline')
                    for method,row in rows.items():
                        rel = row['relative']
                        score_equal(row['joint3'],np.linalg.norm(rel)/np.sqrt(3.))
                        if leg!='realized':
                            score_equal(row['joint4'],np.linalg.norm([summary['price'],*rel])/2.)
                        else:
                            require('joint4' not in row,'No realized price in forecast scores')
                        a,b,l,h = row['linked']
                        require(0<=a<=b and n<b<=2*n and l<=h and 0<=row['wins']<=n,
                                'Calendar deletions')
                    score_equal(rows['all']['relative'],[rows[g]['relative'][i] for i,g in
                                                  enumerate(('quantity','stock','basis'))])
                    score_equal(rows['static']['relative'][0],rows['plan']['relative'][0])
                    score_equal(rows['plain']['relative'][1:],1.)
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT),
            'Private tables')
    result,table = run(a.study,a.version,a.archive)
    validate(result)
    finish(private_directory(a.dest),result,{'updated.csv':table})
    if a.public:
        write_json(OUT,validate(public(result)))
