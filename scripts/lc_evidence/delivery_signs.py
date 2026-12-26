"""#510. Disentangle the sign, within-date covariation and realized calendar mix.

Private post-processing on complete signed policies. Changes always use the
actual parent on that path; there is no data-dependent reweighting.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import (delivery_closure_verify as cv, delivery_sign_channels as channels,
               delivery_source_deletion as deletion)
from .record import (ROOT, check_hashes, finish, fingerprints, private_directory,
                     read, require)

news,market,r = deletion.news,deletion.market,cv.r
BOOK = ROOT/'references/lc_evidence_delivery_signs_20261226.json'
DEAD = 1.e-10
WINDOWS = ('all','common_lag','through_sep25','after_sep25')
SPLIT = ('parent','child','minus_parent_price','minus_parent_output')
SIGNS = ('demand','materials','construction')
Q = ('primary','steel')
FILES = [*deletion.FILES,*cv.FILES,Path(channels.__file__).resolve(),
         Path(deletion.__file__).resolve(),cv.a.OUT,BOOK,Path(__file__).resolve()]


def check_order():
    """Test signed coefficient order independently of the squared coefficients."""
    sig = np.array(list(product((-1.,1.),repeat=3)))
    y = np.tile(sig@np.array([1.,2.,4.]),8).reshape(-1,1)
    z = channels.decompose(y)
    for u in (1,2,4):
        k, = np.where((z['masks']==[0,u]).all(axis=1))[0]
        cv.rr.close(z['coefficients'][k,0],float(u),1.e-12)


def moments(y):
    require(y.ndim==2 and y.shape[1]>=2 and len(y)>0 and np.isfinite(y).all(),
            'At least one finite observation')
    centered = y-y.mean(0)
    return centered.T@centered/len(y)


def direction(y):
    """Joint dead band is applied to each variable, not its product."""
    p,q = y[:,0],y[:,1]
    same = (p>DEAD)&(q>DEAD)|(p<-DEAD)&(q<-DEAD)
    opposite = (p>DEAD)&(q<-DEAD)|(p<-DEAD)&(q>DEAD)
    return np.array([same.mean(),opposite.mean(),(~(same|opposite)).mean()])


def changes(y,levels):
    """Positive parent and child prices and quantities already in logs."""
    cv.rr.close(y[:,:2],levels[:,2:]-levels[:,:2],1.e-12)
    z = channels.decompose(y)
    g = moments(levels)
    terms = np.array([g[0,1],g[2,3],-g[0,3],-g[2,1]])
    cv.rr.close(terms.sum(),z['covariance'][0,1],1.e-12)
    cv.rr.close(z['covariance'],moments(y),1.e-12)
    simple = {f'{period}_{SIGNS[j-1]}':float(values[0,1])
              for (period,j),values in z['single_sign'].items()}
    accounts = dict()
    for section,matrix in z['parts'].items():
        accounts[section] = float(matrix[0,1])
    return dict(mean=z['mean'].tolist(),cov=z['covariance'].tolist(),directions=direction(y).tolist(),
                parts=accounts,terms=terms.tolist(),single=simple,
                by_periods={'_'.join(map(str,k)):float(v[0,1]) for k,v in z['by_periods'].items()},
                other_same_layer=float(sum(u for k,u in accounts.items() if k!='interaction')
                                       -sum(simple.values())))


def month(ledger,date):
    branch = news.inspect(ledger,date,True)
    y = branch.raw.reshape(-1,4)
    levels = np.log(np.array([[float(z[j]) for j in ('p_spot','p_q','c_spot','c_q')]
                              for z in ledger]))
    require(len(y)==(512 if date==news.DELAYED else 64) and np.isfinite(levels).all(),
            'Complete branch accounting')
    z = changes(y,levels)
    # The model has no intermediate quotation clock. Both sides have a two-term split.
    comp = np.column_stack((branch.basis.repeat(8),branch.surprise[:,:,0].ravel(),
                            branch.plan.repeat(8),branch.surprise[:,:,1].ravel()))
    cv.rr.close(comp.reshape(-1,2,2).sum(axis=2),y[:,:2],1.e-12)
    z.update(split_average=comp.mean(0).tolist(),split_cov=moments(comp)[:2,2:].tolist())
    return z


def aggregate(series,actual,dates):
    require(set(dates)<=set(series) and len(dates)==len(set(dates)) and dates,'Distinct observed dates')
    records = [series[d] for d in dates]
    def average(field):
        return np.mean([k[field] for k in records],axis=0)
    means = np.array([k['mean'] for k in records])
    within,between = average('cov'),moments(means)
    total = within+between
    groups = {k:float(np.mean([m['parts'][k] for m in records])) for k in records[0]['parts']}
    levels = average('terms')
    cv.rr.close([sum(groups.values()),sum(levels)],[within[0,1]]*2,1.e-12)
    split = moments(np.array([k['split_average'] for k in records]))[:2,2:]+average('split_cov')
    cv.rr.close(split.sum(),total[0,1],1.e-12)
    by_shock = {}
    for label in ('first','last','middle'):
        by_shock[label] = {}
        for sign in SIGNS:
            terms = []
            for d,rec in zip(dates,records,strict=True):
                if label=='middle' and d!=news.DELAYED:
                    terms.append(0.)
                    continue
                i = {'first':1,'last':2+int(d==news.DELAYED),'middle':2}[label]
                terms.append(rec['single'][f'{i}_{sign}'])
            by_shock[label][sign] = float(np.mean(terms))
    remainder = float(average('other_same_layer'))
    cv.rr.close(sum(sum(z.values()) for z in by_shock.values())+remainder+groups['interaction'],
                within[0,1],1.e-12)
    model = dict(total=total.tolist(),within=within.tolist(),between=between.tolist(),
                 average_direction=direction(means).tolist(),branch_direction=average('directions').tolist(),
                 parts=groups,terms=dict(zip(SPLIT,levels.tolist(),strict=True)),
                 single=by_shock,other_same_layer=remainder,split=split.tolist())
    markets = {}
    for q in Q:
        y = np.array([[actual[d][j] for j in ('spot',q,'stock','basis')] for d in dates])
        prev = np.array([actual[d]['prev'] for d in dates])
        g = np.array([actual[d]['g'] for d in dates])
        cov = moments(y)
        four = moments(np.column_stack((prev,y[:,0]-prev,g,y[:,1]-g)))[:2,2:]
        cv.rr.close(four.sum(),cov[0,1],1.e-12)
        markets[q] = dict(cov=cov.tolist(),direction=direction(y).tolist(),split=four.tolist())
    return dict(n=len(dates),market=markets,model=model)


def erase(series,actual,dates,rule):
    """Remove all observations sharing any input month with a given target."""
    dependencies = {u:deletion.dependencies(u,rule) for u in dates}
    runs = {}
    for d in dates:
        others = [u for u in dates if dependencies[u].isdisjoint(dependencies[d])]
        require(d not in others,'Omit anchor observation')
        if len(others)<2:
            runs[d] = dict(included=others)
            continue
        z = aggregate(series,actual,others)
        runs[d] = dict(included=others,total=z['model']['total'][0][1],
                       within=z['model']['within'][0][1],between=z['model']['between'][0][1],
                       **{q:z['market'][q]['cov'][0][1] for q in Q})
    return runs


def analysis(series,actual):
    require(set(series)<=set(market.WINDOWS['all']),'No out of window dates')
    result = {}
    for k in WINDOWS:
        dates = [d for d in market.WINDOWS[k] if d in series]
        if len(dates)<2:
            result[k] = dict(n=len(dates),status='insufficient')
            continue
        z = aggregate(series,actual,dates)
        z['stability'] = {r:erase(series,actual,dates,r) for r in ('adjacent','span')}
        result[k] = z
    return result


def inputs(source):
    return [*FILES,*([cv.c.OUT] if source==495 else [])]


def run(study,base,dest,family,version):
    require(not dest.resolve().is_relative_to(ROOT) and version in ('A','B') and family in (489,495),
            'Private destination and registered family')
    check_order()
    require(read(BOOK)['id']==510,'Registered test')
    paths = inputs(family)
    receipt = fingerprints(paths)
    actual = market.panel(study,version)
    stamp = r.validate()
    cases = {}
    for ix,mode in r.keys():
        good,bad = (r.observations(base,version,ix,mode,stamp) if family==489
                    else cv.observations(base,version,ix,mode))
        series = {d:month(good[d],d) for d in market.WINDOWS['all'] if d in good}
        missing = {d:bad[d] for d in market.WINDOWS['all'] if d in bad}
        require(len(series)+len(missing)==22 and not set(series)&set(missing),'All dates reported')
        cases[f'i{ix}_{mode}'] = dict(series=series,missing=missing,windows=analysis(series,actual))
    require(fingerprints(paths)==receipt,'Signed policy files changed')
    return finish(private_directory(dest/version),dict(id=510,sha256_lf=receipt,family=family,
                  version=version,cases=cases),{})


def validated(dest,family):
    a,b = [read(dest/v/'audit.json') for v in ('A','B')]
    require(a.pop('version')=='A' and b.pop('version')=='B' and a==b and
            a['id']==510 and a['family']==family and
            set(a['cases'])=={f'i{i}_{m}' for i,m in r.keys()},'Signed branches disagree')
    check_hashes(a,inputs(family))
    return a


def compare(study,old,new,dest):
    require(not dest.resolve().is_relative_to(ROOT),'Keep paired checks outside Git')
    both = [validated(p,k) for p,k in ((old,489),(new,495))]
    actual = market.panel(study,'A')
    result = {}
    for name in both[0]['cases']:
        series = [s['cases'][name]['series'] for s in both]
        dates = sorted(set(series[0])&set(series[1]))
        matched = [analysis({d:src[d] for d in dates},actual) for src in series]
        for k in WINDOWS:
            if matched[0][k]['n']>=2:
                require(matched[0][k]['market']==matched[1][k]['market'],'Unchanged observations')
        result[name] = dict(dates=dates,open=matched[0],closed=matched[1])
    return finish(private_directory(dest),dict(id=510,sha256_lf=fingerprints(inputs(495)),pairs=result),{})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('study','base','dest','old','new'):
        cli.add_argument('--'+key,type=Path,required=(key=='dest'))
    cli.add_argument('--family',type=int,choices=(489,495))
    cli.add_argument('--version',choices=('A','B'))
    args = cli.parse_args()
    if args.old and args.new:
        require(args.study and not args.family and not args.version,'Reconcile matched dates')
        z = compare(args.study,args.old,args.new,args.dest)
        print('Paired calendar',[len(w['dates']) for w in z['pairs'].values()])
    else:
        require(args.family and not args.old and not args.new,'Separate signed families')
        if args.version:
            require(args.study and args.base,'Read signed price and shock ledgers')
            run(args.study,args.base,args.dest,args.family,args.version)
        else:
            z = validated(args.dest,args.family)
            print('Matched editions',[len(w['series']) for w in z['cases'].values()])
