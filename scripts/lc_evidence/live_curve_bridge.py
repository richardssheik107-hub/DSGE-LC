"""#454. Fixed-expiry calendar spreads before each notice and the later log basis."""
import argparse
from math import isfinite,log,sqrt
from pathlib import Path

import numpy as np

from . import live_prequote as pre
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_curve_bridge_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = [*pre.FILES,pre.OUT,DOC,Path(__file__).resolve()]
KEYS = P['benchmarks']
WINDOWS = P['windows']
APPROX = .004
same = pre.close


def before(moment):
    """Only the two deliveries observed on D0 and B enter the spread."""
    def spread(suffix):
        front,later = [moment[k+'_'+suffix] for k in ('same','next')]
        require(front['day']==later['day']==moment[suffix] and front['code']!=later['code'],
                'Simultaneous calendar quote')
        if front['missing'] or later['missing']:
            return None
        return log(later['price']/front['price'])
    prior,current = spread('d0'),spread('b')
    if current is not None and prior is not None:
        same(current-prior,moment['next']-moment['same'])
    ok = moment['same_ok'] and moment['next_ok']
    require(not ok or (current is not None and prior is not None),'Valid inputs')
    return dict(month=moment['month'],quote=moment['quote'],d0=moment['d0'],b=moment['b'],d=moment['d'],
              forecast=moment['forecast'],front=moment['same_d0']['code'],later=moment['next_d0']['code'],
              spread_d0=prior,spread_b=current,ok=ok,low=moment['same_low'] or moment['next_low'])


def spreads(study,version='A',quote='close'):
    """Month -> signed log H/F at D0 and B, common eligibility and low-volume flag.

    F expires in the target month and H one month later. Use only rows with ok.
    D is a calendar label here, and no delivery-day or later price enters.
    """
    return {t:before(r) for t,r in pre.shifts(study,version,quote).items()}


def delivery(moment,tape,raw):
    """D eligibility for the delivery bridge cannot alter the earlier B sample."""
    data = {}
    day,quote = moment['d'],moment['quote']
    for j,name in enumerate(('same','next')):
        code = moment[name+'_b']['code']
        require(code==tape['code'+str(j)] and day==tape['day'],'Unchanged contract')
        bar = pre.bar(code,day,raw[code].get(day),quote)
        for key,field in [('raw_price',quote),('vol','vol'),('interest','interest')]:
            value = tape[field+str(j)]
            if value:
                same(bar[key],float(value))
            else:
                require(bar[key] is None,'No expiry replacement')
        if quote=='settle' and not bar['missing']:
            require(int(tape['in_range'+str(j)])==int(bar['in_range']),'Settlement field')
        data[name] = bar
    require(data['next']['active'] and data['next']['in_range'],'Positive traded deferred quote')
    return data


def observed(info,moment,terminal,p0,p1,spot,r):
    """Prices at D are for ex post scoring. F_D is needed by only one identity."""
    front,later = terminal['same'],terminal['next']
    old = float(p0[spot])
    new = float(p1[spot])
    contract = later['price']
    target = log(contract/new)
    prior = log(moment['same_d0']['price']/old)
    same(target,float(r['basis']))
    same(prior,float(r['prior_basis']))
    require(info['ok']==(r['same_ok']==r['next_ok']=='True')
            and info['low']==('True' in (r['same_low'],r['next_low']))
            and (info['d0'],info['b'],info['d'])==(r['d0'],r['b_day'],r['d']),
            'Identical #449 support and calendar')
    data = dict(**info,spot=spot,primary=r['primary']=='True',clean=r['clean']=='True',
                zero=0.,previous=prior,target=target,p=float(r['p']),q=float(r['q']),
                u=float(r['u']),plan=float(r['plan']),p_error=None,q_error=float(r['q'])-float(r['plan']),
                printed=not front['missing'],d_range=front['in_range'],d_volume=(front['vol'] or 0)>0,
                d_oi=(front['interest'] or 0)>0,d_thin=front['thin'],
                d_active=front['active'],d_ok=front['active'] and front['in_range'],
                d_front=front['price'],d_later=contract,d_vol=front['vol'],d_interest=front['interest'],
                d_low=front['low'],d_high=front['high'],deferred=None,spot_gap=None,
                slope_d=None,change=None,expiry=None)
    if info['spread_b'] is None:
        return data
    B,H = (moment[k+'_b']['price'] for k in ['same','next'])
    deferred,spot_gap = log(contract/H),log(B/new)
    same(info['spread_b']+deferred+spot_gap,target)
    if r['same_remainder']:
        data['p_error'] = float(r['same_remainder'])
        same(spot_gap,-data['p_error']-log(float(p1['cpi'])/float(p0['cpi'])))
    data.update(deferred=deferred,spot_gap=spot_gap)
    if data['printed']:
        slope,exp = log(contract/front['price']),log(front['price']/new)
        delta = slope-info['spread_b']
        same(slope+exp,target)
        same(delta+exp,deferred+spot_gap)
        data.update(slope_d=slope,change=delta,expiry=exp)
    return data


def inputs(study,version,archive):
    ref = pre.validate(read(pre.OUT))
    require(ref==dict(read(archive/'audit.json'),replicas=['A','B']) and
            all(digest(archive/k)==h for k,h in ref['local_sha256'].items()),'Exact #449 witness')
    earlier = rows(archive/'replay.csv')
    old = {(r['quote'],r['spot'],r['month']):r for r in earlier}
    require(len(old)==len(earlier)==88,'Complete early dates')
    data = pre.inputs(study,version)
    _,px,_,daily = data
    panel = []
    for quote in P['quotes']:
        original,_ = pre.extract(data,quote)
        for t,moment in original.items():
            prev = pre.plan.old.src.shift(t,-1)
            status = before(moment)
            terminal = delivery(moment,px[t],daily)
            for spot in P['spots']:
                panel.append(observed(status,moment,terminal,px[prev],px[t],spot,old[quote,spot,t]))
    return panel,ref


def values(data,*keys):
    m = np.array([[r[k] for r in data] for k in keys],dtype=float)
    require(np.isfinite(m).all() and m.shape==(len(keys),len(data)),'Complete data')
    return m


def score(group):
    require(len(group)>=3 and all(r['ok'] for r in group),'Common B eligibility')
    b,p,q,u,r,s = values(group,'target','p','q','u','p_error','q_error')
    require(min(v@v for v in (b,p,q,u))>0.,'Nondegenerate RMS scales')
    outstanding = (r@r)/(p@p)+(s@s)/(q@q)+1.
    estimates = {}
    for k,h in zip(KEYS,values(group,*KEYS),strict=True):
        err = b-h
        squared = float((err@err)/(b@b))
        pred = float((h@h)/(b@b))
        twice = float(-2.*(b@h)/(b@b))
        same(1.+pred+twice,squared)
        estimates[k] = dict(relative=sqrt(squared),joint=.5*sqrt(outstanding+squared),
                            fit_square=pred,cross=twice)
    return estimates


def components(group,form):
    require(form in ('observable','printed','strict') and len(group)>=3 and
            all(r['ok'] and (form=='observable' or r['printed']) and
                (form!='strict' or r['d_ok']) for r in group),'Valid decomposition')
    keys = ('deferred','spot_gap') if form=='observable' else ('change','expiry')
    b,h,j,k = values(group,'target','spread_b',*keys)
    np.testing.assert_allclose(b,h+j+k,rtol=0.,atol=1.e-11)
    d = b@b
    c = b-b.mean()
    require(min(d,c@c,j.std(),k.std())>0.,'Positive decomposition norms')
    result = dict(n=len(b),first=float((j@j)/d),second=float((k@k)/d),
                twice=float(2.*(j@k)/d),error=float((b-h)@(b-h)/d),
                corr=float(np.corrcoef(j,k)[0,1]))
    for i,t in enumerate([h,j,k]):
        result['share'+str(i)] = float((t@b)/d)
        result['cov'+str(i)] = float(((t-t.mean())@c)/(c@c))
    for field in ('share','cov'):
        same(sum(result[field+str(i)] for i in range(3)),1.)
    same(result['first']+result['second']+result['twice'],result['error'])
    return result


def counts(items):
    return dict(n=len(items),**{k:sum(r[k] for r in items) for k in
            ('printed','d_range','d_volume','d_oi','d_thin','d_active','d_ok','low')})


def rounded(data):
    return {k:(round(v,3) if type(v)==float else v) for k,v in data.items()}


def run(study,version,archive):
    panel,ref = inputs(study,version,archive)
    quality,results,local,parts = {},{},[],[]
    for quote in P['quotes']:
        for spot in P['spots']:
            key = spot+'_'+quote
            all_rows = [r for r in panel if r['spot']==spot and r['quote']==quote]
            common = [r for r in all_rows if r['ok']]
            safe = pre.publishable(common)
            quality[quote] = dict(full=counts(all_rows),eligible=counts(common))
            results[key] = dict(scores={},decomposition={})
            for window in WINDOWS:
                v = pre.select(common,window)
                old = ref['cases'][quote][spot][window]
                require(len(v)==old['n'] and len(v)>=9 and safe,'Fixed B sample')
                for label,group in [('common',v),('nonthin',[r for r in v if not r['low']])]:
                    estimates = score(group)
                    local.extend(dict(quote=quote,spot=spot,window=window,sample=label,method=k,**z)
                                 for k,z in estimates.items())
                    if label=='nonthin':
                        continue
                    require(abs(estimates['zero']['joint']-old['same_joint'])<=5.01e-7,'#449 anchor')
                    results[key]['scores'][window] = dict(n=len(v),**{k:rounded(z) for k,z in estimates.items()})
                    for form,field in [('observable',None),('printed','printed'),('strict','d_ok')]:
                        sample = v if field is None else [r for r in v if r[field]]
                        if len(sample)<3:
                            continue
                        z = components(sample,form)
                        parts.append(dict(quote=quote,spot=spot,window=window,method=form,**z))
                        if field:
                            alt = components(sample,'observable')
                            same(z['error'],alt['error'])
                            same(z['share0'],alt['share0'])
                            same(z['cov0'],alt['cov0'])
                        else:
                            same(z['error'],estimates['spread_b']['relative']**2)
                        if window=='early' and (not field or len(sample)>=12 and len(v)-len(sample)>=3):
                            results[key]['decomposition'][form] = rounded(z)
    return dict(sha256_lf=fingerprints(FILES),quality=quality,cases=results),{
         'bridges.csv':panel,'scores.csv':local,'components.csv':parts}


def validate(report):
    check_hashes(report,FILES)
    original = pre.validate(read(pre.OUT))
    require(P['threshold']==pre.P['low_volume'] and set(report['local_sha256'])==
        {'bridges.csv','scores.csv','components.csv'} and list(report['quality'])==P['quotes']
        and list(report['cases'])==[s+'_'+q for q in P['quotes'] for s in P['spots']],'Evidence')
    for key,body in report['cases'].items():
        spot,quote = key.split('_')
        qual = report['quality'][quote]
        for counts0 in qual.values():
            require(0<=counts0['d_ok']<=min(counts0['d_active'],counts0['d_range']) and
                    counts0['d_active']<=min(counts0['d_oi'],counts0['d_volume']) and
                    all(0<=v<=counts0['n'] for v in counts0.values()),'Delivery coverage')
        require(list(body['scores'])==WINDOWS and qual['full']['n']==22 and
                qual['eligible']['n']==body['scores']['early']['n'],'Pre-publication samples')
        for window,table in body['scores'].items():
            old = original['cases'][quote][spot][window]
            require(old['n']==table['n']>=9 and set(table)==set(KEYS)|{'n'}
                    and table['zero']['relative']==1. and abs(table['zero']['joint']-old['same_joint'])<.001,
                    'Benchmark eligibility')
            for k in KEYS:
                z = table[k]
                require(min(z['fit_square'],z['relative'],z['joint'])>=0 and
                        abs(z['relative']**2-1.-z['fit_square']-z['cross'])<=APPROX
                        and abs((z['joint']**2-table['zero']['joint']**2)-
                                (z['relative']**2-1.)/4.)<=APPROX,'Rounded score')
        require('observable' in body['decomposition'],'Complete bridge')
        for name,r in body['decomposition'].items():
            count = qual['eligible']
            if name=='observable':
                require(r['n']==count['n'] and abs(r['error']-
                        body['scores']['early']['spread_b']['relative']**2)<=APPROX,'Full comparison')
            else:
                require(r['n']==count[dict(printed='printed',strict='d_ok')[name]] and
                       count['n']-r['n']>=3 and r['n']>=12,'No narrow decompositions')
            require(abs(r['error']-r['first']-r['second']-r['twice'])<APPROX and
                    min(r['first'],r['second'],r['error'])>=0. and abs(r['corr'])<=1. and
                    all(abs(sum(r[g+str(i)] for i in range(3))-1.)<APPROX for g in ('cov','share')),
                    'Squared-error cross terms and covariance')
    return report


def execute(study,version,dest,archive=None,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and (not publish or version=='B' and match),
            'Independent B replica before release')
    if archive is None:
        archive = study/'实据校核_20261225'/('公告前更新'+version)
    result,tables = run(study,version,archive)
    record = validate(finish(private_directory(dest),result,tables))
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==record and
                all(digest(match/f)==h for f,h in record['local_sha256'].items()),'Identical archive')
    if publish:
        write_json(OUT,dict(record,replicas=['A','B']))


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
