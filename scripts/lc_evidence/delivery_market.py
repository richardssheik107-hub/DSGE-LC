"""#484. Raw equilibrium changes vs pre-announced plan and market updates."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import numpy as np

from . import delivery_book_report as rep
from .record import (ROOT, VERIFY, read, require, rows, mapped, months, fingerprints, check_hashes,
                     private_directory, write_json, finish, digest)

b,e,dc = rep.b,rep.t0,rep.b.level.c
DOC = ROOT/'references/lc_evidence_delivery_market_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*rep.FILES,DOC,Path(__file__).resolve()]))
TARGETS = ('spot','output','stock','basis')
EPS = 1.e-11
CYCLE = months('2024-07','2026-11')
PRIOR = {j:i for i,j in zip(CYCLE,CYCLE[1:])}
WINDOWS = dict(all=b.DATES,through_sep25=b.DATES[:13],after_sep25=b.DATES[13:],
               common_lag=[d for d in b.DATES if d!='2026-03'],delayed=['2026-03'],
               extension=e.DATES)
METHOD = ['direct','raw','prior','kernel']
QUANTITIES = ('primary','steel')
same = rep.close


def registration():
    require({k:len(v) for k,v in WINDOWS.items()}==P['windows'] and
            WINDOWS['through_sep25'][-1]=='2025-09','Window drift')


def panel(study,v):
    registration()
    dates,mask,data,quotes,_ = dc.load(study,v)
    keep,signals,width = quotes['close']
    require(list(dates)==b.DATES and keep.all(),'Same-contract pre-announcement')
    y = data['spot_close']
    levels = mapped([i for i in b.level.sources(study,v)[0] if i['survey']=='steel'],'month')
    plans = mapped(rows(study/'实据校核_20261225'/('排产'+v)/'issues.csv',
                  read(b.level.PIN['live_plan'])['local_sha256']['issues.csv']),'target')
    m = mapped(rows(study/'真实校准_20261225'/('市场'+v)/'monthly.csv',
                  read(b.level.PIN['emp_market'])['local_sha256']['monthly.csv']),'month')
    result = {}
    for j,d in enumerate(dates.tolist()):
        key,lev,z = plans[d],levels[d],y[j]
        stock,q = lev['inventory'],lev['output']
        g,steel = [np.log(float(key[k])/float(key['prior'])) for k in ['planned','reported']]
        same(z[[1,4]], [g,np.log(stock/float(m[PRIOR[d]]['mysteel']))])
        same(z[[3,5,2]], [float(m[d][k]) for k in ('dq','basis','dp')])
        same(z[6:8],z[2:4]-z[:2])
        same(steel-g,np.log(q/float(key['planned'])))
        result[d] = dict(primary=z[3],steel=steel,g=g,prev=z[0],spot=z[2],stock=z[4],
                         basis=z[5],cover=stock/q,signal=signals[j,0],sigma=width[j])
    actual,stock,_ = e.sources(study,v)
    for d in e.DATES:
        p = PRIOR[d]
        a = float(actual[p]['调研产量吨'])
        plan,q = float(actual[p]['下月计划吨']),float(actual[d]['调研产量吨'])
        i = float(stock[d]['数量吨'])
        result[d] = dict(steel=np.log(q/a),g=np.log(plan/a),cover=i/q,
                         stock=np.log(i/float(stock[p]['数量吨'])))
    return result


def features(rows):
    """Each parent is represented once for each conditional production outcome."""
    n = len(rows)//8
    require(n in (1,8) and [(int(i['parent']),int(i['branch'])) for i in rows]
            ==list(product(range(n),range(8))),'Conditional support')
    def col(key):
        return np.array([float(a[key]) for a in rows]).reshape(n,8)
    def log(x,y):
        return np.log(col(x)/col(y))
    raw = np.stack([log('c_spot','p_spot'),log('c_q','p_q'),
                    log('c_physical','p_physical'),log('c_forward','c_spot')],axis=2)
    change = raw.copy()
    change[:,:,0] = log('c_spot','p_forward')
    change[:,:,1] = log('c_q','p_planned')
    g = log('p_planned','p_q')[:,0]
    basis = log('p_forward','p_spot')[:,0]
    same(raw[:,:,:2]-change[:,:,:2],np.repeat(np.stack([basis,g],1)[:,None,:],8,1))
    cover = col('c_physical')/col('c_q')
    own = (col('c_inv')+col('c_earmarked'))/col('c_q')
    same(cover,own+col('c_client')/col('c_q'))
    return raw,change,g,basis,cover,own,col('c_inv')


def project(rows,obs):
    raw,surprise,g,prior,cover,own,free = features(rows)
    main = 'signal' in obs
    if main:
        price = obs['prev']+obs['signal']
        signal,width = obs['signal'],obs['sigma']
        a,h = dc.sc.m.P['sensitivity'][0]
        logw = -.5*(((g-obs['g'])/a)**2+((prior-obs['prev'])/h)**2)
        p = np.exp(logw-logw.max())
        p /= p.sum()
    else:
        require(len(prior)==1,'No priced tail')
        price,signal,width,p = 0.,0.,1.,np.ones(1)
    base = np.array([price,obs['g'],0.,0.])
    estimates = dict(direct=base,raw=raw.mean(axis=(0,1)))
    extras = dict(low=own.min(),high=cover.max(),free_zero=(free<=b.K['raw']).sum(),
                  n=free.size,raw_cover=cover.mean())
    # Ordinary targets have a single parent. The delayed target expands both innovations.
    multiplicity = 2 if len(g)==1 else 4
    extras.update(full_n=free.size*multiplicity,full_zero=extras['free_zero']*multiplicity)
    for mode in METHOD[2:] if main else METHOD[2:3]:
        out,ess = dc.conditional(surprise,p,signal,width,mode)
        weights = p[:,None]*dc.likelihood(surprise[:,:,0],signal,width,mode)
        weights /= weights.sum()
        same(ess,1./np.square(weights).sum())
        expanded = np.repeat(weights.ravel()/multiplicity,multiplicity)
        same(ess*multiplicity,1./np.square(expanded).sum())
        same(expanded@np.repeat(surprise.reshape(-1,4),multiplicity,axis=0),out)
        extras[mode+'_full_ess'] = ess*multiplicity
        same(out,np.sum(weights[:,:,None]*surprise,axis=(0,1)))
        estimates[mode] = base.copy()
        estimates[mode][1:] += out[1:]
        extras.update({mode+'_coverage':np.sum(weights*cover),mode+'_ess':ess})
    axes = [raw[:,:,i] for i in range(4)]+[surprise[:,:,1]]
    extrema = {k:np.array([f(a) for a in axes]) for k,f in [('lo',np.min),('hi',np.max)]}
    return estimates,extras,extrema


def line(d,scope,obs,rows):
    main = d in b.DATES
    require(main or (d in e.DATES and scope=='steel'),'Market availability')
    pred,x,bounds = project(rows,obs)
    k = [0,1,2,3] if main else [1,2]
    obs4 = np.array([obs.get('spot',0.),obs[scope],obs['stock'],obs.get('basis',0.)])
    y = np.append(obs4,obs[scope]-obs['g'])
    support = np.array([i for i in k]+[4])
    delta = np.maximum(0.,np.maximum(bounds['lo']-y,y-bounds['hi']))
    return dict(target=obs4[k],pred={a:v[k] for a,v in pred.items()},stock=obs['cover'],
                outside=delta[support]>EPS,gap=delta[support],**x)


def details(key,d,r):
    labels = TARGETS if d in b.DATES else TARGETS[1:3]
    for method,p in r['pred'].items():
        for i,label in enumerate(labels):
            yield dict(**key,date=d,method=method,variable=label,target=r['target'][i],forecast=p[i],
                       raw_support_gap=r['gap'][i],plan_gap=r['gap'][-1],cover=r['stock'],
                       lower=r['low'],upper=r['high'],raw=r['raw_cover'],prior=r['prior_coverage'],
                       kernel=r.get('kernel_coverage'),ess=r.get(method+'_ess'),zero=int(r['free_zero']),
                       n=r['n'],expanded_n=r['full_n'],expanded_zero=int(r['full_zero']),
                       expanded_ess=r.get(method+'_full_ess'))


def score(signal,dates,keys):
    """Same dates and denominators within every comparison. Drop adjacent changes in pairs."""
    if not dates:
        return dict(n=0)
    z = [signal[d] for d in dates]
    total = sum(int(s['n']) for s in z)
    y = np.array([s['target'] for s in z])
    a = np.array([s['pred']['direct'] for s in z])
    den = np.square(y).sum(0)
    require(y.shape==(len(z),len(keys)) and np.isfinite(y).all(),'Observed dimensions')
    result = dict(n=len(dates),trials=total,zero=sum(int(s['free_zero']) for s in z),
                  expanded_trials=sum(int(s['full_n']) for s in z),
                  expanded_zero=sum(int(s['full_zero']) for s in z),
                  monthly_free_zero=round(float(np.mean([s['free_zero']/s['n'] for s in z])),6),
                  outside=np.sum([s['outside'] for s in z],0).tolist(),
                  beyond=sum(bool(s['stock']>s['high']+EPS) for s in z),
                  below=sum(bool(s['stock']<s['low']-EPS) for s in z))
    if min(den)<=EPS or len(dates)<3:
        return result
    masks = np.array([[d!=m and PRIOR[d]!=m for d in dates] for m in
                      sorted(set(dates)|{PRIOR[d] for d in dates})])
    denom = masks@(y*y)
    base = (a-y)**2
    detail = {}
    for k in z[0]['pred']:
        x = np.array([s['pred'][k] for s in z])
        loss = np.square(x-y)
        rms = np.sqrt(loss.sum(0)/den)
        j = float(np.sqrt(np.mean(rms**2)))
        v = dict(joint=round(j,6),relative=[round(float(e1),6) for e1 in rms],
                 wins=np.sum(loss<base-EPS,axis=0).tolist())
        if k in ('prior','kernel'):
            require(len(keys)==2 or np.array_equal(x[:,0],a[:,0]),'Shared price')
            linked = None
            if denom.min()>EPS:
                linked = int(np.sum(np.mean((masks@(loss-base))/denom,1)<-EPS))
            v.update(jackknife=[linked,len(masks)],robust=bool(
                linked==len(masks) and ((loss-base).sum(0)<=EPS).all() and
                np.mean((loss-base).sum(0)/den)<-EPS))
        if k!='direct':
            cover = np.array([s['raw_cover' if k=='raw' else k+'_coverage'] for s in z])
            v['mean_coverage_error'] = round(float(np.mean(cover-[s['stock'] for s in z])),5)
        detail[k] = v
    result['fits'] = detail
    return result


def cases(study,version,home,source,groups,strict):
    archive,ledger = source
    outcomes,diagnostics = {},{}
    allowed = rep.SOURCES[home]
    if strict:
        contract = rep.validate(home)
    for (ix,mode,d) in groups:
        sig,tables = rep.record(ledger,archive,ix,mode,d)
        key = sig['name']
        require(sig['scope']==home,'One archive')
        if strict:
            require({k:v for k,v in sig.items() if k!='sha256_lf'} in contract['cases'],'Certified trees')
        _,dates,branches = tables
        stats = defaultdict(list)
        for row in branches:
            stats[row['date'],int(row['shift'])].append(row)
        for shift in b.P['offsets']:
            usable = {r['date']:r for r in dates if int(r['shift'])==shift and r['status']=='accepted'}
            require(set(usable)=={dt for dt,h in stats if h==shift} and
                    set(usable)<=set(allowed.DATES),'Same outcomes')
            group = key+'_'+str(shift)
            outcomes[group] = {dt:stats[dt,shift] for dt in usable}
            diagnostics[group] = dict(index=sig['index'],n=len(usable),
                 release=sum(float(r['root_total'])<float(r['opening'])-EPS for r in usable.values()),
                 zero=sum(float(r['root_free'])<=b.K['raw'] for r in usable.values()),
                 branches=sig['local_sha256']['branches.csv'])
    return outcomes,diagnostics


def compare(home,tables,mat,month_table):
    windows = ['extension'] if home=='tail' else list(WINDOWS)[:-1]
    scopes = ['steel'] if home=='tail' else QUANTITIES
    keys = TARGETS[1:3] if home=='tail' else TARGETS
    common = set.intersection(*(set(d) for d in tables.values()))
    cases = {}
    for group,table in tables.items():
        case = {}
        for scope in scopes:
            panel = {}
            for d,bucket in table.items():
                panel[d] = line(d,scope,mat[d],bucket)
                month_table.extend(details(dict(section=home,design=group,output=scope),d,panel[d]))
            for window in windows:
                dates = [d for d in WINDOWS[window] if d in panel]
                available = score(panel,dates,keys)
                paired = [d for d in dates if d in common]
                several = score(panel,paired,keys) if len(paired)<len(dates) else None
                case[scope+'_'+window] = dict(available=available,intersection=several)
        cases[group] = case
    return dict(paired=len(common),tests=cases)


def admissible(full,tail):
    winners = []
    for name,h in full['tests'].items():
        if all((entry:=h[scope+'_'+w]['available'])['n']==P['windows'][w] and
                entry.get('fits',{}).get('kernel',{}).get('robust',False)
                for scope in QUANTITIES for w in ('all','through_sep25','after_sep25','common_lag')):
            winners.append(name)
    ext = [name for name,h in tail['tests'].items() if
           (entry:=h['steel_extension']['available'])['n']==5 and
           entry.get('fits',{}).get('prior',{}).get('robust',False)]
    return dict(main=winners,tail=ext,both=sorted(set(winners)&set(ext)))


def validate(r=None):
    registration()
    if r is None:
        r = read(OUT)
    check_hashes(r,[*FILES,b.OUT,e.OUT])
    group = [rep.tag(*k)+'_'+str(s) for k in rep.designs() for s in b.P['offsets']]
    require(r['id']==484 and r['passes']==admissible(r['book'],r['tail']) and
            list(r['local_sha256'])==['monthly.csv'],'Frozen design')
    for section in ('book','tail'):
        certificate = rep.validate(section)
        table = r[section]
        n = len(rep.SOURCES[section].DATES)
        main = section=='book'
        require(list(table['tests'])==group==list(table['roots']) and
                sum(u['n'] for u in table['roots'].values())==certificate['accepted'] and
                0<=table['paired']<=min(v['n'] for v in table['roots'].values()),'No missing groups')
        for tag,views in table['tests'].items():
            root = table['roots'][tag]
            source = next(c for c in certificate['cases'] if tag.rsplit('_',1)[0]==c['name'])
            index = b.P['offsets'].index(int(tag.rsplit('_',1)[1]))
            require(source['index']==root['index'] and root['n']==source['solved_by_offset'][index]
                    and root['branches']==source['local_sha256']['branches.csv'] and
                    0<=root['zero']<=root['n']<=n and 0<=root['release']<=root['n'],'Witness')
            require(len(views)==(10 if main else 1),'Targets')
            for name,comp in views.items():
                w = name.split('_',1)[1]
                a = comp['available']
                require(0<=a['n']<=min(root['n'],len(WINDOWS[w])) and
                       (a['n']==root['n'] or w not in ('all','extension')),'Sample count')
                for row in comp.values():
                    if not row or not row['n']:
                        continue
                    require(row['n']<=a['n'] and (row is a or row['n']<=table['paired']) and
                            2*row['trials']<=row['expanded_trials']<=4*row['trials'] and
                            2*row['zero']<=row['expanded_zero']<=4*row['zero'] and
                            0<=row['monthly_free_zero']<=1. and
                            0<=row['zero']<=row['trials'] and row['below']+row['beyond']<=row['n']
                            and len(row['outside'])==(5 if main else 3) and
                            0<=min(row['outside'])<=max(row['outside'])<=row['n'],'Margins')
                    if row['n']>=5:
                        require(list(row['fits'])==METHOD[:4 if main else 3],'Frozen comparisons')
                    for method,s in row.get('fits',{}).items():
                        same(np.sqrt(np.mean(np.square(s['relative']))),s['joint'],1.1e-6)
                        require(0<=min(s['wins'])<=max(s['wins'])<=row['n'],'Strict wins')
                        if method in ('prior','kernel') and main:
                            require(s['relative'][0]==row['fits']['direct']['relative'][0] and
                                    s['wins'][0]==0,'No spot credit')
    return r


def run(study,base,version,dest,depths,public=False):
    full = depths==b.P['depths']
    require(not public or full,'All registrations required')
    private_directory(dest)
    y = panel(study,version)
    summary = dict(id=P['id'],sha256_lf=fingerprints([*FILES,b.OUT,e.OUT] if full else FILES))
    table = []
    for section,suffix in [('book',''),('tail','后段')]:
        source = base/('交付树'+suffix+'A'),base/('交付复核'+suffix+version)
        data,checks = cases(study,version,section,source,list(rep.designs(depths)),full)
        summary[section] = dict(**compare(section,data,y,table),roots=checks)
    summary['passes'] = admissible(summary['book'],summary['tail'])
    finish(dest,summary,{'monthly.csv':table})
    if full:
        validate(summary)
    if public:
        write_json(OUT,summary)
    print('Cases',len(table),summary['book']['paired'],summary['tail']['paired'],summary['passes'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--version',choices=['A','B'])
    p.add_argument('--dest',type=Path)
    p.add_argument('--depths',type=int,nargs='+',default=b.P['depths'])
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    if a.study:
        run(**vars(a))
    else:
        require(not a.public,'Provide authorized inputs')
        print(validate()['passes'])
