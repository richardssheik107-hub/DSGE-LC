"""#410. Root pricing on full physical branches of approved #409 solutions. No solver."""
import argparse
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from . import live_ore_report as audit, live_rent_data as dates
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, mapped,
                     private_directory, read, require, rows, write_json)

DOC = ROOT/'references/lc_evidence_live_ore_pricing_20261225.json'
P, OUT = read(DOC), VERIFY/DOC.name
T, OWNERS = P['tolerances'], P['owners']
src = audit.model
FILES = list(dict.fromkeys([*audit.FILES, *dates.FILES, DOC, Path(__file__).resolve()]))
CASES = list(product(range(4), range(3)))
MARKS = list(product(P['sources'],P['quotes']))


def peak(a):
    return float(np.max(np.abs(a)))


def clock(study,version):
    panel = src.baseline.news.replay.data.panel(study)
    inputs = mapped(src.series.source(study,version,'emp_inputs','inputs.csv'),'month')
    announcements = mapped(src.series.source(study,version,'live_plan','issues.csv'),'target')
    dates.match(dates.audit('rates'),dates.NBS)
    releases = {r['month']:r['release_date'] for r in rows(dates.NBS)
                if r['series']=='CPI' and r['measure']=='mom'}
    out = []
    for j,t in enumerate(src.TIMES,3):
        r,prev = panel[j],panel[j-1]['month']
        day, timestamp = r['day'], announcements[t]['forecast']
        require(r['month']==t and r['rank']==10 and r['code1']==panel[j-1]['code2'] and
                r['in_range1'] and abs(float(inputs[t]['cpi'])-r['cpi'])<=T['identity'], 'Quote and price index')
        z = dict(month=t, day=day, contract=r['code1'], forecast=timestamp,
                 early=int(timestamp[:10]<day), same=int(timestamp[:10]==day),
                 before=int(timestamp[:7]<t))
        for name,key in (('current',t),('lag',prev)):
            labels = [inputs[key]['cost_'+s+'_last_date'] for s in ('spodumene','lepidolite')]
            require(min(labels)==max(labels) and labels[0][:7]==key,'Same cost date')
            z[name+'_last'], z[name+'_cpi'] = labels[0],releases[key]
            for k in ('last','cpi'):
                gap = date.fromisoformat(z[name+'_'+k])-date.fromisoformat(day)
                z[name+'_'+k+'_days'] = gap.days
            z[name+'_earlier'] = int(max(labels[0], releases[key])<day)
        for spot, quote in MARKS:
            z[spot+'_'+quote] = r[quote]/r[spot]-1.
        out.append(z)
    require(len(out)==14,'Quote window')
    report = {k:sum(r[k] for r in out) for k in ('early','same','before','current_earlier','lag_earlier')}
    for k in ('current_last_days','lag_last_days','current_cpi_days','lag_cpi_days'):
        gaps = [r[k] for r in out]
        report[k] = [min(gaps),max(gaps)]
    return out,report


def prices(spot, future, bond, h, next_price, discount, size=None):
    """P is the current numeraire for price differences, not for the SDF."""
    h, next_price, discount = map(np.asarray, (h,next_price,discount))
    require(h.shape==(3,) and next_price.shape==(16,) and discount.shape==(16,3)
            and min(spot,future,bond,next_price.min(),discount.min())>0.
            and all(np.isfinite(w).all() for w in (next_price,discount,h)),
            'Positive 16-outcome pricing kernel')
    b = discount.mean(0)
    expected = next_price.mean()
    value = (next_price@discount)/discount.sum(0)
    cov = (discount-b).T@(next_price-expected)/16.
    diff = value-future
    prem, basis, growth = (expected-future)/spot,(future-spot)/spot,(expected-spot)/spot
    covariance, wedge = -cov/(spot*b),diff/spot
    err = dict(identity=abs(growth-prem-basis), decomposition=peak(prem-covariance-wedge),
               discount=peak(b-bond), clearing=abs(h.sum()),
               transfer=peak(np.outer(next_price-future,h).sum(1)),
               fair=peak(value-(expected+cov/b)))
    if size is None:
        err['unrestricted'] = peak(diff)
        hit = np.zeros(3,dtype=int)
    else:
        require(size>0 and np.isfinite(size),'Valid position size')
        # Both one-sided deviations from the chosen position must have nonpositive gains.
        err['regret'] = float(max(0., np.max((size-h)*diff), np.max((-size-h)*diff)))
        err['excess'] = float(max(0., np.max(abs(h)-size)))
        err['projection'] = peak(h-np.minimum(size, np.maximum(-size, h+diff)))
        hit = np.where(abs(h)>=size-T['boundary_label'],np.sign(h),0).astype(int)
    for k,v in err.items():
        tol = (T['identity'] if k in ('identity','decomposition','fair') else
               T['settlement'] if k in ('transfer','clearing') else T['equations'])
        require(np.isfinite(v) and v<=tol,'Price audit failed: '+k)
    values = dict(spot=spot, future=future, bond=bond, expected=expected,
                  growth=growth, basis=basis, premium=prem)
    for i,owner in enumerate(OWNERS):
        values.update({owner+'_'+k:v[i] for k,v in dict(position=h,sdf=b,valuation=value,cov=cov,
                      risk=covariance,wedge=wedge,active=hit).items()})
    return values,err


def replay(t,x,v,saved,child):
    """Restore the missing collateral sign using the submitted economic law of motion."""
    m = t.m
    require(x.shape==(1,29) and v.shape==(1,t.nu) and saved.shape==(8,29)
            and child.shape==(8,t.nu) and not saved[:,27:].any(),'Branch shapes and transitory input')
    require(np.array_equal(m.eps,np.array(list(product((-1.,1.),repeat=4)))) and
            np.array_equal(m.prob,np.full(16,1./16)),'Physical probabilities')
    z = t.allocation(x,v)
    full = m.successors(x[:,:27],z)[0]
    twins = np.repeat(saved[:,:27],2,axis=0)
    twins[::2,3] -= 2.*m.p.shock_scales[3]
    require(peak(full-twins)<=T['identity'],'Restore both collateral states')
    nxt = t.original.allocation(full,np.repeat(child,2,axis=0))
    c0, c1 = z['consumption'][0,1:],nxt['consumption'][:,1:]
    require(min(c0.min(),c1.min())>0.,'Positive consumption')
    sdf = m.p.beta*(c0/c1)**np.asarray(m.p.gamma[1:])
    h, future = z['h'][0],z['forward'][0]
    p = nxt['spot']
    vol = t.volume if t.mode=='near' else None
    values,err = prices(z['spot'][0],future,z['bond_price'][0],h,p,sdf,vol)
    inherited = np.c_[full[:,14:16],-full[:,14:16].sum(1)]
    payment = inherited*(p-full[:,16])[:,None]
    err['position'] = max(peak(h[:2]-v[0,m.npositive:m.npositive+2]),peak(inherited-h))
    err['inheritance'] = max(peak(full[:,16]-future),peak(payment-np.outer(p-future,h)))
    err['twins'] = max(peak(p[::2]-p[1::2]),peak(sdf[::2]-sdf[1::2]))
    err['carried'] = peak(full-twins)
    require(max(err[k] for k in ('position','inheritance','twins','carried'))<=T['identity'],
            'Contracts, inheritance or collateral twins')
    require(peak(payment.sum(1))<=T['settlement'],'Successor cash settlement')
    room = [b['bond_price']*b['next_bonds'][:,3]-b['spot']*abs(b['h'][:,2])*b['collateral']
            for b in (z,nxt)]
    values['room'] = min(c.min() for c in room)
    require(values['room']>0., 'Nonbinding collateral')
    data = [dict(branch=i, price=p[i], **{owner+'_'+k:value[i,j] for j,owner in enumerate(OWNERS)
                     for k,value in (('sdf',sdf),('pay',payment))}) for i in range(16)]
    return values,err,data


def scenario(study,version,index):
    depth,mode,term = src.P['cases'][index]
    original,_ = src.baseline.op.build(study,version,mode,term,depth)
    return src.Event(original)


def read_root(t,folder,index,j,signal,name,attempt,logbasis,sources):
    require(attempt['accepted'] and attempt['step'] in (0,4) and not attempt['bad']
            and not attempt['violations'],'Only complete admissible roots')
    f = folder/f"c{index}"/name/f"m{j:02}"/f"s{attempt['step']}"
    require(digest(f/'audit.json')==attempt['archive'] and
            digest(f/'solution.npz')==attempt['solution'],'Root archive mismatch')
    r = read(f/'audit.json')
    require(r['sha256_lf']==sources,'Economic equations changed')
    require((r['index'],r['date'],r['design'],r['alpha'],r['base'],r['policy'],r['artifact'])==
            (index,j,name,1.,t.origin,t.artifact,attempt['solution']) and r['numeric'],'Root identity')
    with np.load(f/'solution.npz',allow_pickle=False) as file:
        x,v,nxt,u = [file[k] for k in ('x0','v0','x1','v1')]
    require(peak(x[0]-src.initial(t,name,signal,1.))<=T['identity'],'Initial observation')
    values,err,branches = replay(t,x,v,nxt,u)
    require(abs(np.log1p(values['basis'])-float(logbasis))<=T['identity'],'Log basis #409')
    return values,err,branches



def stats(a):
    return dict(mean=float(a.mean()),low=float(a.min()),high=float(a.max()),positive=int((a>0).sum()))


def summarize(results):
    def field(key):
        return np.array([z[key] for z in results])
    owners = {}
    for u in OWNERS:
        marker = field(u+'_active')
        owners[u] = dict(long=int((marker==1).sum()),short=int((marker==-1).sum()),
                        valuation_gap=stats(field(u+'_wedge')),covariance_component=stats(field(u+'_risk')),
                        discount=stats(field(u+'_sdf')),position=stats(field(u+'_position')))
    return dict(owners=owners,growth=stats(field('growth')),premium=stats(field('premium')),
                basis=stats(field('basis')),min_room=float(min(field('room'))))


def paired(actual,baseline,tilt):
    require(len(actual)>=2 and np.isfinite([actual,baseline,tilt]).all(),'Finite complete comparison')
    a = np.vstack((baseline,tilt))
    loss = (a-actual)**2
    total = float(actual@actual)
    require(total>0.,'Nonzero observed benchmark')
    return dict(n=len(actual),rmse=np.sqrt(np.mean(loss,axis=1)).tolist(),
                relative=np.sqrt(loss.sum(1)/total).tolist(),same=((a*actual)>0.).sum(1).tolist(),
                wins=int((loss[0]-loss[1]>T['win']).sum()),
                improvement=float((loss[0]-loss[1]).sum()/total))


def contrast(clock_rows,results,source):
    a,b = [np.array([r['basis'] for r in table]) for table in results]
    dates = np.array([bool(r['early']) for r in clock_rows])
    marks = {}
    for spot,q in MARKS:
        key = spot+'_'+q
        actual = np.array([row[key] for row in clock_rows])
        marks[key] = dict(all=paired(actual,a,b),
                          earlier=paired(actual[dates],a[dates],b[dates]))
        # Omitting exactly one month makes two precise absolute SSEs
        # unnecessarily disclosive. Retain relative comparisons for both.
        del marks[key]['earlier']['rmse']
    reference = np.array([row['spot_close1'] for row in clock_rows])
    match = paired(*map(np.log1p,(reference,a,b)))
    require(peak(np.array(match['relative'])-[r['score']['ratio'][3] for r in source['results']])<=T['identity']
            and match['wins']==source['comparison']['wins'][3]
            and abs(match['improvement']-source['comparison']['improvement'][3])<=T['identity'],
            'Old log measure')
    diff = {k:np.subtract([z[k] for z in results[1]],[z[k] for z in results[0]])
            for k in ('premium','growth','basis')}
    require(peak(diff['growth']-diff['premium']-diff['basis'])<=T['identity'],'Paired decomposition')
    return dict(marks=marks,prior_log=match,peak_shift={k:peak(v) for k,v in diff.items()})


def evaluate(t,live,batch,index,pair,signals,grid,hashes,source_hashes,local):
    folder = live/('双矿核验'+batch)/f'c{index}_{pair}'
    report = read(folder/'audit.json')
    require(report['sha256_lf']==hashes and (index,pair,t.origin)==
            (report['index'],report['pair'],report['seed']),'#409 group certificate')
    scores = rows(folder/'scores.csv',report['local_sha256']['scores.csv'])
    require(len(scores)==28,'Full group coverage')
    names = src.P['designs'][2*pair:2*pair+2]
    require([r['name'] for r in report['results']]==names,'Source designs')
    result,models,errors = [],[],{}
    for side,name in enumerate(names):
        prior = report['results'][side]
        selected = [z for z in scores if z['design']==name]
        require([z['date'] for z in selected]==src.TIMES,'Archived signals')
        roots,failed = [],0
        for j,(row,history) in enumerate(zip(selected,prior['records'],strict=True)):
            require(history and [z['step'] for z in history]==list(range(len(history)))
                    and (len(history)==1 or not history[0]['numeric']),'Bridge order')
            failed += sum(not z['accepted'] for z in history)
            final = history[-1]
            complete = final['accepted'] and final['step'] in (0,4)
            require(complete==bool(int(row['solved'])),'#409 solution status')
            if not complete:
                continue
            require(final['limit']<=T['equations'] and final['minimum']>0.
                    and final['settlement']<=T['settlement']
                    and final['branches']==16*(8**src.P['cases'][index][0]-1)//7,
                    'Verified root and all descendants required')
            v,e,branch = read_root(t,live/'两矿成本A',index,j,signals[j],name,final,row['F1_P'],
                                  source_hashes)
            roots.append(v)
            header = dict(index=index,design=name,month=src.TIMES[j])
            local['roots.csv'].append(dict(**header,**v))
            local['branches.csv'].extend(dict(**header,**item) for item in branch)
            for k,value in e.items():
                errors[k] = max(errors.get(k,0.),float(value))
        require(len(roots)==prior['n'] and (len(roots)==14)==prior['complete'],'No survival weighting')
        result.append(dict(name=name,n=len(roots),rejected_attempts=failed))
        models.append(roots)
    comparison = None
    if all(len(u)==14 for u in models):
        comparison = contrast(grid,models,report)
        for rec,table in zip(result,models,strict=True):
            rec['model'] = summarize(table)
    require((comparison is not None)==(report['comparison'] is not None),'Matched pair')
    return dict(index=index,pair=pair,upstream=digest(folder/'audit.json'),errors=errors,
                results=result,comparison=comparison)


def run(study,version,dest,cases):
    private_directory(dest)
    live = study/'实据校核_20261225'
    grid,summary = clock(study,version)
    signals = src.signals(study,version)
    local = {'calendar.csv':grid, 'roots.csv':[], 'branches.csv':[]}
    hashes = fingerprints(audit.FILES)
    source_hashes = fingerprints(src.FILES)
    study_hashes = fingerprints(FILES)
    reports = []
    for index in sorted(set(cases)):
        t = scenario(study,version,index)
        for pair in range(3):
            info = evaluate(t,live,version,index,pair,signals,grid,hashes,source_hashes,local)
            reports.append(info)
            print(index,pair,[r['n'] for r in info['results']],flush=True)
    require(fingerprints(FILES)==study_hashes,'Interrupted by source edits')
    count = len(local['roots.csv'])
    require(count>0 and len(local['branches.csv'])==count*16,'No usable branches')
    meta = dict(plan=P,sha256_lf=study_hashes,clock=summary,roots=count,branches=count*16,runs=reports,
                missing=[[i,j] for i,j in CASES if i not in cases])
    saved = finish(dest,meta,local)
    write_json(dest/'edition.json',dict(version=version,audit=digest(dest/'audit.json')))
    return saved


def publish(dest,mirror=None):
    record = read(dest/'audit.json')
    check_hashes(record,FILES)
    require(mirror is not None and mirror.resolve()!=dest.resolve(),'Two independent replays')
    for folder,edition in ((mirror,'A'),(dest,'B')):
        require(read(folder/'edition.json')==dict(version=edition,audit=digest(folder/'audit.json')),
                'Local edition')
        for name,sha in record['local_sha256'].items():
            require(digest(folder/name)==sha,'Independent pass: '+name)
    require(digest(mirror/'audit.json')==digest(dest/'audit.json'),'Source summaries')
    if not OUT.exists():
        write_json(OUT,record)
        return
    old = read(OUT)
    if old==record:
        return
    require(old['missing'] and not record['missing'] and old['sha256_lf']==record['sha256_lf']
            and all(r in record['runs'] for r in old['runs']),'Only extend an unchanged partial certificate')
    OUT.write_bytes((dest/'audit.json').read_bytes())


def overview(record):
    """Compact readout by tree depth. Only completed pairs enter the ranges."""
    def span(seq):
        v = list(seq)
        return [min(v),max(v)] if v else []
    result = {}
    for depth in (3,4):
        sets = [r for r in record['runs'] if src.P['cases'][r['index']][0]==depth]
        both = [r for r in sets if r['comparison'] is not None]
        views = [view for r in both for marks in r['comparison']['marks'].values() for view in marks.values()]
        result[depth] = item = dict(approved=sum(t['n'] for r in sets for t in r['results']),
                                    complete_pairs=len(both),views=len(views),
                                    max_error=max((max(r['errors'].values(),default=0.) for r in sets),default=None),
                                    relative=span(a for view in views for a in view['relative']),
                                    below_one=sum(a<1. for view in views for a in view['relative']),
                                    peak_bp={k:max((1.e4*r['comparison']['peak_shift'][k]
                                             for r in both),default=None) for k in ('premium','growth','basis')})
        for mode in ('free','near'):
            z = [u['model'] for r in both if src.P['cases'][r['index']][1]==mode for u in r['results']]
            item[mode] = dict(n=len(z)*14,premium_bp=span(1.e4*a['premium']['mean'] for a in z),
                    basis_bp=span(1.e4*a['basis']['mean'] for a in z),
                    short={k:sum(a['owners'][k]['short'] for a in z) for k in OWNERS},
                    long={k:sum(a['owners'][k]['long'] for a in z) for k in OWNERS},
                    producer_wedge_bp=span(1.e4*a['owners']['I']['valuation_gap']['mean'] for a in z))
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--cases',type=int,nargs='+',choices=range(4),default=list(range(4)))
    cli.add_argument('--public',action='store_true')
    cli.add_argument('--mirror',type=Path)
    args = cli.parse_args()
    info = run(args.study,args.version,args.dest,args.cases)
    print(overview(info))
    if args.public:
        publish(args.dest,args.mirror)
