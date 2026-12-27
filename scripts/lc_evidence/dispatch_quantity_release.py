"""#629–633. Recompute authorized receipts and publish only cross-design quantities."""
import argparse
import contextlib
import io
from pathlib import Path
from . import (dispatch_boundary as cross, dispatch_transfer_check as lp,
               dispatch_release as earlier, dispatch_cold as cold)
from .record import ROOT, read, require, fingerprints, write_json

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_quantity_20261228.json'
restrict=cross.start
cohort=restrict.study
transfer=cohort.prev
delay=transfer.prior
FILES=list(dict.fromkeys([*earlier.FILES,earlier.PUBLIC,*cross.FILES,*lp.FILES,
                          Path(cold.__file__).resolve(),Path(__file__).resolve()]))
MODES=('up','down','both')


def code():
    pins=fingerprints(FILES)
    return dict(files=len(pins),sha256_lf=earlier.hash_object(pins))


def band(rows):
    return [min(rows),max(rows)]


def coverage(entries):
    return {k:band([u[k] for u in entries]) for k in
            ('can_turn_positive','level_match','already_above','still_below','common_build','common_all')}


def single(raw,arms):
    items=[r[a] for r in raw['summary'].values() for a in arms]
    require(len(items)==4*len(arms),'One monthly experiment per rule and arm')
    return {mode:{k:coverage([r[mode][k] for r in items]) for k in ('hold','flex','both')}
            for mode in ('model','replace_q')}


def windows(ledger,independent):
    result={}
    for mode in ('model','replace_q'):
        result[mode]={}
        for initial in ('fixed','free'):
            group=[u[mode][initial] for u in ledger['summary'].values()]
            require(len(group)==8,'Eight timing comparisons')
            stats={}
            for window,n in [('two',20),('three',18),('segments',2)]:
                require(all(r[window]['windows']==n for r in group),'Calendar runs')
                stats[window]={k:band([r[window][k] for r in group])
                               for k in ('paid_only','reduce_only','bidirectional')}
            stats['peak_min_share']=band([max(z['num']/z['den'] for z in row[mode][initial])
                                         for row in ledger['certificates'].values()])
            result[mode][initial]=stats
    result['lp']=dict(n=independent['comparisons'],peak=independent['max_difference'])
    return result


def summary(rows,metrics):
    result={}
    for m in metrics:
        values=[row[m] for row in rows]
        flags=[u['status'] for u in values]
        require(set(flags)<={'positive','uncertain','zero'},'Valid LP outcomes')
        result[m]=dict(positive=flags.count('positive'),uncertain=flags.count('uncertain'),
                       span=band([u['opt'] for u in values]))
        if 'lower' in values[0]:
            result[m]['floor']=min(u['lower'] for u in values)
    return result


def summarize(name,arms,files):
    d,t,p,c,r,b=files
    groups=[a+'_'+rule for a in arms for rule in delay.pool.RULES]
    n=len(groups)
    segments=[row for g in groups for row in c['results'][g]]
    require(len(segments)==n*2,'Complete segments')
    counts={}
    for vintage in cohort.P['vintages']:
        counts[vintage]={}
        for h in ('half','adjustable'):
            cases=[row['cases'][vintage][h] for row in segments]
            require(all(x['physical_slack_status']=='zero' for x in cases),'Every reference admissible')
            counts[vintage][h]=dict(peak=band([u['fits']['both'] for u in cases]),
                 **{m:sum(u['fits'][m]>cohort.EPS for u in cases) for m in MODES})
    letters=('above','below','overlap','uncertain')
    v=lambda row:row['cases']['envelope']['adjustable']['intervals']
    intervals={m:band([sum(v(x)[m] for x in c['results'][g]) for g in groups]) for m in letters}
    links=[sum(x['pairs'] for x in c['results'][g]) for g in groups]
    require(set(links)=={40},'Each within-run adjacent month shares two order estimates')
    disagreement=band([sum(x['conflicts'] for x in c['results'][g]) for g in groups])
    physical={}
    for case in ('broad','batch','free'):
        physical[case]={}
        for scale in ('0','1','4'):
            allrows=[r['results'][g][case][scale] for g in groups]
            require(all(z['plant']['status']=='zero' for z in allrows),'Every plant admissible')
            physical[case][scale]=summary(allrows,MODES)
    cert={case:{scale:summary([b['results'][g][scale][case] for g in groups],(*MODES,'order'))
                for scale in ('0','4')} for case in (name,'variable')}
    return dict(specifications=n,monthly=single(d,arms),segments=counts,intervals=intervals,
                adjacent_comparisons=40,different=disagreement,calendar=physical,boundary=cert)


def project(base,root):
    require(base.is_dir() and root.is_dir() and not root.resolve().is_relative_to(ROOT),
            'Supply existing authorized archives')
    stamp=code()
    earlier.verify(read(earlier.PUBLIC))
    with contextlib.redirect_stdout(io.StringIO()):
        paths=[]
        for module,name in [(delay,'delay629'),(transfer,'transfer630'),(lp,'lp630'),
                            (cohort,'cohort631'),(restrict,'restrict632'),(cross,'boundary633')]:
            p=root/(name+'.json')
            require(p.resolve()==root.resolve()/p.name,'Dedicated receipt')
            if module in (delay,transfer,lp):
                module.run(root,p)
            else:
                module.run(base,root,p)
            paths.append(read(p))
    require(stamp==code(),'Stable input set')
    c,r,b=[x['results'] for x in paths[-3:]]
    expected={a+'_'+j for a in delay.P['arms'] for j in delay.pool.RULES}
    require(all(set(x)==expected for x in (c,r,b)),'Same comparison set')
    check=max(z['check'] for a in b.values() for d in a.values() for w in d.values() for z in w.values())
    return dict(id=633,source=stamp,months=22,builds=11,counts=windows(paths[1],paths[2]),
                inclusive=summarize('inclusive',['pickup','both'],paths),
                title=summarize('title',['joint_title'],paths),max_check=check)


def verify(data):
    require(data['id']==633 and data['source']==code() and data['months']==22 and data['builds']==11
            and data['counts']['lp']['n']==64 and 0.<=data['counts']['lp']['peak']<1.e-8
            and 0.<=data['max_check']<=1.e-8,'Source, calendar and LP comparisons')
    for k in ('model','replace_q'):
        for flag in ('fixed','free'):
            stats=data['counts'][k][flag]
            for field,n in [('two',20),('three',18),('segments',2)]:
                x=stats[field]
                for j in range(2):
                    require(0<=x['paid_only'][j]<=x['reduce_only'][j]<=x['bidirectional'][j]<=n,
                            'Nested timing bounds')
    for name,n in [('inclusive',8),('title',4)]:
        g=data[name]
        require(g['specifications']==n and g['adjacent_comparisons']==40 and
                0<=g['different'][0]<=g['different'][1]<=40,'Order coverage')
        for case in ('0','4'):
            for why in (name,'variable'):
                for mode in (*MODES,'order'):
                    z=g['boundary'][why][case][mode]
                    require(0<=z['positive']<=z['positive']+z['uncertain']<=n and
                            0<=z['floor']<=z['span'][0]+1.e-8 and 0<=z['span'][0]<=z['span'][1],
                            'Verified signs and lower bounds')
                    if why==name and mode in MODES:
                        ref=g['calendar']['batch'][case][mode]
                        require(ref['positive']==z['positive'] and ref['uncertain']==z['uncertain'] and
                                all(abs(a-b)<1.e-8 for a,b in zip(ref['span'],z['span'],strict=True)),
                                'Equivalent physical and ownership calculations')
                    if why=='variable':
                        ref=g['boundary'][name][case][mode]
                        require(all(a<=b+1.e-8 for a,b in zip(z['span'],ref['span'],strict=True)),
                                'Enlarged survey definition')
    return earlier.hash_object(data)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--private',type=Path)
    parser.add_argument('--publish',action='store_true')
    options=parser.parse_args()
    require(bool(options.base)==bool(options.private),'Two private directories together')
    result=project(options.base,options.private) if options.private else None
    if options.publish:
        require(result is not None,'Require the authorized replay')
        verify(result)
        write_json(PUBLIC,result)
    public=read(PUBLIC)
    if result is not None:
        require(result==public,'Same conditional diagnostics')
    print('Recomputed from signed scores' if result else 'Portable checks only',verify(public))
