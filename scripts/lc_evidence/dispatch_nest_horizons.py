"""#947. Score the same two dated contracts against two subsequent realized targets."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, log
from pathlib import Path

import numpy as np

from . import (dispatch_industry_delivery as delivery, dispatch_industry_mark_clock as clock,
               dispatch_industry_spot_leg as previous)
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_nest_horizons_20261230.json'
PUBLIC = VERIFY/REG.name
DOC = ROOT/'docs/947_lc_dispatch_nest_horizons.md'
FILES = list(dict.fromkeys([REG,DOC,Path(__file__),
                            ROOT/'tests/test_lc_dispatch_nest_horizons.py',
                            previous.PUBLIC,previous.c.PUBLIC,clock.REG,clock.finance.PUBLIC,
                            delivery.PUBLIC,*(Path(m.__file__) for m in (previous,clock,delivery))]))
METHODS = ('old','same_spot_gap','common','full','flat_spot')
COMPARISONS = {
    'spot_gap_minus_old':('same_spot_gap','old'),
    'common_minus_spot_gap':('common','same_spot_gap'),
    'full_minus_common':('full','common'),
    'full_minus_old':('full','old'),
    'full_minus_flat_spot':('full','flat_spot'),
}
MILESTONE = '2025-09'
STRESS = '2026-01'
MARKS = ('close','settle')
SIZES = dict(full=20,extension=27,early=13,late=7,all_target_months_in_D=18,stress_removed_level=16)
TIERS = dict(tape=20,strict=18,clean=1)


def canonical(a):
    payload = json.dumps(a,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def plan():
    spec = read(REG)
    roster,timing = spec['roster'],spec['clock']
    require(spec['id']==947 and tuple(timing['marks'])==MARKS and timing['rank']==10
            and (roster['original'],roster['joint'])==(len(previous.c.DATES),20)
            and tuple(roster['extension'])==('2024-02','2026-04',27)
            and roster['influence_level']==STRESS and roster['early_last']==MILESTONE
            and roster['influence_affected']==4 and roster['coverage_missing']==['2026-05','2026-06']
            and tuple(spec['rules'])==METHODS and tuple(spec['comparisons'])==tuple(COMPARISONS)
            and tuple(spec['sensitivity']['groups'])==tuple(SIZES)
            and tuple(spec['sensitivity']['terminal_tiers'])==tuple(TIERS)
            and tuple(spec['sensitivity']['proxy_pair_counts'])==tuple(TIERS.values()),
            'Original supported horizons and frozen retrospective comparison')
    return spec


def shift(m,k):
    return str(np.datetime64(m,'M')+np.timedelta64(k,'M'))


def projections(mark):
    y,prior,new,u,spot=(mark[k] for k in ('target','old','new','spot_gap','current_spot'))
    y,prior,new=np.asarray(y),np.asarray(prior),np.asarray(new)
    c=(new-prior).mean()
    return y,dict(old=prior,same_spot_gap=prior+u,common=prior+c,full=new,
                  flat_spot=np.broadcast_to(spot,(2,)))


def errors(row):
    y,rules=projections(row)
    out={}
    for k,q in rules.items():
        near,far=y-q
        mean=(near+far)/2
        shape=far-near
        loss=(near**2+far**2)/2
        require(abs(loss-mean**2-shape**2/4)<1e-12,'Orthogonal loss identity')
        out[k]=(loss,mean**2,shape**2,near,far)
    require(abs(out['common'][2]-out['same_spot_gap'][2])<1e-12
          and abs(out['common'][1]-out['full'][1])<1e-12,'One component changed per comparison')
    return out


def evaluate(rows, influence=False):
    if not rows:
        return dict(n=0)
    error=[errors(row) for row in rows]
    x={k:np.array([v[k] for v in error]) for k in METHODS}
    cols=('pair_mse','common_mse','shape_mse','near_mse','far_mse')
    methods={}
    for k,v in x.items():
        means=np.column_stack((v[:,:3],v[:,3:]**2)).mean(0)*1e4
        methods[k]={col:float(a) for a,col in zip(means,cols,strict=True)}
        methods[k]['pair_rmse_log_pp']=float(np.sqrt(means[0]))
        methods[k]['average_error_log_pp']=(v[:,3:].mean(0)*100).tolist()
    comps={}
    for k,(left,right) in COMPARISONS.items():
        d=x[right][:,0]-x[left][:,0]
        comps[k]=dict(gain=float(d.mean()*1e4),wins=int((d>1e-14).sum()),
                      loss=int((d< -1e-14).sum()),ties=int((abs(d)<=1e-14).sum()))
        if influence:
            bounds={}
            for m in sorted({d for row in rows for d in row['months']}):
                keep=[m not in row['months'] for row in rows]
                if any(keep):
                    bounds[m]=float(d[keep].mean()*1e4)
            if bounds:
                lo,hi=min(bounds,key=bounds.get),max(bounds,key=bounds.get)
                comps[k]['leave_level_range']=[bounds[lo],bounds[hi]]
                comps[k]['leave_level_minmax']=[lo,hi]
    u=np.array([r['spot_gap'] for r in rows])
    common=np.array([(np.array(r['new'])-r['old']).mean() for r in rows])
    relative=np.array([np.diff(np.array(r['new'])-r['old'])[0] for r in rows])
    update=dict(u_rms_log_pp=float(np.linalg.norm(u)/np.sqrt(len(u))*100),
                relative_rms_log_pp=float(np.linalg.norm(relative)/np.sqrt(len(u))*100),
                common_rms_log_pp=float(np.linalg.norm(common)/np.sqrt(len(u))*100),
                common_less_u_rms_log_pp=float(np.linalg.norm(common-u)/np.sqrt(len(u))*100))
    if len(u)>1 and min(u.std(),common.std())>0.:
        update['corr_common_u']=float(np.corrcoef(common,u)[0,1])
    return dict(n=len(rows),methods=methods,comparisons=comps,updates=update)


def replay(lab,ed):
    study=lab.parent.parent
    reference=clock.actual_forward_quotes(lab,ed)
    quotes=reference['levels']['10']
    core,*_=clock.clock._market_rows(study,ed)
    spot={m:float(row['spot']) for m,row in core.items()}
    old_note=lab/'夜间_20261229'/'同码现货'/f'rows{ed}.json'
    note=read(previous.PUBLIC)
    previous.verify(note)
    require(digest(old_note)==note['private'],'Signed #873 exact market comparator')
    previous_truth=read(old_note)
    paired={r['issue_month']:r for r in delivery.load(lab,ed)}
    out={'close':{},'settle':{}}
    blocked={'close':{},'settle':{}}

    def read_leg(m,j,mark):
        p,why=clock.select_quote(quotes[m],j,mark)
        if why:
            raise LookupError((m,j,mark,why))
        return log(p)

    for m in sorted(core):
        a,h1,h2=shift(m,-1),shift(m,1),shift(m,2)
        if a not in core:
            continue
        months=[a,m,h1,h2]
        q1,q2=[l['code'] for l in quotes[a]['legs'][1:3]]
        require([q1,q2]==[l['code'] for l in quotes[m]['legs'][:2]]
              and [q1,q2]==['LC'+h[2:].replace('-','') for h in (h1,h2)]
              and quotes[a]['legs'][0]['code']=='LC'+m[2:].replace('-',''),
              'Both fixed codes and separate current-month forecast')
        for mark in out:
            try:
                old=[read_leg(a,i,mark) for i in (1,2)]
                new=[read_leg(m,i,mark) for i in (0,1)]
                u=log(spot[m])-read_leg(a,0,mark)
            except LookupError as why:
                blocked[mark][m]=str(why)
                continue
            observed=np.array(new)-old
            cpi=log(float(core[m]['cpi'])/float(core[a]['cpi']))
            if m in previous_truth:
                obs=previous_truth[m]['actual'][mark]
                require(np.max(abs(observed-cpi-obs[4:6]))<1e-10
                      and abs(log(spot[m]/spot[a])-cpi-obs[0])<1e-10,
                      '#873 original price / same-code market returns')
            if h1 not in spot or h2 not in spot:
                continue
            d1,d2=paired[m],paired[h1]
            views={}
            for label in ('tape','strict','clean'):
                slots=[]
                for target,row,code in ((h1,d1,q1),(h2,d2,q2)):
                    require(row['terminal_month']==target and row['same_contract']==code
                          and row['expiry_session_10']==core[target]['day']
                          and abs(float(row['next_spot_same_source'])-spot[target])<1.e-7
                          and row['official_delivery'] is None,
                          'Dated spot and equivalent-code proxy, separate from official delivery')
                    amount=row['delivery_vwap_'+label]
                    slots.append(None if amount is None else log(float(amount)))
                views[label]=slots
            out[mark][m]=dict(months=months,old=old,new=new,spot_gap=u,
                              current_spot=log(spot[m]),target=[log(spot[h1]),log(spot[h2])],
                              code=[q1,q2],days=[core[d]['day'] for d in months],proxy=views,
                              cpi=[float(core[h]['cpi']) for h in (h1,h2)])
            obs=out[mark][m]
            q=np.log(obs['cpi'])
            # Equal terminal deflators on each quote and its observed payoff:
            # this is an algebraic sensitivity, never an input to the forecasts.
            y,fore=projections(obs)
            require(all(np.max(abs(y-v-((y-q)-(v-q))))<2e-15 for v in fore.values()),
                  'Deflators cancel per horizon in log error')
    stats={}
    froz=previous.c.DATES
    for mark,rows in out.items():
        signed=[r for d,r in rows.items() if d in froz]
        stats[mark]=dict(full=evaluate(signed,True),
                         extension=evaluate(list(rows.values()),True),
                         early=evaluate([r for d,r in rows.items() if d in froz and d<=MILESTONE]),
                         late=evaluate([r for d,r in rows.items() if d in froz and d>MILESTONE]),
                         all_target_months_in_D=evaluate([r for r in signed if all(m in froz for m in r['months'][2:])]),
                         stress_removed_level=evaluate([r for r in signed if STRESS not in r['months']]))
        for tier in ('tape','strict','clean'):
            group=[r for r in signed if None not in r['proxy'][tier]]
            stats[mark][tier]=dict(proxy=evaluate([dict(r,target=r['proxy'][tier]) for r in group],True),
                                  spot=evaluate(group,True))
    proof=dict(finance=reference['proof']['finance_private'],market=reference['proof']['signed_month_data'],
               original_spot_leg=note['private'],delivery=read(delivery.PUBLIC)['private'])
    coverage = {mark:dict(original_scored=len(set(froz)&rows.keys()),
                          extension=[min(rows),max(rows),len(rows)],missing_horizons={
                              d:sum(shift(d,k) not in spot for k in (1,2))
                              for d in froz if d not in rows},quality_omissions=len(blocked[mark]))
                for mark,rows in out.items()}
    return dict(summary=stats,coverage=coverage,sources=proof)



def without_rows(summary):
    """Omit single-observation scores and identities of the extreme influences."""
    n = summary['n']
    if n < 2:
        return dict(n=n)
    result = dict(summary)
    result['comparisons'] = {
        k:{name:v for name,v in row.items() if name != 'leave_level_minmax'}
        for k,row in summary['comparisons'].items()
    }
    return result


def _aggregate(summary):
    return {
        mark:{**{name:without_rows(values[name]) for name in SIZES},
              **{tier:{kind:without_rows(row) for kind,row in values[tier].items()} for tier in TIERS}}
        for mark,values in summary.items()
    }


def _proof():
    return dict(finance=read(clock.finance.PUBLIC)['private'],spot_leg=read(previous.PUBLIC)['private'],
                delivery=canonical(read(delivery.PUBLIC)['private']),opening=read(REG)['prior']['replay_sha256'])


def build(lab):
    spec = plan()
    lab = lab.resolve()
    initial = lab/'结构续验_20261230'/'嵌套'/'期限'
    start = initial/'复算.json'
    require(lab.is_dir() and not lab.is_relative_to(ROOT)
            and digest(start)==spec['prior']['replay_sha256']
            and digest(initial/'登记.md')==spec['prior']['plan_sha256'],
            'Frozen exploratory result and originally registered roster')
    expected = read(start)
    a,b = [replay(lab,ed) for ed in 'AB']
    require(a==b and a['sources']=={k:expected['sources'][k] for k in a['sources']},
            'Both archival markets and proxy marks agree exactly')
    require(all(a['summary'][mark]=={k:v for k,v in panel.items() if k!='stress_origin'}
                for mark,panel in expected['summary'].items()),
            'All replicable aggregates match the signed exploratory run')
    result = dict(id=947,editions=2,sha256_lf=fingerprints(FILES),proof=_proof(),
                  coverage=a['coverage'],aggregate=_aggregate(a['summary']))
    return dict(result,hash=canonical(result))


def _verify_stats(s,n,influence):
    require(s['n']==n,'Fixed number of update dates')
    if n<2:
        require(set(s)=={'n'},'Minimum coverage for released scoring')
        return
    require(set(s)=={'n','methods','comparisons','updates'} and
            set(s['methods'])==set(METHODS) and set(s['comparisons'])==set(COMPARISONS),
            'Aggregate-only nested rule schema')
    for value in s['methods'].values():
        require(set(value)=={'pair_mse','common_mse','shape_mse','near_mse','far_mse',
                             'pair_rmse_log_pp','average_error_log_pp'}
                and len(value['average_error_log_pp'])==2
                and np.isfinite(value['average_error_log_pp']).all()
                and all(isfinite(value[k]) and value[k]>=0. for k in value if k!='average_error_log_pp'),
                'Two-horizon summary with valid loss units')
        require(abs(value['pair_mse']-value['near_mse']/2.-value['far_mse']/2.)<1.e-9
                and abs(value['pair_mse']-value['common_mse']-value['shape_mse']/4.)<1.e-9
                and abs(value['pair_mse']-value['pair_rmse_log_pp']**2)<1.e-9,
                'Pair loss identity from both decompositions')
    f = s['methods']
    require(abs(f['same_spot_gap']['shape_mse']-f['common']['shape_mse'])<1.e-9
            and abs(f['common']['common_mse']-f['full']['common_mse'])<1.e-9,
            'Nested changes are isolated to the intended component')
    for name,(left,right) in COMPARISONS.items():
        row = s['comparisons'][name]
        fields = {'gain','wins','loss','ties'}
        if influence:
            fields.add('leave_level_range')
        require(set(row)==fields and sum(row[k] for k in ('wins','loss','ties'))==n
                and all(type(row[k]) is int and 0<=row[k]<=n for k in ('wins','loss','ties'))
                and abs(row['gain']-(f[right]['pair_mse']-f[left]['pair_mse']))<1.e-9,
                'Positive gain means lower loss, on the same scoring dates')
        if influence:
            a,b = row['leave_level_range']
            require(isfinite(a) and isfinite(b) and a<=b,'Influence extrema only')
    u = s['updates']
    require(set(u)=={'u_rms_log_pp','relative_rms_log_pp','common_rms_log_pp',
                     'common_less_u_rms_log_pp','corr_common_u'}
            and all(isfinite(v) and v>=0. for k,v in u.items() if k!='corr_common_u')
            and -1.<=u['corr_common_u']<=1.,'Aggregate update scales and correlation')


def verify(result):
    plan()
    require(set(result)=={'id','editions','sha256_lf','proof','coverage','aggregate','hash'}
            and result['id']==947 and result['editions']==2 and result['sha256_lf']==fingerprints(FILES)
            and result['hash']==canonical({k:v for k,v in result.items() if k!='hash'})
            and result['proof']==_proof(),'Portable public receipt and input fingerprints')
    for name in ('coverage','aggregate'):
        require(set(result[name])==set(MARKS),'Keep both pricing marks')
    for mark in MARKS:
        coverage = result['coverage'][mark]
        require(coverage==dict(original_scored=20,extension=['2024-02','2026-04',27],
                               missing_horizons={'2026-05':1,'2026-06':2},quality_omissions=0),
                'Missing actual second horizon retained without date or quote stitching')
        blocks = result['aggregate'][mark]
        require(set(blocks)==set(SIZES)|set(TIERS),'Coverage and robustness groups only')
        for group,n in SIZES.items():
            _verify_stats(blocks[group],n,group in ('full','extension'))
        for tier,n in TIERS.items():
            require(set(blocks[tier])=={'proxy','spot'},'Use identical date support for spot and delivery proxies')
            for x in blocks[tier].values():
                _verify_stats(x,n,True)
    return dict(id=947,editions=2,paired_horizons=20,
                score_improvement={m:result['aggregate'][m]['full']['comparisons']['spot_gap_minus_old']['gain']
                                   for m in MARKS})


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--publish',action='store_true')
    args = p.parse_args()
    require(args.lab is not None or not args.publish,'Double replay required for publication')
    result = build(args.lab) if args.lab else read(PUBLIC)
    summary = verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    require(result==read(PUBLIC),'Same receipt in both local editions')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    main()
