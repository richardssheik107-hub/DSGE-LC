"""#605–626. Derive a small aggregate record only from already cross-checked runs.

The portable check authenticates the source set, arithmetic and figure-free
aggregate, never substitutes for authorized reconstruction from private archives.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import dispatch_pool as pool, dispatch_seed as seed, dispatch_renewal as renew
from . import dispatch_spring_calendar as spring, dispatch_month_steel as steel
from . import dispatch_month_smm as smm, dispatch_buffer as buffer, dispatch_quote_clock as quotes
from .record import ROOT, digest, fingerprints, require, read, write_json

PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_review_20261227.json'
LOCAL=ROOT/'local/dispatch_20261227'
FILES=list(dict.fromkeys([*pool.FILES,*seed.FILES,*renew.FILES,*spring.FILES,*steel.FILES,
        *(Path(m.__file__).resolve() for m in (smm,buffer,quotes)),
        quotes.public,quotes.source,quotes.clock,
        ROOT/'references/lc_industry_reports_20261227.csv',
        ROOT/'docs/validation/lc_evidence_dispatch_gap_20261227.json', Path(__file__).resolve()]))
RULES=pool.RULES
FIELDS=('spot','output','stock','premium','all')


def hash_object(x):
    b=json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return hashlib.sha256(b.encode('utf8')).hexdigest()


def public_code():
    pins=fingerprints(FILES)
    return dict(count=len(pins),sha256_lf=hash_object(pins))


def private_sources():
    def receipt(name,file='audit.json'):
        record=read(LOCAL/name/file)
        pins=record['sha256_lf']
        require(all((ROOT/k).resolve().is_relative_to(ROOT) and digest(ROOT/k,True)==h
                    for k,h in pins.items()),'Matching local sources')
        return record
    q=receipt('quote_clock')['summary']
    u=receipt('buffer')['summary']
    c=receipt('calendar','calendar.json')['public']
    w=receipt('month_steel')['summary']['guarded']
    z=receipt('month_smm')['results']
    def holder(row,keys,metrics,series):
        return [[row[k][metrics[0]],*[row[k][m][series] for m in metrics[1:]]] for k in keys]
    return dict(buffer=u,calendar=dict(coverage=c['coverage'],
                vs_neighbors=c['january_february_minus_neighbors']),
                quote=dict(days=q['june_days'],reports=q['reports'],intervals=q['intervals'],
                           at_tenth=q['report_at_tenth'],
                           checks={k:[q[k]['reports'][s] for s in ('traded','overlap','contains')]
                                   for k in ('LC2607','LC2609')}),
                steel={j:holder(w[j],('first','other'),('n','same','following') if j=='common'
                               else ('n','same'),'salt_down_materials_up') for j in ('all','common')},
                smm={j:holder(z[j],('first_thursday','other_thursdays'),
                              ('weeks','same_week','next_week'),'upstream_down_cathode_up') for j in z})


def seed_result(root,arm):
    folder=root/'runs623'/arm
    parent=root/'runs618'/arm/'pair0'
    head=dict(id=623,arm=arm,source=digest(parent/'review.json'),sha256_lf=fingerprints(seed.FILES))
    require(read(folder/'registration.json')==head,'Registered second start')
    entries=read(folder/'index.json')['entries']
    require(read(folder/'review.json')==seed.roll.solver.certify(folder,head,entries)
            and len(entries)==7,'Same seven renewed cases')
    for e,r in zip(entries,read(parent/'index.json')['entries'],strict=True):
        d=e['day']
        a,b=(p/d/'audit.json' for p in (parent,folder))
        require(d==r['day'] and digest(a)==r['sha'] and digest(b)==e['sha'],'Paired input and output')
        u,v=read(a),read(b)
        renew.audit.adjudicate(v,0,False)
        renew.audit.check_files(b.parent,v,False)
        require(e==dict(day=d,sha=digest(b),passed=v['stage']=='consistent',
                        **seed.difference(u,v,a.parent,b.parent)),'Bound cross-start statistic')
    return dict(pairs=len(entries),stage_changes=sum(e['standard']!=e['alternate'] for e in entries),
                **{k:max(e[k] for e in entries) for k in ('controls','raw_rows','scaled_rows')})


def market(q,reference):
    out={}
    for scope,u in q['summary']['markets'].items():
        key='reference' if reference else 'candidate'
        summary=u['comparisons']['571']['full']
        hits=summary['direction_hits'][key]
        support=u['original_support' if reference else 'support']
        out[scope]=dict(hits=[hits[k] for k in FIELDS],
                        matching_path=[support[str(i)]['support']['all'] for i in (1,2,3)],
                        error_improved=None if reference else summary['relative_gain']['joint'])
    return out


def project(root):
    def proved(name,files):
        record=read(root/name)
        require(record['sha256_lf']==fingerprints(files),'Frozen '+name)
        return record
    merged=proved('pool625.json',pool.FILES)
    for k,h in merged['sources'].items():
        p=root/'hull617' if k in RULES else root
        require(digest(p/(k+'.json'))==h,'Same census and hull inputs')
    a,b=[read(root/f'census{i}.json') for i in (607,620)]
    require(a['attempts']==3520 and a['lanes']==80 and b['attempts']==2112,
            'Complete registered census')
    market_cases,guards,peaks={},{},{}
    for rule in RULES:
        _,records,account=pool.bindings(root,rule,a,b)
        pack=merged['packets'][rule]
        require(account['balance']==pack['balance'] and account['ownership']==pack['ownership']
                and pool.env.results(records)==pack['envelope'],'Paper and physical measures')
        cases={}
        for arm in pool.SCHEDULE:
            base=arm=='identity'
            packet=records['both' if base else arm]
            bal=account['balance'][arm]
            envelope=pack['envelope'][arm]
            mean=packet['references']['571'] if base else packet['means']
            y=np.array([mean[d] for d in pool.DATES])
            q=np.cov(y[:,:2].T,ddof=0)[0,1]
            require(y.shape==(22,4) and np.isfinite(q) and abs(q)>pool.hull.src.EPS,
                    'Actual coefficient sign distinct from zero')
            m=packet['summary']
            require(m['mechanism']['actual_pq']=='positive' and m['classification']['accepted']==176
                    and m['verified_edges']==176*2*9360,'Original scope and complete witness')
            if not base:
                for k,x in m['maxima'].items():
                    peaks[k]=max(peaks.get(k,0.),x)
            cases[arm]=dict(markets=market(packet,base),negative_pq=bool(q<0),
                draws=bal['normalized_draw'],log_draws=bal['log_draw'],miss=bal['miss'],
                fixed_q_miss=bal['fixed_output_still_draw'],full=bal['full'],
                draws_all_weights=envelope['solved']['draw_every_weight'],
                remaining_after_q=envelope['output_only']['observed_build_no_increase'])
        market_cases[rule]=cases
        guards[rule]={arm:dict(accepted=r['accepted'],rejected_months=r['rejected_months'],
                        **{k:int(r['counts'].get(k,0)) for k in
                        ('inherited','resolved','reused','opening_rejected','unaccepted')})
                        for arm,r in b['results'][rule].items()}
    d=proved('depth_review.json',renew.audit.prior.FILES)
    r=proved('roll_review.json',renew.audit.FILES)
    n=proved('renewal622.json',renew.FILES)
    require(r['receipts']['depth']==digest(root/'depth_review.json') and
            n['source']==digest(root/'roll_review.json'),'Same matched cases')
    paired={}
    for arm,case in r['summary'].items():
        stats={}
        for k,depth in (('four','d4'),('five','d5')):
            z=case[k]
            agg=n['report'][arm]['summary'][depth]
            require(agg==renew.summarize(n['report'][arm]['details'][depth]),
                    'Marginal conditions from signed roots')
            stats[k]=dict(stages=z['stages'],accepted_continuations=z['children_in_fully_accepted_continuations'],
                by_scale={s:dict(peak=z['renewal'][s]['peak_abs'],over=z['renewal'][s]['over_pairs'],
                            leaders={j:t['unique_largest_pairs'] for j,t in z['renewal'][s]['groups'].items()})
                           for s in ('raw','scaled')},dominant=agg['largest'],
                payoff_largest=agg['payoff_largest'],common_larger=agg['common_larger'],
                quote_same_direction=agg['quote_same_direction'])
        paired[arm]=dict(depth=d['summary'][arm],matched=case['pair0'],renewal=stats,
                         alternate=seed_result(root,arm))
    return dict(id=625,source=public_code(),census=dict(new=3520,guarded=2112,
                exceptions_607=a['recorded_numerical_exceptions'],peaks=peaks),
                evidence=private_sources(),guards=guards,markets=market_cases,
                union=merged['summary'],rolling=paired)


def verify(body):
    require(body['id']==625 and body['source']==public_code() and
            set(body)=={'id','source','census','evidence','guards','markets','union','rolling'},
            'Portable schema and current code')
    require(set(body['markets'])==set(body['guards'])==set(RULES) and
            set(body['rolling'])=={'identity','both'},'Scope')
    for rule,arms in body['markets'].items():
        require(set(arms)==set(pool.SCHEDULE),'Eight full-coverage arms')
        for group in body['guards'][rule].values():
            require(group['accepted']==group['inherited']+group['resolved'] and
                    group['accepted']+group['opening_rejected']+group['unaccepted']==176
                    and group['opening_rejected']==8*group['rejected_months'],'Coverage')
        for r in arms.values():
            require(r['full']['n']==22 and 0<=r['remaining_after_q']<=r['fixed_q_miss']<=11
                    and 0<=r['draws_all_weights']<=r['draws']<=22,'Accounting envelope')
            for m in r['markets'].values():
                require(len(m['hits'])==5 and all(0<=u<=22 for u in m['hits'])
                        and len(m['matching_path'])==3 and all(0<=i<=j for i,j in
                        zip(m['matching_path'],(22,20,17),strict=True)),'Path and target counts')
    for scope in pool.SCOPES:
        for scale in pool.hull.LIMITS:
            for window,n in (('full',22),('early',6)):
                for mode in pool.MODES:
                    z=body['union'][scope][scale][window][mode]
                    for key in pool.P['keys']:
                        bounds=z['joint'][key]
                        require(len(bounds)==3 and all(type(k) is int and k>=0 for k in bounds)
                                and sum(bounds)==n==z['n'],'All dates counted')
    for case in body['rolling'].values():
        require(case['depth']['attempts']==56 and case['alternate']['pairs']==7,'Depth scope')
        for label,n in (('four',56),('five',7)):
            v=case['renewal'][label]
            require(sum(v['stages'].values())==sum(v['dominant'].values())==n
                    and v['accepted_continuations']==8*n,'Every renewed pair')
    return hash_object(body)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    check=project(args.private) if args.private else None
    if args.publish:
        require(check is not None,'Private matched inputs required')
        verify(check)
        write_json(PUBLIC,check)
    result=read(PUBLIC)
    if args.private:
        require(check==result,'Reproduced aggregate')
    print('Authorized aggregate' if args.private else 'Portable sources and counts only',verify(result))
