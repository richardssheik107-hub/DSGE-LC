"""#625. Union of monthly support across models, without pooling their decisions."""
import argparse
from pathlib import Path
from math import isfinite
from . import dispatch_hull as hull, dispatch_envelope as env
from .record import ROOT, fingerprints, read, digest, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_pool_20261227.json'
P=read(REG)
FILES=list(dict.fromkeys([*hull.FILES,*env.FILES,REG,Path(__file__).resolve()]))
RULES=hull.solver.PLAN['rules']
ARMS=tuple(a for a in hull.src.ARMS if a!=hull.opening.ARM)
SCHEDULE=('identity',*ARMS)
DATES=hull.src.DATES
SCOPES=('primary','steel')
MODES=('free','parent')


def union(records,key,limit):
    """One witness in any hull suffices. A miss needs a lower bound in every hull."""
    require(records and limit in hull.LIMITS.values(),'Nonempty hulls, fixed bands')
    bounds=[a['dist'][key] for a in records]
    require(all(len(z)==2 and all(type(v) in (float,int) and isfinite(v) for v in z)
                and 0.<=z[0]<=z[1] for z in bounds),'Ordered certificate endpoints')
    return 0 if min(z[1] for z in bounds)<=limit else 1 if min(z[0] for z in bounds)>limit else 2


def summarize(matrices,dates,mode,limit):
    result={key:[0,0,0] for key in P['keys']}
    marg=[0]*4
    joint_only=0
    for d in dates:
        rows=[c[d][mode] for c in matrices]
        status={k:union(rows,k,limit) for k in P['keys']}
        for k,i in status.items():
            result[k][i]+=1
            require(not (status['all']==0 and i==1),'Projection cannot lose a witness')
        for j in range(4):
            marg[j]+=int(all(row['marginal'][j]>limit for row in rows))
        if status['all']==1 and any(max(row['marginal'])<=limit for row in rows):
            joint_only+=1
    return dict(n=len(dates),joint=result,always_outside=marg,
                all_marginals_in_one_spec_but_joint_out=joint_only)


def roster(data):
    pairs={}
    for lane in data['lanes']:
        for e in lane['pairs']:
            k=e['day'],e['pair']
            require(k not in pairs,'No duplicate attempts')
            pairs[k]=e['audit']
    require(len(pairs)==data.get('accepted',data.get('passed'))==176,'Complete confirmed controls')
    return [pairs[d,j] for d in DATES for j in range(8)]


def bindings(root,rule,a,b):
    require(a['id']==607 and b['id']==620 and a['sha256_lf']==fingerprints(hull.solver.FILES) and
            a['auditor_sha256_lf']==fingerprints([Path(hull.src.receipts.__file__).resolve()])
            and b['sha256_lf']==fingerprints(hull.opening.FILES),'Current census and auditor')
    q=read(root/'hull617'/(rule+'.json'))
    require(q['id']==617 and not q['pilot'] and q['rule']==rule and
            q['sha256_lf']==fingerprints(hull.FILES),'Full paired branch audit #617')
    packets,allocation,seals=hull.split.load_records(root,rule,ARMS)
    origin=a['origins'][rule]
    seals.update(origin=origin,candidates={})
    for arm in ARMS:
        block=a['groups'][arm][rule] if arm in a['groups'] else b['results'][rule][arm]
        seals['candidates'][arm]=roster(block)
    require(q['seals']==seals,'Market vectors refer to the certified trees')
    # Bind the exploratory exclusion to the stronger #620 census that
    # authenticated every predecessor and payload, including reused attempts.
    both=hull.opening.ARM
    proof=b['results'][rule][both]
    unsigned=hull.opening.combined(root,rule,origin)
    require(unsigned==proof and proof['rejected_months']>0,'Same authenticated exclusions')
    parents={(z['day'],z['pair']):z['source'] for z in proof['entries']}
    require([parents[d,i] for d in DATES for i in range(8)]==seals['candidates']['both'] and
            q['excluded']=={both:dict(reason='incompatible_opening',attempts=176,
            months=proof['rejected_months'])},'All parent receipts and skipped arm')
    require(set(q['details'])==set(q['summary'])==set(SCHEDULE),'Every full-coverage arm')
    return q,packets,allocation


def run(root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private summary')
    stamp=fingerprints(FILES)
    early=hull.src.timing.private_flags(root.parent)
    windows=dict(full=DATES,early=[d for d in DATES if early[d]])
    require(len(windows['early'])==6 and list(hull.GROUPS)==P['keys'],'Frozen calendar and axes')
    a,b=[read(root/f'census{i}.json') for i in (607,620)]
    packets={}
    sources={f'census{i}':digest(root/f'census{i}.json') for i in (607,620)}
    cases={}
    for rule in RULES:
        q,records,allocation=bindings(root,rule,a,b)
        sources[rule]=digest(root/'hull617'/(rule+'.json'))
        packets[rule]=dict(balance=allocation['balance'],ownership=allocation['ownership'],
                           envelope=env.results(records))
        for arm in SCHEDULE:
            for scope in SCOPES:
                rows=q['details'][arm][scope]
                require(set(rows)==set(DATES),'No missing dates')
                for label,limit in hull.LIMITS.items():
                    for window,days in windows.items():
                        for mode in MODES:
                            fresh=hull.counts([rows[d][mode] for d in days],limit)
                            require(fresh==q['summary'][arm][scope][label][window][mode],
                                    'Exact #617 marginal and joint counts')
                cases[rule,arm,scope]=rows
    summary={}
    for scope in SCOPES:
        data=[cases[rule,arm,scope] for rule in RULES for arm in SCHEDULE]
        require(len(data)==32,'Eight complete arms by four rules')
        summary[scope]={label:{window:{mode:summarize(data,days,mode,limit)
                        for mode in MODES} for window,days in windows.items()}
                        for label,limit in hull.LIMITS.items()}
    require(stamp==fingerprints(FILES),'No code drift')
    result=dict(id=625,sha256_lf=stamp,sources=sources,packets=packets,summary=summary)
    if not out.exists():
        write_json(out,result)
    require(read(out)==result,'Frozen pooled report')
    for scope in SCOPES:
        print(scope,summary[scope]['band']['full'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    run(**vars(cli.parse_args()))
