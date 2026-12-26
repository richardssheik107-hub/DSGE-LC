"""Reconcile full-depth studies in a separate non-Git working copy.

The exact #484/#486 moments are licensed evidence. Do not put the internal
certificates in the publication tree. Shared code and tree hashes stay invariant.
"""
import argparse
from pathlib import Path

from . import delivery_bundle as bundle, delivery_flow as flow, delivery_market as market
from .record import ROOT, digest, fingerprints, require, read, private_directory, write_json

rep = market.rep
DEPTHS = [4,5]
HOMES = ('market','flow','timing','covariance','parent','denominator','horizon')


def install(base,name,folders):
    """A/B agreement first; only an authorized non-Git copy can hold precise moments."""
    require(name in ('market','flow') and ROOT.is_relative_to(base.resolve()) and
            all(not (p/'.git').exists() for p in (ROOT,*ROOT.parents)),
            'Full-precision outputs require an isolated non-Git copy within the private study')
    f = market if name=='market' else flow
    require(f.OUT.resolve().is_relative_to(ROOT.resolve()) and
            f.OUT.parent.resolve()==ROOT.resolve()/'docs'/'validation' and not f.OUT.is_symlink(),
            'No redirection of precise evidence')
    spec = (484,market.DOC,('monthly.csv',)) if name=='market' else (486,flow.DOC,('balances.csv','bounds.csv'))
    note = bundle.replica_pair(folders,spec)
    f.validate(note)
    if not f.OUT.exists():
        write_json(f.OUT,note)
    require(note==f.validate(),'Exact certificate and both replays must agree')
    return note


def verify_windows(market_report,flow_report,calendars):
    """Rebuild every available, pooled and paired support count from certified statuses."""
    require(set(calendars)=={'book','tail'},'Both date cohorts')
    for section,tables in calendars.items():
        main = section=='book'
        mt = market_report[section]
        require(tables and set(mt['tests'])==set(mt['roots'])==set(tables)==set(flow_report['cases']),
                'All design calendars')
        all_days = set(rep.SOURCES[section].DATES)
        ok = {}
        for label,status in tables.items():
            require(set(status)==all_days and set(status.values())<={'accepted','failed','blocked'},
                    'Each date, including the missing statuses')
            ok[label]={d for d,item in status.items() if item=='accepted'}
            require(len(ok[label])==mt['roots'][label]['n'],'Actual root count')
        common = set.intersection(*ok.values())
        require(len(common)==mt['paired'],'Whole-sample date overlap')
        for label,tests in mt['tests'].items():
            fields = market.QUANTITIES if main else ('steel',)
            for name,dates in market.WINDOWS.items():
                if (name=='extension')==main:
                    continue
                actual = len(set(dates)&ok[label])
                shared = len(set(dates)&common)
                for field in fields:
                    obs = tests[field+'_'+name]
                    joint = obs['intersection']
                    require(obs['available']['n']==actual and
                            ((joint is None) if actual==shared else
                             (joint is not None and joint['n']==shared)),'Market support by actual dates')
        for name,dates in flow.ALL.items():
            if (name=='extension')==main:
                continue
            for k,accepted in ok.items():
                require(flow_report['cases'][k][name]['n']==len(accepted&set(dates)),
                        'Exit window by actual dates')
            for group,report in flow_report['pools'].items():
                subset = [q for k,q in ok.items() if group=='both' or '_'+group+'_' in k]
                require(subset and report[name]['n']==len(set.intersection(*subset)&set(dates)),
                        'Exit intersection by actual dates')
    return True


def endpoints(summary):
    require(len(summary['book']['tests'])==len(summary['tail']['tests'])==24,
            'All two-depth designs required')
    return compact(summary)


def compact(summary):
    """No single month, overlapping-window mean or maximum error is released."""
    eligible = summary['book']['tests']
    names = list(eligible)
    count = len(names)
    require(count>0 and set(summary['tail']['tests'])==set(names),'Both cohorts')
    result = dict(designs=count,main_common=summary['book']['paired'],
                  late_common=summary['tail']['paired'],
                  accepted={key:len(arr) for key,arr in summary['passes'].items()})
    for key in market.QUANTITIES:
        rows = [z[key+'_all']['available'] for z in eligible.values()]
        full = [z for z in rows if z['n']==22]
        stats = dict(full=len(full))
        if full:
            good = []
            for row in full:
                plans = row['fits']
                ref = plans['direct']
                new = plans['kernel']
                good.append([x<y-market.EPS for x,y in zip(new['relative'],ref['relative'],strict=True)]
                             +[new['joint']<ref['joint']-market.EPS,new['robust'],row['zero']==0])
            stats.update(joint_better=sum(x[-3] for x in good),
                         robust=sum(x[-2] for x in good),
                         no_zero=sum(x[-1] for x in good),
                         components_better=[sum(x[j] for x in good) for j in range(4)],
                         high_min=min(x['beyond'] for x in full),high_max=max(x['beyond'] for x in full))
        result[key]=stats
    return result


def exits(report):
    """Pool branches only for the most permissive ex-post exclusion check."""
    r = report['pools']['both']['all']
    result = dict(dates=r['n'])
    if r['n']>=6:
        result.update(production_accepted=r['can_match'],outside=r['outside'],
                      exit_after_q=r['fixed_exit'],delivery_after_q=r['fixed_delivery'],
                      joint_only=r['strictly_joint'])
    return result


def bundle_paths(work):
    return {k:tuple(work/(k+v) for v in 'AB') for k in HOMES}


def build(base,work):
    sets = bundle_paths(work)
    cert_m = install(base,'market',sets['market'])
    cert_f = install(base,'flow',sets['flow'])
    _,calendars,_ = bundle.tree_sources(base,{k:rep.validate(k) for k in rep.SOURCES})
    verify_windows(cert_m,cert_f,calendars)
    short = bundle.build(base,{k:sets[k] for k in bundle.INPUTS})
    info = dict(scope='retrospective',studies={'484':endpoints(cert_m),'486':exits(cert_f),
                                             **short['studies']},
                private_audits={k:digest(pair[0]/'audit.json') for k,pair in sets.items()},
                sha256_lf=fingerprints([*rep.FILES,market.b.OUT,market.e.OUT,
                    *(Path(m.__file__).resolve() for m in
                      (bundle,market,flow,bundle.timing,bundle.covariance,bundle.parent,
                       bundle.denominator,bundle.horizon)),Path(__file__).resolve()]))
    return info


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--dest',type=Path)
    p.add_argument('--install',choices=('market','flow'))
    args = p.parse_args()
    if args.install:
        install(args.base,args.install,bundle_paths(args.work)[args.install])
        print(args.install,'verified in the authorized private copy')
    else:
        result = build(args.base,args.work)
        write_json(private_directory(args.dest)/'summary.json',result)
        print(result['studies']['484'],result['studies']['486'])
