"""Cross-check the local experiment and prepare a redacted portable receipt."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import structure_checks as design, switch_inherited, wealth_run, wealth_cross
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,rows)

ck = switch_inherited.check
sn = ck.sn
PLAN = ck.PLAN
RECEIPT = VERIFY/'lc_evidence_structure_20261219.json'
FILES = list(dict.fromkeys([*design.FILES,*switch_inherited.FILES,*wealth_run.FILES,
                            Path(__file__).resolve()]))
POINTS = ('fixed','children','old_bad','short_bad','inherited_bad')


def planned():
    n = Counter(fixed=164,children=2624,old_bad=462,short_bad=1,inherited_bad=2624)
    for k,_,_,draws in ck.jobs():
        n[k] += sum(map(len,draws))
    return dict(n)


def state(row):
    return np.array([float(row[f'state{i}']) for i in range(17)])


def summarize(k,parts):
    paths = k not in POINTS
    n = sum(v['visited'] for v in parts)
    fails = sum(v['failures'] for v in parts)
    return dict(visited=n,failures=fails,planned=planned()[k],
                paths=sum(v['paths'] for v in parts) if paths else None,
                rejected=sum(v['failed_histories'] for v in parts) if paths else None,
                domain=sum(v['domain'] for v in parts),max_raw=max(v['max_raw'] for v in parts),
                max_settlement=max(v['max_settlement'] for v in parts),
                scalar=max(v['max_independent'] for v in parts),checks=sum(v['checks'] for v in parts),
                first=min((v['earliest_h'] for v in parts if v['failures']),default=None),
                worst=dict(sum((Counter(v['by_worst']) for v in parts),Counter())),
                min_slack=min(min(v['minima'].values()) for v in parts),
                min_variance=min(v['min_variance'] for v in parts),
                max_inventory=max(v['max_inventory'] for v in parts),
                max_euler=[max(v['euler'][i] for v in parts) for i in range(4)],
                passed=n==planned()[k] and not fails)


def matching(base,folder,fit,old,job_map):
    prior = sn.locations(base)[2]
    shared = defaultdict(list)
    summary = defaultdict(list)
    dates,errors,closeups,paired = [],[],[],[]
    old_cases = defaultdict(list)
    for k,v in sn.visited(prior):
        if k.endswith('_bad'):
            old_cases[k].append(v)
    ref = read(sn.REF)
    cross = rows(prior/'研究表/cross.csv',ref['local_sha256']['cross.csv'])
    def key(r):
        return (r['kind'],r['group'],r['path'],r['h'])
    reference = {key(r):r for r in cross}
    A = prior/'独立验证_A'
    earlier = read(A/'index.json')['parts']
    atag = {k.replace('constant','inherited_bad'):k for k,p in earlier.items()
            if 'children' in p['stats']}
    for tag,name in atag.items():
        shared[tag] = [r for r in rows(A/name/'history.csv',earlier[name]['local_sha256']['history.csv'])
                       if r['kind']=='children']
    models = [sn.w.original(*sn.locations(base)[:2]),
              sn.w.load(*sn.locations(base)[:2],prior/'冻结投影_A')[0],
              ck.fit.load(base,folder/'冻结投影_S')[0]]
    require(models[0].p==models[1].p==models[2].p,'Different economics')
    for part,files,expected in [('独立验证_S',ck.FILES,set(job_map)|{'old_bad_000','short_bad_000'}),
                                ('原后继复核',switch_inherited.FILES,set(atag))]:
        root = folder/part
        index = read(root/'index.json')
        check_hashes(index,files)
        require(index['policy']==fit and set(index['parts'])==expected and
                index.get('plan',PLAN)==PLAN,'Changed rule or jobs')
        for tag,block in index['parts'].items():
            p = root/tag
            require(block==read(p/'audit.json') and block['policy']==fit['weights'] and
                    block['failures_sha256']==digest(p/'failures.json'),'Shard')
            data = rows(p/'history.csv',block['local_sha256']['history.csv'])
            failed = read(p/'failures.json')
            require(len(failed)==sum(v['accepted']=='False' for v in data),'Lost failure')
            badlog = {(r['kind'],r['path'],r['h'],r['arm']):r for r in failed}
            for k,stat in block['stats'].items():
                lines = [v for v in data if v['kind']==k]
                if k.endswith('_bad'):
                    targets = shared[tag] if tag in shared else old_cases[k]
                    for v,b in zip(lines,targets,strict=True):
                        require(np.array_equal(state(v),state(b)) and v['h']==b['h']
                                and v['innovation']==b['innovation'],'Mismatch in frozen points')
                        if k=='old_bad':
                            origin = reference[key(b)]
                            paired.append(dict(kind=b['kind'],group=int(b['group']),path=int(b['path']),
                                    h=int(b['h']),original=origin['old_passed']=='True',
                                    W=float(b['raw_max']),S=float(v['raw_max']),success=v['accepted']=='True'))
                else:
                    _,g,seed,draws = job_map[tag]
                    wealth_run.verify_rows(lines,draws,k,g,seed,old)
                bad = [v for v in lines if v['accepted']=='False']
                require(len(lines)==stat['visited'] and len(bad)==stat['failures'] and
                        max(float(v['raw_max']) for v in lines)==stat['max_raw'] and
                        max(float(v['settlement']) for v in lines)==stat['max_settlement'] and
                        all((v['accepted']=='True')==(
                            not v['domain'] and float(v['raw_max'])<=PLAN['raw'] and
                            float(v['settlement'])<=PLAN['settlement'] and
                            all(float(v[t])>0 for t in ck.sample.MARGINS)) for v in lines),'False gate')
                summary[k].append(dict(**stat,paths=len({v['path'] for v in lines}),
                    min_variance=min(float(v['variance']) for v in lines),
                    max_inventory=max(abs(float(v['I'])) for v in lines)))
                if k in POINTS:
                    continue
                for j,seq in enumerate(draws):
                    path = [r for r in lines if int(r['path'])==j]
                    hits = [r for r in path if r['accepted']=='False']
                    h0 = int(hits[0]['h']) if hits else None
                    prefix = (g if k=='turn' else g//10) if k in ('turn','release','short','suffix') else 0
                    dates.append(dict(kind=k,group=g,path=j,seed=seed,sign=int(seq[0]),prefix=prefix,
                                  visits=len(seq),failures=len(hits),first=h0,peak=max(float(v['raw_max']) for v in path)))
                    if not hits:
                        continue
                    for h in range(max(0,h0-1),min(len(path),h0+2)):
                        closeups.append(path[h])
                    for v in hits:
                        h = int(v['h'])
                        log = badlog[k,j,h,-1]
                        require(log['tape']==seq[:h+1].tolist() and len(log['raw'])==431,'Failure tape')
                        a,b,c = [wealth_cross.scalar(m,m.unpack_state(state(v))) for m in models]
                        gap = max(abs(x-c[1][e]) for e,x in log['raw'].items())
                        require(not c[0]['passed'] and gap<2e-12,'Independent failure reproduction')
                        errors.append(dict(kind=k,group=g,path=j,h=h,prefix=prefix,
                                    sign=int(seq[0]),after=h+1-prefix,worst=v['worst'],scalar_gap=gap,
                                    raw=float(v['raw_max']),decimal_gap=c[0]['decimal_gap'],
                                    old_at_S=a[0]['max_raw'],W_at_S=b[0]['max_raw'],
                                    cI_rel=float(v['cI_rel']),cF_rel=float(v['cF_rel']),
                                    E35_q=float(v['q_bond']),E35_I=c[0]['expected_sdf_I'],
                                    debt_I=float(v['state12']),slack=c[0]['min_slack']))
    stats = {k:summarize(k,v) for k,v in summary.items()}
    require(set(stats)==set(planned()) and all(d['visited']==d['planned'] for d in stats.values())
            and len(paired)==462 and sum(v['original'] for v in paired)==85,'Coverage')
    groups = []
    for k,h in sorted({(v['kind'],v['prefix']) for v in dates}):
        subset = [v for v in dates if v['kind']==k and v['prefix']==h]
        groups.append(dict(kind=k,prefix=h,paths=len(subset),
                           rejected=sum(bool(v['failures']) for v in subset),
                           failures=sum(v['failures'] for v in subset),
                           peak=max(v['peak'] for v in subset)))
    stats_bad = dict(n=len(errors),old_passes=sum(v['old_at_S']<=PLAN['raw'] for v in errors),
                     W_passes=sum(v['W_at_S']<=PLAN['raw'] for v in errors),
                     prefix_signs=dict(Counter(str(v['sign']) for v in errors)),
                     max_decimal_gap=max((v['decimal_gap'] for v in errors),default=0),
                     max_scalar_gap=max((v['scalar_gap'] for v in errors),default=0))
    tab = {'matched.csv':paired,'groups.csv':groups,'histories.csv':dates}
    if errors:
        tab.update({'exceptions.csv':errors,'neighbours.csv':closeups})
    return dict(samples=stats,groups=groups,exceptions=stats_bad,
        previously_only_W=sum(v['original'] and v['success'] for v in paired),
        passed=all(v['passed'] for v in stats.values())),tab


def validate(a):
    check_hashes(a,FILES)
    s = a['switch']
    require(a['design']==PLAN and not a['estimated'] and not a['global_solution'] and not a['replaced']
            and a['solo']['plan']==design.solo_recovery.PLAN and set(s['samples'])==set(planned()),
            'Scope')
    for kind,n in planned().items():
        r = s['samples'][kind]
        require(r['visited']==n==r['planned'] and r['min_slack']>0 and r['min_variance']>0
                and r['max_inventory']==0 and r['scalar']<2e-12
                and r['passed']==(r['max_raw']<=PLAN['raw'] and r['max_settlement']<=PLAN['settlement']
                                  and not r['domain'] and not r['failures']),'Validation gates')
    require(s['passed']==all(v['passed'] for v in s['samples'].values()) and
            sum(v['failures'] for v in s['samples'].values())==s['exceptions']['n'],'Acceptance')
    return a


def run(base,folder):
    hashes = fingerprints(FILES)
    out = private_directory(folder/'汇总复核')
    a = read(folder/'实物与识别/audit.json')
    check_hashes(a,design.FILES)
    require(a['solo']==digest(folder/'单参数/audit.json') and all(
        digest(folder/'实物与识别'/k)==v for k,v in a['local_sha256'].items()),'Changed tables')
    solo = design.solo(folder/'单参数')
    fit = ck.fit.load(base,folder/'冻结投影_S')[1]
    require(fit['cache']==digest(folder/'切换配点/index.json'),'Cache mismatch')
    sn.load(folder/'切换配点')
    old = ck.wp.prior(sn.locations(base)[2]/'原政策复现/corners/history.csv')
    s,tables = matching(base,folder,fit,old,{f'{k}_{g:03d}':(k,g,seed,seq) for k,g,seed,seq in ck.jobs()})
    reports = ['实物与识别/audit.json','单参数/audit.json','原后继复核/index.json','独立验证_S/index.json']
    record = dict(sha256_lf=hashes,design=PLAN,freeze=fit,switch=s,site=a['site'],material=a['material'],
                  load=a['load'],observation=a['observation'],solo=solo,estimated=False,
                  replaced=False,global_solution=False,index=[digest(folder/p) for p in reports])
    validate(record)
    return finish(out,record,tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','folder'):
        cli.add_argument('--'+arg,type=Path)
    args=cli.parse_args()
    result=run(args.base,args.folder) if args.base and args.folder else validate(read(RECEIPT))
    print({k:v['failures'] for k,v in result['switch']['samples'].items()})
