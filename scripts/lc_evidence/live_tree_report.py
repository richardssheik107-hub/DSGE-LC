"""Read the direct conditional trees and an independent all-sign check on fixed node samples."""
import argparse
from pathlib import Path
from . import live_tree_verify as audit,live_tree_run as r
from .record import VERIFY,read,require,write_json,check_hashes,fingerprints,private_directory,finish,digest

P = r.P
FILES = list(dict.fromkeys([*audit.FILES,*r.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_live_tree_20261225.json'


def collect(run,local,parts,folder,dest):
    private_directory(dest)
    summary,local_rows = [],[]
    signed = []
    for i in P['ids']:
        for name in P['closure']:
            t = r.tr.Tree(run,local,parts,i,name)
            stored = []
            for depth in P['depths']:
                path = folder/f'c{i:03}'/name/f'd{depth}'
                if (path/'failure.json').is_file():
                    meta = read(path/'failure.json')
                    check_hashes(meta,r.FILES)
                    stored.append(dict(depth=depth,exception=meta['error'],passed=False))
                    break
                meta = read(path/'audit.json')
                v = audit.verify(t,path)
                require(v['verified'] and v['recorded_passed']==v['passed'],'Independent audit '+str(path.name))
                localfile = dest/f'{i}_{name}_{depth}.json'
                write_json(localfile,v)
                signed.append(digest(localfile))
                raw = max(r['raw'] for r in meta['levels'])
                scaled = max(r['scaled'] for r in meta['levels'])
                accounts = max(r['ledger'] for r in meta['levels'])
                floor = min(r['minimum'] for r in meta['levels'])
                settlement = max(r['settlement'] for r in meta['levels'])
                bad = [r['nonpositive'] for r in meta['levels']]
                current = meta['root']
                stored.append(dict(depth=depth,passed=meta['passed'],file=meta['artifact'],
                              raw=raw,scaled=scaled,accounts=accounts,minimum=floor,settlement=settlement,
                              infeasible=bad,spot=current['spot'],forward=current['forward'],
                              q=current['q'],upstream=current['inv'],down=current.get('down'),
                              sampled=v['sampled'],expanded=v['expanded'],sample_ok=v['sample_passed'],
                              audit=max(d for q in v['levels'] for d in q['differences'].values()),
                              discrepancy=v['root_difference'],iterations=len(meta['trace'])-1))
                local_rows.append(dict(case=i,closure=name,depth=depth,raw=raw,scaled=scaled,
                                  accounts=accounts,floor=floor,total=sum(bad),passed=v['passed']))
                if not meta['passed']:
                    break
            summary.append(dict(case=i,closure=name,policy=t.artifact,attempts=stored))
            print(i,name,len(stored),stored[-1]['passed'],flush=True)
    info = dict(sha256_lf=fingerprints(FILES),plan=P,summary=summary,signed=signed,
                active_terminal=False,estimated=False)
    return finish(dest,info,{'direct.csv':local_rows})


def validate(x):
    check_hashes(x,FILES)
    combos = [(i,name) for i in P['ids'] for name in P['closure']]
    require(x['plan']==P and not x['estimated'] and not x['active_terminal'] and
            [(row['case'],row['closure']) for row in x['summary']]==combos,'Inventory')
    count = 0
    for entry in x['summary']:
        a = entry['attempts']
        require(1<=len(a)<=5 and [u['depth'] for u in a]==list(range(1,len(a)+1))
                and all(u['passed'] for u in a[:-1]) and (not a[-1]['passed'] or len(a)==5),
                'First failure and horizon')
        for u in a:
            if 'exception' in u:
                require(not u['passed'],'Exception status')
                continue
            count += 1
            require(u['passed']==(max(u['raw'],u['scaled'],u['accounts'])<=1.e-8
                    and u['minimum']>0 and u['settlement']<=1.e-12)
                    and (u['minimum']>0)==(sum(u['infeasible'])==0)
                    and (not u['passed'] or u['sample_ok']),'Separate numeric and physical criteria')
    require(count==len(x['signed']),'Independent results')
    return x


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ['run','local','folder','dest']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--parts',type=int,required=True)
    p.add_argument('--public',action='store_true')
    args = vars(p.parse_args())
    public = args.pop('public')
    result = validate(collect(**args))
    if public:
        write_json(OUT,result)
