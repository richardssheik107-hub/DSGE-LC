"""Read the same #550 decisions for market, accounting and predecessor checks."""
import argparse
import json
import sys
from pathlib import Path

from . import (delivery_update as src, delivery_update_score as price,
               delivery_update_prior as prior, delivery_update_stock as stock)
from .delivery_history_release import validate_counts
from .record import ROOT, read, digest, fingerprints, check_hashes, private_directory, require, write_json

REG = ROOT/'references/lc_evidence_delivery_update_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*price.FILES,*prior.FILES,*stock.FILES,
                            ROOT/'scripts/lc_evidence/delivery_history_release.py',
                            REG,Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_update_report_20261226.json'


def full(items):
    return {d:[group[k] for k in range(8)] if len(group)==8 else None for d,group in items.items()}


def numerical(scans,attempts,retries):
    return dict(attempts=attempts,accepted=len(scans),retries=retries,
                **{k:sum(x[k] for x in scans) for k in ('branches','full_branches','opening_histories')},
                **{'max_'+k:max((x[k] for x in scans),default=None) for k in ('initial','raw','scaled')})


def evaluate(base,ix,mode,edition):
    t,source,stamp,info,panel = src.system(base,ix,mode,edition)
    root = base/'公告更新550'
    sealed,indices = {},{}
    for lane in range(2):
        p = src.group(root,ix,mode,lane)
        a,b = read(p/'index.json'),read(p/'review.json')
        entries = a['items']
        require(a==dict(**stamp,lane=lane,items=entries) and
                [(z['day'],z['pair']) for z in entries]==[(d,k) for d in src.DAYS for k in range(lane,8,2)]
                and b==dict(first=digest(p/'index.json'),edition='B',accepted=sum(z['passed'] for z in entries)),
                'Original complete pair order and independent acceptance')
        sealed.update({(z['day'],z['pair']):z for z in entries})
        indices[str(lane)] = b
    seen = set()
    scans,retries = [],[]
    parents,inventory = ({d:{} for d in src.DAYS} for _ in range(2))
    def loader(d,k):
        require((d,k) in sealed and (d,k) not in seen,'Every child forest loaded once')
        seen.add((d,k))
        key,x,v = source(d,k)
        p = src.group(root,ix,mode,k%2)/d/f'pair{k}'
        item = sealed[d,k]
        require(digest(p/'audit.json')==item['receipt'],'Child receipt')
        row,new = src.load(t,p,x,v,key,False)
        require(row['passed']==item['passed'],'Original acceptance')
        retries.append(int(row['steps'][-1]['label']=='retry'))
        if new is None:
            return None
        X,V = new
        j,r = key['layer'],key['ratio']
        scans.append(row['steps'][-1]['review']['scan'])
        parents[d][k] = prior.inspect(t,x,v,X,V,j,r)
        inventory[d][k] = stock.inspect(t,x,v,X,V,j,r)
        require(parents[d][k]['pair']==inventory[d][k]['representative']==k,'Paired decision and root')
        return x,v,X,V
    scored = price.score(t,loader,info,panel,base)
    require(seen==set(sealed) and len(seen)==176,'No selective omissions')
    report = dict(scored=scored,parents=parents,stock=inventory,indices=indices,sha256_lf=fingerprints(FILES),
                  audit=numerical(scans,len(seen),sum(retries)))
    p = base/'公告复查556'/f'i{ix}_{mode}'/edition/'audit.json'
    if not p.exists():
        write_json(private_directory(p.parent)/p.name,report)
    require(read(p)==json.loads(json.dumps(report,allow_nan=False)),'Same private report')
    return report


def release(base):
    stamp = fingerprints(FILES)
    groups = {}
    for i,m in src.old.h.r.keys():
        a,b = [evaluate(base,i,m,v) for v in 'AB']
        require(a==b,'Same signed inputs and all original diagnostics')
        groups[f'i{i}_{m}'] = dict(audit=a['audit'],market=price.summary(a['scored']),
                                     inventory=stock.summary(full(a['stock'])),parent=prior.summary(full(a['parents'])))
        print('Replicated',i,m,flush=True,file=sys.stderr)
    require(stamp==fingerprints(FILES),'Frozen code')
    return dict(id=556,groups=groups,sha256_lf=stamp)


def coverage(market,accepted,module,extra):
    require(type(accepted) is int and 0<=accepted<=176 and
            set(market)=={'targets','common_months','arms','contrasts',extra}
            and market['targets']==22,'All eight pairs needed per month')
    low,high,n = max(0,accepted-7*22),accepted//8,market['common_months']
    if n is None:
        require(low<module.release.MIN_OBSERVATIONS and
                all(market[k] is None for k in ('arms','contrasts',extra)),'Suppress all tiny panels')
        return
    require(type(n) is int and max(low,module.release.MIN_OBSERVATIONS)<=n<=high and
            set(market['arms'])==set(module.ARMS) and
            set(market['contrasts'])=={a+'_to_'+b for a,b in module.CONTRASTS} and
            isinstance(market[extra],dict) and market[extra],'Complete supported common panel')
    for arm in market['arms'].values():
        require(0<=arm['price_up']<=n and 0<=arm['stock_down']<=n and
                sum(arm['price_output_quadrants'].values())==n and
                set(arm['scopes'])==set(module.SCOPES),'Each arm must use the whole panel')
        for r in arm['scopes'].values():
            for k in ('direction_hits','days_any_branch','days_all_branches'):
                require(set(r[k])==set(module.release.GROUPS) and
                        all(type(x) is int and 0<=x<=n for x in r[k].values()),'Valid hit counts')
    require(all(set(z)==set(module.SCOPES) for z in market['contrasts'].values()),'Paired market losses')


def portable(a):
    check_hashes(a,FILES)
    require(set(a)=={'id','groups','sha256_lf'} and a['id']==read(REG)['id']==556 and
            set(a['groups'])=={f'i{i}_{m}' for i,m in src.old.h.r.keys()},'Registered groups')
    for v in a['groups'].values():
        require(set(v)=={'audit','parent','market','inventory'},'Only whole windows')
        validate_counts({k:z for k,z in v.items() if k!='audit'})
        z = v['audit']
        n = z['accepted']
        coverage(v['market'],n,price,'decomposition')
        h,p = v['inventory'],v['parent']
        c = h['covered']
        require(p['complete']==c and h['expected']==p['months']==22 and
                p['missing']==h['missing']==22-c and p['suppressed']==int(c<22) and
                (c if c>=price.release.MIN_OBSERVATIONS else None)==v['market']['common_months']
                and max(0,n-154)<=c<=n//8,'Physical, parent and market coverage must agree')
        if c==22:
            require(p['parents']==232 and p['pairs']==176 and h['diagnostics'] is not None and
                    all(set(p[key])==set(prior.LABELS) for key in prior.MODES) and
                    all(p['control'][k]['parents']==0 for k in prior.LABELS),'Authenticated parent control')
        late,remainder = divmod(z['opening_histories']-32*n,480)
        require(set(z)==set(numerical([],0,0)) and 0<=z['retries']<=z['attempts']==176
                and remainder==0 and 0<=late<=8 and 0<=n-late<=168
                and z['branches']==9344*n-128*late and z['full_branches']==139776*n-512*late,
                'Ordinary and delayed histories match the evaluation ledger')
        for k in ('initial','raw','scaled'):
            x = z['max_'+k]
            require((0<=x<=src.old.a.ck.threshold(k) if n else x is None),'No relaxed thresholds')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--check',action='store_true')
    opts = parser.parse_args()
    require(opts.base or opts.check,'New evaluations require the private study')
    item = release(opts.base) if opts.base else read(PUBLIC)
    portable(item)
    if opts.check:
        require(item==read(PUBLIC),'Confirmed aggregate')
        print('Verified #556','authorized' if opts.base else 'portable')
    else:
        print(json.dumps(item,indent=2,allow_nan=False,ensure_ascii=False))
