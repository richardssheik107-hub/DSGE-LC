"""#560. Compare on the same dates and verify both copies of every diagnostic."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

from . import delivery_memory_solve as src, delivery_memory_score as score
from .delivery_history_release import validate_counts
from .delivery_update_report import coverage
from .record import ROOT, read, require, fingerprints, digest, private_directory, check_hashes, write_json

REG = ROOT/'references/lc_evidence_delivery_memory_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*score.FILES,ROOT/'scripts/lc_evidence/delivery_update_report.py',ROOT/'scripts/lc_evidence/delivery_history_release.py',
                            REG,Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_memory_report_20261226.json'


def attest(base,ix,mode,stamp):
    root = base/'开盘扰动558'
    sealed = {}
    for lane in range(2):
        p = src.path(root,ix,mode,lane)
        a,b = read(p/'index.json'),read(p/'review.json')
        entries = a['items']
        require(a==dict(**stamp,lane=lane,items=entries) and
                [(z['day'],z['pair']) for z in entries]==[(d,k) for d in src.DAYS for k in range(lane,8,2)]
                and b==dict(first=digest(p/'index.json'),edition='B',accepted=sum(z['passed'] for z in entries)),
                'Original complete pair order and independent acceptance')
        sealed.update({(z['day'],z['pair']):z for z in entries})
    return root,sealed


def evaluate(base,ix,mode,edition):
    t,source,stamp,news,terms = src.prepare(base,ix,mode,edition)
    root,sealed = attest(base,ix,mode,stamp)
    _,info = src.old.a.setup(base.parent,base,edition,ix,mode)
    panel = score.seq.market.panel(base.parent,edition)
    seen,scans,retries = set(),[],[]
    def loader(d,k):
        require((d,k) in sealed and (d,k) not in seen,'Every root pair visited once')
        seen.add((d,k))
        key,x,v = source(d,k)
        p = src.path(root,ix,mode,k%2)/d/f'pair{k}'
        item = sealed[d,k]
        require(digest(p/'audit.json')==item['receipt'],'Frozen solution receipt')
        row,new = src.load(t,p,key,False)
        require(row['passed']==item['passed'],'Unchanged acceptance')
        retries.append(int(row['steps'][-1]['label']=='retry'))
        if new is None:
            return None
        X,V = new
        src.identity(t,x[0][0],X[0][0],terms[d]['response']['nearest']['control'])
        scans.extend(z['scan'] for z in row['steps'][-1]['checks'])
        return x,v,X,V
    result = score.score(t,loader,info,panel,base)
    require(seen==set(sealed) and len(seen)==176 and
            len(scans)==2*sum(z['passed'] for z in sealed.values()),'Preserve every classified root')
    n = dict(attempts=176,retries=sum(retries),accepted=len(scans)//2,
             branches=sum(z['branches'] for z in scans),
             **{'max_'+k:max((z[k] for z in scans),default=None) for k in ('initial','raw','scaled')})
    note = dict(scored=result,audit=n,sha256_lf=fingerprints(FILES),local=stamp['local'])
    home = base/'历史核验560'/f'i{ix}_{mode}'/edition
    p = home/'audit.json'
    if not p.exists():
        write_json(private_directory(home)/p.name,note)
    require(read(p)==json.loads(json.dumps(note,allow_nan=False)),'Reproduced private ledger')
    on_face = sum(bool(np.any(np.abs(r['response']['nearest']['unit_control'])>=1.-1.e-11))
                  for r in terms.values())
    return note,dict(**src.support.summary(terms),on_tangent_face=on_face)


def release(base):
    stamp = fingerprints(FILES)
    out = {}
    for i,m in src.old.h.r.keys():
        (a,tan),(b,check) = [evaluate(base,i,m,v) for v in 'AB']
        require(a==b and tan==check,'Same frozen solution and observations')
        out[f'i{i}_{m}'] = dict(audit=a['audit'],market=score.summary(a['scored']),tangent=tan)
        print('Verified',i,m,a['audit']['accepted'],file=sys.stderr,flush=True)
    require(stamp==fingerprints(FILES),'Unchanged equations and scoring')
    return dict(id=560,sha256_lf=stamp,groups=out)


def portable(a):
    check_hashes(a,FILES)
    require(set(a)=={'id','groups','sha256_lf'} and a['id']==read(REG)['id']==560 and
            set(a['groups'])=={f'i{i}_{m}' for i,m in src.old.h.r.keys()},'Registered groups')
    for v in a['groups'].values():
        require(set(v)=={'audit','tangent','market'},'Only whole windows')
        validate_counts(v['market'])
        validate_counts(v['tangent'])
        z,r = v['audit'],v['tangent']
        coverage(v['market'],z['accepted'],score,'conditioning_fit')
        require(set(r)=={'targets','reachable','separated','gray','rank_two','plan_outside',
                         'basis_outside','on_tangent_face'} and all(type(q) is int and 0<=q<=22 for q in r.values())
                and r['targets']==sum(r[k] for k in ('reachable','separated','gray'))==22 and
                set(z)=={'attempts','retries','accepted','branches','max_initial','max_raw','max_scaled'}
                and 0<=z['retries']<=z['attempts']==176 and 0<=z['accepted']<=176
                and z['branches']==18720*z['accepted'],'Complete registered designs')
        for k in ('initial','raw','scaled'):
            x = z['max_'+k]
            require((0<=x<=src.old.a.ck.threshold(k) if z['accepted'] else x is None),'Original gates')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    require(args.base or args.check,'Authorized inputs required for new results')
    p = release(args.base) if args.base else read(PUBLIC)
    portable(p)
    if args.check:
        require(p==read(PUBLIC),'Original public data unchanged')
        print('Verified #560','authorized' if args.base else 'portable')
    else:
        print(json.dumps(p,indent=2,ensure_ascii=False,allow_nan=False))
