"""#576. Validate every #575 pair against the original #558 receipts before scoring."""
import argparse
import json
import sys
from pathlib import Path

from . import (delivery_worker as src, delivery_worker_verify as independent,
               delivery_worker_market as market, delivery_memory_report as previous,
               delivery_lag_physical as flows)
from .record import ROOT, read, require, fingerprints, check_hashes, digest, write_json, private_directory
from .delivery_history_release import validate_counts

REG = ROOT/'references/lc_evidence_delivery_worker_report_20261226.json'
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_worker_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*independent.FILES,*market.FILES,*previous.FILES,
                            *flows.FILES,REG,Path(__file__).resolve()]))
RULES = tuple(src.src.old.h.r.keys())
PEAKS = ('limit','raw','scaled','initial','worker_dynamic_error','worker_leaf_error')


def certify(path,history,lane):
    p = path/'index.json'
    a,b = read(p),read(path/'review.json')
    expected = src.pairs(lane)
    require(a==dict(id=575,history=history,sha256_lf=fingerprints(src.FILES),lane=lane,items=a['items'])
            and b==dict(first=digest(p),edition='B',sha256_lf=fingerprints(independent.FILES),items=b['items'])
            and all([(z['day'],z['pair']) for z in w['items']]==expected for w in (a,b)),
            'Every original pair in the same order and both authenticated methods')
    return dict(zip(expected,zip(a['items'],b['items'],strict=True),strict=True))


def stats(items):
    require(len(items)==176,'Complete joint register')
    retained = repaired = dynamic = leaf = either = 0
    peaks = {k:[] for k in PEAKS}
    for a,b in items:
        require(src.accepted(a,b['checks'])==b['passed'],'Verification decision')
        if not b['passed']:
            continue
        retained += int(a['preserved'])
        repaired += int(not a['preserved'])
        peaks['limit'].append(a['limit'])
        for z in b['checks']:
            peaks['limit'].append(z['limit'])
            for k in PEAKS[1:]:
                peaks[k].append(z['scan'][k])
        dyn,end = [any(z['scan'][k] for z in b['checks'])
                   for k in ('worker_dynamic_binding','worker_leaf_binding')]
        dynamic += int(dyn)
        leaf += int(end)
        either += int(dyn or end)
    n = retained+repaired
    return dict(attempts=176,previously_valid=sum(int(a['preserved']) for a,b in items),
                retained=retained,repaired=repaired,accepted=n,failed=176-n,branches=18720*n,
                dynamic_pairs=dynamic,terminal_pairs=leaf,either_pairs=either,
                maximum={k:max(v,default=None) for k,v in peaks.items()})


def relabel(data):
    if isinstance(data,dict):
        keys = {('575' if k=='571' else k):relabel(v) for k,v in data.items()}
        require(len(keys)==len(data),'Unique labels')
        return keys
    return data


def evaluate(base,i,m,edition):
    label = f'i{i}_{m}'
    t,source,stamp,_,terms = src.src.prepare(base,i,m,edition)
    archive,prior = previous.attest(base,i,m,stamp)
    root = base/'工人制约575'
    _,info = src.src.old.a.setup(base.parent,base,edition,i,m)
    panel = previous.score.seq.market.panel(base.parent,edition)
    indexes = {}
    for lane in range(2):
        indexes.update(certify(src.src.path(root,i,m,lane),stamp,lane))
    seen = set()
    inventory = {d:{} for d in src.src.DAYS}
    ledger = []
    def loader(d,k):
        require((d,k) not in seen,'One decision per representative')
        seen.add((d,k))
        key,x,v = source(d,k)
        original = src.src.path(archive,i,m,k%2)/d/f'pair{k}'
        a,b = indexes[d,k]
        path = src.src.path(root,i,m,k%2)/d/f'pair{k}'
        require(digest(original/'audit.json')==prior[d,k]['receipt'] and
                digest(path/'audit.json')==a['receipt'] and digest(path/'check.json')==b['receipt'],
                'Original and revised trial and independent verification are signed')
        first,w = src.src.load(t,original,key,False)
        meta = src.key_for(key,first,original)
        rec,decision = src.load(t,path,key,meta,w,False)
        verified = read(path/'check.json')
        require(first['passed']==prior[d,k]['passed']==a['preserved']==rec['preserved']
                and b['passed']==verified['passed']==src.accepted(rec,verified['checks']),
                'No changed failure or missing representative')
        ledger.append((rec,verified))
        if not b['passed']:
            return None
        X,V = decision
        src.src.identity(t,x[0][0],X[0][0],terms[d]['response']['nearest']['control'])
        inventory[d][k] = flows.collect(t,x,v,X,V,key['layer'])
        return x,v,X,V
    scored = previous.score.score(t,loader,info,panel,base)
    require(seen==set(indexes)==set(prior),'Registered witness coverage')
    audit = stats(ledger)
    prices = market.summarize(base,i,m,scored,terms)
    physical = relabel(flows.summary(inventory,scored,panel))
    row = dict(audit=audit,market=prices,stock=physical)
    receipt = dict(summary=row,sha256_lf=fingerprints(FILES),history=stamp,
                   reviewed=[digest(src.src.path(root,i,m,lane)/'review.json') for lane in (0,1)])
    dest = base/'工人核查576'/label/edition/'audit.json'
    if not dest.exists():
        write_json(private_directory(dest.parent)/dest.name,receipt)
    require(read(dest)==receipt,'Unchanged signed report')
    return receipt


def check_audit(a):
    n = a['accepted']
    retained,old = a['retained'],a['previously_valid']
    require(set(a)=={'attempts','previously_valid','retained','repaired','accepted','failed','branches',
                     'dynamic_pairs','terminal_pairs','either_pairs','maximum'}
            and all(type(v) is int and v>=0 for k,v in a.items() if k!='maximum')
            and n+a['failed']==a['attempts']==176 and n==retained+a['repaired']
            and retained<=old<=176 and a['repaired']<=176-old and a['branches']==n*18720
            and max(a['dynamic_pairs'],a['terminal_pairs'])<=a['either_pairs']<=n
            and a['either_pairs']<=a['dynamic_pairs']+a['terminal_pairs'],'Paired verification counts')
    require(set(a['maximum'])==set(PEAKS),'Registered maxima')
    for k,x in a['maximum'].items():
        limit = src.RAW if k=='limit' else src.src.verify.ck.threshold(k)
        require((type(x) in (int,float) and 0<=x<=limit) if n else x is None,'No relaxed gate')


def portable(item):
    check_hashes(item,FILES)
    require(set(item)=={'id','groups','sha256_lf'} and item['id']==read(REG)['id']==576 and
            set(item['groups'])=={f'i{i}_{m}' for i,m in RULES},'Original four regulations')
    for group in item['groups'].values():
        require(set(group)=={'market','audit','stock'},'Only aggregate records')
        check_audit(group['audit'])
        m,z,n = group['market'],group['stock'],group['audit']['accepted']
        validate_counts(m)
        validate_counts(z)
        c = m['common_months']
        require(z['expected']==m['targets']==22 and z['covered']==c and m['family']==575
                and 22-c==m['missing_months']==z['missing'] and max(0,n-154)<=c<=n//8
                and (n==176)==(z['diagnostics'] is not None) and (n==176)==('full_window' in m),
                'Same complete months, no partial score')


def release(base):
    require(not base.resolve().is_relative_to(ROOT),'Private evidence')
    proof = fingerprints(FILES)
    groups = {}
    for i,m in RULES:
        a,b = (evaluate(base,i,m,v) for v in 'AB')
        require(a==b,'Independent rereading and identical market conditions')
        groups[f'i{i}_{m}'] = a['summary']
        print('Checked #576',i,m,a['summary']['audit']['accepted'],file=sys.stderr,flush=True)
    require(proof==fingerprints(FILES),'No source changes')
    item = dict(id=576,groups=groups,sha256_lf=proof)
    portable(item)
    return item


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Licensed working directory required to run')
    output = release(args.base) if args.base else read(PUBLIC)
    portable(output)
    if args.check:
        require(output==read(PUBLIC),'Frozen verification summary')
        print('Verified #576','authorized' if args.base else 'portable')
    else:
        print(json.dumps(output,indent=2,allow_nan=False))
