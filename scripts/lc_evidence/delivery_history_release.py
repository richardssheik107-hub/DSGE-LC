"""#539. Public counts from complete #532 trials, #533 audits and paired #538 reports."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

from . import (delivery_history_report as report, delivery_history_counts as counts,
               delivery_history_directions as directions)
from . import (delivery_history_boxes as boxes, delivery_history_clock as clock,
               delivery_history_bridge as bridge, delivery_history_split as split)
from .record import ROOT, read, check_hashes, digest, fingerprints, require

REG = ROOT/'references/lc_evidence_delivery_history_release_20261226.json'
FILES = list(dict.fromkeys([*report.FILES,*boxes.FILES,*clock.FILES,*clock.deletion.FILES,
                            *bridge.FILES,*split.FILES,REG,Path(__file__).resolve(),
                            *[Path(mod.__file__).resolve() for mod in (counts,directions)],
                            *[ROOT/f'references/lc_evidence_delivery_history_{q}_20261226.json'
                              for q in ('counts','directions')]]))
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_history_release_20261226.json'
CASES = tuple(product((1,3),('free','near'),('ratio','level')))


def validate_counts(q):
    if isinstance(q,dict):
        for k,v in q.items():
            require(k.isascii() and len(k)<=80 and (k in directions.QUADRANTS or all(a.isalnum() or a=='_' for a in k))
                    and not (len(k)>=6 and k.isdigit()),'Aggregate metric key')
            validate_counts(v)
    else:
        require(q is None or (type(q) is int and 0<=q<10**9) or q in ('positive','negative','zero'),
                'Only aggregate counts or signs')


def crosscheck(verify,first,result,receipt,ix,mode,denom,anchor):
    tag = receipt['tag']
    require((tag['edition'],tag['ix'],tag['mode'],tag['denom'])==('B',ix,mode,denom)
            and (receipt['review'] is not None)==first['passed']
            and receipt['review']==result,'Independent review corresponds to trial')
    if not first['passed']:
        return
    require(verify['passed']==result['passed'] and result['denom']==denom
            and result['cover']==first['key']['amount'],'Measured reference')
    stock = result['stock']
    q = stock['denominator']
    gap = stock['end_stock']-result['cover']*q
    norm = max(abs(gap),abs(gap/q),abs(gap/anchor),result['limit'])
    old = first['scores']
    require(old['raw']==gap and old['ratio']==gap/q and old['scaled']==gap/anchor
            and old['root']==result['limit'] and old['limit']==norm<=report.src.P['required'],
            'Original target in units, per denominator and per anchor')


def audit_group(archive,review,dest,ix,mode,denom):
    src,verify = report.src,report.replay
    folder = src.root_folder(archive,ix,mode,denom)
    rev = src.root_folder(review,ix,mode,denom)
    trials = verify.accepted(archive,review,ix,mode,denom)
    a = report.compare(dest,ix,mode,denom)
    require(a['source']==digest(folder/'index.json') and a['verified']==digest(rev/'index.json')
            and len(trials)==26,'Current frozen inputs')
    missing = {m:('independent_recheck' if z['covered'] else 'original')
               for m,(z,_,_) in trials.items() if not z['passed']}
    require(a['missing']==missing and set(a['details'])==set(trials)-set(missing),
            'No dropped months or replacement witnesses')
    t,info,proof,_,_ = src.initialize(archive.parent.parent,archive.parent,ix,mode,'B')
    first_index = read(folder/'index.json')
    require(set(trials)==set(info) and all(first_index[k]==v for k,v in proof.items()),
            'Paired data and frozen model')
    checked = []
    for m,(status,first,result) in trials.items():
        require(first['key']['month']==m and first['key']['amount']==info[m]['amount']
                and first['key']['dates']==info[m]['dates'],'Same opening and observation dates')
        crosscheck(status,first,result,read(rev/m/'audit.json'),ix,mode,denom,t.m.c0.q)
        if 'artifact' in first:
            require(digest(folder/m/'solution.npz')==first['artifact'],'Frozen binary digest')
        if status['passed']:
            require(result['passed'] and not result['failed'] and first['artifact']
                    and result['denom']==denom and result['cover']==first['key']['amount']
                    and result['scan']['branches']==74896,'Original full tree')
            for metric in ('raw','scaled'):
                x = result['scan'][metric]
                require(math.isfinite(x) and 0<=x<=src.P['required']
                        and x==first['scan'][metric],'Original residual tolerances')
            checked.append(result)
    audit = dict(trials=len(trials),accepted_first=sum(z[0]['covered'] for z in trials.values()),
                 confirmed=len(checked),branches=sum(z['scan']['branches'] for z in checked),
                 **{f'max_{k}':max((z['scan'][k] for z in checked),default=None) for k in ('raw','scaled')})
    first_terms,second_terms = (split.run(archive.parent.parent,archive.parent,ix,mode,denom,v)
                                for v in 'AB')
    require(first_terms==second_terms,'Same decomposition under both source editions')
    stats = dict(measurement=counts.summary(a),market=directions.summary(a),
                 deletion=clock.summary(a),physical=bridge.summary(a),accounting=first_terms)
    validate_counts(stats)
    return dict(audit=audit,**stats)


def build(base):
    require(read(REG)['id']==539,'Registered release')
    stamp = fingerprints(FILES)
    rows = {f'i{i}_{m}_{d}':audit_group(base/'历史均衡532',base/'历史复验533',base/'同窗历史538',i,m,d)
            for i,m,d in CASES}
    require(fingerprints(FILES)==stamp,'No changed source')
    mechanical = boxes.run(base.parent,base)
    require(mechanical.pop('replicas_match') and mechanical.pop('id')==540,'Dated interval checks')
    return dict(id=539,sha256_lf=stamp,intervals=mechanical,groups=rows)


def portable(a):
    check_hashes(a,FILES)
    validate_counts(a['intervals'])
    require(a['id']==539 and set(a)=={'id','sha256_lf','intervals','groups'}
            and set(a['groups'])=={f'i{i}_{m}_{d}' for i,m,d in CASES},'All registered cases')
    for row in a['groups'].values():
        require(set(row)=={'audit','market','measurement','deletion','physical','accounting'},
                'No private metadata')
        validate_counts({k:v for k,v in row.items() if k!='audit'})
        q = row['audit']
        require(set(q)=={'trials','accepted_first','confirmed','branches','max_raw','max_scaled'}
                and 0<=q['confirmed']<=q['accepted_first']<=q['trials']==26
                and q['branches']==74896*q['confirmed'],'Trial accounting')
        for k in ('max_raw','max_scaled'):
            require((q[k] is None if not q['confirmed'] else 0<=q[k]<=report.src.P['required']),
                    'Numerical tolerances')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,help='Authorized workspace containing frozen solutions and reports')
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'To generate counts provide an authorized workspace')
    record = build(args.base) if args.base else read(PUBLIC)
    portable(record)
    if args.check:
        require(read(PUBLIC)==record,'Same public aggregate')
        print('Checked #539', 'authorized' if args.base else 'portable')
    else:
        print(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False))
