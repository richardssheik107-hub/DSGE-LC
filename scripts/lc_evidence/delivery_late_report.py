"""#563. Keep the five-month economic outcomes out of the numerical report."""
import argparse
from pathlib import Path
import json
from . import delivery_late as src, delivery_late_score as score
from .record import ROOT, read, require, digest, check_hashes, fingerprints, private_directory, write_json

PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_late_report_20261226.json'
REG = ROOT/'references/lc_evidence_delivery_late_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*score.FILES,REG,Path(__file__).resolve()]))


def evaluate(base,ix,mode,edition):
    path = base/'延长实物562'/f'i{ix}_{mode}'
    t,obtain,stamp,inputs = src.setup(base,ix,mode,edition)
    clock = src.data.check(base.parent,edition)
    require(set(clock)==set(inputs),'Publication sequence for every target')
    outcomes = src.data.outcomes(base.parent,edition)
    first,review = read(path/'index.json'),read(path/'review.json')
    seq = first['items']
    require(first==dict(**stamp,items=seq) and [(z['day'],z['pair']) for z in seq]==[
        (d,k) for d in src.old.a.tail.DATES for k in range(8)] and
        review==dict(edition='B',first=digest(path/'index.json'),early=sum(z['early']['passed'] for z in seq),
                     late=sum(bool(z['late'] and z['late']['passed']) for z in seq)),
        'Frozen nominal and updated inputs')
    items = {(z['day'],z['pair']):z for z in seq}
    seen = set()
    early,late = [],[]
    def loader(d,k):
        require((d,k) not in seen,'No duplicate paths')
        seen.add((d,k))
        z,tree = obtain(path,d,k,'read')
        require(z==items[d,k],'Same pair')
        w = z['early']
        if w['passed']:
            folder = path/'early'/w['month']/f'pair{k}'/w['selected']
            early.extend(q['scan'] for q in read(folder/'audit.json')['checks'])
        if tree is not None:
            b = read(path/'revised'/d/f'pair{k}'/'audit.json')
            late.append(b['steps'][-1]['review']['scan'])
        return tree
    audit = score.score(t,loader,inputs,outcomes)
    require(set(items)==seen and len(early)==2*review['early'] and len(late)==review['late'],
            'All target pairs checked')
    result = dict(audit=audit,clock=clock,index=review['first'],sha256_lf=fingerprints(FILES))
    dest = base/'延长核验563'/f'i{ix}_{mode}'/edition/'audit.json'
    if not dest.exists():
        write_json(private_directory(dest.parent)/dest.name,result)
    require(read(dest)==json.loads(json.dumps(result,allow_nan=False)),'Private report unchanged')
    records = early+late
    stats = dict(targets=5,attempts=40,early=review['early'],late=review['late'],
                 initial_branches=sum(q['branches'] for q in early),
                 revised_branches=sum(q['full_branches'] for q in late),
                 **{'max_'+k:max((q[k] for q in records),default=None) for k in ('raw','scaled','initial')})
    return stats,result


def release(base):
    stamp = fingerprints(FILES)
    numerical = {}
    for i,m in src.old.h.r.keys():
        (a,r),(b,s) = [evaluate(base,i,m,v) for v in 'AB']
        require(a==b and r==s,'Paired physical evidence')
        numerical[f'i{i}_{m}'] = a
    require(stamp==fingerprints(FILES) and read(REG)['id']==563,'Source freeze')
    item = dict(id=563,groups=numerical,sha256_lf=stamp)
    portable(item)
    return item


def portable(item):
    check_hashes(item,FILES)
    require(set(item)=={'id','groups','sha256_lf'} and item['id']==read(REG)['id']==563 and
            set(item['groups'])=={f'i{i}_{m}' for i,m in src.old.h.r.keys()},'Only original rules')
    counts = ('targets','attempts','early','late','initial_branches','revised_branches')
    maxima = ('raw','scaled','initial')
    for row in item['groups'].values():
        require(set(row)==set(counts)|{'max_'+k for k in maxima} and
                all(type(row[k]) is int for k in counts) and
                row['targets']==5 and row['attempts']==40 and 0<=row['late']<=row['early']<=40 and
                row['initial_branches']==18720*row['early'] and
                row['revised_branches']==139776*row['late'],'Only paired numerical verification counts')
        for k in maxima:
            v = row['max_'+k]
            require((type(v) in (float,int) and 0<=v<=src.old.a.ck.threshold(k))
                    if row['early'] else v is None,'Certified maxima only')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'New evaluations require the private study')
    q = release(args.base) if args.base else read(PUBLIC)
    portable(q)
    if args.check:
        require(q==read(PUBLIC),'Same numerical release')
        print('Verified #563','authorized' if args.base else 'portable')
    else:
        print(json.dumps(q,indent=2,allow_nan=False,ensure_ascii=False))
