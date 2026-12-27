"""Reconcile #618 and #619 against #613. Signed trees are kept local."""
import argparse
from collections import Counter
from pathlib import Path

from . import dispatch_long as long, dispatch_roll_rows as rows, dispatch_depth_review as prior
from .record import ROOT, read, digest, fingerprints, require, write_json

roll = long.roll
archive = roll.market.receipts
SIGNED = ['registration.json','index.json','review.json']
FILES = [*long.FILES, *rows.FILES, Path(prior.__file__).resolve(), Path(__file__).resolve()]


def check_pair(pair, i, branches=None):
    require(len(pair)==2 and [x['sign'] for x in pair]==[2*i+1,2*i] and
            all(type(x['passed']) is bool for x in pair), 'Correct signs and verdicts')
    if branches is not None:
        require(all(x['branches']==branches for x in pair),'Branch count')
    else:
        rows.summarize([pair])
    return all(x['passed'] for x in pair)


def adjudicate(record, i, deep):
    stage = record['stage']
    if stage=='unresolved_parent':
        require('renewed' not in record and not record.get('children'), 'No roll without parent')
        return
    old = record['five' if deep else 'four']
    require(check_pair(old,i) and check_pair(record['five'],i),'Passed positive controls')
    children = record['children']
    require([x['child'] for x in children]==list(range(8)) and
            all(type(x['saved']) is bool for x in children),'Every successor attempted')
    if deep:
        for item in children:
            ok = item['saved'] and check_pair(item['checks'],i,74896)
            require(item['passed'] is ok,'Signed d5 successor status')
        passed = all(x['passed'] for x in children)
    else:
        if not all(c['saved'] for c in children):
            require(stage=='child_exception' and 'renewed' not in record and
                    'future' not in record and not record['complete'],'Unsolved d4 successor')
            return
        passed = check_pair(record['future'],i,74880)
        require(record['complete'] is passed,'Both signs of complete continuation')
    if not passed:
        require(stage=='child_rejected' and 'renewed' not in record,'Rejected continuation')
        return
    ok = check_pair(record['renewed'],i)
    require(stage==('consistent' if ok else 'root_rejected'),'Rolling classification')
    for past,new in zip(old,record['renewed'],strict=True):
        for field in ('raw_rows','scaled_rows'):
            require(all(past[field][k]==new[field][k] for k in
                        (*rows.GROUPS['static'],*rows.GROUPS['capacity'])),
                    'Contemporaneous conditions unchanged')


def trace_check(trial,deep):
    # Preserve the 607 failure taxonomy. Compress two adjacent maxima only in
    # the trace checker for a d5 tree, retaining the exact largest residual.
    steps=[]
    for row in trial['trace']:
        condensed=dict(row)
        for k in ('raw','score'):
            v=row[k]
            require(len(v)==5+int(deep) and all(archive._number(a) for a in v),
                    'Correct number of finite level errors')
            condensed[k]=v[:4]+[max(v[4:])]
        steps.append(condensed)
    if 'error' in trial:
        archive._error(dict(trial,trace=steps))
    else:
        archive._trace(steps)


def check_files(folder, record,deep):
    archive._members(folder, directories=[f"child{c['child']}" for c in record.get('children',[])],
                     files=SIGNED if deep else ['audit.json'])
    for child in record.get('children',[]):
        target=folder/('child'+str(child['child']))
        archive._members(target,files=['result.json']+(['tree.npz'] if child['saved'] else []))
        p=target/'result.json'
        trial=read(p)
        require(digest(p)==child['sha'] and trial['child']==child['child'] and
                ('sha' in trial)==child['saved']!=('error' in trial),'Successor provenance')
        trace_check(trial,deep)
        if child['saved']:
            require(digest(target/'tree.npz')==trial['sha'],'Intact successor')


def metrics(cases):
    verdicts=Counter(r['stage'] for r in cases)
    batch=[r['renewed'] for r in cases if 'renewed' in r]
    require(len(batch)==verdicts['consistent']+verdicts['root_rejected'],'All renewable cases')
    return dict(attempted=len(cases),stages=dict(verdicts),
                saved_children=sum(c['saved'] for r in cases for c in r.get('children',[])),
                children_in_fully_accepted_continuations=8*len(batch),
                renewal=rows.summarize(batch))


def matched(four,five):
    require(len(four)==len(five),'Paired support')
    for a,b in zip(four,five,strict=True):
        require(a.get('five')==b.get('five'),'Same depth-five positive control')
    if not all('renewed' in c for c in [*four,*five]):
        return None
    def change(field):
        def peak(case):
            return max(abs(v) for z in case['renewed'] for v in z[field])
        x,y=map(lambda batch: list(map(peak,batch)),(four,five))
        return dict(lower=sum(v<u for u,v in zip(x,y,strict=True)),
                    equal=sum(v==u for u,v in zip(x,y,strict=True)),
                    peak_four=max(x),peak_five=max(y),
                    mean_four=sum(x)/len(x),mean_five=sum(y)/len(y))
    return {s:change(s+'_rows') for s in ('raw','scaled')}


def collect(root):
    controls=read(root/'depth_review.json')
    require(controls['id']==613 and controls['sha256_lf']==fingerprints(prior.FILES),
            'Fixed #613 reconciliation')
    f4,f5=fingerprints(roll.FILES),fingerprints(long.FILES)
    report,receipts={},dict(depth=digest(root/'depth_review.json'))
    calendar=None
    for arm in roll.PLAN['arms']:
        four,five=[],[]
        for i in range(8):
            pref=root/'runs613full'/arm/f'pair{i}'
            origin=digest(pref/'review.json')
            require(origin==controls['receipts'][arm+str(i)] and
                    read(pref/'review.json')['index']==digest(pref/'index.json'),'Same five-step inputs')
            batch=read(pref/'index.json')['entries']
            days=[r['day'] for r in batch]
            if calendar is None:
                calendar=days
            require(days==calendar and len(set(days))==len(days)==7 and
                    set(days)<=set(roll.market.DATES),'Matched seven positions')
            folder=root/'runs618'/arm/f'pair{i}'
            archive._members(folder,directories=days,files=SIGNED)
            header=dict(id=618,arm=arm,pair=i,origin=origin,sha256_lf=f4)
            require(read(folder/'registration.json')==header,'Signed d4 rolling method')
            entries=[]
            for pos,item in enumerate(batch):
                day=item['day']
                src=pref/day/'audit.json'
                require(digest(src)==item['sha'],'Five-step parent')
                seals=dict(four=read(src)['source'],five=item['sha'])
                audit=folder/day/'audit.json'
                a=read(audit)
                require(a['source']==seals and (a['stage']!='unresolved_parent')==item['passed'],
                        'Signed parent and stage')
                adjudicate(a,i,False)
                check_files(audit.parent,a,False)
                entries.append(dict(day=day,passed=a['stage']=='consistent',sha=digest(audit)))
                four.append(a)
                if i==0:
                    deep=root/'runs619'/arm/f'position{pos}'
                    head=dict(id=619,arm=arm,position=pos,origin=origin,seals=seals,sha256_lf=f5)
                    idx=read(deep/'index.json')
                    b=idx['record']
                    require(read(deep/'registration.json')==head and idx==dict(head,record=b) and
                            read(deep/'review.json')==dict(index=digest(deep/'index.json'),
                            edition='B',stage=b['stage']),'Signed independent d5 review')
                    require((b['stage']!='unresolved_parent')==item['passed'],'Signed d5 stage')
                    adjudicate(b,0,True)
                    check_files(deep,b,True)
                    five.append(b)
                    receipts[f'long_{arm}_{pos}']=digest(deep/'review.json')
            require(read(folder/'review.json')==roll.solver.certify(folder,header,entries),
                    'Signed independent d4 review')
            receipts[f'roll_{arm}_{i}']=digest(folder/'review.json')
        report[arm]=dict(four=metrics(four),five=metrics(five),pair0=matched(four[:7],five))
    return report,receipts


def run(root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Outside source checkout, inside private run directory')
    stamp=fingerprints(FILES)
    report,receipts=collect(root)
    require(stamp==fingerprints(FILES),'Stable code')
    obj=dict(id=619,summary=report,receipts=receipts,sha256_lf=stamp)
    if not out.exists():
        write_json(out,obj)
    require(read(out)==obj,'Stable reconciliation')
    for a,r in report.items():
        print(a,r['four']['stages'],r['five']['stages'],r['pair0'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    run(**vars(p.parse_args()))
