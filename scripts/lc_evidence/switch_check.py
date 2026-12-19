"""Frozen, full-equation R7C-S replay and independent continuation check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from . import switch_fit as fit, wealth_burst as burst, sample
from .record import digest, fingerprints, finish, private_directory, require, write_json

sn = fit.sn
wp = sn.paths
PLAN = fit.PLAN
FILES = [*fit.FILES,*burst.FILES,Path(__file__).resolve()]
T = PLAN['horizon']
F = sample.frozen


def jobs():
    for job in wp.jobs():
        if job[0]!='iid':
            yield job
    for h,rep,seqs in burst.sequences():
        yield 'short',10*h+rep,burst.PLAN['seed'],seqs
    rng = np.random.default_rng(PLAN['suffix_seed'])
    for h in PLAN['release']:
        for rep in range(PLAN['repeats']):
            yield 'suffix',10*h+rep,PLAN['suffix_seed'],[
                np.r_[np.full(h,k),rng.integers(16,size=T-h)] for k in range(16)]
    for i,seed in enumerate(PLAN['iid']):
        for j,group in enumerate(np.array_split(np.random.default_rng(seed).integers(
                16,size=(PLAN['per_seed'],T)),4)):
            yield 'iid',4*i+j,seed,group


def block(task):
    (base,rule,folder,expected),job,points = task
    m,info = fit.load(base,rule)
    require(info==expected and F.TOL==PLAN['raw']==sample.PLAN['tolerance']
            and PLAN['settlement']==sample.PLAN['settlement'],'Wrong inputs')
    kind,group,seed,draws = job
    tag = f'{kind}_{group:03d}'
    target = private_directory(folder/tag)
    records,failures = [],[]

    def check(s,part,index,h,arm,seq):
        c,v,r = sample.observe(m,s,len(records)%PLAN['check_every']==0)
        raw = r['residuals']
        q = 1/c.gross_rate
        row = dict(kind=part,group=group,seed=seed,path=index,h=h,arm=arm,innovation=int(seq[-1]))
        extra = {k:raw.get(k) for k in wp.E35}
        records.append({**row,**v,**extra,'J_choice':c.investment,'q_bond':q,
                        'E35_rhs_I':q-raw.get(wp.E35[1],np.nan),
                        'E35_rhs_F':q-raw.get(wp.E35[3],np.nan)})
        if not v['accepted']:
            failures.append({**row,'tape':seq.tolist(),'state':s.as_dict(),'decision':c.as_dict(),
                'raw':raw,'domain':r['domain_errors'],'settlement':float(v['settlement'])})
        return c,v['domain']

    for j,seq in enumerate(draws):
        x = m.base.copy()
        x[:4] = m.eps[seq[0]]*m.p.shock_scales
        s = m.unpack_state(x)
        for h,idx in enumerate(seq):
            if h:
                s = F.next_state(s,c,m.eps[idx],m.p)
            c,invalid = check(s,kind,j,h,-1,seq[:h+1])
            if invalid:
                break
            if kind=='constant' and (group,h) in points:
                check(m.unpack_state(points[group,h]),'fixed',j,h,h,seq[:h+1])
                for k,e in enumerate(m.eps):
                    check(F.next_state(s,c,e,m.p),'children',j,h+1,h*16+k,np.r_[seq[:h+1],k])
    for j,(h,seq,x) in enumerate(points if kind.endswith('_bad') else []):
        check(m.unpack_state(x),kind,j,h,-1,seq)
    stats = {}
    for name in sorted({r['kind'] for r in records}):
        lines = [r for r in records if r['kind']==name]
        rec = sample.stats(lines,len(lines))
        rec['euler'] = [max(abs(r[k]) for r in lines if not r['domain']) for k in wp.E35]
        stats[name] = rec
    write_json(target/'failures.json',failures)
    rec = dict(policy=info['weights'],stats=stats,failures_sha256=digest(target/'failures.json'))
    finish(target,rec,{'history.csv':records})
    print(tag,len(records),len(failures),max(o['max_raw'] for o in stats.values()),flush=True)
    return tag,rec


def run(base,rule,folder,workers):
    folder = private_directory(folder)
    hashes = fingerprints(FILES)
    _,info = fit.load(base,rule)
    shared = base,rule,folder,info
    prior = sn.locations(base)[-1]
    original = wp.prior(prior/'原政策复现/corners/history.csv')
    seqs = {(k,g):draws for k,g,_,draws in jobs() if k in ('turn','release','short')}
    old = {'old_bad':[],'short_bad':[]}
    for k,r in sn.visited(prior):
        if k not in old:
            continue
        h = int(r['h'])
        x = np.array([float(r[f'state{i}']) for i in range(17)])
        if k=='short_bad':
            seq = seqs['short',240+int(r['group'])][int(r['path'])]
        else:
            seq = seqs[r['kind'],int(r['group'])][int(r['path'])]
        require(seq[h]==int(r['innovation']),'Misaligned tape')
        old[k].append((h,seq[:h+1],x))
    tasks = [(shared,(k,0,0,[]),v) for k,v in old.items()]
    tasks += [(shared,job,original if job[0]=='constant' else {}) for job in jobs()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = dict(pool.map(block,tasks))
    require(len(parts)==len(tasks) and hashes==fingerprints(FILES) and
            fit.load(base,rule)[1]==info,'Changed inputs')
    write_json(folder/'index.json',dict(sha256_lf=hashes,policy=info,parts=parts,plan=PLAN))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','rule','out'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=6)
    a = cli.parse_args()
    run(a.base,a.rule,a.out,a.workers)
