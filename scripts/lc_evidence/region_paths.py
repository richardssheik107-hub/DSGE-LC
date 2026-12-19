"""Independent path and point audit, preserving full suffixes and every failure locally."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import time

import numpy as np

from . import region_policy as policy
from .record import (check_hashes,digest,fingerprints,private_directory,read,
                     require,rows,write_json)

PLAN = policy.PLAN
ck = policy.ck
F = ck.F
MARGINS = tuple(ck.sample.MARGINS)
E35 = ck.wp.E35
VALUES = ('P','F','Q','I','C','K_e','omega','m','flexible','committed','expected_spot',
          'variance','basis','premium','premium_cov','H_I','H_D','H_F','cI_rel','cF_rel',
          'J_choice','pJ','required','bond_price','SDF_I','SDF_F','output','wealth_I','wealth_F')
FIELDS = ('index','h','branch','draw','raw_max','settlement','accepted','domain','independent',
          *MARGINS,*E35,*VALUES,*(f'state{i}' for i in range(17)))
FILES = [*policy.FILES,Path(__file__).resolve()]
T = PLAN['T']
HB = '独立验收'
FB = '配对实验'


def benchmark():
    for kind,g,seed,draws in ck.jobs():
        if kind!='iid':
            yield kind,g,seed,np.asarray(draws)
    gen = np.random.default_rng(PLAN['new_switch']['seed'])
    for h in PLAN['new_switch']['lengths']:
        for rep in range(PLAN['new_switch']['repeats']):
            yield 'fresh',h*10+rep,PLAN['new_switch']['seed'],np.array([
                np.r_[np.full(h,k),gen.integers(16,size=T-h)] for k in range(16)])
    for i,seed in enumerate(PLAN['new_iid']['seeds']):
        a = np.random.default_rng(seed).integers(16,size=(PLAN['new_iid']['per_seed'],T))
        for j,group in enumerate(np.split(a,len(a)//16)):
            yield 'random',i*(len(a)//16)+j,seed,group


def paired():
    design = PLAN['mechanism']
    for k,seed in enumerate(design['seeds']):
        tapes = np.random.default_rng(seed).integers(16,size=(design['per_seed'],T-1))
        blocks = len(tapes)//design['batch']
        for j,section in enumerate(np.split(tapes,blocks)):
            paths = np.column_stack([np.tile(np.arange(16),len(section)),section.repeat(16,axis=0)])
            yield 'impact',k*blocks+j,seed,paths


def old_points(base):
    ref = policy.fit.nodes.prev
    root = policy.fit.nodes.old(base)
    info = ref.validate(read(ref.RECEIPT))
    fixed = []
    for name,tag,order in [('独立验证_S','S',3),('原后继复核','W',2)]:
        path = root/name
        require(digest(path/'index.json')==info['index'][order],'Inherited archive')
        for key,v in read(path/'index.json')['parts'].items():
            if key.startswith('iid'):
                continue
            data = rows(path/key/'history.csv',v['local_sha256']['history.csv'])
            for row in data:
                k = row['kind']
                typ = {'fixed':'R7C','children':'Schild','inherited_bad':'Wchild',
                       'old_bad':'Wturn','short_bad':'Wshort'}.get(k)
                if typ or row['accepted']=='False':
                    fixed.append((typ or tag+'fail',key,int(row['path']),int(row['h']),int(row['arm']),
                                  int(row['innovation']),ref.state(row)))
    counts = Counter(x[0] for x in fixed)
    require(counts==dict(R7C=164,Wchild=2624,Schild=2624,Wturn=462,Wshort=1,Sfail=54),
            'Archive completeness')
    return fixed


def pointsets(base):
    archive = old_points(base)
    for k in sorted(set(row[0] for row in archive)):
        group = [x for x in archive if x[0]==k]
        for j in range(0,len(group),512):
            yield k,j//512,0,group[j:j+512]


def folder_init(path):
    if path.exists():
        require(path.is_dir(),'Directory')
    else:
        private_directory(path)


def process_init(base,root,freeze,expected):
    global model
    model,info = policy.load(base,root)
    require(info['weights']==freeze and fingerprints(FILES)==expected,'Worker signature')


def track(task):
    root,kind,group,seed,seqs,points,freeze,sig = task
    m = model
    tag = f'{kind}_{group:04d}'
    dst = root/tag
    spec = dict(tag=tag,kind=kind,group=group,seed=seed,weights=freeze,code=sig)
    if (dst/'audit.json').exists():
        done = read(dst/'audit.json')
        require(done['spec']==spec and done['history']==digest(dst/'history.npz')
                and done['bad']==digest(dst/'failures.json'),'Refuse changed checkpoint')
        return tag,done
    folder_init(dst)
    table,failures,worst = [],[],[]
    paths = len(seqs) if not points else 0
    planned = len(points) or sum(map(len,seqs))
    if kind=='constant':
        planned += 16*sum(1 for x in original if x[0]==group) + 5*(16+16*16)
    def check(s,i,h,branch,seq):
        c,v,raw = ck.sample.observe(m,s,len(table)%PLAN['checks']==0)
        domain = bool(v['domain'])
        if not domain:
            require(len(raw['residuals'])==PLAN['record_count'] and raw['branch_count']==16,
                    'Conditional coverage')
        q = 1/c.gross_rate
        v.update({k:raw['residuals'].get(k) for k in E35})
        v.update(index=i,h=h,branch=branch,draw=int(seq[-1]),domain=domain,J_choice=c.investment,
                 pJ=m.p.pj_bar*np.exp(s.z[2]),required=m.p.collateral_bar*np.exp(s.z[3]),
                 bond_price=q,SDF_I=q-v[E35[1]] if not domain else None,
                 SDF_F=q-v[E35[3]] if not domain else None,output=c.output,
                 wealth_I=s.bonds[1],wealth_F=s.bonds[3])
        table.append([v[k] for k in FIELDS])
        worst.append(v['worst'])
        if not v['accepted']:
            failures.append(dict(index=i,h=h,branch=branch,sequence=seq.tolist(),
                                 state=s.as_dict(),decision=c.as_dict(),domain=raw['domain_errors'],
                                 errors=raw['residuals'],settlement=float(v['settlement']),worst=v['worst']))
        return c,domain

    for i,seq in enumerate(seqs):
        x = m.base.copy()
        x[:4] = m.eps[seq[0]]*m.p.shock_scales
        s = m.unpack_state(x)
        for h,j in enumerate(seq):
            if h:
                s = F.next_state(s,c,m.eps[j],m.p)
            c,invalid = check(s,i,h,-1,seq[:h+1])
            if invalid:
                break
            if kind=='constant':
                take = (group,h) in original
                tree = h+1 in (36,48,60,65,67)
                if take or tree:
                    for a,e in enumerate(m.eps):
                        nx = F.next_state(s,c,e,m.p)
                        tape = np.r_[seq[:h+1],a]
                        if take:
                            check(nx,i,h+1,a,tape)
                        if tree:
                            second,invalid_next = check(nx,i,h+1,16+a,tape)
                            if not invalid_next:
                                for b,f in enumerate(m.eps):
                                    ns = F.next_state(nx,second,f,m.p)
                                    check(ns,i,h+2,32+16*a+b,np.r_[tape,b])
    for i,(_,key,index,h,arm,j,x) in enumerate(points):
        check(m.unpack_state(x),i,h,arm,np.array([j]))
    a = np.asarray(table,dtype=float)
    keys = [f'{q[1]}/{q[2]}/{q[3]}/{q[4]}' for q in points]
    with (dst/'history.npz').open('xb') as f:
        np.savez(f,fields=np.array(FIELDS),data=a,seq=np.asarray(seqs,dtype=np.int16),
                 archive=np.asarray(keys,dtype='U64'),worst=np.asarray(worst))
    write_json(dst/'failures.json',failures)
    line = describe(a)
    require(line['failed']==len(failures),'Failure log')
    rec = dict(spec=spec,planned=planned,paths=paths,stats=line,history=digest(dst/'history.npz'),
               bad=digest(dst/'failures.json'))
    write_json(dst/'audit.json',rec)
    return tag,rec


def describe(a):
    t = dict(zip(FIELDS,a.T,strict=True))
    valid = t['domain']==0
    ok = valid & (t['raw_max']<=PLAN['raw']) & (t['settlement']<=PLAN['settlement'])
    for k in MARGINS:
        ok &= t[k]>0
    require(np.array_equal(ok,t['accepted']) and np.isfinite(a[valid][:,np.array(FIELDS)!='independent']).all(),
            'Independent gate check')
    def peak(k):
        return float(np.max(abs(t[k][valid]))) if valid.any() else None
    direct = t['independent'][np.isfinite(t['independent'])]
    return dict(n=len(a),domain=int((~valid).sum()),failed=int((~ok).sum()),
                rejected=len(set(t['index'][~ok])),first=int(t['h'][~ok].min()) if not ok.all() else None,
                peak=peak('raw_max'),settlement=peak('settlement'),inventory=peak('I'),
                variance=float(t['variance'][valid].min()) if valid.any() else None,
                checks=len(direct),scalar=float(max(direct,default=0)),
                slack={k:float(t[k][valid].min()) for k in MARGINS} if valid.any() else {},
                euler=[peak(k) for k in E35])


def initialize(base,root,freeze,expected,origin):
    global original
    process_init(base,root,freeze,expected)
    original = origin


def run(base,root,workers,impact):
    design = FB if impact else HB
    output = root/design
    folder_init(output)
    hashes = fingerprints(FILES)
    freeze = policy.load(base,root)[1]['weights']
    tasks = [(k,g,seed,seq,[]) for k,g,seed,seq in (paired() if impact else benchmark())]
    if not impact:
        tasks += [(k,g,seed,[],v) for k,g,seed,v in pointsets(base)]
    src = policy.fit.nodes.sn.locations(base)[2]
    origin = list(ck.wp.prior(src/'原政策复现/corners/history.csv'))
    sig = digest(Path(__file__))
    args = [(output,*v,freeze,sig) for v in tasks]
    parts = {}
    before = datetime.now().astimezone().isoformat()
    t = time.monotonic()
    count = bad = 0
    print(design,len(tasks),freeze,flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,
                             initargs=(base,root,freeze,hashes,origin)) as pool:
        for tag,v in pool.map(track,args):
            parts[tag] = v
            count += v['stats']['n']
            bad += v['stats']['failed']
            if len(parts)%10==0 or v['stats']['failed']:
                print(tag,len(parts),count,bad,int(time.monotonic()-t),flush=True)
    require(len(parts)==len(tasks) and hashes==fingerprints(FILES) and
            policy.load(base,root)[1]['weights']==freeze,'Source drift')
    rec = dict(sha256_lf=hashes,weights=freeze,plan=PLAN,parts=parts,t0=before,
               t1=datetime.now().astimezone().isoformat(),workers=workers)
    write_json(output/'index.json',rec)
    print('Total',design,count,bad,rec['t1'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--workers',type=int,default=9)
    cli.add_argument('--impact',action='store_true')
    args=cli.parse_args()
    run(args.base,args.root,args.workers,args.impact)
