"""Frozen R26 projection audit. Replay all witnesses and evaluate every distinct prefix."""
import argparse
from collections import Counter
import csv
import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np

from . import firm_check as check
from .record import (HERE,VERIFY,read,rows,write_csv,check_hashes,require,digest,write_json,
                     private_directory,fingerprints,close)

fp = check.fp
nodes = fp.nodes
ref = nodes.ref
rr = ref.rr
SPEC = HERE/'firm_validation_scope.json'
PLAN = read(SPEC)
FILES = [*check.FILES,SPEC,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_firm_validation_20261220.json'


def tapes():
    """Base group and all scenarios. Prefix sharing is exact, with full paths counted separately."""
    old = rr.fixed_tapes()+ref.wr.new_tapes()
    pressure = []
    seen = set()
    yield 'impact',1,np.arange(16)[:,None]
    for k,b,z in old:
        if k not in ('stress','persistent'):
            yield k,b,z
        else:
            for tape in z:
                if tuple(tape) not in seen:
                    pressure.append(tape)
                    seen.add(tuple(tape))
    require(len(seen)==PLAN['old_dedup'],'Pressure witnesses')
    yield 'old_pressure',1,np.array(pressure)
    rng = np.random.default_rng(PLAN['first'])
    fresh = rng.integers(16,size=(PLAN['reps'],PLAN['months']))
    for i in PLAN['initial']:
        yield 'new_'+str(i),i,fresh
    rng = np.random.default_rng(PLAN['second'])
    ids = np.arange(1,16,2)
    for t in PLAN['release']:
        yield f'release_{t}',1,np.column_stack((np.tile(ids[:,None],(1,t)),
                     rng.integers(16,size=(8,PLAN['tail']))))
    block = np.array(list(product(ids,repeat=3)))
    yield 'triples',1,np.repeat(block,PLAN['persistent'],axis=1)


def prior_failures(base):
    old = read(rr.OUT)['support']
    extra = read(ref.OUT)
    seen = set()
    for folder,result in [('备货敏感性验证',old),('单中心追加验证',extra)]:
        src = base/'合同与生产_20261220'/folder
        require(read(src/'audit.json')==result,'History identity')
        skip = set()
        for r in rows(src/'tapes.csv',result['local_sha256']['tapes.csv']):
            if r['group'] in ('stress','persistent'):
                v = tuple(json.loads(r['tape']))
                if v in seen:
                    skip.add((r['group'],r['path']))
                seen.add(v)
        for r in rows(src/'observations.csv',result['local_sha256']['observations.csv']):
            if r['tag'] in ('stress','persistent') and (r['tag'],r['path']) not in skip:
                require(not r['error'],'Unexpected reference domain')
                if r['valid']=='False':
                    yield r


def verdict(r):
    return bool(not r['raw'].get('message','') and r['floor']>0 and
                r['peak']<=PLAN['limit'] and r['settlement']<=PLAN['settlement'])


def packed(r):
    return {**r,'valid':verdict(r),'raw':json.dumps(r['raw'],allow_nan=False)}


def replay(base,m,f,out):
    old = list(prior_failures(base))
    require(len(old)==PLAN['old_failed'],'Missing witnesses')
    table = []
    for i in range(0,len(old),16):
        group = old[i:i+16]
        x = np.array([json.loads(r['state']) for r in group])
        _,audit = rr.evaluate(m,f,x)
        for t,v in zip(group,audit,strict=True):
            table.append(dict(origin=t['tag'],path=t['path'],t=t['t'],sign=t['sign'],state=t['state'],
                              prior=float(t['peak']),prior_condition=t['binding'],**packed(v)))
    write_csv(out,table)
    return dict(n=len(table),failed=sum(not v['valid'] for v in table),
                before=max(t['prior'] for t in table),peak=max((v['peak'] for v in table
                if v['peak'] is not None),default=None),sha256=digest(out))


def branches(prefixes,tape,t):
    """Only paths with identical complete sign prefixes and identical initial conditions can share."""
    bins = {}
    for node,paths in enumerate(prefixes):
        for p in paths:
            bins.setdefault((node,int(tape[p,t])),[]).append(p)
    return list(bins),list(bins.values())


class Archive:
    def __init__(self,stream):
        self.stream = stream
        self.writer = None

    def append(self,row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream,fieldnames=list(row),lineterminator='\n')
            self.writer.writeheader()
        self.writer.writerow(row)


def follow(m,f,group,initial,tape,archive):
    n,T = tape.shape
    require(len(m.prob)==PLAN['kernel']==16 and
            np.all(m.eps[np.arange(1,16,2),3]==1),'Sign order')
    root = m.base.copy()
    root[18] *= initial
    x = np.tile(root,(16,1))[None,:,:]
    x[0,:,:4] += m.eps*np.array(m.p.shock_scales)
    prefixes = [list(range(n))]
    total,passed,unique,bad,stopped = 0,0,0,0,0
    failed,domain = set(),set()
    peak,settled,resource,floor = 0.,0.,0.,np.inf
    worst,first = None,None
    reasons = Counter()
    direct = []
    for t in range(T):
        if not prefixes:
            break
        from_node,grouped = branches(prefixes,tape,t)
        states = np.array([x[a,b] for a,b in from_node])
        keep,children = [],[]
        for j in range(0,len(grouped),16):
            g = states[j:j+16]
            z,records = rr.evaluate(m,f,g)
            nxt = m.successors(g,z)
            for k,r in enumerate(records):
                ids = grouped[j+k]
                sign = int(tape[ids[0],t])
                passed_here = verdict(r)
                why = r['raw'].get('message','')
                total += len(ids)
                unique += 1
                local = dict(t=int(t),path=ids[0],sign=sign,condition=r['binding'])
                data = dict(t=t,paths=json.dumps(ids),sign=sign,state=json.dumps(g[k].tolist()),
                            **{a:float(z[a][k]) for a in rr.FIELDS},**packed(r))
                archive.append(data)
                if passed_here:
                    passed += len(ids)
                else:
                    bad += 1
                    failed.update(ids)
                    name = ('domain' if why else r['binding'] if r['peak']>PLAN['limit'] else
                            'margin' if r['floor']<=0 else 'settlement')
                    reasons[name] += len(ids)
                    if first is None:
                        first = dict(**local,cause=name)
                if why:
                    stopped += len(ids)
                    domain.update(ids)
                    continue
                if worst is None or r['peak']>peak:
                    peak,worst = float(r['peak']),local
                floor = min(floor,float(r['floor']))
                settled = max(settled,float(r['settlement']))
                resource = max(resource,abs(float(r['resource'])))
                if group=='anchor' and t in PLAN['direct'] and 0 in ids:
                    delta = rr.au.two_step(m,g[k:k+1],f)[0]
                    direct.append(dict(t=t,branches=256,absolute=float(abs(delta))))
                keep.append(ids)
                children.append(nxt[k])
        prefixes,x = keep,np.array(children)
        if (t+1)%23==0:
            print(group,t+1,unique,peak,len(failed),flush=True)
    return dict(n=n,months=T,initial=initial,requested=n*T,attempted=total,passed=passed,
                failed_rows=total-passed,distinct=unique,failed_distinct=bad,failed_paths=sorted(failed),
                stops=stopped,domain_paths=sorted(domain),unvisited=n*T-total,first=first,
                reasons=dict(reasons),worst=worst,peak=peak if worst else None,
                minimum_slack=floor if worst else None,settlement=settled,resource=resource,direct=direct)

def decisions(v):
    groups = v['groups']
    complete = [t['t'] for t in groups['anchor']['direct']]==PLAN['direct']
    direct = complete and all(t['absolute']<=PLAN['limit'] for t in groups['anchor']['direct'])
    def ok(names):
        return all(groups[k]['passed']==groups[k]['requested'] for k in names)
    reg = [k for k in groups if k.startswith(('initial','new')) or k in ('impact','anchor','fresh')]
    return dict(ordinary=bool(direct and ok(reg)),pressure=ok(['old_pressure']),
                unseen_iid=ok([k for k in reg if k.startswith('new')]),
                releases=ok([k for k in groups if k.startswith('release')]),triples=ok(['triples']),
                replay=(v['replay']['failed']==0),all_checks=bool(direct and ok(groups)
                                      and v['replay']['failed']==0))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['fit']==fp.PLAN and v['nodes']==nodes.PLAN and
            PLAN['steps']==fp.PLAN['steps']==4 and
            v['original']==read(rr.OUT)['support']['weights']['7'] and
            len(v['weights'])==64 and len(v['steps'])==4,'Identity')
    require(v['replay']['n']==PLAN['old_failed'] and v['replay']['before']>PLAN['limit']
            and (v['replay']['failed']>0 or v['replay']['peak']<=PLAN['limit']),'Replay')
    require(PLAN['limit']==rr.PLAN['limit'] and PLAN['settlement']==rr.PLAN['settlement']
            and PLAN['direct']==rr.PLAN['direct'],'Tolerance')
    require([r['step'] for r in v['steps']]==[1,2,3,4] and v['training']==9384 and
            v['probes']==192 and v['basis']==list(fp.BASIS),'Fixed steps')
    require(v['derivative']['plan']==check.PLAN and v['derivative']['offset']<1e-12 and
            [r['block'] for r in v['derivative']['results']]==[-1,0,1,2,3] and
            max(r['errors'][-1] for r in v['derivative']['results'])<=
            check.PLAN['relative_limit']+check.PLAN['absolute_limit'],'Derivative')
    expected = dict(impact=(16,1),anchor=(8,69),initial_0=(8,69),initial_1=(8,69),
                    **{'initial_1.5':(8,69)},fresh=(16,90),old_pressure=(40,69))
    expected.update({f'new_{i}':(PLAN['reps'],PLAN['months']) for i in PLAN['initial']})
    expected.update({f'release_{k}':(8,k+PLAN['tail']) for k in PLAN['release']})
    expected['triples'] = (8**3,sum(PLAN['persistent']))
    require(set(v['groups'])==set(expected),'Group list')
    for name,(n,T) in expected.items():
        r = v['groups'][name]
        require(n==r['n'] and T==r['months'] and
                n*T==r['requested']==r['attempted']+r['unvisited'] and
                r['attempted']==r['passed']+r['failed_rows'] and
                r['failed_rows']==sum(r['reasons'].values()) and
                0<=r['failed_distinct']<=r['distinct']<=r['attempted'] and
                r['stops']==len(r['domain_paths']) and
                bool(r['failed_paths'])==bool(r['failed_rows'])==(r['first'] is not None) and
                (r['stops'] or not r['unvisited']),'Count mismatch')
        if not r['failed_rows']:
            require(r['peak']<=PLAN['limit'] and r['settlement']<=PLAN['settlement']
                    and r['minimum_slack']>0 and r['unvisited']==0,'False pass')
        if name=='triples' and not r['stops']:
            require(r['distinct']==sum(k*8**(i+1) for i,k in enumerate(PLAN['persistent'])),'Tree')
    require(v['outcome']==decisions(v),'Decision')
    return v


def run(base,folder,probe,source,out,resume=False):
    t0 = monotonic()
    m,f,key = fp.load(base,folder)
    derivative = read(probe)
    check_hashes(derivative,check.FILES)
    require(key['design']==digest(source/'design.json') and
            derivative['design']==read(source/'design.json')['design'],'Wrong probe')
    start = dict(plan=PLAN,sha256_lf=fingerprints(FILES),freeze=digest(folder/'freeze.json'),
                 original=key['weight'],weights=key['policy'],nodes=nodes.PLAN,fit=key['plan'],
                 training=key['n'],probes=key['probe'],basis=key['basis'],
                 derivative={k:v for k,v in derivative.items() if k!='sha256_lf'},steps=key['steps'])
    if resume:
        require(read(out/'start.json')==start and not (out/'audit.json').exists(),'Resume identity')
    else:
        private_directory(out)
        write_json(out/'start.json',start)
    refpath = out/'witnesses.json'
    if not refpath.exists():
        write_json(refpath,replay(base,m,f,out/'witnesses.csv'))
    replayed = read(refpath)
    require(replayed['sha256']==digest(out/'witnesses.csv'),'Witness integrity')
    print('fixed',replayed['failed'],replayed['peak'],round(monotonic()-t0,1),flush=True)
    groups = {}
    for k,initial,tape in tapes():
        csv_path,meta,ids = (out/(k+suffix) for suffix in ('.csv','.json','_tapes.csv'))
        if not meta.exists():
            write_csv(ids,[dict(path=j,initial=initial,tape=json.dumps(seq.tolist()))
                           for j,seq in enumerate(tape)])
            with csv_path.open('x',encoding='utf-8-sig',newline='') as stream:
                row = follow(m,f,k,initial,tape,Archive(stream))
            write_json(meta,dict(**row,sha256=digest(csv_path),sequence=digest(ids)))
        r = read(meta)
        require(r['sha256']==digest(csv_path) and r['sequence']==digest(ids),'Archive integrity')
        rec = rows(ids,r['sequence'])
        require(len(rec)==len(tape) and all(float(b['initial'])==initial and
                json.loads(b['tape'])==tape[i].tolist() for i,b in enumerate(rec)),'Tape')
        groups[k] = r
        print(k,r['passed'],r['failed_rows'],r['peak'],round(monotonic()-t0,1),flush=True)
    require(digest(folder/'freeze.json')==start['freeze'] and digest(folder/'policy.npy')==key['policy'],
            'Frozen input changed')
    v = dict(**start,groups=groups,replay=replayed)
    v['outcome'] = decisions(v)
    validate(v)
    write_json(out/'audit.json',v)
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','folder','probe','source','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = vars(cli.parse_args())
    publish = args.pop('publish')
    record = run(**args)
    if publish:
        write_json(OUT,record)
    print(record['outcome'])
