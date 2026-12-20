"""Independent tape, inventory and unscaled residual counts for the R26 held-out audit."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from . import firm_validation as val
from .record import (VERIFY,digest,fingerprints,check_hashes,require,close,read,rows,
                     private_directory,write_json,finish)

FILES = [*val.FILES,val.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_firm_recount_20261220.json'
PLAN = dict(raw=val.PLAN['limit'],clearing=val.PLAN['settlement'],tolerance=1.e-12,
            note='Check taped prefixes by tuple equality, not tree traversal. Verify raw residuals, '
                 'business batches and prior state against all stored columns. Recompute KKT on the '
                 'development probes without replacing the frozen candidate.')


def decision(r):
    raw = json.loads(r['raw'])
    if raw.get('message'):
        require(r['valid']=='False','Suppressed stop')
        return 'domain',{}
    require(np.isfinite(list(raw.values())).all(),'Residual')
    bound = max(raw,key=lambda k:abs(raw[k]))
    peak = abs(raw[bound])
    close(peak,float(r['peak']),1.e-16)
    close(abs(raw[r['binding']]),peak,1.e-16)
    close(raw['settlement'],float(r['settlement']),1.e-16)
    close(raw['E38.final_resources_redundant_audit'],float(r['resource']),1.e-16)
    reason = r['binding'] if peak>PLAN['raw'] else 'margin' if float(r['floor'])<=0 else (
             'settlement' if abs(raw['settlement'])>PLAN['clearing'] else '')
    require(str(not reason)==r['valid'],'Residual count')
    return reason,raw


def partition(tape,t,paths,alive):
    require(len(paths)==len(set(paths))>0 and all(k in alive for k in paths),'Path assignment')
    key = tuple(tape[paths[0],:t+1])
    require(all(key==tuple(tape[k,:t+1]) for k in paths),'Invalid grouping')
    return key


def trace(m,folder,name,initial,tape,stat,failures):
    n,T = tape.shape
    ids = rows(folder/(name+'_tapes.csv'),stat['sequence'])
    require(len(ids)==n and all(float(r['initial'])==initial and int(r['path'])==i and
            json.loads(r['tape'])==tape[i].tolist() for i,r in enumerate(ids)),'Sequence')
    file = folder/(name+'.csv')
    require(digest(file)==stat['sha256'],'Table')
    keys,attempted,failed,hosts,dead = set(),0,0,set(),set()
    at,causes,violations,counts = {},Counter(),Counter(),Counter()
    previous = {}
    maxima,slack,settlement = {},np.inf,0.
    bridge = 0.
    # Coverage is per path even if a branch is only evaluated once.
    clock = np.zeros(n,dtype=int)
    minimum = dict(free=np.inf,customer=np.inf,earmarked=np.inf)
    with file.open(encoding='utf-8-sig',newline='') as h:
        for row in csv.DictReader(h):
            t = int(row['t'])
            paths = json.loads(row['paths'])
            key = partition(tape,t,paths,range(n))
            require(key not in keys and 0<=t<T and key[-1]==int(row['sign']),'Duplicate prefix')
            keys.add(key)
            size = len(paths)
            attempted += size
            z = np.array(json.loads(row['state']))
            q,c,p,I,Toll,own,client,assigned,physical,due = [
                float(row[a]) for a in ['q','c','planned','inv','toll','own','client','earmarked','physical','due']]
            X = (1-m.late)*c+m.late*z[5]
            early = m.e*X/m.loss
            hole = max(abs(q-Toll-own),abs(physical-I-client-assigned),abs(early-client-assigned),
                       abs(z[19]-due),abs(Toll-m.tau*((1-m.e)*due+early)),abs(client-m.tau*early))
            for path in paths:
                require(path not in dead and clock[path]==t,'Non-contiguous path')
                clock[path] += 1
                if t:
                    hole = max(hole,float(abs(z[[4,5,17,18,19]]-previous[path]).max()))
                else:
                    hole = max(hole,abs(z[18]-m.base[18]*initial))
                previous[path] = np.array([q,c,p,I,X])
            bridge = max(bridge,hole)
            reason,raw = decision(row)
            for k,v in raw.items():
                maxima[k] = max(maxima.get(k,0.),abs(v))
                if abs(v)>(PLAN['clearing'] if k=='settlement' else PLAN['raw']):
                    violations[k] += size
                    counts[k] += 1
            if reason=='domain':
                dead.update(paths)
            else:
                slack = min(slack,float(row['floor']))
                settlement = max(settlement,abs(float(row['settlement'])))
                for label,x in zip(minimum,[I,client,assigned],strict=True):
                    minimum[label] = min(minimum[label],x)
            if reason:
                causes[reason] += size
                hosts.update(paths)
                failed += 1
                for j in paths:
                    at.setdefault(j,t)
                failures.append(dict(group=name,paths=row['paths'],time=t,reason=reason,
                                     prefix=json.dumps([int(k) for k in key]),state=row['state'],
                                     peak=row['peak'],raw=row['raw']))
    require(bridge<PLAN['tolerance'] and all(clock[i]==T or i in dead for i in range(n)),'Flow')
    require(attempted==stat['attempted'] and sum(causes.values())==stat['failed_rows'] and
            len(keys)==stat['distinct'] and failed==stat['failed_distinct'] and
            sorted(hosts)==stat['failed_paths'] and sorted(dead)==stat['domain_paths'] and
            dict(causes)==stat['reasons'],'Counts')
    if maxima:
        close(max(maxima.values()),stat['peak'],1.e-15)
        close(slack,stat['minimum_slack'],1.e-15)
        close(settlement,stat['settlement'],1.e-15)
    return dict(distinct=len(keys),attempted=attempted,multiplicity=sum(causes.values()),
                failed=failed,failed_paths=len(hosts),first_time=min(at.values(),default=None),
                prefix_reuse=attempted-len(keys),bridge=bridge,inventory=minimum if maxima else None,
                maximum=maxima,all_excess=dict(violations),excess_nodes=dict(counts))


def probe(base,e,out):
    m,f,key = val.fp.load(base,e/'修正政策')
    _,x,_ = val.nodes.inputs(base,e/'政策配点')
    folder = e/'修正政策'
    file = folder/'step4.npz'
    require(digest(file)==key['steps'][-1]['digest'],'Checkpoint')
    with np.load(file,allow_pickle=False) as a:
        expected = abs(a['probe']).max(axis=1)
        require(np.array_equal(a['coef'],np.load(folder/'policy.npy',allow_pickle=False)),'Coefficients')
    table = []
    for i in range(0,len(x),12):
        z,errors = val.rr.evaluate(m,f,x[i:i+12])
        for j,u in enumerate(errors):
            table.append(dict(id=i+j,simple=expected[i+j],full=u['peak'],reason=u['binding'],
                              state=json.dumps(x[i+j].tolist()),raw=json.dumps(u['raw']),
                              slack=u['floor'],passed=val.verdict(u)))
    require(len(table)==192 and np.isfinite([r['full'] for r in table]).all(),'Probes')
    meta = dict(n=len(table),fixed=int(sum(r['simple']>PLAN['raw'] for r in table)),
                failed=sum(not r['passed'] for r in table),maximum=max(r['full'] for r in table),
                causes=dict(Counter(r['reason'] for r in table if not r['passed'])))
    return m,meta,table


def validate(v):
    check_hashes(v,FILES)
    src = val.validate(read(val.OUT))
    require(v['plan']==PLAN and v['weights']==src['weights'] and
            list(v['groups'])==list(src['groups']),'Versions')
    require(v['probe']['n']==192 and v['probe']['fixed']==src['steps'][-1]['development']['n_over']
            and sum(v['probe']['causes'].values())==v['probe']['failed'],'Probes')
    for k,z in v['groups'].items():
        r = src['groups'][k]
        require(z['attempted']==z['distinct']+z['prefix_reuse']==r['attempted'] and
                z['distinct']==r['distinct'] and z['failed']==r['failed_distinct'] and
                z['bridge']<PLAN['tolerance'] and z['multiplicity']==r['failed_rows'] and
                bool(z['multiplicity'])==(z['first_time'] is not None),'Recount')
    require(sum(r['failed'] for r in v['groups'].values())==v['failure_rows'],'Failures')
    return v


def run(base,e,out):
    folder = e/'冻结审计'
    src = val.validate(read(val.OUT))
    require(src==read(folder/'audit.json'),'Original')
    private_directory(out)
    m,diag,table = probe(base,e,out)
    detail = []
    groups = {k:trace(m,folder,k,b,s,src['groups'][k],detail) for k,b,s in val.tapes()}
    replay = rows(folder/'witnesses.csv',src['replay']['sha256'])
    previous = list(val.prior_failures(base))
    require(len(replay)==len(previous) and all(json.loads(a['state'])==json.loads(b['state'])
                and float(a['prior'])==float(b['peak']) for a,b in zip(replay,previous)) and
            sum(bool(decision(r)[0]) for r in replay)==src['replay']['failed'],'Original witnesses')
    v = validate(dict(plan=PLAN,weights=src['weights'],sha256_lf=fingerprints(FILES),groups=groups,
                      probe=diag,failure_rows=len(detail)))
    files = {'development.csv':table}
    if detail:
        files['failures.csv'] = detail
    return finish(out,v,files)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','e','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,v)
