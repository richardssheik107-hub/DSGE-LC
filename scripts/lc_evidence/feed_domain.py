"""Recompute the tested support and first failures, without selecting passing trajectories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import feed_review as fr, feed_tail as ft, feed_projection_audit as pa
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,
                     private_directory,read,require,rows,write_json)

OUT = VERIFY/'lc_evidence_feed_domain_20261223.json'
FILES = list(dict.fromkeys([*ft.FILES,*fr.FILES,*pa.FILES,fr.OUT,Path(__file__).resolve()]))
PLAN = dict(extension=ft.PLAN,projection=pa.PLAN,baseline=fr.PLAN,rule='Each full tape including failures',
            stages=[16,34,69,96,120],limits=[1.e-8,1.e-12])
RULES = ('T6','R6','projection')


def direct(checks,times):
    if not all('error' not in r for r in checks):
        return False
    return ([r['t'] for r in checks]==times and all(
        r['branches']==256 and max(r['absolute'],r['ore_peak'],r['allocation_error'])<=PLAN['limits'][0]
        and r['settlement']<=PLAN['limits'][1] and r['minimum_slack']>0. for r in checks))


def check_row(r,tape):
    i,t = int(r['path']),int(r['t'])
    require(0<=i<len(tape) and 0<=t<tape.shape[1] and int(r['sign'])==tape[i,t],'Time and shock')
    valid = r['valid']=='True'
    require(r['valid'] in ('True','False'),'Validity')
    if r['error']:
        require(not valid,'Domain stop')
        return (i,t),None
    raw = json.loads(r['raw'])
    z = np.fromiter(raw.values(),float)
    require(np.isfinite(z).all(),'Raw fields')
    p = float(abs(z).max())
    close(p,float(r['peak']),1.e-13)
    fee,slack = float(r['settlement']),float(r['floor'])
    good = p<=PLAN['limits'][0] and fee<=PLAN['limits'][1] and slack>0.
    require(valid==good,'Stored flag')
    require(abs(float(r['basis'])+float(r['premium'])-float(r['forecast'])+float(r['spot']))<1.e-12,
            'Futures identity')
    return (i,t),dict(peak=p,settlement=fee,floor=slack,producer=abs(raw[fr.PRODUCER]),pass_=valid)


def tally(points,n,N):
    obs = [u for (i,t),u in points.items() if t<N]
    attempted = [u for u in obs if u is not None]
    bad = [(t,i) for (i,t),u in points.items() if t<N and (u is None or not u['pass_'])]
    require(attempted and len(obs)<=n*N,'Coverage')
    return dict(passed=sum(r['pass_'] for r in attempted),requested=n*N,failed_rows=len(bad),
                domain=len(obs)-len(attempted),after=n*N-len(obs),first=min(bad,default=(None,None))[0],
                failed_paths=len({i for t,i in bad}),producer=sum(r['producer']>1.e-8 for r in attempted),
                minimum_slack=min(r['floor'] for r in attempted),
                settlement=max(r['settlement'] for r in attempted),peak=max(r['peak'] for r in attempted))


def archive(folder,rule,key,reference,projection=None):
    fit = rule=='projection'
    info = read(folder/'audit.json')
    check_hashes(info,pa.FILES if fit else ft.FILES)
    require(info['key']==key and info['policy']==reference['policy'] and
            info['plan']==(pa.PLAN if fit else ft.PLAN),'Same signed base and plan')
    if fit:
        spec = read(projection/'metadata.json')
        check_hashes(spec,pa.pr.FILES)
        require(spec['key']==key and spec['policy']==info['policy'] and spec['metrics']==info['metrics']
                and digest(projection/'rule.npz')==info['solution']==spec['correction'] and
                digest(projection/'metadata.json')==info['manifest'] and not any(info['overlap'].values()),
                'Correction')
        tapes = dict(pa.tapes())
        probe = dict(matched=info['direct'],holdout=info['additional'])
    else:
        require(info['rule']==rule,'Evaluator')
        tapes = dict(ft.tapes())
        if rule=='R6':
            require(max(info['check'].values())<=1.e-13,'Coefficient certificate')
            tapes.update(fr.audit.driver(6).tapes())
        probe = info['direct']
    sequence = rows(folder/'tapes.csv',info['local_sha256']['tapes.csv'])
    require(set(info['groups'])==set(tapes) and len(sequence)==sum(map(len,tapes.values())),'Tapes')
    by = {tag:{} for tag in tapes}
    file = folder/'rows.csv'
    require(digest(file)==info['local_sha256']['rows.csv'],'Raw output')
    with file.open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            tag = r['tag']
            index,item = check_row(r,tapes[tag])
            i,t = index
            require(index not in by[tag] and (not t or by[tag].get((i,t-1)) is not None),'Missing link')
            by[tag][index] = item
    out = dict(policy=info['policy'],archive=digest(folder/'audit.json'),local=info['local_sha256'],
               frozen=info['solution' if fit else 'tables'],tests=info['metrics' if fit else 'check'],
               probes=probe,groups={})
    for tag,tape in tapes.items():
        idx = [r for r in sequence if r['tag']==tag]
        n,T = tape.shape
        require([int(r['path']) for r in idx]==list(range(n)) and np.array_equal(
            [json.loads(r['signs']) for r in idx],tape),'Unexpected history')
        horizons = [t for t in PLAN['stages'] if t<T]+[T]
        win = {str(t):tally(by[tag],n,t) for t in horizons}
        g = info['groups'][tag]
        b = win[str(T)]
        require(all(b[k]==g[k] for k in ('requested','passed','failed_rows')) and
                b['domain']==g['domain_stops'] and b['after']==g['after_stop'] and
                b['failed_paths']==len(g['failed_paths']),'Group coverage')
        for k in ['peak','minimum_slack','settlement']:
            close(b[k],g[k],1.e-13)
        times = [0,34,68,T-1] if tag in ft.PLAN['outcomes'] else (
            [0,34,68] if tag in ('matched','holdout') else [])
        same = direct(probe.get(tag,[]),times)
        out['groups'][tag] = dict(windows=win,batch=b,state_link=g['state_link'],direct_ok=same,
                                 passed=bool(b['passed']==n*T and same and g['state_link']<=1.e-8))
    out['original'] = reference['accepted'] if rule=='T6' else all(
        out['groups'][tag]['passed'] for tag in ('impact','matched','second'))
    out['complete'] = out['original'] and all(g['passed'] for g in out['groups'].values())
    if fit:
        require(info['original_pass']==out['original'] and info['accepted']==out['complete'],'Recheck gates')
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and set(v['cases'])==set(fr.fj.CASES),'Scope')
    for key,case in v['cases'].items():
        require(set(case)==set(RULES if key in pa.fp.PLAN['cases'] else RULES[:2]),'Evaluators')
        require(len({x['policy'] for x in case.values()})==1,'Policy provenance')
        for rule,item in case.items():
            for tag,g in item['groups'].items():
                b = g['batch']
                require(b['passed']+b['failed_rows']+b['after']==b['requested'] and
                        b['domain']<=b['failed_rows'] and
                        (b['first'] is None)==(not b['failed_rows']),'Coverage')
                require(g['passed']==(b['peak']<=1.e-8 and b['minimum_slack']>0. and
                        b['settlement']<=1.e-12 and not b['domain'] and not b['after'] and
                        g['direct_ok'] and g['state_link']<=1.e-8),'Finite test')
            require(item['complete']==(item['original'] and all(g['passed'] for g in item['groups'].values())),
                    'Joint acceptance')
    return v


def run(root,out):
    private_directory(out)
    ref = read(fr.OUT)
    check_hashes(ref,fr.FILES)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    log = []
    for key,r in ref['by_order']['6'].items():
        z = v['cases'][key] = {}
        for label in RULES:
            if label=='projection' and key not in pa.fp.PLAN['cases']:
                continue
            file = root/'原料投影冻结'/key if label=='projection' else root/'原料延展'/label/key
            item = z[label] = archive(file,label,key,r,root/'原料投影政策'/key)
            for tag,b in item['groups'].items():
                for horizon,w in b['windows'].items():
                    log.append(dict(key=key,method=label,group=tag,horizon=horizon,**w))
            print(key,label,item['original'],item['complete'],flush=True)
    return finish(out,validate(v),{'checks.csv':log})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    x = p.parse_args()
    summary = run(x.root,x.out)
    if x.publish:
        write_json(OUT,summary)
