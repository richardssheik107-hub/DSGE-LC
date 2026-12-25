"""Conditional value of prior notice, with date-0 expectations frozen before any surprise."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_notice as sn
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_sc_notice_read_20261225.json'
FILES = [*sn.FILES,Path(__file__).resolve()]
PLAN = dict(design=sn.PLAN,unit=sn.er.PLAN['units'],level=sn.er.DIFF,
            meaning='news = announced over surprise. impact = surprise over no event. Same t=1 dates.',
            placebo=1.e-8)


def results(folder,sign,archive,ref):
    dest = folder/str(sign)
    chk = read(dest/'audit.json')
    sol = read(dest/'solve.json')
    s = chk['meta']
    check_hashes(s,sn.FILES)
    old = archive/str(sign)/'audit.json'
    require(s['plan']==sn.PLAN and s['sign']==sign and s==sol['meta']
            and s['source']==digest(old)==ref['hashes'][sn.se.PLAN['controls'].index(sign)]
            and all(s[k]==v for k,v in ref['tail'].items()),'Matched history')
    prior = read(old)
    results = {}
    gap,placebo = 0.,0.
    for tag,announced in sn.PLAN['cases'].items():
        file = dest/(tag+'.npz')
        report = file.with_suffix('.json')
        item = read(report)
        target = dest/(tag+'_check.npz')
        cert = target.with_suffix('.json')
        r = read(cert)
        require(sol['records'][tag]==digest(report)==r['input'] and item['meta']==r['meta']==s
                and item['sha']==digest(file) and tag==item['tag']==r['tag']
                and chk['records'][tag]==digest(cert) and r['sha']==digest(target),'Checked controls')
        baseline = prior['cases'][announced]['result'][1:]
        with np.load(target,allow_pickle=False) as z:
            for j,row in enumerate(r['result'],1):
                def at(k):
                    return z[f't{j}_'+k]
                raw = at('raw')
                flag = ~sn.rep.approved(abs(raw).max(1),at('floor'),at('settlement'))
                require(np.array_equal(flag,at('flags')) and flag.sum()==row['failed']
                        and len(flag)==row['n']==2*16**j and abs(raw).max()==row['peak']
                        and at('floor').min()==row['floor'] and at('settlement').max()==row['cash']
                        and row['hits']==int((at('dual')>1.e-12).sum()),'All branches')
                for k,v in row['mean'].items():
                    require(at(k).mean()==v,'Levels')
                    if tag=='base':
                        placebo = max(placebo,abs(v-baseline[j-1]['mean'][k]))
            if tag=='base':
                gap = item['max_delta']
            results[tag] = (r['result'],baseline)
    return results,dict(sign=sign,solution=digest(dest/'solve.json'),archive=digest(dest/'audit.json'),
                        policy_gap=gap,placebo=placebo)


def run(archive,out,dest):
    private_directory(dest)
    ref = sn.er.validate(read(sn.er.OUT))
    records = [results(out,s,archive,ref) for s in sn.se.PLAN['controls']]
    meta = [m for r,m in records]
    logs,impact,news,rows = {},{},{},[]
    for tag in sn.PLAN['cases']:
        logs[tag],news[tag],impact[tag] = [],[],[]
        for j in range(2):
            a,b = {},{}
            x = [r[tag][0][j] for r,m in records]
            stats = dict(n=sum(u['n'] for u in x),failed=sum(u['failed'] for u in x),
                         hits=sum(u['hits'] for u in x),peak=max(u['peak'] for u in x),
                         floor=min(u['floor'] for u in x),settlement=max(u['cash'] for u in x))
            logs[tag].append(stats)
            for k in x[0]['mean']:
                def values(t,b):
                    return np.array([r[t][b][j]['mean'][k] for r,m in records])
                surprise,announced,control = values(tag,0),values(tag,1),values('base',0)
                a[k] = sn.er.contrast(surprise,control,k)
                b[k] = sn.er.contrast(announced,surprise,k)
                for i,s in enumerate(sn.se.PLAN['controls']):
                    rows.append(dict(tag=tag,month=j+1,key=k,sign=s,
                                     surprise=surprise[i],prior=announced[i],base=control[i]))
            impact[tag].append(a)
            news[tag].append(b)
    v = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),records=meta,
                      audit=logs,impact=impact,news=news))
    return finish(dest,v,{'levels.csv':rows})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [s['sign'] for s in v['records']]==sn.se.PLAN['controls']
            and all(max(s['policy_gap'],s['placebo'])<=PLAN['placebo'] for s in v['records']),'Placebo')
    require(all(list(v[k])==list(sn.PLAN['cases']) for k in ('audit','impact','news')),'Coverage')
    for tag,x in v['audit'].items():
        require(len(x)==2,'Timing')
        for i,s in enumerate(x):
            require(s['n']==16**(2+i) and 0<=s['failed']<=s['n'] and 0<=s['hits']<=s['n']
                    and (s['failed']==0)==sn.rep.approved(s['peak'],s['floor'],s['settlement']),'Checks')
            for view in ['impact','news']:
                vec = v[view][tag][i]
                require(set(vec)==set(sn.rep.FIELDS+sn.er.DIFF+['forecast','own_sc']),'Observables')
                for c,a,b in vec.values():
                    require(np.isfinite([c,a,b]).all() and a-1.e-11<=c<=b+1.e-11,'Support')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('archive','out','dest'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.archive,a.out,a.dest)
    if a.publish:
        write_json(OUT,v)
