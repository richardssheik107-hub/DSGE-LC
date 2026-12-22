"""Separate ledger replay of private T6 logs. Recompute transfer and inventory checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import ore_index_paths as indexed, stock_adjust_paths as stock
from .record import (VERIFY, close, check_hashes, digest, fingerprints, private_directory,
                     read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_ore_index_check_20261222.json'
FILES = list(dict.fromkeys([*indexed.FILES,*stock.FILES,stock.OUT,
                             indexed.OUT,Path(__file__).resolve()]))


def audit_rows(name,sample,m):
    peak = 0.
    ledger = 0.
    low = np.inf
    failures = 0
    entries = {}
    for row in sample:
        i,t = int(row['path']),int(row['t'])
        require((i,t) not in entries,'Duplicate')
        x = np.array(json.loads(row['state']))
        entries[i,t] = row
        raw = json.loads(row['raw'])
        if row['error']:
            require(row['valid']=='False' and raw['message'],'Unmarked termination')
            failures += 1
            continue
        err = max(abs(v) for v in raw.values())
        close(err,float(row['peak']),1e-15)
        close(err,abs(raw[row['binding']]),1e-15)
        passed = err<=1.e-8 and float(row['floor'])>0 and float(row['settlement'])<=1e-12
        require(str(passed)==row['valid'],'Wrong pass label')
        peak = max(peak,err)
        failures += int(not passed)
        q = float(row['q'])
        p = m.p
        # Compare the variable part of the bill with the payment by the processor.
        due = (1-m.late)*float(row['c'])+m.late*x[5]
        E = m.e*due/p.inventory_survival
        T = m.tau*((1-m.e)*x[19]+E)
        real = p.m_bar*np.exp(x[1])
        premium = (0. if name=='baseline' else
                   p.m_bar*(float(row[name])/m.c0.spot-1.)*indexed.PLAN['rate'])
        paid = float(row['paid']) if name!='baseline' else real
        transfer = float(row.get('transfer',0.))
        proc = paid*q-.5*real*T
        client = .5*real*T
        low = min(low,proc/q)
        ledger = max(ledger,abs(transfer-q*premium),abs(proc+client-transfer-real*q),
                     abs(real+premium-paid),abs(T-float(row['toll'])),
                     abs(E+float(row['inv'])-float(row['physical'])))
    require(ledger<1e-11,'Flow discrepancy')
    return dict(peak=float(peak),ledger=float(ledger),minimum_net=float(low),
                failures=failures,count=len(sample))


def chain(sample,n):
    # Each row is one independent history. Center separately before pooling.
    x = sorted(sample,key=lambda r:(int(r['path']),int(r['t'])))
    def value(k):
        return np.array([float(r[k]) for r in x]).reshape(n,69)
    p,f = value('spot'),value('forward')
    b = np.log(f[:,48:68]/p[:,48:68])
    y = np.log(p[:,49:69]/p[:,48:68])
    g = np.log(p[:,48:68]/p[:,47:67])
    err = np.log(p[:,49:69]/f[:,48:68])
    require(abs(err+b-y).max()<1e-12,'Endpoint identity')
    def center(a):
        return a-a.mean(1,keepdims=True)
    def corr(a,b):
        u,v = center(a),center(b)
        return np.sum(u*v,axis=1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1)
    def summarize(a):
        return [float(v) for v in np.quantile(a,[0,.5,1])]
    def sd(a):
        return float(np.linalg.norm(center(a))/np.sqrt(n*19))
    return dict(now=summarize(corr(g,b)),future=summarize(corr(b,y)),sd_error=sd(err),
                sd_spread=sd(b),sd_price=sd(g),error_width=float(np.ptp(err)),
                max_path_width=float(np.ptp(err,axis=1).max()))


def validate(v):
    check_hashes(v,FILES)
    r = indexed.validate(read(indexed.OUT))
    require(list(v['cases'])==indexed.PLAN['names'] and len(set(v['policies']))==3,'Scope')
    require(v['policies']==[u['policy'] for u in r['cases'].values()] and
            v['policies'][0]==read(indexed.op.OUT)['weights']['6'],'Policies')
    for name,case in v['cases'].items():
        for tag,group in case.items():
            other = r['cases'][name]['groups'][tag]
            require(other['attempted']==group['count'] and group['failures']==other['failed_rows']
                    and group['ledger']<1e-11,'Tallies')
            close(other['peak'],group['peak'],1e-15)
    require(set(v['chain'])=={'baseline','spot','forward','inventory1','inventory4'},'Chain')
    return v


def run(e,root,out):
    private_directory(out)
    src = indexed.validate(read(indexed.OUT))
    policies = stock.validate(read(stock.OUT))
    v = dict(sha256_lf=fingerprints(FILES),policies=[],cases={},chain={})
    for name in indexed.PLAN['names']:
        info = src['cases'][name]
        weights = e/'产线政策' if name=='baseline' else root/'矿价A'/name
        m,_,key = indexed.frozen(name,weights)
        require(key==info['policy'],'Frozen digest changed')
        v['policies'].append(key)
        path = root/'验证A'/name
        data = rows(path/'rows.csv',info['local_sha256']['rows.csv'])
        v['cases'][name] = {}
        for tag,indices in indexed.tapes():
            subset = [r for r in data if r['tag']==tag]
            require(all(int(r['sign'])==indices[int(r['path']),int(r['t'])] for r in subset),'Signs')
            v['cases'][name][tag] = audit_rows(name,subset,m)
            if tag=='same' and info['groups'][tag]['passed']==indices.size:
                z = chain(subset,len(indices))
                close(z['sd_spread'],info['groups'][tag]['moments']['chain']['sd'],1e-12)
                v['chain'][name] = z
    for name in ('O114','inventory1','inventory4'):
        rec = policies['runs'][name]
        require(rec['all_pass'],'Stock archive')
        raw = rows(root/'库存调整'/name/'rows.csv',rec['local_sha256']['rows.csv'])
        matched = [r for r in raw if r['tag']=='matched']
        indices = dict(indexed.tapes())['same']
        require(all(int(r['sign'])==indices[int(r['path']),int(r['t'])] for r in matched),'Matched')
        z = chain(matched,len(indices))
        if name=='O114':
            require(z==v['chain']['baseline'],'Baseline reread')
        else:
            v['chain'][name] = z
    write_json(out/'audit.json',validate(v))
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','root','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.e,args.root,args.out)
    if args.publish:
        write_json(OUT,v)
