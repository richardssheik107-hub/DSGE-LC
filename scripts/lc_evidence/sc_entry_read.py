"""Reconstruct matched conditional means from the complete two-date opening experiment."""
import argparse
from pathlib import Path

import numpy as np

from . import sc_entry_audit as replay
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

se = replay.se
OUT = VERIFY/'lc_evidence_sc_entry_read_20261225.json'
FILES = [*replay.FILES,Path(__file__).resolve()]
COMPARE = [['slots','base'],['cap','base'],['joint','base'],['joint','cap'],['joint','slots'],
           ['later','base'],['later_cap','base'],['later_joint','base'],['later_joint','later_cap'],
           ['later_joint','later'],['pulse','base']]
DIFF = ['basis','premium','reserve','before','dual','use','arrivals','raw_cost']
PLAN = dict(event=se.PLAN,pairs=COMPARE,level=DIFF,
            units='Differences in model units for level list. Otherwise percent of reference conditional mean. '
                  'Equal mass per sign. Take ratios after averaging. Min and max across initial sign pairs. '
                  'All tests include failed nodes and all children, even in contrast means.')


def read_pair(source,root,sign):
    dest = root/str(sign)
    h = read(dest/'audit.json')
    m = h['meta']
    check_hashes(m,replay.FILES)
    solve = source/str(sign)/'solve.json'
    r = read(solve)
    check_hashes(m['input'],se.FILES)
    require(m['solution']==digest(solve) and r['meta']==m['input'] and
            r['meta']['sign']==sign and r['meta']['plan']==se.PLAN and
            list(h['cases'])==list(se.PLAN['calendars']),'Design')
    for name,entry in h['cases'].items():
        file = solve.parent/(name+'.npz')
        record = file.with_suffix('.json')
        tag = read(record)
        require(r['records'][name]==digest(record) and tag['sha']==digest(file) and
                tag['tag']==name and tag['meta']==r['meta'],'Decision archive')
        path = dest/(name+'.npz')
        require(digest(path)==entry['sha'] and read(path.with_suffix('.json'))==dict(meta=m,case=name,**entry),
                'Archive')
        with np.load(path,allow_pickle=False) as z:
            for t,s in enumerate(entry['result']):
                def at(k):
                    return z['t'+str(t)+'_'+k]
                raw = at('raw')
                peak = abs(raw).max(1)
                flags = ~replay.approved(peak,at('floor'),at('settlement'))
                require(s['n']==len(raw)==2*16**t and s['failed']==int(flags.sum())
                        and s['peak']==peak.max() and s['floor']==at('floor').min()
                        and s['cash']==at('settlement').max() and (at('dual')>1.e-12).sum()==s['hits']
                        and np.array_equal(flags,at('flags')),'Node flags')
                for k,v in s['mean'].items():
                    require(np.mean(at(k))==v,'Node mean')
                np.testing.assert_allclose(at('before')+at('arrivals')-at('use'),at('reserve'),rtol=0.,atol=1.e-12)
                if t>0:
                    np.testing.assert_allclose(at('before'),np.repeat(z[f't{t-1}_reserve'],16),rtol=0.,atol=1.e-12)
    return h,digest(dest/'audit.json')


def gap(x,y,k):
    if k in DIFF:
        return x-y
    require(np.all(y>0.),'Denominator')
    return (x/y-1.)*100.


def contrast(x,y,k):
    u = gap(x,y,k)
    return [float(gap(x.mean(),y.mean(),k)),float(u.min()),float(u.max())]


def run(source,root,out):
    private_directory(out)
    pairs = [read_pair(source,root,i) for i in se.PLAN['controls']]
    histories = [x['cases'] for x,_ in pairs]
    certs = [x['meta']['input'] for x,_ in pairs]
    signature = {k:certs[0][k] for k in ['policy','sample','correction']}
    require(all(all(c[k]==v for k,v in signature.items()) for c in certs),'One continuation')
    levels,table,items = {},{},[]
    for name in se.PLAN['calendars']:
        series = []
        for t in range(3):
            s = [h[name]['result'][t] for h in histories]
            high = max(s,key=lambda row:row['peak'])
            a = dict(n=sum(v['n'] for v in s),peak=high['peak'],binding=high['binding'],
                     floor=min(v['floor'] for v in s),cash=max(v['cash'] for v in s),
                     failed=sum(v['failed'] for v in s),hits=sum(v['hits'] for v in s))
            series.append(a)
            levels[name,t] = {k:np.array([v['mean'][k] for v in s]) for k in high['mean']}
            for i,v in enumerate(s):
                items.append(dict(case=name,month=t,sign=se.PLAN['controls'][i],
                                  failed=v['failed'],hits=v['hits'],**v['mean']))
        table[name] = series
    changes = {}
    for name,base in COMPARE:
        changes[name+'-'+base] = [
            {k:contrast(v,levels[base,t][k],k) for k,v in levels[name,t].items()} for t in range(3)]
    v = validate(dict(sha256_lf=fingerprints(FILES),plan=PLAN,hashes=[z for _,z in pairs],
                      tail=signature,audit=table,changes=changes))
    return finish(out,v,{'levels.csv':items})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['audit'])==list(se.PLAN['calendars'])
            and len(set(v['hashes']))==8 and list(v['changes'])==[x+'-'+y for x,y in COMPARE],'All designs')
    for name,path in v['audit'].items():
        require(len(path)==3,'Tail including return')
        for t,s in enumerate(path):
            require(s['n']==16**(t+1) and 0<=s['failed']<=s['n'] and 0<=s['hits']<=s['n']
                    and (s['failed']==0)==replay.approved(s['peak'],s['floor'],s['cash']),'All nodes')
            if t==2 or se.PLAN['calendars'][name][t][1] is None:
                require(s['hits']==0,'No shadow charge on unrestricted dates')
    for c in v['changes'].values():
        require(len(c)==3,'All dates')
        for u in c:
            require(set(replay.FIELDS+DIFF+['forecast','own_sc'])==set(u),'Outcomes')
            for k,(x,a,b) in u.items():
                require(np.isfinite([x,a,b]).all() and a-1.e-11<=x<=b+1.e-11,'Means bounded')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('source','root','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = run(a.source,a.root,a.out)
    if a.publish:
        write_json(OUT,v)
