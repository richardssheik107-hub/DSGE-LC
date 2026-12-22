"""Decompose the inherited whole 69-month histories with exact level differences."""
import argparse
from pathlib import Path
import json

import numpy as np

from . import feed_stream_read as sr
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,
                     require,rows,write_json)

fd,fs = sr.fd,sr.fs
OUT = VERIFY/'lc_evidence_feed_accounts_20261223.json'
FILES = list(dict.fromkeys([*sr.FILES,Path(__file__).resolve()]))
PLAN = dict(designs=fs.RULES,windows=sr.PLAN['changes'],samples=['matched','second'],pairs=sr.PAIRS,
            blocks=sr.ATTR,checks=fs.PLAN['checks'],
            purpose='Compare each primary calendar as originally defined. No stress or newer '
                    'histories are combined with these samples. Use all 69 dates for ledger tests.')


def data(root,key):
    folder = root/('原料投影冻结' if fs.RULES[key]=='projection' else '原料冻结6')/key
    rec = read(folder/'audit.json')
    m,_,sha,change = fs.rule(root,key)
    require(rec['accepted'] and sha==rec['policy'] and rec.get('solution')==change and
            fd.direct(rec['direct'],PLAN['checks']),'Complete primary pass')
    if change:
        check_hashes(rec,fs.pa.FILES)
        require(not any(rec['overlap'].values()),'No overlap')
    logs = rows(folder/'rows.csv',rec['local_sha256']['rows.csv'])
    batches = dict(fs.ft.a.driver(6).tapes())
    out = dict(policy=sha,correction=change,source=digest(folder/'audit.json'),samples={})
    for name in PLAN['samples']:
        tape = batches[name]
        batch = sorted((r for r in logs if r['tag']==name),key=lambda r:(int(r['path']),int(r['t'])))
        require(rec['groups'][name]['passed']==len(batch)==tape.size and
                rec['groups'][name]['state_link']<=1.e-8,'Full batch')
        for r,idx in zip(batch,np.ndindex(tape.shape),strict=True):
            h,b = fd.check_row(r,tape)
            require(h==idx and b['pass_'],'Point')
        z = {k:np.array([float(r[k]) for r in batch]).reshape(tape.shape) for k in sr.FIELDS}
        x = np.array([json.loads(r['state']) for r in batch]).reshape(*tape.shape,m.ns)
        terms = sr.ledger(m,z,x)
        acc = sr.fr.ledgers(m,x,m.eps[tape],z)
        v = out['samples'][name] = dict(rows=len(batch),errors=terms,accounts=acc,periods={})
        vals = np.log(np.stack([z[k] for k in sr.pc.KEYS],axis=-1))
        for window,scope in PLAN['windows'].items():
            a = sr.series(m,z,scope)
            sums,parts,ratios = {},{},{}
            norm = np.linalg.norm
            for k,(l,r) in sr.PAIRS.items():
                sums[k] = float((a[l]*a[r]).sum()/norm(a[l])/norm(a[r]))
            for label,fields in sr.ATTR.items():
                l,r = sr.PAIRS[label.split('_')[0]]
                den = norm(a[l])*norm(a[r])
                parts[label] = {k:float((a[l]*a[k]).sum()/den) for k in fields}
                ratios[label] = {k:float(norm(a[k])/norm(a[r])) for k in fields}
            older,_ = sr.pc.table(vals,scope)
            for k,orig in [('pq','pq'),('ps','ps'),('qs','qs'),('basis_now','now'),('basis_ahead','future')]:
                close(sums[k],older['cor'][orig],1.e-11)
            v['periods'][window] = dict(cor=sums,parts=parts,ratios=ratios,count=older['count'],
                                        four=bool(sr.pc.four(older['cor'])))
    return out


def validate(v):
    check_hashes(v,FILES)
    ref = read(sr.fr.OUT)['by_order']['6']
    require(v['plan']==PLAN and list(v['cases'])==list(fs.RULES),'Scope')
    for k,e in v['cases'].items():
        require(e['policy']==ref[k]['policy'] and bool(e['correction'])==(fs.RULES[k]=='projection')
                and list(e['samples'])==PLAN['samples'],'Source')
        for batch,u in e['samples'].items():
            require(max(u['errors'].values())<1.e-10 and u['rows']==(2208 if batch=='matched' else 552)
                    and list(u['periods'])==list(PLAN['windows']),'Complete ledgers')
            for w,a in u['periods'].items():
                r = a['cor']
                require(list(r)==list(sr.PAIRS) and list(a['parts'])==list(sr.ATTR) and all(
                    abs(h)<=1. for h in r.values()),'Stats')
                require(a['four']==(r['pq']>0 and r['ps']<0 and r['basis_now']>0 and
                                     r['basis_now']>r['basis_ahead']),'Signs')
                if ref[k]['accepted']:
                    for tag in ('pq','ps','qs'):
                        close(r[tag],ref[k]['batches'][batch]['periods'][w]['cor'][tag],1.e-11)
                for tag,b in a['parts'].items():
                    require(list(b)==sr.ATTR[tag],'Components')
                    close(sum(b.values()),r[tag.split('_')[0]],1.e-10)
    return v


def run(root,out):
    private_directory(out)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases={})
    export = []
    for key in fs.RULES:
        d = v['cases'][key] = data(root,key)
        for cohort,c in d['samples'].items():
            for w,z in c['periods'].items():
                for label,terms in z['parts'].items():
                    for name,value in terms.items():
                        export.append(dict(key=key,cohort=cohort,window=w,ledger=label,component=name,value=value))
        print(key,max(d['samples']['matched']['errors'].values()),flush=True)
    return finish(out,validate(v),{'components.csv':export})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('root','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--publish',action='store_true')
    x = parser.parse_args()
    item = run(x.root,x.out)
    if x.publish:
        write_json(OUT,item)
