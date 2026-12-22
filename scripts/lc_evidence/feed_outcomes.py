"""Reconcile frozen projected solutions on every saved path, failing the whole batch on any miss."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import feed_projected_tail as pt
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

fd,ft,pa = pt.fd,pt.ft,pt.pa
fr,pc = fd.fr,fd.fr.pc
OUT = VERIFY/'lc_evidence_feed_outcomes_20261223.json'
FILES = list(dict.fromkeys([*pt.FILES,*fd.FILES,fd.OUT,Path(__file__).resolve()]))
TAPES = dict([*pa.tapes(),*ft.tapes()])
KEYS = pa.fp.PLAN['cases']
EVAL = ['matched','second','holdout','fresh']
PLAN = dict(cases=KEYS,calendars=fr.PLAN['periods'],primary=pa.PLAN,extra=pt.PLAN,batches=EVAL,
            rule='All primary and both new iid tapes must pass before economic descriptions. '
                 'Separate stress results remain mandatory. Use the first 69 months in each pooled comparison; '
                 'whole tape lengths for numerical checks and ledger bounds.')


def degrees(tag,archive,tape,raw):
    ids = np.ndindex(tape.shape)
    checked = {}
    for row in raw:
        key,x = fd.check_row(row,tape)
        i,t = key
        require(key not in checked and (not t or checked.get((i,t-1)) is not None),'Chronology')
        checked[key] = x
    g = archive['groups'][tag]
    n,T = tape.shape
    win = {str(t):fd.tally(checked,n,t) for t in [*fd.PLAN['stages'],T] if t<=T}
    b = win[str(T)]
    require(all(g[k]==b[k] for k in ('requested','passed','failed_rows')) and b['domain']==g['domain_stops']
            and b['after']==g['after_stop'] and b['failed_paths']==len(g['failed_paths']),'Tally')
    for k in ('peak','minimum_slack','settlement'):
        close(g[k],b[k],1.e-13)
    if tag in ft.PLAN['outcomes']:
        direct = archive['direct'][tag]
        times = [*ft.PLAN['checkpoints'],T-1]
    elif tag in ('matched','holdout'):
        direct = archive['direct' if tag=='matched' else 'additional']
        times = [0,34,68]
    else:
        direct,times = [],[]
    ok = fd.direct(direct,times)
    first = min((k for k in checked if not checked[k] or not checked[k]['pass_']),
                key=lambda k:(k[1],k[0]),default=None)
    trigger = None
    if first is not None:
        i,t = first
        hit = next(r for r in raw if (int(r['path']),int(r['t']))==first)
        trigger = dict(path=i,date=t,shock=int(tape[i,t]),cause=hit['error'] or hit['binding'])
    require(b['first']==(first[1] if first else None),'First failure')
    if b['passed']==n*T:
        require(set(checked)==set(ids),'Full grid')
    return dict(windows=win,batch=b,state_link=g['state_link'],direct_ok=ok,probes=direct,
                trigger=trigger,passed=bool(b['passed']==n*T and ok and g['state_link']<=1.e-8))


def economic(m,tag,data):
    tape = TAPES[tag]
    data.sort(key=lambda r:(int(r['path']),int(r['t'])))
    fields = list(dict.fromkeys([*pc.KEYS,*fr.audit.FIELDS,'earmarked','client','toll','forecast',
                                 'committed_own','unassigned','a_sc','a_mica','a_salt','basis','premium']))
    z = {k:np.array([float(r[k]) for r in data]).reshape(tape.shape) for k in fields}
    x = np.array([json.loads(r['state']) for r in data]).reshape(*tape.shape,m.ns)
    ledgers = fr.ledgers(m,x,m.eps[tape],z)
    pos = np.stack([z['position_I'],z['position_D']])
    demand = np.maximum(abs(pos).max(0),abs(pos.sum(0)))/z['q']
    close(abs(z['forecast']-z['forward']-z['premium']).max(),0.,1.e-12)
    spread = z['forecast']-z['spot']
    ledgers.update(exposure=fr.bounds(demand),delivery=fr.bounds(z['earmarked']+z['client']),
                   physical=fr.bounds(z['physical']),premium=fr.bounds(z['premium']),
                   premium_sd_ratio=float(z['premium'].std()/spread.std()))
    vals = np.log(np.stack([z[k] for k in pc.KEYS],axis=-1))
    keep = {}
    for label,scope in PLAN['calendars'].items():
        q,per = pc.table(vals[:,:69],scope)
        q['four'] = bool(pc.four(q['cor']))
        q['centered'] = [[i,*[float(per[k][i]) for k in ('pq','ps','now','future')]]
                         for i in range(len(tape))]
        keep[label] = q
    return dict(accounts=ledgers,periods=keep)


def one(root,key,reference):
    main = root/'原料投影冻结'/key
    tail = root/'投影扩展'/key
    old = read(main/'audit.json')
    after = read(tail/'audit.json')
    check_hashes(old,pa.FILES)
    check_hashes(after,pt.FILES)
    require(after['plan']==pt.PLAN and old['plan']==pa.PLAN and old['key']==after['key']==key and
            after['original']==digest(main/'audit.json')==reference['archive'] and
            after['rule']==old['solution']==reference['frozen']==digest(root/'原料投影政策'/key/'rule.npz')
            and after['policy']==old['policy']==reference['policy']==digest(root/'原料随机'/key/'order6.npz'),
            'One frozen rule')
    groups,logs = {},{}
    for folder,info,tapes in [(main,old,dict(pa.tapes())),(tail,after,dict(ft.tapes()))]:
        seq = rows(folder/'tapes.csv',info['local_sha256']['tapes.csv'])
        data = rows(folder/'rows.csv',info['local_sha256']['rows.csv'])
        require(set(r['tag'] for r in data)==set(tapes)==set(info['groups'])==set(info['overlap'])
                and not any(info['overlap'].values()) and
                len(seq)==sum(len(x) for x in tapes.values()),'All batches, no training overlap')
        for tag,tape in tapes.items():
            hs = [r for r in seq if r['tag']==tag]
            require([int(r['path']) for r in hs]==list(range(len(tape))) and
                    np.array_equal([json.loads(r['signs']) for r in hs],tape),'Tapes')
            logs[tag] = [r for r in data if r['tag']==tag]
            groups[tag] = degrees(tag,info,tape,logs[tag])
            if folder==main:
                b = reference['groups'][tag]
                for k in b:
                    require(groups[tag][k]==b[k],'Independent primary check')
    ok = all(groups[t]['passed'] for t in ['impact',*EVAL])
    require(ok==(reference['complete'] and groups['fresh']['passed']),'Acceptance')
    obj = dict(policy=after['policy'],correction=after['rule'],audit=digest(tail/'audit.json'),
               local=after['local_sha256'],groups=groups,iid=ok,all_paths=all(g['passed'] for g in groups.values()),
               economics={})
    if ok:
        m = fr.fj.model(fr.fj.CASES[key])
        obj['economics'] = {tag:economic(m,tag,logs[tag]) for tag in EVAL}
    return obj


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==KEYS,'Scope')
    prev = fd.validate(read(fd.OUT))
    for key,item in v['cases'].items():
        ref = prev['cases'][key]['projection']
        require(item['policy']==ref['policy'] and item['correction']==ref['frozen'] and
                list(item['groups'])==list(TAPES),'Frozen rules')
        for name,h in item['groups'].items():
            b = h['batch']
            require(b['requested']==TAPES[name].size==b['passed']+b['failed_rows']+b['after'] and
                    h['passed']==(b['passed']==b['requested'] and h['direct_ok'] and h['state_link']<=1.e-8)
                    and (b['first'] is None)==(h['trigger'] is None),'Failure accounting')
        require(item['all_paths']==all(g['passed'] for g in item['groups'].values()) and
                item['iid']==(ref['complete'] and item['groups']['fresh']['passed']) and
                list(item['economics'])==(EVAL if item['iid'] else []),'Separate gates')
        for name,group in item['economics'].items():
            require(group['accounts']['free'][0]>0.,'Positive free stock')
            for q in group['periods'].values():
                require(q['n']==len(TAPES[name])==len(q['centered']) and q['four']==bool(pc.four(q['cor'])) and
                        q['count']==sum(p>0 and s<0 and b>0 and b>f for _,p,s,b,f in q['centered']),
                        'Per-path directions')
    return v


def run(root,out):
    private_directory(out)
    parent = fd.validate(read(fd.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    report = []
    for key in KEYS:
        item = v['cases'][key] = one(root,key,parent['cases'][key]['projection'])
        for tag,g in item['groups'].items():
            report.append(dict(key=key,tag=tag,accepted=g['passed'],**g['batch']))
        print(key,item['iid'],item['all_paths'],flush=True)
    return finish(out,validate(v),{'outcomes.csv':report})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.root,args.out)
    if args.publish:
        write_json(OUT,v)
