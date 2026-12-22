"""Exact identities for turnover, order timing and price/volume co-movement on sign cubes."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import feed_streams as fs, feed_domain as fd
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

fr,pc = fd.fr,fd.fr.pc
OUT = VERIFY/'lc_evidence_feed_stream_read_20261223.json'
FILES = list(dict.fromkeys([*fs.FILES,*fr.FILES,Path(fd.__file__).resolve(),fr.OUT,Path(__file__).resolve()]))
MASKS = ['mean','order','materials','investment_margin','order_materials','order_investment',
         'materials_investment','all']
WHICH = [[],[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]]
W = np.array([np.prod(fs.SIGNS[:,v],axis=1) for v in WHICH])
PAIRS = dict(pq=['p','q'],ps=['p','s'],qs=['q','s'],p_free=['p','free'],p_lock=['p','lock'],
             basis_now=['p','basis'],basis_ahead=['ahead','basis'],order_price=['c','p'],
             order_invoice=['c','point'],order_advance=['c','advance'],order_plan=['c','plan'],
             order_future_q=['c','future_q'],plan_future_q=['plan','future_q'])
ATTR = dict(pq=['unassigned','committed_own','toll'],ps=['inv','earmarked','client'],
            qs=['inv','earmarked','client'],pq_schedule=['inherited','deviation'],
            ps_due=['inv','latest','previous'],qs_due=['inv','latest','previous'],
            pq_routes=['q_sc','q_mica','q_salt'])
PLAN = dict(run=fs.PLAN,changes=fr.PLAN['periods'],modes=MASKS,pairs=PAIRS,parts=ATTR,mask=WHICH,
            normalization='Center each path before combining cross products. Log-mean contributions '
                          'share the denominator of the parent correlation. Independent unit is one '
                          'seed history, not a corner. Use all blocks or withhold a design.')
FIELDS = list(dict.fromkeys([*pc.KEYS,*fr.audit.FIELDS,'earmarked','client','toll','physical_delivery',
             'batch_new','due_next','point_price','advance_price','charge','U','ds','committed_own',
             'unassigned','a_sc','a_mica','a_salt','premium','forecast']))


def ledger(m,z,x):
    """Rebuild invoices, new work, the due queue and stock ownership independently."""
    tests = dict(queue=z['due_next']-(1.-m.late)*z['c']-m.late*x[:,:,5],due=z['due']-x[:,:,19],
                 batch=z['batch_new']-(1.-m.e)*z['due']-m.e*z['due_next']/m.loss,
                 earmarked=z['earmarked']-(1.-m.tau)*m.e*z['due_next']/m.loss,
                 client=z['client']-m.tau*m.e*z['due_next']/m.loss,
                 toll=z['toll']-m.tau*z['batch_new'],production=z['q']-z['unassigned']-z['toll']-z['committed_own'],
                 delivery=z['physical_delivery']-z['due']-z['ds'],
                 stock=z['physical']-z['inv']-z['client']-z['earmarked'],
                 goods=z['physical']-z['q']+z['physical_delivery']-m.loss*(x[:,:,18]+m.e*x[:,:,19]/m.loss),
                 point=z['point_price']-z['spot']-m.tau*z['charge'],
                 advance=z['advance_price']-z['point_price']+m.share*z['U']-m.charge_store,
                 premium=z['forecast']-z['forward']-z['premium'],
                 schedule=z['planned'][:,:-1]-x[:,1:,17],contract=z['c'][:,:-1]-x[:,1:,5])
    errors = {k:float(abs(u).max()) for k,u in tests.items()}
    require(max(errors.values())<1.e-10,'Accounting identities')
    return errors


def series(m,z,dates):
    lo,hi = dates
    def diff(x,shift=0):
        return x[:,lo+shift:hi+shift]-x[:,lo-1+shift:hi-1+shift]
    def d(k,shift=0):
        return diff(np.log(z[k]),shift)
    u = dict(p=d('spot'),q=d('q'),s=d('physical'),free=d('inv'),
             lock=d('earmarked'),c=d('c'),point=d('point_price'),advance=d('advance_price'),
             plan=d('planned'),future_q=d('q',1),ahead=d('spot',1),
             basis=np.log(z['forward']/z['spot'])[:,lo:hi])
    def factor(k):
        lag = z[k][:,lo-1:hi-1]
        a = diff(z[k])/lag
        return np.divide(np.log1p(a),a,out=np.ones_like(a),where=a!=0.)/lag
    fq,fs_ = factor('q'),factor('physical')
    for k in ATTR['pq']+ATTR['pq_routes']:
        u[k] = diff(z[k])*fq
    for k in ATTR['ps']:
        u[k] = diff(z[k])*fs_
    u['latest'] = (1.-m.late)*m.e/m.loss*diff(z['c'])*fs_
    u['previous'] = m.late*m.e/m.loss*diff(z['c'],-1)*fs_
    u['inherited'] = diff(z['planned'],-1)*fq
    u['deviation'] = (diff(z['q'])-diff(z['planned'],-1))*fq
    for tag,parts in ATTR.items():
        close(abs(sum(u[k] for k in parts)-u[PAIRS[tag.split('_')[0]][1]]).max(),0.,1.e-12)
    return {k:y-y.mean(1,keepdims=True) for k,y in u.items()}


def modes(x):
    require(x.ndim==2 and len(x)%8==0,'Complete cubes')
    return np.einsum('kc,bct->kbt',W,x.reshape(-1,8,x.shape[1]))/8.


def attribute(values):
    coeff = {k:modes(a) for k,a in values.items()}
    r = {}
    for tag,(a,b) in PAIRS.items():
        x,y = values[a],values[b]
        den = float(np.linalg.norm(x)*np.linalg.norm(y))
        require(den>0.,'No constant outcomes')
        p = float(np.sum(x*y)/den)
        def parts(k):
            return (8.*(coeff[a]*coeff[k]).sum((1,2))/den).tolist()
        r[tag] = dict(cor=p,modes=parts(b))
        close(sum(r[tag]['modes']),p,1.e-11)
    by = {}
    for label,components in ATTR.items():
        parent = label.split('_')[0]
        a,b = PAIRS[parent]
        den = np.linalg.norm(values[a])*np.linalg.norm(values[b])
        blocks = {k:(8.*(coeff[a]*coeff[k]).sum((1,2))/den).tolist() for k in components}
        check = np.sum(list(blocks.values()),axis=0)
        close(abs(check-r[parent]['modes']).max(),0.,1.e-10)
        by[label] = blocks
    return dict(pairs=r,blocks=by)


def compute(m,data,tapes):
    samples = [u for label in tapes for u in sorted(data[label],key=lambda r:(int(r['path']),int(r['t'])))]
    grid = np.vstack(list(tapes.values()))
    z = {k:np.fromiter((float(r[k]) for r in samples),float).reshape(grid.shape) for k in FIELDS}
    x = np.stack([json.loads(u['state']) for u in samples]).reshape(*grid.shape,m.ns)
    errors = ledger(m,z,x)
    controls = fr.ledgers(m,x,m.eps[grid],z)
    vals = np.log(np.stack([z[k] for k in pc.KEYS],axis=-1))
    by = {}
    for name,interval in PLAN['changes'].items():
        series_all = series(m,z,interval)
        idx = np.arange(len(grid))
        dates = by[name] = {}
        for label,where in zip(['full','first','second'],[idx,*np.array_split(idx,2)],strict=True):
            v = attribute({k:x[where] for k,x in series_all.items()})
            a,_ = pc.table(vals[where],interval)
            for k,orig in [('ps','ps'),('pq','pq'),('qs','qs'),('basis_now','now'),('basis_ahead','future')]:
                close(v['pairs'][k]['cor'],a['cor'][orig],1.e-10)
            dates[label] = dict(four=bool(pc.four(a['cor'])),per_path=a['count'],size=len(where),**v)
    return dict(errors=errors,ledger=controls,by_window=by)

def load(root,key):
    folder = root/'成组反号'/key
    item = read(folder/'audit.json')
    check_hashes(item,fs.FILES)
    m,_,sha,change = fs.rule(root,key)
    require(item['key']==key and item['policy']==sha and item['plan']==fs.PLAN and
            item['rule']==fs.RULES[key] and item['correction']==change,'Same rule')
    logs = rows(folder/'rows.csv',item['local_sha256']['rows.csv'])
    hdr = rows(folder/'tapes.csv',item['local_sha256']['tapes.csv'])
    tapes = dict(fs.tapes())
    require(list(item['groups'])==list(tapes)==list(item['probes']) and
            set(z['tag'] for z in logs)==set(tapes) and len(hdr)==sum(map(len,tapes.values())),'Batches')
    groups,data = {},{}
    for k,tape in tapes.items():
        n,T = tape.shape
        paths = [r for r in hdr if r['tag']==k]
        require([int(r['path']) for r in paths]==list(range(n)) and
                np.array_equal(tape,[json.loads(r['signs']) for r in paths]),'Seed histories')
        batch = data[k] = [r for r in logs if r['tag']==k]
        checks = {}
        for r in batch:
            idx,b = fd.check_row(r,tape)
            i,t = idx
            require(idx not in checks and (not t or checks.get((i,t-1)) is not None),'Sequential history')
            checks[idx] = b
        counts = fd.tally(checks,n,T)
        a = item['groups'][k]
        for col in ('peak','requested','passed','failed_rows','settlement','minimum_slack'):
            close(counts[col],a[col],1.e-13)
        require(counts['after']==a['after_stop'] and counts['domain']==a['domain_stops'],'Coverage')
        probe = fd.direct(item['probes'][k],fs.PLAN['checks'])
        groups[k] = dict(probe=probe,state_link=a['state_link'],counts=counts,
                         ok=bool(probe and counts['passed']==n*T and a['state_link']<=1.e-8))
    passed = all(z['ok'] for z in groups.values())
    return dict(policy=sha,correction=change,archive=digest(folder/'audit.json'),local=item['local_sha256'],
                probes=item['probes'],groups=groups,passed=passed,
                analysis=compute(m,data,tapes) if passed else None)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==list(fs.RULES),'Scope')
    ref = read(fr.OUT)['by_order']['6']
    for key,q in v['cases'].items():
        require(q['policy']==ref[key]['policy'] and q['passed']==all(g['ok'] for g in q['groups'].values())
                and list(q['groups'])==[tag for tag,_ in fs.tapes()],'Policy and flags')
        for name,g in q['groups'].items():
            r = g['counts']
            require(g['probe']==fd.direct(q['probes'][name],fs.PLAN['checks']) and
                    r['requested']==r['passed']+r['failed_rows']+r['after']==32*69 and
                    g['ok']==(g['probe'] and g['state_link']<=1.e-8 and r['peak']<=1.e-8 and
                              r['minimum_slack']>0. and r['settlement']<=1.e-12 and
                              r['passed']==r['requested']),'Group')
        require((q['analysis'] is not None)==q['passed'],'Whole design or no attribution')
        if not q['passed']:
            continue
        u = q['analysis']
        require(max(u['errors'].values())<1.e-10 and list(u['by_window'])==list(PLAN['changes']),'Accounting')
        for table in u['by_window'].values():
            require(list(table)==['full','first','second'],'Windows')
            for name,row in table.items():
                p = row['pairs']
                require(row['size']==(128 if name=='full' else 64) and list(p)==list(PAIRS) and
                        list(row['blocks'])==list(ATTR),'Path counts')
                for value in p.values():
                    require(-1.<=value['cor']<=1. and len(value['modes'])==8,'Correlation')
                    close(sum(value['modes']),value['cor'],1.e-10)
                for label,c in row['blocks'].items():
                    require(list(c)==ATTR[label],'Accounting parts')
                    close(abs(np.sum(list(c.values()),axis=0)-p[label.split('_')[0]]['modes']).max(),0.,1.e-9)
                require(row['four']==(p['pq']['cor']>0. and p['ps']['cor']<0. and
                        p['basis_now']['cor']>0. and p['basis_now']['cor']>p['basis_ahead']['cor']),'Four signs')
    return v


def run(root,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    export = []
    for key in fs.RULES:
        q = v['cases'][key] = load(root,key)
        for tag,g in q['groups'].items():
            export.append(dict(key=key,batch=tag,ok=g['ok'],**g['counts']))
        print(key,q['passed'],[g['counts']['failed_rows'] for g in q['groups'].values()],flush=True)
    return finish(out,validate(v),{'stream.csv':export})


if __name__=='__main__':
    cmd = argparse.ArgumentParser()
    cmd.add_argument('--root',type=Path,required=True)
    cmd.add_argument('--out',type=Path,required=True)
    cmd.add_argument('--publish',action='store_true')
    a = cmd.parse_args()
    v = run(a.root,a.out)
    if a.publish:
        write_json(OUT,v)
