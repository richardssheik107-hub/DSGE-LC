"""Re-read both orders of the ore experiment, including every rejected observation."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import feed_audit as audit, plant_queue_read as pq
from .record import VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory, read, require, write_json

fj, pc = audit.fj, pq.pc
OUT = VERIFY/'lc_evidence_feed_review_20261223.json'
FILES = list(dict.fromkeys([*audit.FILES,*pq.FILES,Path(__file__).resolve()]))
PLAN = dict(cases=fj.CASES,orders=[5,6],audit=audit.PLAN,periods=pc.PLAN['dates'],
            change='Increase order only. Unconditional diagnostics; economic tables require the entire policy to pass.')
PRODUCER = 'E35.bond_euler_WID[1]'


def violations(data, cfg):
    """Different equations can fail at once. Do not count a reduced-form copy as a mechanism."""
    counts, ceilings, dates = Counter(), {}, Counter()
    failed = []
    for r in data:
        t = int(r['t'])
        if r['valid']=='False':
            failed.append((int(r['path']),t))
            dates[str(t)] += 1
        if r['error']:
            continue
        raw = json.loads(r['raw'])
        for k,u in raw.items():
            require(np.isfinite(u),'Finite raw residuals')
            if k in ('raw_reduced','reduced_crosscheck'):
                continue
            ceilings[k] = max(ceilings.get(k,0.),abs(u))
            if abs(u)>cfg['limit']:
                counts[k] += 1
    peak = max(ceilings,key=ceilings.get,default=None)
    return dict(rows=len(failed),paths=len({i for i,t in failed}),months=dict(dates),
                first=min(failed,default=None,key=lambda a:(a[1],a[0])),
                largest=peak,absolute=ceilings.get(peak),violations=dict(counts),
                producer=ceilings.get(PRODUCER),producer_above=counts[PRODUCER],
                ore=max((h for k,h in ceilings.items() if k.startswith(('direct_','reserve_euler_'))),default=None))


def bounds(v):
    return [float(np.min(v)),float(np.max(v))]


def ledgers(m, x, signs, z):
    high = pq.states(m.base_model,x[:,:,:25],signs,z)
    for k,bins in [('physical',['inv','earmarked','client']),('q',['q_mica','q_sc','q_salt']),
                   ('q',['toll','committed_own','unassigned'])]:
        close(abs(z[k]-sum(z[i] for i in bins)).max(),0.,1.e-12)
    q = m.c0.q
    out = dict(coordinates=high,ores={},free=bounds(z['inv']/q),
               position_to_output=bounds(z['position_I']/q))
    for j,k in enumerate(audit.ORES):
        a,u,b,s,r,h = [z[w+'_'+k] for w in ('arrivals','use','opening','reserve','reserve_level','losses')]
        require(np.all(h==0.) and np.all(a>0.) and np.all(u>0.),'Only native innovations')
        close(abs(x[:,:,25+j]-b if m.storage else b).max(),0.,1.e-12)
        close(abs(r-s-float(m.storage)).max(),0.,1.e-12)
        close(abs(b+a-u-s).max(),0.,1.e-12)
        if not m.storage:
            close(abs(s).max(),0.,1.e-12)
        else:
            require(r.min()>0.,'Nonpositive raw inventory')
        out['ores'][k] = dict(reserve=bounds(r),arrival=bounds(a),use=bounds(u),
                              draw=bounds(u-a),ratio=float(a.std()/u.std()))
    return out


def read_one(root, key, degree):
    mod = audit.driver(degree)
    f,p = root/('原料冻结'+str(degree))/key,root/'原料随机'/key/f'order{degree}.npz'
    info, series = mod.archive(f)
    meta = read(p.with_suffix('.json'))
    check_hashes(meta,fj.FILES)
    require(meta['order']==degree and meta['case']==fj.CASES[key] and info['name']==key and
            meta['policy_sha256']==digest(p)==info['policy'] and len(meta['history'])==degree-1,'Policy')
    require([d['degree'] for d in meta['history']]==list(range(2,degree+1)) and
            max(d[k] for d in meta['history'] for k in ('linear_solve_error','wrong_parity','portfolio_parity'))
            <1.e-11,'Coefficient diagnostics')
    m = fj.model(fj.CASES[key])
    result = dict(policy=info['policy'],metadata=digest(p.with_suffix('.json')),anchor=info['anchor'],
                  archive=digest(f/'audit.json'),local=info['local_sha256'],accepted=info['accepted'],
                  direct=info['direct'],history=meta['history'],batches={})
    logs = []
    common = dict(pc.ta.driver().tapes())
    for tag,tape in mod.tapes():
        require(np.array_equal(tape,common[tag]),'Reference draws')
        g = info['groups'][tag]
        b = result['batches'][tag] = {k:v for k,v in g.items() if k not in ('descriptive','first','failed_paths')}
        data = sorted(series[tag],key=lambda r:(int(r['path']),int(r['t'])))
        b['diagnostic'] = w = violations(data,mod.PLAN)
        require(w['rows']==g['failed_rows'] and w['paths']==len(g['failed_paths']),'Failed decisions')
        if g['domain_stops'] or g['after_stop']:
            require(not info['accepted'],'Truncated experiment')
            continue
        require([(r['path'],r['t']) for r in data]==list(np.ndindex(tape.shape)),'Rows')
        fields = list(dict.fromkeys([*pc.KEYS,*audit.FIELDS,'earmarked','client','toll',
                                    'committed_own','unassigned','a_sc','a_mica','a_salt']))
        z = {k:np.array([r[k] for r in data]).reshape(tape.shape) for k in fields}
        x = np.array([json.loads(r['state']) for r in data]).reshape(*tape.shape,m.ns)
        ledger = ledgers(m,x,m.eps[tape],z)
        b['coordinates'] = ledger['coordinates']
        if not info['accepted']:
            continue
        b['ledger'] = ledger
        if tag=='impact':
            b['impact'] = pc.dj.impact(data,m)
            continue
        vals = np.log(np.stack([z[k] for k in pc.KEYS],axis=-1))
        b['periods'] = {}
        for label,dates in PLAN['periods'].items():
            actual,items = pc.table(vals,dates)
            b['periods'][label] = actual
            for i in range(len(tape)):
                logs.append(dict(key=key,degree=degree,batch=tag,window=label,path=i,
                                 **{k:a[i] for k,a in items.items()}))
    return result,logs


def comparison(left,right):
    if not (left['accepted'] and right['accepted']):
        return None
    changes = {}
    for tag in ('matched','second'):
        a,b = [v['batches'][tag]['periods'] for v in (left,right)]
        changes[tag] = {}
        for label in PLAN['periods']:
            x,y = [v[label] for v in (a,b)]
            require(x['n']==y['n'],'Equal history counts')
            changes[tag][label] = {k:y['cor'][k]-x['cor'][k] for k in pc.STAT}
    return changes


def run(root,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),by_order={},buffer_minus_direct={})
    summary,paths = [],[]
    for n in PLAN['orders']:
        groups = v['by_order'][str(n)] = {}
        for key in fj.CASES:
            q,logs = read_one(root,key,n)
            groups[key] = q
            paths.extend(logs)
            for k,b in q['batches'].items():
                summary.append(dict(key=key,degree=n,group=k,accepted=q['accepted'],passed=b['passed'],
                                    failures=b['failed_rows'],max_error=b['peak'],producer=b['diagnostic']['producer']))
            if n>5:
                old = v['by_order']['5'][key]
                require(old['history']==q['history'][:-1] and old['anchor']==q['anchor'] and
                        old['local']['tapes.csv']==q['local']['tapes.csv'],'Unchanged baseline')
        v['buffer_minus_direct'][str(n)] = {k:comparison(groups[k+'_joint_direct'],groups[k+'_joint_buffer'])
                                            for k in fj.pq.SOLVE}
    tables = {'numerical.csv':summary}
    if paths:
        tables['moments.csv'] = paths
    return finish(out,v,tables)


if __name__=='__main__':
    c = argparse.ArgumentParser()
    c.add_argument('--root',type=Path,required=True)
    c.add_argument('--out',type=Path,required=True)
    c.add_argument('--publish',action='store_true')
    a = c.parse_args()
    out = run(a.root,a.out)
    if a.publish:
        write_json(OUT,out)
    print({k:[t['accepted'] for t in g.values()] for k,g in out['by_order'].items()})
