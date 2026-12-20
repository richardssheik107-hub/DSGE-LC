"""Compare linked-news equilibria with contemporaneous and independent controls."""
import argparse
from pathlib import Path
import numpy as np

from . import linked_news as ln, cost_windows as w
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

cf = w.cf
p = cf.cr.p
OUT = VERIFY/'lc_evidence_linked_review_20261220.json'
FILES = list(dict.fromkeys([*ln.FILES,*w.FILES,w.OUT,Path(__file__).resolve()]))
PLAN = dict(groups=['independent']+[str(s)+'_'+str(t) for s in ln.PLAN['sources'] for t in ln.PLAN['delays']],
            count=144,tol=1.e-9,dates=p.PLAN['clock'],keys=['now_Q','lag_Q','now_K','now_R','P','K','R',
            'auto','serial','sd_q','bound_q','D','Dmax','now_prior','now_updated','now_miss',
            'lag_prior','lag_updated','lag_miss','sd_plan','d_now','d_lag','c_now','c_lag'],
            note='Pairs ordered by the same original reference id. Differences against wait=0 '
                 'within the same source and against the independent archive. '
                 'The labels d and c always index primitive signs, never pure structural causes '
                 'when a second flow shares that sign. No filtering of failed cases.')


def verify_flow(case,flow):
    i,h = case['source'],case['wait']
    require(i in (0,1) and h in (0,1,3),'Calendar')
    a = np.array(flow)
    target = np.zeros((h+1,4,4))
    target[0] = np.eye(4)
    target[0,1-i,1-i] = target[h,1-i,i] = 2.**(-.5)
    require(a.shape==target.shape and np.allclose(a,target,rtol=0,atol=1.e-14),'Incidence')


def one(path,sha,case):
    require(digest(path)==sha,'Load hash')
    y = np.load(path,allow_pickle=False)
    x,u = p.replay(y,case,PLAN['dates'])
    stats = p.o.scaled(x)
    extra = cf.cr.contributions(x)
    g = cf.forms(x)
    t = np.trace(g,axis1=1,axis2=2)
    a,b,d = [w.PLAN[k] for k in ['pp','kk','lq']]
    coef = np.array([-a,-b,1.,0.,d])
    normalized = t[:5]/t[-1]
    score = coef@normalized
    bound = np.linalg.eigvalsh(np.einsum('a,aij->ij',coef,cf.whiten(g[None])[0]))[-1:]
    close(stats['now_Q'],u['now_total'],1.e-10)
    close(stats['lag_Q'],u['lag_total'],1.e-10)
    close(t[0]/t[-1],stats['P']**2,1.e-10)
    close(t[1]/t[-1],stats['K']**2,1.e-10)
    close(normalized[3],stats['P']*stats['now_Q'],1.e-10)
    close(normalized[4],stats['lag']*stats['lag_Q'],1.e-10)
    close(normalized[2],p.bound(x)['auto'],1.e-10)
    require(score<=bound[0]+1.e-10,'Rayleigh bound')
    for tag in ['now','lag']:
        close(u[tag+'_updated']+u[tag+'_miss'],stats[tag+'_Q'],1.e-10)
    v = dict(**stats,auto=normalized[2],serial=normalized[2]/(stats['P']*stats['lag']),
             sd_q=extra['sd_q'],bound_q=extra['bound_q'],D=score,Dmax=bound[0],sd_plan=u['S'],
             d_now=extra['current_demand'],c_now=extra['current_cost'],d_lag=extra['lag_demand'],
             c_lag=extra['lag_cost'])
    v.update({k:u[k] for k in PLAN['keys'] if k in u})
    require(np.isfinite([v[k] for k in PLAN['keys']]).all(),'Metrics')
    return {k:float(v[k]) for k in PLAN['keys']}


def compare(data,prior):
    ids = sorted(set(data)&set(prior))
    def measure(k):
        delta = np.array([data[i][k]-prior[i][k] for i in ids])
        return dict(up=int(sum(delta>PLAN['tol'])),down=int(sum(delta< -PLAN['tol'])),
                    mean=float(delta.mean()),median=float(np.median(delta)))
    return dict(n=len(ids),diff={k:measure(k) for k in PLAN['keys']} if ids else {})


def summary(data,target,market):
    if not data:
        return dict(n=0)
    a = list(data.values())
    def count(*keys):
        return sum(all(v[k]>=target[k][0] for k in keys) for v in a)
    return dict(n=len(a),span={k:[min(x[k] for x in a),float(np.median([x[k] for x in a])),
           max(x[k] for x in a)] for k in PLAN['keys']},both=sum(x['now_Q']>0 and x['lag_Q']>0 for x in a),
           corr=count('now_Q','lag_Q'),triple=count('now_Q','lag_Q','auto'),
           four=count('now_Q','lag_Q','auto','P'),above=sum(x['D']>=market for x in a),
           reachable_bound=sum(x['Dmax']>=market for x in a))


def archive(e):
    old = ln.cc.sr.validate(read(ln.cc.sr.OUT))
    folder = e/'建设安排'
    require(ln.cc.sr.portable(read(folder/'audit.json'))==old,'Archive')
    input_file = e/'联动消息/audit.json'
    linked = ln.validate(read(input_file))
    cases = {i:x for i,x in enumerate(old['cases']) if x['case']['schedule']=='current'}
    require(list(cases)==list(range(144)),'Pairing')
    yield 'independent',[(i,r,folder/f'load{i:03}.npy',r['pulse']) for i,r in cases.items()]
    for j,name in enumerate(PLAN['groups'][1:]):
        batch = []
        for i in cases:
            k = j*144+i
            r = linked['cases'][k]
            c = r['case']
            require(c['reference']==i and name==str(c['source'])+'_'+str(c['wait']) and
                    all(c[u]==v for u,v in cases[i]['case'].items()),'Paired controls')
            if 'error' not in r:
                verify_flow(c,r['flow'])
            batch.append((i,r,e/'联动消息'/f'joint{k:03}.npy',r.get('sha256')))
        yield name,batch


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['groups'],'Scope')
    close(v['floor'],read(w.OUT)['full'][0]['floor'])
    for k,r in v['cases'].items():
        a = r['result']
        require(a['n']+len(r['failures'])==PLAN['count'] and
                0<=r['exceed']<=r['attempted']<=16*PLAN['count'],'Coverage')
        if a['n']:
            require(0<=a['four']<=a['triple']<=a['corr']<=a['both']<=a['n'] and
                    0<=a['above']<=a['reachable_bound']<=a['n'],'Hierarchy')
            require(all(lo<=m<=hi for lo,m,hi in a['span'].values()),'Ranges')
        for ref in ['original','same_date']:
            s = r[ref]
            require(s['n']<=a['n'] and all(x['up']+x['down']<=s['n'] for x in s['diff'].values()),
                    'Contrasts')
    return v


def run(e,out):
    private_directory(out)
    target,_ = cf.cr.targets()
    floor = w.validate(read(w.OUT))['full'][0]['floor']
    groups,matched,table = {},{},[]
    for tag,records in archive(e):
        data,fail = {},[]
        tried,bad,optimizer = 0,0,0
        for i,r,f,sha in records:
            if 'error' not in r:
                tried += 16
                bad += r['raw']['failed']
                optimizer += int(r['test']['optimizer'])
            if 'error' in r or r['minimum']<=0:
                fail.append(dict(index=i,error=r.get('error','nonpositive linear support')))
                continue
            v = one(f,sha,r['case'])
            data[i] = v
            table.append(dict(group=tag,reference=i,**v))
        matched[tag] = data
        same = 'independent' if tag=='independent' else tag[0]+'_0'
        groups[tag] = dict(result=summary(data,target,floor),failures=fail,attempted=tried,exceed=bad,
                 optimizer=optimizer,original=compare(data,matched['independent']),
                 same_date=compare(data,matched[same]))
        print(tag,len(data),len(fail),bad,flush=True)
    v = dict(sha256_lf=fingerprints(FILES),plan=PLAN,cases=groups,floor=floor,
             source=digest(e/'联动消息/audit.json'))
    return finish(out,validate(v),{'linked.csv':table})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ['e','out']:
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.e,args.out)
    if args.publish:
        write_json(OUT,result)
