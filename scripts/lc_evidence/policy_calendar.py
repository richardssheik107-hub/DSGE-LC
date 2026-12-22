"""Fixed calendar, paired linear and nonlinear histories, no fitting or residual selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import price_identity as pi,three_month_audit as ta,timing_simplex as ts,target_precision as target
from .record import VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,read,require,write_json

sc,dj,ms = pi.sc,pi.sc.dj,ts.ns.mn.ms
MODULE = dict(**pi.MODULE,t=ta)
FOLDER = dict(**pi.FOLDER,t=['三期政策','三期冻结'])
SOURCES = dict(**sc.SOURCE,t=ta.qp.FILES,m=ms.mr.FILES)
FILES = list(dict.fromkeys([*pi.FILES,*ta.FILES,ts.OUT,*ts.FILES,target.OUT,Path(__file__).resolve()]))
OUT = {k:VERIFY/f'lc_evidence_policy_calendar_{k}_20261223.json' for k in MODULE}
KEYS = ['spot','q','physical','capacity','forward','inv','c','planned','due','active','q_sc','q_mica','q_salt']
PLAN = dict(cases={k:list(z.PLAN['designs']) for k,z in MODULE.items()},
            dates=ts.PLAN['intervals'],keys=KEYS,units='log differences, log F/P; centered by path',
            waves=['impact','matched','second'],groups={k:[z.PLAN['seed'],z.PLAN['second_seed']] for k,z in MODULE.items()},
            note='Paired across families only for matched tapes. An observed sign count '
                 'or a numerically valid rule does not license fitting.')
STAT = ['pq','ps','now','future','gap','qs','lag','relative','relative_q']


def instance(group,key):
    if group=='p':
        return sc.pa.pd.Plants(key)
    if group=='q':
        return sc.qa.qp.Queued(sc.qa.qp.CASES[key])
    if group=='r':
        return sc.qr.isolated().Queued(sc.qr.CASES[key])
    if group=='t':
        return ta.qp.Queued(ta.qp.CASES[key])
    return ms.mr.Margins(ms.mr.design(key))


def across(x,y):
    return np.sum(x*y,axis=1)/np.sqrt(np.sum(x*x,axis=1)*np.sum(y*y,axis=1))


def four(r):
    return (r['pq']>0)&(r['ps']<0)&(r['now']>0)&(r['gap']>0)


def table(a,scope):
    """Log levels: (paths,69,13). Center each short history before pooling."""
    lo,hi = scope
    require(a.ndim==3 and a.shape[1:]==(69,13) and 2<=lo<hi<=68,'Calendar')
    def diff(i,k=0):
        return a[:,lo+k:hi+k,i]-a[:,lo+k-1:hi+k-1,i]
    p,q,s = [diff(i) for i in range(3)]
    b = a[:,lo:hi,4]-a[:,lo:hi,0]
    z = [p,q,s,b,diff(0,1),diff(0,-1),diff(11)-diff(10)]
    p,q,s,b,f,lag,r = [x-x.mean(1,keepdims=True) for x in z]
    pairs = [(p,q),(p,s),(p,b),(b,f),(q,s),(lag,q),(p,r),(q,r)]
    names = [k for k in STAT if k!='gap']
    cor = {k:float(dj.cor(x,y)) for k,(x,y) in zip(names,pairs,strict=True)}
    per = {k:across(x,y) for k,(x,y) in zip(names,pairs,strict=True)}
    for u in [per,cor]:
        u['gap'] = u['now']-u['future']
    require(np.isfinite(list(per.values())).all(),'Constant column')
    return dict(cor=cor,count=int(sum(four(per))),n=len(a),
                sd=[float(np.linalg.norm(dj.centered(x))) for x in [p,q,s,b,f,r]]),per


def known(x,m,signs):
    e = signs[:,:,0]*m.risk_scale
    a,b,c = getattr(m,'now',1.),getattr(m,'later',0.),getattr(m,'end',0.)
    h = np.array([np.convolve(r,[a,b,c])[:len(r)] for r in e])
    z = np.zeros(e.shape)
    for i in range(e.shape[1]):
        z[:,i] = h[:,i]+(0. if i==0 else m.p.shock_persistence[0]*z[:,i-1])
    error = float(abs(z-x[:,:,0]).max())
    if hasattr(m,'later'):
        error = max(error,float(abs(z-a*e-x[:,:,21]).max()))
    if hasattr(m,'end'):
        raw = np.zeros_like(e)
        raw[:,1:] = c*e[:,:-1]
        error = max(error,float(abs(raw-x[:,:,22]).max()))
    require(error<1.e-13,'Demand known components')
    return error


def convolve(g,signs):
    T = signs.shape[1]
    z = np.zeros((len(signs),T,len(KEYS)))
    for h in range(T):
        z[:,h:] += signs[:,:T-h]@g[h,:len(KEYS)].T
    return z


def history(m,tape,data,g):
    samples = sorted(data,key=lambda r:(r['path'],r['t']))
    require([(z['path'],z['t']) for z in samples]==list(np.ndindex(tape.shape)),'Order')
    signs = m.eps[tape]
    x = np.array([json.loads(i['state']) for i in samples]).reshape(*tape.shape,m.ns)
    err = known(x,m,signs)
    val = np.array([[r[k] for k in KEYS] for r in samples]).reshape(*tape.shape,len(KEYS))
    require(np.min(val)>0,'Positive observations')
    close(abs(val[:,:,10:13].sum(2)-val[:,:,1]).max(),0.,1.e-12)
    out = dict(state=err,periods={})
    detail = []
    if tape.shape[1]==1:
        out['impact'] = dj.impact(data,m)
        return out,detail
    true = np.log(val)
    pred = convolve(g,signs)
    for k,scope in PLAN['dates'].items():
        exact,y = table(true,scope)
        approx,z = table(pred,scope)
        change = {name:exact['cor'][name]-approx['cor'][name] for name in STAT}
        out['periods'][k] = dict(nonlinear=exact,linear=approx,delta=change,
                                   flips=int(sum(four(y)!=four(z))))
        for i in range(len(tape)):
            detail.append(dict(window=k,path=i,**{label+'_'+j:row[j][i] for label,row in
                        [('solved',y),('tangent',z)] for j in STAT}))
    return out,detail


def collect(group,key,root):
    src,base = [root/k for k in FOLDER[group]]
    mod = MODULE[group].driver()
    rec,data = mod.archive(base/key)
    original = sc.mr.ma.original(key) if group=='m' else key
    file = src/original/'order6.npz'
    meta = read(file.with_suffix('.json'))
    check_hashes(meta,SOURCES[group])
    spec = ms.mr.design(original) if group=='m' else MODULE[group].PLAN['designs'][key]
    require(rec['name']==key and meta['order']==6 and meta['case']==spec and
            meta['policy_sha256']==rec['policy']==digest(file),'Frozen source')
    m = instance(group,key)
    g,qual = ms.response(m)
    # The common-plant share equation used in the old screen does not apply to separate plants.
    if group=='p':
        qual.pop('share_error')
    require(qual['linear']<1.e-8 and qual['hedge']<1.e-7 and qual['neutral']==3,'Tangent')
    item = dict(policy=rec['policy'],accepted=rec['accepted'],quality=qual,direct=rec['direct'],
                metadata=digest(file.with_suffix('.json')),archive=digest(base/key/'audit.json'),
                local=rec['local_sha256'],batches={},tangent={})
    dumps = []
    for label,scope in PLAN['dates'].items():
        h = ts.gram(g,np.arange(*scope)).trace(axis1=1,axis2=2)
        item['tangent'][label] = ts.ratios(h)
    for tag,tape in mod.tapes():
        y = rec['groups'][tag]
        v = item['batches'][tag] = {k:x for k,x in y.items() if k not in ('descriptive','first')}
        v['shock_hash'] = hashlib.sha256(tape.astype('uint8').tobytes()).hexdigest()
        if not rec['accepted']:
            continue
        v['results'],part = history(m,tape,data[tag],g)
        dumps.extend(dict(group=group,key=key,batch=tag,**row) for row in part)
    return item,dumps

def truth():
    ref = read(target.OUT)['joint']
    return {k:{z:ref[key]['clocks']['tenth']['sources'][z]['fixed'] for z in ['common_last','monthly']}
            for k,key in [('short','core'),('extended','extended')]}


def validate(v):
    check_hashes(v,FILES)
    group = v['group']
    require(v['plan']==PLAN and v['market']==truth() and list(v['cases'])==PLAN['cases'][group],'Source')
    mod = MODULE[group].driver()
    old = read(ts.OUT)
    hashes = {tag:hashlib.sha256(tape.astype('uint8').tobytes()).hexdigest() for tag,tape in mod.tapes()}
    shared = dict(sc.mr.ma.driver().tapes())['matched']
    require(hashes['matched']==hashlib.sha256(shared.astype('uint8').tobytes()).hexdigest(),'Matched signs')
    for key,item in v['cases'].items():
        require(item['accepted']==mod.passed(dict(groups=item['batches'],direct=item['direct'])),
                'Numerical gate')
        if group=='t':
            spec = ta.qp.CASES[key]
            j = 6 if spec['inventory']==4 else 3
            ref = old['cases'][spec['name']]['items'][j]['periods']
            for k,y in item['tangent'].items():
                chk = ref[k]['sum']['profiles'][spec['arrival']]
                close(float(max(abs(np.subtract(chk,y)))),0.,1.e-8)
        for tag,n in [('impact',16),('matched',32),('second',8)]:
            b = item['batches'][tag]
            require(b['shock_hash']==hashes[tag] and b['requested']==(n if tag=='impact' else 69*n)
                    and b['requested']==b['passed']+b['failed_rows']+b['after_stop']
                    and ('results' in b)==item['accepted'],'No selection')
            if not item['accepted']:
                continue
            d = b['results']
            require(d['state']<1.e-13 and b['minimum_slack']>0 and b['peak']<=mod.PLAN['limit']
                    and b['settlement']<=mod.PLAN['settlement'],'Validation scope')
            if tag=='impact':
                for u in d['impact'].values():
                    close(u['due'],0.,1.e-13)
                    close(u['q'],sum(u['q_'+label] for label in sc.pa.pd.LABELS),1.e-12)
                continue
            require(list(d['periods'])==list(PLAN['dates']),'All periods')
            for z in d['periods'].values():
                for h in ['linear','nonlinear']:
                    p = z[h]
                    require(p['n']==n and 0<=p['count']<=n and min(p['sd'])>0.,'Sums')
                    a = p['cor']
                    close(a['now']-a['future'],a['gap'],1.e-13)
                    require(all(abs(a[k])<=1.+1.e-12 for k in STAT if k!='gap'),'Correlation')
                for k in STAT:
                    close(z['nonlinear']['cor'][k]-z['linear']['cor'][k],z['delta'][k],1.e-12)
                l,r = [z[k]['count'] for k in ['linear','nonlinear']]
                require(abs(l-r)<=z['flips']<=min(l+r,2*n-l-r),'Pair counts')
    return v


def run(group,root,out):
    private_directory(out)
    v = dict(plan=PLAN,group=group,market=truth(),sha256_lf=fingerprints(FILES),cases={})
    log = []
    for key in PLAN['cases'][group]:
        v['cases'][key],data = collect(group,key,root)
        log.extend(data)
        print(key,v['cases'][key]['accepted'],flush=True)
    return finish(out,validate(v),{'path_changes.csv':log} if log else {})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--group',required=True,choices=MODULE)
    for name in ('root','out'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.root is None:
        require(not a.publish and a.out is None,'Input')
        validate(read(OUT[a.group]))
    else:
        v = run(a.group,a.root,a.out)
        if a.publish:
            write_json(OUT[a.group],v)
