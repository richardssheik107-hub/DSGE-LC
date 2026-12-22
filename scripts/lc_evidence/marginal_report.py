"""Compare the same frozen heterogeneous technologies across all outcome windows."""
import argparse
from pathlib import Path

import numpy as np

from . import marginal_audit as ma, marginal_region as lim
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

mr,ms,dj = ma.mr,lim.ms,lim.ms.dj
FILES = list(dict.fromkeys([*ma.FILES,*lim.FILES,ms.OUT,lim.OUT,Path(__file__).resolve()]))
PLAN = dict(paths=ma.PLAN,pairs=[list(p) for p in dj.PAIRS],
            gate='Score all and only complete groups. No failed path removed. '
            'Hold synthetic parameters and shock signs fixed. No estimation.')
OUT = VERIFY/'lc_evidence_marginal_report_20261223.json'


def shares(m,group,n):
    """Reconstruct route shares by equipment intensity, toll assignment and procurement exposure."""
    sample = sorted(group,key=lambda z:(z['path'],z['t']))
    def data(k):
        return np.array([v[k] for v in sample]).reshape(n,69)[:,36:64]
    A,Q,T = [data(k) for k in ('active','q','toll')]
    unit = data('m') if 'm' in sample[0] else 2*(data('spot')+data('charge')-data('fee'))
    v = np.stack([1-m.r0*A/Q,T/Q-m.ded,A*(unit-m.p.m_bar)/Q],axis=2)
    terms = v[:,:,:,None]*ms.components(m).T
    actual = np.stack([data('q_'+key)/Q for key in mr.rd.ROUTES],axis=2)
    require(abs(actual-m.shares-terms.sum(2)).max()<1.e-11,'Share identity')
    # Reconstruct the primitive spread without linearizing ln(s_mica/s_sc).
    def mean_log(x):
        u,w = x[:,:-1],x[:,1:]
        return np.divide(np.diff(np.log(x),axis=1),w-u,out=1./u,where=(w!=u))
    alloc = np.diff(terms,axis=1)
    add = (alloc[:,:,:,1]*mean_log(actual[:,:,1])[:,:,None]-
           alloc[:,:,:,0]*mean_log(actual[:,:,0])[:,:,None])
    relative = np.diff(np.log(actual[:,:,1]/actual[:,:,0]),axis=1)
    close(abs(relative-add.sum(2)).max(),0.,1.e-12)
    p = np.diff(np.log(data('spot')),axis=1)
    q = np.diff(np.log(Q),axis=1)
    def explain(y):
        y = dj.centered(y)
        den = np.linalg.norm(y)*np.linalg.norm(dj.centered(relative))
        return [float(dj.centered(add[:,:,j])@y/den) for j in range(3)]
    return dict(rise=dj.cor(p,relative),output=dj.cor(q,relative),
                relative_sd=float(np.linalg.norm(dj.centered(relative))),
                terms_p=explain(p),terms_q=explain(q),
                route_span=np.ptp(actual,axis=1).max(0).tolist(),
                max_error=float(abs(relative-add.sum(2)).max()))


def collect(name,root,market,surveys):
    mod = ma.driver()
    rec,series = mod.archive(root/'曲率验证'/name)
    require(rec['name']==name,'Case')
    path = root/'曲率政策'/ma.original(name)/'order6.npz'
    meta = read(path.with_suffix('.json'))
    check_hashes(meta,mr.FILES)
    require(rec['policy']==meta['policy_sha256']==digest(path) and
            meta['case']==mr.design(ma.original(name)) and meta['order']==6,'Frozen source')
    m = mr.Margins(mr.design(name))
    obj = {k:rec[k] for k in ('policy','groups','direct','accepted','local_sha256')}
    obj.update(aggregate=ma.original(name),metadata=digest(path.with_suffix('.json')))
    logs = []
    for tag,tape in mod.tapes():
        c = obj['groups'][tag]
        if c['passed']!=tape.size:
            continue
        if tag=='impact':
            c['score'] = dj.impact(series[tag],m)
            continue
        x,entries = dj.moments(series[tag],len(tape),m,market,surveys)
        x['relative'] = shares(m,series[tag],len(tape))
        c['score'] = x
        logs.extend(dict(experiment=name,group=tag,**v) for v in entries)
    return obj,logs


def validate(v):
    check_hashes(v,FILES)
    ms.validate(read(ms.OUT))
    lim.validate(read(lim.OUT))
    require(v['plan']==PLAN and list(v['cases'])==mr.MAIN and v['estimated'] is False,'Design')
    mod = ma.driver()
    require(len(set(w['policy'] for w in v['cases'].values()))==len(set(map(ma.original,mr.MAIN))),
            'Unexpected policy reuse')
    for name,z in v['cases'].items():
        src = v['cases'][ma.original(name)]
        require(mod.passed(z)==z['accepted'] and z['policy']==src['policy'] and
                z['aggregate']==ma.original(name),'Acceptance')
        for tag,tape in mod.tapes():
            g = z['groups'][tag]
            require(g['requested']==tape.size==g['attempted']+g['after_stop'] and
                    g['passed']+g['failed_rows']==g['attempted'] and
                    ('score' in g)==(g['passed']==tape.size),'Tally')
            if 'score' not in g:
                continue
            require(g['minimum_slack']>0 and g['peak']<=ma.PLAN['limit'] and
                    g['settlement']<=ma.PLAN['settlement'],'Tolerance')
            s = g['score']
            if tag=='impact':
                for b in s.values():
                    close(b['due'],0.)
                    close(b['q'],sum(b['q_'+key] for key in mr.rd.ROUTES))
                continue
            a = s['relative']
            close(sum(a['terms_p']),a['rise'],1.e-10)
            close(sum(a['terms_q']),a['output'],1.e-10)
            close(sum(s['jobs'].values()),1.)
            close(sum(s['inventory'].values()),s['stock']['inventory_output'])
            require(s['cash']['count']==len(tape)*67 and s['cash']['gap']<=1.e-12 and
                    a['max_error']<=1.e-12 and a['relative_sd']>0,'Audit')
            if 'score' in src['groups'][tag]:
                w = src['groups'][tag]['score']
                for obj,keys in [('route',['sd_p','sd_q','pq','lag']),('stock',['ps','inventory_output']),
                                 ('chain',['now','future','sd'])]:
                    for k in keys:
                        close(s[obj][k],w[obj][k],1.e-10)
    return v


def run(base,e,d,root,out):
    private_directory(out)
    market = dj.targets(base,e,d)
    require(market==dj.validate(read(dj.OUT))['market'],'Changed market')
    surveys = dj.observations(base,e,market)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={},estimated=False)
    log = []
    for name in mr.MAIN:
        v['cases'][name],data = collect(name,root,market,surveys)
        log.extend(data)
        print(name,v['cases'][name]['accepted'],flush=True)
    return finish(out,validate(v),{'contracts.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('base','e','d','root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.base,args.e,args.d,args.root,args.out)
    if args.publish:
        write_json(OUT,v)
