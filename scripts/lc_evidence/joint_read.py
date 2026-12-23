"""Rebuild all 16-way histories, current and successor ledgers and terminal probes."""
import gzip
from pathlib import Path
import numpy as np

from . import joint_curve as jc
from .record import (VERIFY,check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

cr,hr,br,hs,ot = jc.cr,jc.hr,jc.br,jc.hs,jc.ot
ea,dr,wp = hr.ea,hr.dr,hr.wp
FILES = [*jc.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_joint_read_20261223.json'
PLAN = dict(solve=jc.PLAN,probes=hr.PLAN['probes'],scope=hr.PLAN['scope'])


def families(rr):
    prefixes = ['E35','E22','stock_interior','raw_reduced','child_ledger']
    return {key:max(abs(v) for a in rr for k,v in a['raw'].items() if k.startswith(key))
            for key in prefixes}


def replay(m,x,h,tag,scenario,mat,bank,stream):
    require(mat.shape==((8**h-1)//7,26) and np.isfinite(mat).all(),'Tree')
    stages = jc.case(scenario,h)
    groups = {}
    checks = []
    for t in range(h):
        loss,cap = stages[t]
        idx = ea.groups(t)
        ids = np.unique(idx,return_index=True)[1]
        mask = np.arange(m.ns)!=3
        require(np.array_equal(x[:,mask],x[ids[idx]][:,mask]),'Collateral copies')
        z = ot.operating(m,x,mat[(8**t-1)//7+idx],loss,cap)
        require(np.all(z['availability']==m.usable*(1.-np.array([0.,loss,0.]))) and
                np.all(z['window']==0.),'Supply calendar')
        y = m.successors(x,z)
        rr = []
        for start in range(0,len(x),128):
            b = slice(start,start+128)
            now = {k:a[b] for k,a in z.items()}
            nxt = y[b].reshape(-1,m.ns)
            if t+1<h:
                ix = ea.groups(t+1)[16*start:16*(start+128)]
                u = mat[(8**(t+1)-1)//7+ix]
                zz = ot.operating(m,nxt,u,*stages[t+1])
                ceiling = stages[t+1][1]
            else:
                zz = cr.rule(m,bank,h,checks)[1](nxt,True)
                ceiling = None
            rr.extend(ea.fa.branches(m,x[b],now,y[b],zz,dr.detail(m,x[b],now,cap),
                                     dr.detail(m,nxt,zz,ceiling)))
        hr.emit(stream,tag,t,range(len(rr)),x,rr)
        moments = hr.moments(m,x,z,rr,dr.detail(m,x,z,cap))
        moments.update(dr.levels(m,x,z,cap,rr))
        groups[str(t)] = dict(**dr.summary(rr),**moments)
        x = y.reshape(-1,m.ns)
    probes = hr.indices(h)
    q = x[probes]
    u = cr.rule(m,bank,h,checks)[1](q,True)
    y = m.successors(q,u)
    z = cr.rule(m,bank,h+1,checks)[1](y,True)
    probe = hr.ca.audit(m,q,u,y,z)
    hr.emit(stream,tag,h,probes,x,probe)
    terminal = dict(**dr.summary(probe),paths=probes,components=families(probe))
    book = {k:max(i[k] for i in checks) for k in br.KEYS}
    book.update(n=sum(i['n'] for i in checks),min_consumption=min(i['min_consumption'] for i in checks))
    return dict(dated=groups,terminal_probe=terminal,boundary=book,
                finite=all(not a['failed'] for a in groups.values()),continuation=not terminal['failed'])


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    ref = read(path/'solve.json')
    check_hashes(ref,jc.FILES)
    require(ref['role']==role and ref['sign']==sign and ref['plan']==jc.PLAN and
            ref['policy']==digest(path/'joint.npz'),'Signature')
    rec = dict(role=role,sign=sign,plan=PLAN,sha256_lf=fingerprints(FILES),
               solve=digest(path/'solve.json'),policy=ref['policy'],parent=ref['parent'],results={})
    m,_ = ot.c.load(root,hs.PLAN['roles'][role])
    ea.fa.check_model(m)
    archive = folder/'nodes.jsonl.gz'
    with np.load(path/'joint.npz',allow_pickle=False) as d, gzip.open(
            archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for tag,i,scenario,h,factor in jc.jobs(key):
            x = ot.parent.exp.setup(m,'base',sign)[0][None]
            x[0,18] += hs.PLAN['amounts'][i]*m.c0.q
            case = ref['cases'][tag]
            bank = [d[k] for k in case['curve']]
            require(case['curve'][0]==f'curve{i}_'+('main' if factor==1 else 'half')+'_state'
                    and all(len(a)==cr.PLAN['stop']-2 for a in bank),'Dated forecast')
            r = replay(m,x,h,tag,scenario,d[tag],bank,stream)
            r['iterations'] = len(case['trace'])
            rec['results'][tag] = r
            print(key,tag,r['finite'],max(a['peak'] for a in r['dated'].values()),
                  r['terminal_probe']['peak'],flush=True)
    rec['nodes'] = digest(archive)
    write_json(folder/'audit.json',rec)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['jobs'])==jc.ds.er.names(),'Design')
    for key,r in v['jobs'].items():
        check_hashes(r,FILES)
        require(r['plan']==PLAN and key==f"{r['role']}_{r['sign']}" and
                list(r['results'])==[a[0] for a in jc.jobs(key)],'Cases')
        for tag,i,scenario,h,factor in jc.jobs(key):
            d = r['results'][tag]
            br.check_boundary(d['boundary'],h)
            groups,probe = d['dated'],d['terminal_probe']
            require(list(groups)==list(map(str,range(h))) and d['finite']==all(
                not a['failed'] for a in groups.values()) and d['continuation']==
                (not probe['failed']) and probe['paths']==hr.indices(h),'Dates')
            hr.check_group(probe,2**h)
            require(0.<=max(probe['components'].values())<=probe['peak'],'Raw equations')
            for t,(_,cap) in enumerate(jc.case(scenario,h)):
                a = groups[str(t)]
                hr.check_group(a,16**t)
                close(a['premium'],a['forecast']-a['forward'],1.e-12)
                close(a['basis'],a['forward']-a['spot'],1.e-12)
                close(a['q'],a['q_sc']+a['q_mica']+a['q_salt'],1.e-12)
                require(a['rush']==a['on_rush'] and a['inv_foc']<=a['peak'] and
                        0<=a['rationed']<=16**t and a['mu']>=0. and
                        (a['buy_sc']<=cap+1.e-12 if cap is not None else a['mu']==0.),'Decisions')
                for line in ('sc','mica'):
                    close(a['end_'+line],a['start_'+line]+a['buy_'+line]-a['use_'+line],1.e-12)
                    close(a['start_'+line],groups[str(t-1)]['end_'+line] if t else 0.,1.e-12)
                if t:
                    close(a['spot'],groups[str(t-1)]['forecast'],1.e-12)
                else:
                    close(a['ratio'],a['inv']/a['q'],1.e-12)
    return v


def collect(folder):
    jobs = {}
    for key in dr.ds.er.names():
        path = folder/key
        r = read(path/'audit.json')
        require(r['nodes']==digest(path/'nodes.jsonl.gz'),'Archive changed')
        jobs[key] = r
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),jobs=jobs))


if __name__=='__main__':
    arg = hs.cli()
    if arg.publish:
        write_json(OUT,collect(arg.out))
    else:
        run(arg.root,arg.src,arg.out,arg.role,arg.sign)
