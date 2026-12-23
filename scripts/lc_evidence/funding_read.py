"""Verify the liquid transfer independently, then replay both physical histories."""
import gzip
from pathlib import Path
import numpy as np

from . import funding_solve as fs
from .record import (VERIFY,check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

rr,ot,rc = fs.rr,fs.ot,fs.rc
jr,hr,br = rr.jr,rr.hr,rr.br
FILES = [*fs.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_funding_read_20261223.json'
PLAN = dict(solve=fs.PLAN,probes=hr.PLAN['probes'],scope=hr.PLAN['scope'])


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    ref = read(path/'solve.json')
    check_hashes(ref,fs.FILES)
    require(ref['role']==role and ref['sign']==sign and ref['plan']==fs.PLAN and
            ref['policy']==digest(path/'funding.npz'),'Signature')
    rec = dict(role=role,sign=sign,plan=PLAN,sha256_lf=fingerprints(FILES),comparisons={},
               solve=digest(path/'solve.json'),policy=ref['policy'],parent=ref['parent'],results={})
    m,_ = ot.c.load(root,fs.hs.PLAN['roles'][role])
    rr.ea.fa.check_model(m)
    archive = folder/'nodes.jsonl.gz'
    initial = ot.parent.exp.setup(m,'base',sign)[0]
    with np.load(path/'funding.npz',allow_pickle=False) as d, gzip.open(
            archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for i in fs.PLAN['stocks']:
            x = d[f'i{i}_opening']
            dx = x-initial
            goods = dx[18]*m.c0.spot
            close(goods,(0. if i==0 else .36)*m.c0.q*m.c0.spot,1.e-14)
            close(dx[12]+dx[13],0.,1.e-14)
            close(dx[13],.36*m.c0.q*m.c0.spot,1.e-14)
            require(set(np.flatnonzero(dx))<={12,13,18},'Unchanged initial states')
            row = dict(goods=goods,producer=dx[12],buyer=dx[13],net=goods+dx[12],
                       exposed=rr.exposure(m,d[f'i{i}_baseline'],x[None]))
            rec['comparisons'][str(i)] = row
            for scenario in rc.PLAN['regimes']:
                tag = f'i{i}_{scenario}'
                case = ref['cases'][tag]
                bank = [d[k] for k in case['curve']]
                require(case['curve'][0]==f'i{i}_state' and all(len(a)==22 for a in bank),'Curve')
                r = jr.replay(m,x[None],3,tag,scenario,d[tag],bank,stream)
                r['iterations'] = len(case['trace'])
                rec['results'][tag] = r
                print(key,tag,r['finite'],max(a['peak'] for a in r['dated'].values()),
                      r['terminal_probe']['peak'],flush=True)
    rec['nodes'] = digest(archive)
    write_json(folder/'audit.json',rec)


def validate(v):
    check_hashes(v,FILES)
    baseline = rr.validate(read(rr.OUT))
    require(v['plan']==PLAN and list(v['jobs'])==list(baseline['jobs']),'Design')
    for key,r in v['jobs'].items():
        check_hashes(r,FILES)
        require(r['plan']==PLAN and key==f"{r['role']}_{r['sign']}" and
                r['parent']==baseline['jobs'][key]['parent'] and
                list(r['results'])==[f'i{i}_{a}' for i in fs.PLAN['stocks']
                                     for a in rc.PLAN['regimes']],'Comparability')
        for i in fs.PLAN['stocks']:
            c = r['comparisons'][str(i)]
            require(c['buyer']>0. and len(c['exposed'])==3,'Opening')
            close(c['buyer'],r['comparisons']['0']['buyer'],1.e-14)
            close(c['buyer']+c['producer'],0.,1.e-14)
            close(c['goods'],0. if i==0 else c['buyer'],1.e-14)
            close(c['goods']+c['producer'],c['net'],1.e-14)
            for scenario in rc.PLAN['regimes']:
                d = r['results'][f'i{i}_{scenario}']
                br.check_boundary(d['boundary'],3)
                groups,end = d['dated'],d['terminal_probe']
                require(list(groups)==['0','1','2'] and d['finite']==all(not a['failed'] for
                        a in groups.values()) and d['continuation']==(not end['failed'])
                        and end['paths']==hr.indices(3),'Status')
                hr.check_group(end,8)
                for t,(_,cap) in enumerate(fs.jc.case(scenario,3)):
                    a = groups[str(t)]
                    hr.check_group(a,16**t)
                    close(a['premium'],a['forecast']-a['forward'],1.e-12)
                    close(a['basis'],a['forward']-a['spot'],1.e-12)
                    close(a['q'],a['q_sc']+a['q_mica']+a['q_salt'],1.e-12)
                    require(a['buy_sc']<=cap+1.e-12 if cap is not None else a['mu']==0.,'Ore')
                    for line in ('sc','mica'):
                        close(a['end_'+line],a['start_'+line]+a['buy_'+line]-a['use_'+line],1.e-12)
                        close(a['start_'+line],groups[str(t-1)]['end_'+line] if t else 0.,1.e-12)
                    if t:
                        close(a['spot'],groups[str(t-1)]['forecast'],1.e-12)
    return v


def collect(folder):
    jobs = {}
    for key in fs.jc.ds.er.names():
        path = folder/key
        r = read(path/'audit.json')
        require(r['nodes']==digest(path/'nodes.jsonl.gz'),'Archive changed')
        jobs[key] = r
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),jobs=jobs))


if __name__=='__main__':
    arg = fs.hs.cli()
    if arg.publish:
        write_json(OUT,collect(arg.out))
    else:
        run(arg.root,arg.src,arg.out,arg.role,arg.sign)
