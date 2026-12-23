"""Check the new derivative scheme and the actual exposure to both operating limits."""
import gzip
from pathlib import Path
import numpy as np

from . import robust_curve as rc
from .record import (VERIFY,check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

jr,jc,cr,ot,hs = rc.jr,rc.jc,rc.cr,rc.ot,rc.hs
ea,br,hr = jr.ea,jr.br,jr.hr
FILES = [*rc.FILES,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_robust_read_20261223.json'
PLAN = dict(solve=rc.PLAN,probes=hr.PLAN['probes'],scope=hr.PLAN['scope'])


def exposure(m,control,opening):
    """At baseline choices, would either announced restriction require an adjustment?"""
    x = opening
    rows = []
    for t,(loss,cap) in enumerate(jc.case('joint3',3)):
        w = control[(8**t-1)//7+ea.groups(t)]
        z = ot.operating(m,x,w,0.,None)
        no_extra = z['q_mica']/(m.shares[1]*z['a_mica']*np.broadcast_to(m.usable,(3,))[1])
        ore = z['raw_buy'][:,0]
        change = no_extra>1.-loss
        ceiling = ore>cap
        rows.append(dict(n=len(x),max_mica=float(no_extra.max()),max_buy=float(ore.max()),
                         mica=int(change.sum()),ore=int(ceiling.sum()),either=int((change|ceiling).sum())))
        x = m.successors(x,z).reshape(-1,m.ns)
    return rows


def distances(a,b):
    delta = abs(a-b)
    return dict(root=float(delta[0].max()),hedge=float(delta[:,24:].max()),
                other=float(delta[:,:24].max()))


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    ref = read(path/'solve.json')
    check_hashes(ref,rc.FILES)
    require(ref['role']==role and ref['sign']==sign and ref['plan']==rc.PLAN and
            ref['policy']==digest(path/'joint.npz'),'Signature')
    rec = dict(role=role,sign=sign,plan=PLAN,sha256_lf=fingerprints(FILES),
               solve=digest(path/'solve.json'),policy=ref['policy'],parent=ref['parent'],results={})
    m,_ = ot.c.load(root,hs.PLAN['roles'][role])
    ea.fa.check_model(m)
    archive = folder/'nodes.jsonl.gz'
    with np.load(path/'joint.npz',allow_pickle=False) as d, gzip.open(
            archive,'xt',encoding='utf8',compresslevel=1) as stream:
        h = rc.PLAN['depth']
        rec['comparisons'] = {}
        for tag,i,scenario,factor in rc.jobs():
            x = ot.parent.exp.setup(m,'base',sign)[0][None]
            x[0,18] += hs.PLAN['amounts'][i]*m.c0.q
            case = ref['cases'][tag]
            bank = [d[k] for k in case['curve']]
            require(case['curve'][0]==f'curve{i}_'+('main' if factor==1 else 'half')+'_state'
                    and all(len(a)==cr.PLAN['stop']-2 for a in bank),'Dated forecast')
            r = jr.replay(m,x,h,tag,scenario,d[tag],bank,stream)
            r['iterations'] = len(case['trace'])
            if scenario=='baseline' and factor==1.:
                rec['comparisons'][str(i)] = dict(exposed=exposure(m,d[tag],x),
                    response=distances(d[tag],d[f'i{i}_joint3']))
            if factor!=1.:
                rec['half'] = distances(d[tag],d['i3_baseline'])
                rec['half']['curvature'] = cr.hw.peak(d['curve3_half_square']-d['curve3_main_square'])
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
                list(r['results'])==[a[0] for a in rc.jobs()],'Cases')
        require(list(r['comparisons'])==list(map(str,jc.PLAN['stocks'])),'Exposures')
        require(all(np.isfinite(a) and a>=0. for a in r['half'].values()),'Precision')
        for item in r['comparisons'].values():
            for t,row in enumerate(item['exposed']):
                loss,cap = jc.case('joint3',3)[t]
                require(row['n']==16**t and (row['max_buy']>cap)==(row['ore']>0)
                        and (row['max_mica']>1.-loss)==(row['mica']>0)
                        and max(row['mica'],row['ore'])<=row['either']<=min(
                            row['n'],row['mica']+row['ore']),'Capacity check')
        h = rc.PLAN['depth']
        for tag,i,scenario,factor in rc.jobs():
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
    for key in jc.ds.er.names():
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
