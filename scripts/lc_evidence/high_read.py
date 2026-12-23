"""Independent replay of frozen high-inventory trees, including the first off-tree Euler errors."""
import itertools
import json
import gzip
from pathlib import Path

import numpy as np

from . import high_solve as hs, duration_read as dr
from .record import (VERIFY, check_hashes, close, digest, fingerprints, private_directory,
                     read, require, write_json)

st,wp,ca,ea = hs.st,hs.st.wp,dr.ca,dr.ea
FILES = list(dict.fromkeys([*hs.FILES,*dr.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_high_read_20261223.json'
PLAN = dict(solve=hs.PLAN,probes='Every word from {0,15} of length H, original 16 successors.',
            ranges=['dated','terminal_probe'],scope='Test the last forecast separately as a '
            'decision at its own date. Finite-tree acceptance cannot override a failed continuation.')
FIELDS = ['spot','forward','q','inv','physical','planned','c','j','hurry','rush_gap','position_I',
          'position_D','basis','q_sc','q_mica','q_salt']


def indices(depth):
    return [sum(j*16**i for i,j in enumerate(t))
            for t in itertools.product([0,15],repeat=depth)]


def moments(m,x,z,rr,book):
    table = ea.levels(m,x,z)
    out = {k:float(table[k].mean()) for k in FIELDS}
    out.update(ratio=float((z['inv']/z['q']).mean()),
               gap_min=float(z['rush_gap'].min()),gap_max=float(z['rush_gap'].max()),
               rush=int((z['rush_gap']>0.).sum()),
               current_book=float(book['peak'].max()),
               premium=float(np.mean([r['premium'] for r in rr])),
               forecast=float(np.mean([r['forecast'] for r in rr])),
               inv_foc=max(abs(r['raw']['stock_interior']) for r in rr))
    return out


def emit(stream,tag,t,indices_,x,rr):
    for j,r in zip(indices_,rr,strict=True):
        # Reconstruct any v and every successor from the control file and the base-16 path.
        out = dict(tag=tag,t=t,index=int(j),result=r)
        if not ea.accepted(r['peak'],r['floor'],r['settlement']):
            out['x'] = x[j].tolist()
        stream.write(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')


def replay(m,tag,mat,centres,depth,mode,x0,stream):
    require(mat.shape==((8**depth-1)//7,26) and np.isfinite(mat).all(),'Saved controls')
    x = x0
    rr,states = {},[x]
    for t in range(depth):
        ix = ea.groups(t)
        keep = np.unique(ix,return_index=True)[1]
        mask = np.arange(m.ns)!=3
        require(np.array_equal(x[:,mask],x[keep[ix]][:,mask]),'Only collateral may differ')
        z = wp.operating(m,x,mat[(8**t-1)//7+ix])
        if t:
            prev = list(ea.fa.branches(m,states[-2],last,following,z,last_book,ca.detail(m,x,z)))
            emit(stream,tag,t-1,range(len(prev)),states[-2],prev)
            rr[str(t-1)] = dict(**dr.summary(prev),**moments(m,states[-2],last,prev,last_book))
        last,last_book = z,ca.detail(m,x,z)
        following = m.successors(x,z)
        x = following.reshape(-1,m.ns)
        states.append(x)

    # Terminal budget controls get recomputed from the same saved graph at every state.
    control,tail = st.local(m,centres,depth,mode)
    prev = []
    for start in range(0,len(last['q']),128):
        block = slice(start,start+128)
        parent = {k:b[block] for k,b in last.items()}
        child = tail(following[block],True)
        prev.extend(ca.audit(m,states[-2][block],parent,following[block],child))
    emit(stream,tag,depth-1,range(len(prev)),states[-2],prev)
    rr[str(depth-1)] = dict(**dr.summary(prev),**moments(m,states[-2],last,prev,last_book))
    probes = indices(depth)
    q = x[probes]
    p = wp.operating(m,q,control(q))
    next_x = m.successors(q,p)
    end = st.local(m,centres,depth+1,mode)[1](next_x,True)
    check = ca.audit(m,q,p,next_x,end)
    emit(stream,tag,depth,probes,x,check)
    edge = dr.summary(check)
    edge['paths'] = probes
    return dict(dated=rr,terminal_probe=edge,finite=all(not g['failed'] for g in rr.values()),
                continuation=not edge['failed'])


def run(root,src,out,role,sign):
    key = f'{role}_{sign}'
    path,folder = src/key,out/key
    private_directory(folder)
    ref = read(path/'solve.json')
    check_hashes(ref,hs.FILES)
    require(ref['role']==role and ref['sign']==sign and ref['plan']==hs.PLAN and
            ref['policy']==digest(path/'centred.npz'),'Signature')
    rec = dict(role=role,sign=sign,plan=PLAN,sha256_lf=fingerprints(FILES),
               solve=digest(path/'solve.json'),policy=ref['policy'],results={})
    m,f = st.c.load(root,hs.PLAN['roles'][role])
    ea.fa.check_model(m)
    archive = folder/'nodes.jsonl.gz'
    with np.load(path/'centred.npz',allow_pickle=False) as d, gzip.open(
            archive,'xt',encoding='utf8',compresslevel=1) as stream:
        for i,amount in enumerate(hs.PLAN['amounts']):
            x = st.ot.parent.exp.setup(m,'base',sign)[0][None]
            x[0,18] += amount*m.c0.q
            for T,h,mode in hs.PLAN['designs']:
                job = hs.tag(i,T,h,mode)
                name = f'i{i}_t{T}'
                centre = [d[name+'_'+k] for k in ('state','control','slope')]
                require(np.array_equal(centre[0][0],x[0]) and len(centre[0])==T+1,'Opening')
                r = replay(m,job,d[job],centre,h,mode,x,stream)
                rec['results'][job] = r
                peak = max(a['peak'] for a in r['dated'].values())
                print(key,job,r['finite'],peak,r['terminal_probe']['peak'],r['dated']['0']['ratio'],flush=True)
    rec['nodes'] = digest(archive)
    write_json(folder/'audit.json',rec)


def check_group(g,n):
    require(g['n']==n and g['critical'] in range(n) and sorted(set(g['failed']))==g['failed']
            and set(g['failed'])<=set(range(n)) and (not g['failed'])==
            ea.accepted(g['peak'],g['slack'],g['cash']),'Original residuals')


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['jobs'])==dr.ds.er.names(),'Designs')
    for key,r in v['jobs'].items():
        check_hashes(r,FILES)
        require(r['plan']==PLAN and key==f"{r['role']}_{r['sign']}" and
                list(r['results'])==[hs.tag(i,*design) for i in range(len(hs.PLAN['amounts']))
                                    for design in hs.PLAN['designs']],'Trials')
        for i in range(len(hs.PLAN['amounts'])):
            for T,h,mode in hs.PLAN['designs']:
                d = r['results'][hs.tag(i,T,h,mode)]
                groups,probe = d['dated'],d['terminal_probe']
                require(list(groups)==list(map(str,range(h))) and d['finite']==all(
                    not a['failed'] for a in groups.values()) and d['continuation']==
                    (not probe['failed']) and probe['paths']==indices(h),'Tail vs finite')
                check_group(probe,2**h)
                for t in range(h):
                    a = groups[str(t)]
                    check_group(a,16**t)
                    require(0<=a['rush']<=a['n'] and a['inv_foc']<=a['peak'] and
                            a['gap_min']<=a['rush_gap']+1.e-14<=a['gap_max']+2.e-14,'Inventory')
                    close(a['premium'],a['forecast']-a['forward'],1.e-12)
                    close(a['basis'],a['forward']-a['spot'],1.e-12)
                    close(a['q'],a['q_sc']+a['q_mica']+a['q_salt'],1.e-12)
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
