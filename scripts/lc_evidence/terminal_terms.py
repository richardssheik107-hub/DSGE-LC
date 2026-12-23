"""Attribute terminal Euler residuals to the consumption part of the budget projection.

All actual state transitions, prices and quantities stay fixed. The intermediate
marginal-utility ratios are algebraic terms, never candidate allocations.
"""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from . import funding_read as fr
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,
                     read,require,write_json)

cr,rr = fr.fs.cr,fr.rr
FILES = [*fr.FILES,fr.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_terminal_terms_20261223.json'
PLAN = dict(batches=['D','E'],axes=['bond_W','bond_I','bond_D','bond_F','stock'],
            stages=['unadjusted','current','future','change','final'],depth=3,
            note='Fixed states, prices, goods and successor wealth. Decompose ratios only. '
                 'Average the two substitution orders. Never accept the unadjusted levels.')


def terms(m,x,bank):
    """Calculate pre-projection consumption by revaluing old contracts at actual spot."""
    control = cr.dec(m,x,bank)
    actual = cr.wp.operating(m,x,control)
    ref,v,H,C = bank
    p = actual['spot']
    dx = x-ref
    dx[:,12:14] += ((x[:,14:16]-ref[14:16])*p[:,None]+ref[14:16]*ref[16]-
                     x[:,14:16]*x[:,16,None])
    z = dx[:,cr.KEEP]/m.widths[cr.KEEP]
    raw = v+z@H.T+(z[:,cr.I]*z[:,cr.J])@C.T
    require(cr.hw.peak(raw[:,4]-control[:,4])<1.e-12,'Fixed price')
    before = m.positive_anchor[7:11]*(1.+raw[:,7:11])
    require(before.min()>0.,'Marginal utilities')
    ledger = cr.hw.budgets(m,x,cr.wp.operating(m,x,raw))
    return actual,(before,actual['consumption']),max(map(cr.hw.peak,ledger))


def split(r00,r10,r01,r11):
    a = .5*((r10-r00)+(r11-r01))
    b = .5*((r01-r00)+(r11-r10))
    return np.stack((r00,a,b,a+b,r11),axis=1)


def components(m,x,bank):
    p = m.p
    z,c,pre = terms(m,x,[a[0] for a in bank])
    y = m.successors(x,z).reshape(-1,m.ns)
    u,d,post = terms(m,y,[a[1] for a in bank])
    factor = m.factor*m.c0.spot/m.c0.q
    cost = (z['spot']-m.share*m.u*z['hurry']+p.storage_linear+p.storage_quadratic*z['inv']
            +factor*(z['inv']-x[:,18]))
    returns = (p.inventory_survival*(u['spot']+(1.-m.share)*m.u*u['hurry'])).reshape(len(x),16)
    returns += factor*(u['inv'].reshape(len(x),16)-z['inv'][:,None])
    def residual(i,j):
        sdf = p.beta*(c[i][:,None,:]/d[j].reshape(len(x),16,4))**np.asarray(p.gamma)
        bonds = z['bond_price'][:,None]-np.einsum('ijk,j->ik',sdf,m.prob)
        stock = cost-(returns*sdf[:,:,1])@m.prob
        return np.column_stack((bonds,stock))
    return split(residual(0,0),residual(1,0),residual(0,1),residual(1,1)),pre,post


def calculate(base,out):
    private_directory(out)
    home = base/'高库存持续降载_20261223'
    tables = {s:[] for s in PLAN['batches']}
    records = {}
    for key in rr.jc.ds.er.names():
        for name,module,folder,file in [('D',rr,'D2','joint.npz'),('E',fr,'E','funding.npz')]:
            job = read(module.OUT)['jobs'][key]
            if name=='D':
                m,_ = rr.ot.c.load(base/'夜间推进_20261223',rr.hs.PLAN['roles'][job['role']])
            policy = home/('高库存求解'+name)/key/file
            archive = home/('高库存复核'+folder)/key/'nodes.jsonl.gz'
            require(job['policy']==digest(policy) and job['nodes']==digest(archive),'Frozen archives')
            with gzip.open(archive,'rt',encoding='utf8') as stream:
                probes = [r for r in map(json.loads,stream) if r['t']==3]
            require(len(probes)==8*len(job['results']),'All probes')
            with np.load(policy,allow_pickle=False) as data:
                for tag in job['results']:
                    rows = [r for r in probes if r['tag']==tag]
                    require([r['index'] for r in rows]==rr.hr.indices(3),'Paths')
                    x = np.array([r['x'] for r in rows])
                    if name=='D':
                        start = 'curve'+tag[1]+('_half' if tag.endswith('half_step') else '_main')
                    else:
                        start = tag[:2]
                    bank = [data[start+'_'+k] for k in ('state','value','slope','square')]
                    a,b,n = components(m,x,bank)
                    labels = [f'E35.bond_euler_WID[{j}]' for j in range(3)]+[
                        'E35.bond_euler_F','stock_interior']
                    ref = [[r['result']['raw'][k] for k in labels] for r in rows]
                    gap = cr.hw.peak(a[:,-1]-ref)
                    require(gap<1.e-12 and cr.hw.peak(a[:,0]+a[:,3]-a[:,-1])<1.e-13,'Component sum')
                    ident = name+'_'+key+'_'+tag
                    write_json(out/(ident+'.json'),dict(tag=tag,paths=rr.hr.indices(3),parts=a.tolist()))
                    records[ident] = dict(current=b,future=n,gap=gap,
                                          sha256=digest(out/(ident+'.json')))
                    tables[name].append(a)
    stats = {}
    for name,t in tables.items():
        x = np.vstack(t)
        stats[name] = dict(n=len(x),peak=abs(x).max(0).tolist(),rms=np.sqrt((x*x).mean(0)).tolist(),
            change_larger=(abs(x[:,3])>abs(x[:,0])).sum(0).tolist(),
            raw_over=(abs(x[:,0])>1.e-8).sum(0).tolist(),final_over=(abs(x[:,-1])>1.e-8).sum(0).tolist())
    rec = validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),records=records,stats=stats))
    write_json(out/'audit.json',rec)
    return rec


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['stats'])==PLAN['batches'],'Settings')
    keys = []
    for key in rr.jc.ds.er.names():
        for name,mod in [('D',rr),('E',fr)]:
            keys.extend(name+'_'+key+'_'+tag for tag in read(mod.OUT)['jobs'][key]['results'])
    require(list(v['records'])==keys and all(0<=i['gap']<1.e-12 and len(i['sha256'])==64
            for i in v['records'].values()),'Ledger')
    for name,r in v['stats'].items():
        require(r['n']==8*sum(k.startswith(name+'_') for k in keys),'Probes')
        rms,peak = np.array(r['rms']),np.array(r['peak'])
        require(peak.shape==rms.shape==(5,5) and np.all((0.<=rms)&(rms<=peak+1.e-15)),'Moments')
        for k in ['change_larger','raw_over','final_over']:
            require(len(r[k])==5 and all(0<=z<=r['n'] for z in r[k]),'Counts')
    return v


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    arg = cli.parse_args()
    rec = calculate(arg.base,arg.out)
    if arg.publish:
        write_json(OUT,rec)
