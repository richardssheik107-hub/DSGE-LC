"""Enumerate the fourth month's Euler checks across all histories, not just corner paths."""
import argparse
from pathlib import Path
import numpy as np

from . import terminal_terms as tt
from .record import (VERIFY,check_hashes,digest,fingerprints,private_directory,
                     read,require,write_json)

rr,cr = tt.rr,tt.cr
FILES = [*tt.FILES,tt.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_terminal_census_20261223.json'
FIELDS = ['E35','stock_interior','E22']
PLAN = dict(depth=3,branches=16,full=4096,limit=1.e-8,fields=FIELDS,
            note='Only three specified families, every history in D and E. No policy changes.')


def residual(m,x,z,f):
    p = m.p
    sdf = p.beta*(z['consumption'][:,None,:]/f['consumption'].reshape(len(x),16,4))**p.gamma
    bonds = z['bond_price'][:,None]-sdf.mean(1)
    excess = f['spot'].reshape(len(x),16)-z['forward'][:,None]
    premium = (sdf[:,:,1:]*excess[:,:,None]).mean(1)
    coeff = m.factor*m.c0.spot/m.c0.q
    value = p.inventory_survival*(f['spot']+(1.-m.share)*m.u*f['hurry'])
    future = value.reshape(len(x),16)+coeff*(f['inv'].reshape(len(x),16)-z['inv'][:,None])
    inventory = (z['spot']-m.share*m.u*z['hurry']+p.storage_linear+p.storage_quadratic*z['inv']
                 +coeff*(z['inv']-x[:,18])-(sdf[:,:,1]*future).mean(1))
    # The policy is on the slack-collateral branch, with multiplier zero.
    return np.column_stack((abs(bonds).max(1),abs(inventory),abs(premium).max(1)))


def evaluate(m,x,bank):
    diagnostics = []
    z = cr.rule(m,bank,3,diagnostics)[1](x,True)
    y = m.successors(x,z)
    f = cr.rule(m,bank,4,diagnostics)[1](y,True)
    margin = min(float(a['inv'].min()) for a in (z,f))
    for a in (z,f):
        slack = a['next_bonds'][:,3]*a['bond_price']-a['collateral']*a['spot']*abs(a['h'][:,2])
        margin = min(margin,float(a['consumption'].min()),float(slack.min()))
    values = residual(m,x,z,f)
    return values,margin,max(max(r[k] for k in rr.br.KEYS) for r in diagnostics)


def run(base,out,key):
    bench = base/'高库存持续降载_20261223'
    dest = private_directory(out/key)
    jobs = read(rr.OUT)['jobs']
    model = jobs[key]
    m,_ = rr.ot.c.load(base/'夜间推进_20261223',rr.hs.PLAN['roles'][model['role']])
    require(np.array_equal(m.prob,np.full(16,1./16.)),'Support')
    rows = {}
    archive = {}
    for name,mod,file in [('D',rr,'joint.npz'),('E',tt.fr,'funding.npz')]:
        r = read(mod.OUT)['jobs'][key]
        src = bench/('高库存求解'+name)/key
        require(r['policy']==digest(src/file) and r['solve']==digest(src/'solve.json'),'Policy')
        cases = read(src/'solve.json')['cases']
        with np.load(src/file,allow_pickle=False) as d:
            for label,rec in r['results'].items():
                tag = name+'_'+label
                i = int(label[1])
                x = m.base[None].copy()
                x[0,:4] += m.eps[model['sign']]*m.p.shock_scales
                x[0,18] += rr.hs.PLAN['amounts'][i]*m.c0.q
                if name=='E':
                    x[:,12:14] += .36*m.c0.q*m.c0.spot*np.array([-1.,1.])
                    require(cr.hw.peak(x[0]-d[f'i{i}_opening'])<1.e-14,'Transfer')
                scenario = 'joint3' if label.endswith('_joint3') else 'baseline'
                for t,stage in enumerate(rr.jc.case(scenario,3)):
                    u = d[label][(8**t-1)//7+rr.ea.groups(t)]
                    x = m.successors(x,rr.ot.operating(m,x,u,*stage)).reshape(-1,27)
                bank = [d[k] for k in cases[label]['curve']]
                runs = [evaluate(m,x[s:s+128],bank) for s in range(0,len(x),128)]
                values = np.vstack([a[0] for a in runs])
                archive[tag] = values
                require(values.shape==(4096,3) and np.isfinite(values).all(),'Full support')
                edge = rec['terminal_probe']
                previous = np.array([edge['components'][k] for k in FIELDS])
                gap = cr.hw.peak(values[edge['paths']].max(0)-previous)
                failed = values>PLAN['limit']
                rows[tag] = dict(n=len(x),fail=failed.sum(0).tolist(),any=int(failed.any(1).sum()),
                    peak=values.max(0).tolist(),median=np.median(values,axis=0).tolist(),
                    minimum=values.min(0).tolist(),corner_gap=gap,
                    margin=min(a[1] for a in runs),ledger=max(a[2] for a in runs))
                print(key,tag,rows[tag]['fail'],gap,flush=True)
    path = dest/'values.npz'
    with path.open('xb') as stream:
        np.savez(stream,**archive)
    write_json(dest/'audit.json',dict(key=key,rows=rows,plan=PLAN,values=digest(path),
                                      sha256_lf=fingerprints(FILES)))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['jobs'])==rr.jc.ds.er.names(),'Design')
    for key,row in v['jobs'].items():
        check_hashes(row,FILES)
        tags = [n+'_'+k for n,mod in [('D',rr),('E',tt.fr)] for k in read(mod.OUT)['jobs'][key]['results']]
        require(key==row['key'] and row['plan']==PLAN and list(row['rows'])==tags,'Groups')
        for a in row['rows'].values():
            require(a['n']==4096 and a['corner_gap']<1.e-12 and a['margin']>0.
                    and a['ledger']<=1.e-12,'Verification')
            require(max(a['fail'])<=a['any']<=min(sum(a['fail']),a['n']),'Total')
            for j in range(3):
                count = a['fail'][j]
                require(0<=a['minimum'][j]<=a['median'][j]<=a['peak'][j]
                        and (count>0)==(a['peak'][j]>1.e-8) and
                        (count==a['n'])==(a['minimum'][j]>1.e-8),'Counts')
    return v


def collect(out):
    jobs = {key:read(out/key/'audit.json') for key in rr.jc.ds.er.names()}
    for key,r in jobs.items():
        require(r['values']==digest(out/key/'values.npz'),'Detail')
    return validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),jobs=jobs))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--key',choices=rr.jc.ds.er.names())
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.publish:
        write_json(OUT,collect(a.out))
    else:
        run(a.base,a.out,a.key)
