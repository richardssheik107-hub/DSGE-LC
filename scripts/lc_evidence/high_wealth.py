"""Separate actual futures cash flows from the wealth coordinate of terminal forecast A."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import high_read as hr
from .record import (VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,write_json)

OUT = VERIFY/'lc_evidence_high_wealth_20261223.json'
FILES = list(dict.fromkeys([*hr.FILES,Path(__file__).resolve()]))
PLAN = dict(solve=hr.hs.PLAN, stages=['boundary','probe_children'],
            tolerance=hr.hs.PLAN['limits'][1], benchmark='wage', sensitivity='price',
            note='Only the affinely projected wealth coordinate is tested against the final quote. '
                 'Actual cash settlement and positive consumption are tested separately. '
                 'Neither implies dynamic optimality at or beyond the boundary.')


def relative_cash(x,ref,spot):
    """Cash received on inherited I,D positions relative to holding the centre contracts."""
    return (x[:,14:16]*(spot-x[:,16])[:,None]
            -ref[14:16]*(spot-ref[16])[:,None])


def affine(x,ref,v,h,shift):
    dx = x-ref
    dx[:,14:17] = 0.
    dx[:,12:14] += shift
    return v+dx@h.T


def budgets(m,x,z):
    """Rebuild the four individual cash accounts from net invoices, including early custody."""
    p = m.p
    old = np.column_stack([x[:,11:14],-x[:,11:14].sum(1)])
    pos = np.column_stack([x[:,14:16],-x[:,14:16].sum(1)])
    settlement = pos*(z['spot']-x[:,16])[:,None]
    early = m.e*((1.-m.late)*z['c']+m.late*x[:,5])/p.inventory_survival
    cash = (z['ds']*z['spot']+(1.-m.e)*x[:,19]*z['point_price']+early*z['advance_price'])
    costs = z['cq']+z['cj']+z['storage']+z['adjustment']+z['extra']
    income = np.column_stack([z['nw']*z['w'],cash-p.storage_linear*early-z['w']*z['q']/p.al-costs,
                              z['pb']*z['yb']-z['w']*z['nd']-cash-z['ac'],np.zeros(len(x))])
    income[:,1:] += settlement
    error = z['consumption']+z['bond_price'][:,None]*z['next_bonds']-old-income
    resources = z['output']-costs-z['ac']-early*p.storage_linear-z['consumption'].sum(1)
    return error,settlement.sum(1),resources


def peak(values):
    return float(np.max(np.abs(values)))


def boundary(m,x,centre,mode):
    ref,v,H = centre
    initial = hr.wp.feedback(m,x,ref,v,H)
    final = hr.st.budget_graph(m,x,initial,mode)
    z = hr.wp.operating(m,x,final)
    p0 = (1.+initial[:,4])*m.c0.spot
    p1 = z['spot']
    before,after = [relative_cash(x,ref,p) for p in (p0,p1)]
    predicted = affine(x,ref,v,H,before)
    changed = affine(x,ref,v,H,after)
    dist = np.max(abs(after-before),axis=1)
    closed = (x[:,14:16]-ref[14:16])*(p1-p0)[:,None]
    require(peak(after-before-closed)<2.e-14 and peak(initial-predicted)<2.e-12,'Feedback')
    raw,net,resource = budgets(m,x,z)
    den = 1.-m.c0.spot*((x[:,14:16]-ref[14:16])@H[4,12:14])
    p = m.p
    e = 1.-p.epsilon
    ces = (1.-z['omega'])*z['p0']**e+z['omega']*z['pb']**e-1.
    labour = z['w']-p.labor_weight*z['nw']**p.labor_elasticity_power*z['consumption'][:,0]**p.gamma[0]
    a = (1.+initial[:,8:11])*m.positive_anchor[8:11]
    share = a/a.sum(1,keepdims=True)
    b = z['consumption'][:,1:]
    info = dict(n=len(x), failures=int((dist>PLAN['tolerance']).sum()),
                quote_change=peak(p1-p0), wealth_gap=peak(dist),
                affine_gap=peak(changed-initial), initial_feedback=peak(predicted-initial),
                minimum_den=float(np.min(abs(den))), minimum_consumption=float(z['consumption'].min()),
                budgets=peak(raw), settlements=peak(net), resources=peak(resource), labour=peak(labour),
                relative=peak(share-b/b.sum(1,keepdims=True)), ces=peak(ces))
    return info,z


def evaluate(m,x,mat,centres,depth,mode):
    # Construct all actual collateral histories. Only the lookup of the dated control is shared.
    index = np.zeros(1,dtype=int)
    for t in range(depth):
        v = mat[index+(8**t-1)//7]
        z = hr.wp.operating(m,x,v)
        y = m.successors(x,z)
        known = np.column_stack([z['next_bonds'][:,:3],z['h'][:,:2],z['forward']])
        require(peak(y[:,:,11:17]-known[:,None,:])<1.e-14,'Carried bonds, positions and strike')
        x = y.reshape(-1,m.ns)
        index = (index[:,None]*8+np.arange(16)[None,:]//2).reshape(-1)
    # Control-law independence of collateral is verified exactly on the frozen states.
    # Actual collateral margins and dynamic errors remain the separate full-tree audit.
    ref = tuple(a[depth] for a in centres)
    _,ix,back,cnt = np.unique(index,return_index=True,return_inverse=True,return_counts=True)
    mask = np.arange(m.ns)!=3
    require((ref[2][:,3]==0.).all() and len(ix)==8**depth and (cnt==2**depth).all() and
            np.array_equal(x[:,mask],x[ix[back]][:,mask]),'Collateral-only repetitions')
    current,_ = boundary(m,x[ix],ref,mode)
    ids = [sum(j*16**k for k,j in enumerate(word)) for word in product((0,15),repeat=depth)]
    probes = x[ids]
    controls = hr.st.local(m,centres,depth,mode)[0](probes)
    branch = m.successors(probes,hr.wp.operating(m,probes,controls))
    tail,_ = boundary(m,branch.reshape(-1,m.ns),tuple(a[depth+1] for a in centres),mode)
    current['multiplicity'] = 2**depth
    tail['multiplicity'] = 1
    return dict(boundary=current,probe_children=tail)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['jobs'])==hr.dr.ds.er.names(),'Frozen jobs')
    for k,item in v['jobs'].items():
        require(len(item['policy'])==len(item['solve'])==64 and
                list(item['cases'])==[hr.hs.tag(i,*a) for i in range(len(PLAN['solve']['amounts']))
                                      for a in PLAN['solve']['designs']], 'Controls')
        for i in range(len(PLAN['solve']['amounts'])):
            for T,h,mode in PLAN['solve']['designs']:
                a = item['cases'][hr.hs.tag(i,T,h,mode)]
                require(list(a)==PLAN['stages'],'Dated boundary and one further forecast')
                for stage,row in a.items():
                    expected = (8**h,2**h) if stage=='boundary' else (16*2**h,1)
                    require((row['n'],row['multiplicity'])==expected and np.isfinite(list(row.values())).all()
                            and 0<=row['failures']<=row['n'] and (row['failures']==0)==
                            (row['wealth_gap']<=PLAN['tolerance']) and min(row['minimum_den'],
                            row['minimum_consumption'])>0. and max(row[s] for s in (
                                'initial_feedback','budgets','settlements','resources','labour',
                                'relative','ces'))<=PLAN['tolerance'],'Boundary ledger')
    return v


def run(root,src,out):
    private_directory(out)
    audit = dict(plan=PLAN,sha256_lf=fingerprints(FILES),jobs={})
    records = []
    for role,key in PLAN['solve']['roles'].items():
        m,_ = hr.st.c.load(root,key)
        for sign in PLAN['solve']['signs']:
            job = f'{role}_{sign}'
            folder = src/job
            source = read(folder/'solve.json')
            check_hashes(source,hr.hs.FILES)
            archive = folder/'centred.npz'
            require(source['plan']==PLAN['solve'] and source['role']==role and source['sign']==sign
                    and digest(archive)==source['policy'],'Solver A')
            item = audit['jobs'][job] = dict(policy=source['policy'],solve=digest(folder/'solve.json'),cases={})
            with np.load(archive,allow_pickle=False) as saved:
                for i,amount in enumerate(PLAN['solve']['amounts']):
                    for T,h,mode in PLAN['solve']['designs']:
                        label = hr.hs.tag(i,T,h,mode)
                        centre = [saved[f'i{i}_t{T}_'+k] for k in ('state','control','slope')]
                        x = hr.st.ot.parent.exp.setup(m,'base',sign)[0][None]
                        x[0,18] += amount*m.c0.q
                        require(np.array_equal(x,centre[0][:1]),'Opening inventory')
                        case = evaluate(m,x,saved[label],centre,h,mode)
                        item['cases'][label] = case
                        records.extend(dict(job=job,label=label,stage=k,**row) for k,row in case.items())
            print(job,flush=True)
    return finish(out,validate(audit),{'boundary.csv':records})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','src','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    info = run(args.root,args.src,args.out)
    if args.publish:
        write_json(OUT,info)
