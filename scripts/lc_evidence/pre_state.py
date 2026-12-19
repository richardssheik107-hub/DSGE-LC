"""Lagged-state support and necessary conditions for the inherited-quantity grid."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from model.dsge.shocks import kernel
from model.dsge.state import effective_capacity
from . import pre_state_economy as ec, pre_state_law as law, region_audit as au
from .record import (HERE, ROOT, VERIFY, close, require, check_hashes, digest, finish,
                     fingerprints, private_directory, read)

rp = au.rp
PLAN = ec.PLAN
TOL = PLAN['tolerance']
GRID = HERE/'origin_stock_scope.json'
FILES = list(dict.fromkeys([*au.FILES,au.OUT,ec.SCOPE,GRID,Path(ec.__file__).resolve(),
         Path(law.__file__).resolve(),Path(__file__).resolve(),ROOT/'docs/06_equation_chain.md',
         *(ROOT/'model/dsge'/f'{k}.py' for k in ('parameters','economy','state','residuals','shocks'))]))
OUT = VERIFY/'lc_evidence_pre_state_20261220.json'
SECTIONS = ('paths','new_random','children','inherited','all')


def header(m):
    p = m.p
    x = m.base
    require(list(p.shock_persistence)==[a/b for a,b in law.LAW] and p.shock_scales==(.01,)*4,
            'Exact decimal specification')
    eps = kernel(p)
    require(len(eps)==16 and all(pr==1/16 for pr,_ in eps) and
            {tuple(e) for _,e in eps}==set(product((-1,1),repeat=4)), 'Independent signs')
    s = m.unpack_state(x)
    k = effective_capacity(s,p)
    require(s.inventory_prev==0. and np.array_equal(x[:4],np.zeros(4))
            and np.allclose(x[4:6],[m.c0.q,m.c0.commitment],rtol=0.,atol=TOL),
            'Zero stock pre-innovation base')
    require(p.debt_floors[0]<=s.bonds[0]<=0 and s.bonds[2]>p.debt_floors[2]
            and ec.BOX['F'][0]<=s.old_forward<=ec.BOX['F'][1]
            and k+p.inventory_survival*s.inventory_prev<=ec.BOX['available_max'],
            'Current inherited balances and price do not meet the necessary-condition hypotheses')
    require(read(GRID)['grid']==PLAN['ratios'], 'Different conditional grid')
    require(np.any(s.old_positions!=0.) and np.all(m.s0.old_positions==0.),
            'Use actual B pre-innovation state, not deterministic old positions')
    require(p.ramp_weights==(.45,.80) and p.depreciation==.03,'Physical timing')
    return dict(Q=m.c0.q,C=m.c0.commitment,K=k,F=s.old_forward,
                W=float(s.bonds[0]),D=float(s.bonds[2]),old_positions=s.old_positions.tolist(),
                prior_max=ec.predecessor_capacity(s.mature,s.ramp[-1],p))


def stats(a):
    require(a.ndim==2 and a.shape[1]==2 and np.isfinite(a).all() and np.min(a)>0, 'Input coordinates')
    return dict(n=len(a),q_min=float(a[:,0].min()),q_max=float(a[:,0].max()),
                c_min=float(a[:,1].min()),c_max=float(a[:,1].max()))


def geometry(a, target):
    """All distances on Qprev/Qbar, Cprev/Cbar; zeros do not imply a full state hit."""
    differences = np.abs(a-target)
    metric = differences.max(axis=1)
    j = int(np.argmin(metric))
    axis = np.maximum(np.maximum(np.min(a,axis=0)-target,target-np.max(a,axis=0)),0)
    require(axis.max()<=metric[j]+TOL,'Joint vs marginal distance')
    return dict(distance=float(metric[j]),rect=float(axis.max()),q_out=float(axis[0]),
                c_out=float(axis[1]),nearest=a[j].tolist()),j


def check_children(m, a, g):
    """All first-layer children of the five fully enumerated prefix lengths in 32j."""
    z = au.table(a)
    out = []
    for length in (36,48,60,65,67):
        i, = np.flatnonzero((z['h']==length-1)&(z['branch']==-1))
        ids = np.flatnonzero((z['h']==length)&(z['branch']>=16)&(z['branch']<32))
        ids = ids[np.argsort(z['draw'][ids])]
        require(np.array_equal(z['draw'][ids],np.arange(16)) and
                au.validate_links(m,z,np.full(16,i),ids)<TOL,'Sibling histories')
        parent = m.controls(None,a[i:i+1,-17:])
        children = m.controls(None,a[ids,-17:])
        p, d, C = z['P'][ids], z['flexible'][ids], z['C'][i]
        F, before, q = z['F'][i], z['state5'][i], z['bond_price'][i]
        close(C,parent['c'][0],TOL)
        close(F,parent['forward'][0],TOL)
        require(np.max(abs(p-children['spot']))<TOL and np.max(abs(d-children['ds']))<TOL
                and np.max(abs(z['C'][ids]-children['c']))<TOL, 'Saved and recomputed decisions')
        M = m.p.beta*(children['consumption']/parent['consumption'])**(-np.array(m.p.gamma))
        buyer = M[:,2]
        current = z['C'][ids]
        adj = m.p.adjustment_c
        raw22 = float(np.mean(buyer*(p-F)))
        benefit = (2/3)*p*d/C-p + adj*(current-C)
        raw23 = float(adj*(C-before)-np.mean(buyer*benefit))
        raw35 = q-M.mean(axis=0)
        for j in (0,2):
            close(raw35[j],z[rp.E35[j]][i],TOL)
        error = max(abs(raw22),abs(raw23),abs(raw35[0]),abs(raw35[2]))
        require(error<=z['raw_max'][i]+TOL,'Predecessor FOC')
        weights = buyer/buyer.sum()
        # Account for E22, E23 and E35 before comparing the two ways of computing E[P*d].
        direct = float(weights@(p*d))/F
        mass = buyer.mean()
        implied = 1.5*C/F*(F+raw22/mass+adj*(C-weights@current)+(adj*(C-before)-raw23)/mass)
        close(direct,implied,TOL)
        out.append(dict(sign=g,length=length,raw=error,E22_D=raw22,E23=raw23,
                    E35_D=raw35[2],E35_W=raw35[0],q=q,weight_min=min(weights),weight_max=max(weights),
                    price_weighted=direct,implied=implied,difference=abs(direct-implied),
                    min_ces=float(np.min((p*d)**30*p**3/(C*C))),
                    capacity_limit=float(z['K_e'][ids[0]]),C=C,F=F))
    return out


def short_support(m,anchor):
    """Exhaust the short sign tree of the B mapping, never dropping a branch."""
    x = np.repeat(m.base[None,:],16,axis=0)
    x[:,:4] = m.eps*np.array(m.p.shock_scales)
    scale = np.array([anchor['Q'],anchor['C']])
    records, ends = [], []
    for n in range(1,1+PLAN['B_steps']):
        slots = []
        err = 0.
        for start in range(0,len(x),16):
            state = x[start:start+16]
            ctl = m.controls(None,state)
            states = m.successors(state,ctl)
            lag = np.column_stack((ctl['q'],ctl['c']))
            require(np.isfinite(states).all() and np.array_equal(states[:,:,4:6],
                    np.broadcast_to(lag[:,None,:],states[:,:,4:6].shape)), 'Q and C transition')
            slots.append(states)
            err = max(err,float(np.max(ctl['settlement_error'])))
        nodes = np.vstack(slots)
        require(nodes.shape==(16**n,16,m.ns),'Full B tree')
        pair = nodes[:,0,4:6]/scale
        witness = {}
        for k,v in (('q_min',0),('q_max',0),('c_min',1),('c_max',1)):
            j = int(np.argmin(pair[:,v]) if k.endswith('min') else np.argmax(pair[:,v]))
            tape = [j//(16**i)%16 for i in reversed(range(n))]
            y = m.base.copy()
            y[:4] = m.eps[tape[0]]*m.p.shock_scales
            for step,code in enumerate(tape):
                a = m.controls(None,y[None])
                y = m.successors(y[None],a)[0,tape[step+1] if step+1<n else 0]
            require(np.max(abs(y[4:6]/scale-pair[j]))<TOL, 'Scalar replay of extremum')
            witness[k] = '-'.join(map(str,tape))
        records.append(dict(n_decisions=n,first_lag_date=n+1,**stats(pair),settlement=err,**{
            'path_'+k:v for k,v in witness.items()}))
        ends.append(pair)
        x = nodes.reshape(-1,m.ns)
    return records,np.vstack([np.ones((1,2)),*ends])

def collect(m,root,base,idx,h):
    data = []
    replay = []
    counts = {}
    jobs = [(*v,[]) for v in rp.benchmark()]+[(k,g,s,[],pts) for k,g,s,pts in rp.pointsets(base)]
    require(len(idx['parts'])==len(jobs),'Archives')
    for k,g,seed,tapes,pts in jobs:
        a,_,failure = au.read_part(root/rp.HB,idx,k,g,seed,tapes,pts)
        z = au.table(a)
        require(not failure and np.all(z['accepted']==1) and np.all(z['I']==0)
                and np.all(z['inventory_gap']>0) and np.array_equal(z['state5'],z['committed']),
                'Retain all archived histories')
        if pts:
            require(np.array_equal(a[:,-17:],[v[-1] for v in pts]), 'Inherited coordinates')
        else:
            require(au.timeline(m,a[z['branch']<0],tapes)<TOL, 'Q and C alignment')
        if k=='constant':
            replay.extend(check_children(m,a,g))
        for key, ids in au.groups(k,a):
            counts[key] = counts.get(key,0)+len(ids)
            group = 'inherited' if pts else 'children' if key in ('children','first','second') else 'paths'
            pair = np.column_stack((z['state4'][ids]/h['Q'],z['state5'][ids]/h['C']))
            data.append((key,group,f'{k}_{g:04d}',ids,pair))
    require(counts==au.NAMES and len(replay)==80, 'Entire 32j archive and nested parents')
    ranges, distances, witnesses = {}, {}, []
    for section in SECTIONS:
        subset = [v for v in data if section=='all' or section==v[1] or
                  (section=='new_random' and v[0]=='random')]
        a = np.vstack([v[4] for v in subset])
        ends = np.cumsum([len(v[3]) for v in subset])
        ranges[section] = stats(a)
        distances[section] = []
        for j,target in enumerate(PLAN['ratios']):
            u,i = geometry(a,np.array(target))
            part = np.searchsorted(ends,i,side='right')
            key,_,tag,ids,pair = subset[part]
            local = i-(ends[part-1] if part else 0)
            require(u['nearest']==pair[local].tolist(), 'Nearest pair')
            witnesses.append(dict(section=section,case=j,tag=tag,group=key,row=int(ids[local]),
                                  q=a[i,0],c=a[i,1],max_difference=u['distance']))
            distances[section].append(u)
    detail = {k:stats(np.vstack([v[-1] for v in data if v[0]==k])) for k in sorted(au.NAMES)}
    return ranges,distances,detail,witnesses,replay


def grid(h,distances,early):
    records,flat = [],[]
    for i,v in enumerate(PLAN['ratios']):
        Q,C = v[0]*h['Q'],v[1]*h['C']
        lower,upper = ec.static_bounds(C,h['F'])
        dist,_ = geometry(early,np.array(v))
        rows = {k:t[i] for k,t in distances.items()}
        entry = dict(index=i,q_ratio=v[0],c_ratio=v[1],lag_Q=Q,lag_C=C,
                     capacity_violation=bool(Q>h['prior_max']),
                     kkt_excluded=lower is not None,lower=lower,upper=upper,
                     early_distance=dist['distance'])
        flat.append(dict(**entry,**{k:w['distance'] for k,w in rows.items()}))
        records.append(dict(**entry,geometry=rows))
    return records,flat


def run(base,root,out):
    sig = fingerprints(FILES)
    proof = ec.certify()
    prior = au.validate(read(au.OUT))
    m,cache,idx = au.header(base,root,rp.HB)
    h = header(m)
    require(cache['weights']==prior['policy'] and cache['winner']=='B' and prior['accepted']
            and digest(root/rp.HB/'index.json')==prior['signature'],'Original B and actual archived inputs')
    exact,nearest = law.exact()
    short,early = short_support(m,h)
    r,distances,detail,witness,parents = collect(m,root,base,idx,h)
    cases,flat = grid(h,distances,early)
    terms = dict(n=len(parents),max_raw=float(max(r['raw'] for r in parents)),
                 max_error=float(max(r['difference'] for r in parents)),
                 min_weight=float(min(r['weight_min'] for r in parents)),
                 max_weight=float(max(r['weight_max'] for r in parents)))
    info = dict(policy=prior['policy'],signature=prior['signature'],proof=proof,anchor=h,
                visits=r,groups=detail,parents=terms,grid=cases,exact=exact,short=short)
    rec = dict(summary=info,scope=PLAN,sha256_lf=sig)
    validate(rec)
    return finish(private_directory(out),rec,{'siblings.csv':parents,'grid.csv':flat,'witness.csv':witness,
            'nearest.csv':nearest,'short.csv':short})


def validate(rec):
    check_hashes(rec,FILES)
    z = rec['summary']
    old = au.validate(read(au.OUT))
    require(rec['scope']==PLAN and z['signature']==old['signature'] and z['policy']==old['policy']
            and z['proof']==ec.certify() and PLAN['ratios']==read(GRID)['grid'], 'Inputs and proof')
    law.verify(z['exact'])
    require({k:v['n'] for k,v in z['groups'].items()}==au.NAMES and
            [z['visits'][k]['n'] for k in SECTIONS]==[223280,141312,24384,5929,253593],
            'Frozen policy visit counts')
    h = z['anchor']
    require(-.5<=h['W']<=0 and h['D']>-.5 and h['K']<=.70 and .555<=h['F']<=.557
            and any(h['old_positions']),'Prior assets, capacity and price')
    require(len(z['short'])==PLAN['B_steps'] and all(
          r['n']==16**k and r['n_decisions']==k and r['first_lag_date']==k+1
          and r['settlement']<=rp.PLAN['settlement'] for k,r in enumerate(z['short'],1)),
          'No missing short branches')
    s = z['parents']
    require(s['n']==80 and s['max_raw']<=rp.PLAN['raw']+TOL and s['max_error']<=TOL
            and 0<s['min_weight']<=1/16<=s['max_weight']<1, 'Predecessor pricing')
    for i,(v,r) in enumerate(zip(PLAN['ratios'],z['grid'],strict=True)):
        require(v==[r['q_ratio'],r['c_ratio']] and r['index']==i and set(r['geometry'])==set(SECTIONS),
                'Fixed design')
        close(r['lag_Q'],h['Q']*v[0],TOL)
        close(r['lag_C'],h['C']*v[1],TOL)
        low,high = ec.static_bounds(r['lag_C'],h['F'])
        require(r['capacity_violation']==(r['lag_Q']>h['prior_max']) and
                r['kkt_excluded']==(low is not None) and (low,high)==(r['lower'],r['upper']),
                'Independent economic check')
        for k,d in r['geometry'].items():
            b = z['visits'][k]
            q,c = d['nearest']
            close(d['distance'],max(abs(q-v[0]),abs(c-v[1])),TOL)
            close(d['q_out'],max(0,b['q_min']-v[0],v[0]-b['q_max']),TOL)
            close(d['c_out'],max(0,b['c_min']-v[1],v[1]-b['c_max']),TOL)
            close(d['rect'],max(d['q_out'],d['c_out']),TOL)
            require(d['distance']+TOL>=d['rect'] and b['q_min']<=q<=b['q_max']
                    and b['c_min']<=c<=b['c_max'], 'Nearest point vs outer rectangle')
        close(r['geometry']['all']['distance'],min(
              r['geometry'][k]['distance'] for k in ('paths','children','inherited')),TOL)
    return z


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','out'):
        cli.add_argument('--'+k,type=Path)
    a = vars(cli.parse_args())
    require(all(a.values()) or not any(a.values()),'Full replay or public review')
    z = validate(run(**a) if a['base'] else read(OUT))
    print(z['visits'],z['parents'])
    print('Economic exclusion:',[r['index'] for r in z['grid'] if r['kkt_excluded']])
