"""Joint arrival, revision and inventory rules, all re-solved as local equilibria."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import marginal_screen as ms
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,
                     read,require,rows,write_json)

mr = ms.mr
sr = mr.sa.jets.sr
lead = sr.lead
OUT = VERIFY/'lc_evidence_marginal_news_20261223.json'
FILES = list(dict.fromkeys([*ms.FILES,ms.OUT,*sr.FILES,Path(__file__).resolve()]))
ARRIVALS = dict(now=[1],one_lead=[0,1],two_lead=[0,0,1],
                front=[3,1],equal=[1,1],back=[1,3],quarter=[1,1,1])
POLICIES = dict(locked=[],order=[0],all=[0,1,2])
PLAN = dict(names=['same_all','214_rock','124_rock','214_buffer','214_reverse'],
            arrivals=ARRIVALS,revision=POLICIES,inventory=[0.,1.,4.],ratio=1.,
            dates=ms.PLAN['window'],horizon=69,
            note='A public demand signal is not a measured order. Originals are independent '
            'equiprobable signs. Hold energy or cumulative impulse fixed for phased demand. '
            'Do not select a schedule by a single historical sign. No estimation.')
KEYS = ['spot','q','physical','capacity','forward','inv','c','planned','due','active',
        'q_sc','q_mica','q_salt']
FLOORS = ['free','rush','unassigned','spot_purchase','service','starts','unused','collateral',
          'worker','producer','buyer','fund','debt0','debt1','debt2','late',
          'toll_floor','own_floor','toll_headroom','own_headroom','commit','next','plan',
          'due','reserve_price','revised']


def cases():
    for inv,info,w in product(PLAN['inventory'],POLICIES,ARRIVALS):
        for norm in (['sum','energy'] if sum(ARRIVALS[w])>1 else ['sum']):
            yield dict(inventory=inv,revision=info,known=POLICIES[info],arrival=w,norm=norm,
                       ratio=PLAN['ratio'])


def queue(m,case):
    w = np.asarray(ARRIVALS[case['arrival']],float)
    w /= w.sum() if case['norm']=='sum' else np.linalg.norm(w)
    k = len(w)-1
    b = np.zeros((m.ns+k,4))
    b[:4] = np.diag(np.array(m.p.shock_scales)/m.scale[:4])
    r = np.zeros((m.ns,k))
    r[0] = b[0,0]*w[1:]
    b[0,0] *= w[0]
    if k:
        b[m.ns,0] = 1.
    return dict(R=r,S=np.eye(k,k=-1),B=b,weights=[w,*[np.ones(1) for _ in range(3)]])


def solve(name,case):
    m = mr.Margins(mr.design(name))
    m.factor = case['inventory']
    m.kI = m.factor*m.c0.spot/m.c0.q
    queue0 = queue(m,case)
    def at(h):
        s = lead.solve_linear(m,h)
        g = sr.rev.augment(m,queue0,s,case)
        value,var = lead.leading(m,g)
        return value,var,s,g
    ans = root(lambda h:at(h)[0],[-.1,.05],tol=1.e-9)
    value,var,s,g = at(ans.x)
    eig = np.linalg.eigvals(g['A'])
    def raw(step):
        return sr.original_raw(m,queue0,s,g,case,step)
    up,dn = raw(.001),raw(-.001)
    info = dict(hedge=float(max(abs(value))),success=bool(ans.success),variance=float(var),
                raw=float(abs(raw(0.)).max()),finite=float(abs(raw(1.)).max()),
                slope=float(abs(up-dn).max()/.002),linear=g['gap'],qz=lead.schur(g),
                neutral=int(sum(abs(eig-1)<2.e-7)),radius=float(abs(eig).max()),
                positions=s['holdings'].tolist())
    return m,s,g,info


def impulses(m,s,g,case):
    def obs(v):
        x,a = sr.ed.revised(m,s,g,case,v[None])
        def key(k):
            return a[k][0]
        q,t,A = key('q'),key('toll'),key('active')
        tolled = np.array([key('toll_'+k) for k in mr.rd.ROUTES])
        owned = np.array([key('q_'+k) for k in mr.rd.ROUTES])-tolled
        late = (1-m.share)*(key('ds')+(1-m.e)*key('due'))-m.tau*(1-m.e)*key('due')
        margin = key('bond_price')*key('next_bonds')[3]-key('collateral')*key('spot')*abs(key('h')[2])
        z = [1-m.r0*A/q,t/q-m.ded,A*(key('m')-m.p.m_bar)/q]
        floors = np.r_[key('inv'),key('hurry'),key('unassigned'),key('ds'),key('fee')-m.share*key('U'),
                       key('j'),key('capacity')-A,margin,key('consumption'),
                       key('next_bonds')[:3]-m.p.debt_floors,late,tolled,owned,
                       m.usable*m.ded*A*m.mix-tolled,m.usable*A*m.other-owned,
                       key('c'),key('due_next'),key('planned'),key('due'),key('spot')-m.share*key('U'),
                       key('revision')]
        return np.r_[np.log([key(k) for k in KEYS]),z,floors]
    v = np.zeros(g['n'])
    jac = ms.complex_jacobian(obs,v)
    base = obs(v)
    b = g['B']
    a = []
    for _ in range(PLAN['horizon']):
        a.append(jac@b)
        b = g['A']@b
    a = np.array(a)
    close(abs(a[:-1,4]-a[1:,0]).max(),0.,1.e-10)
    # Collateral shocks enter the constraint slack even when choices are invariant.
    close(abs(a[:,:16,3]).max(),0.,1.e-12)
    lo = base[16:]-abs(a[:,16:]).sum(axis=(0,2))
    floors = np.r_[lo[:16],[min(block) for block in lo[16:28].reshape(4,3)],lo[28:]]
    return a[:,:16],dict(zip(FLOORS,floors.tolist(),strict=True))


def audit(r):
    s = r['quality']
    require(s['neutral']==3 and s['radius']<1.00002 and s['variance']>0 and
            s['hedge']<1.e-7 and max(s[k] for k in ['raw','linear','qz','slope'])<1.e-8,
            'Linear conditions or timing')
    close(sum(s['positions']),0.)
    require(list(r['floor'])==FLOORS and r['supported']==(min(r['floor'].values())>0),
            'Linear support')
    z = r['score']
    close(sum(z['price_terms']),z['rise'],1.e-9)
    close(sum(z['output_terms']),z['output'],1.e-9)


def one(name,case):
    m,s,g,test = solve(name,case)
    a,slack = impulses(m,s,g,case)
    z = ms.stats(m,a)
    v = dict(spec=case,quality=test,floor=slack,supported=min(slack.values())>0,score=z)
    audit(v)
    return v,a


def validate_set(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['name'] in PLAN['names'] and
            list(cases())==[r['spec'] for r in v['experiments']],'Design')
    ref = ms.validate(read(ms.OUT))['cases'][v['name']]['score']
    for r in v['experiments']:
        audit(r)
        c = r['spec']
        if c['inventory']==1 and c['revision']=='locked' and c['arrival']=='now':
            for k in ['pq','lag','ps','sd_p','sd_q','rise','output']:
                close(r['score'][k],ref[k],1.e-8)
    return v


def run(name,out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),name=name,experiments=[])
    data = []
    for i,case in enumerate(cases()):
        item,a = one(name,case)
        v['experiments'].append(item)
        data.extend(dict(case=i,t=t,news=s,**{f'v{j}':float(x) for j,x in enumerate(a[t,:,s])})
                    for t,s in np.ndindex(len(a),4))
        if (i+1)%11==0:
            print(name,i+1,flush=True)
    return finish(out,validate_set(v),{'responses.csv':data})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--name',choices=PLAN['names'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    run(args.name,args.out)
