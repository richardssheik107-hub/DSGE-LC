"""Seven moments per window. Extra timing and commitment diagnostics on known filters."""
import argparse
from pathlib import Path
from itertools import product
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning

from . import lead_test_measure as m
from .record import (HERE,VERIFY,check_hashes,digest,fingerprints,finish,private_directory,
                     read,require,close)

s=m.bank
PLAN=s.PLAN
SPEC=HERE/'lead_test_extra_scope.json'
DIAG=read(SPEC)
FILES=[*m.FILES,SPEC,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_lead_test_20261219.json'


def cone(a,goal,free):
    """Certify the Chebyshev distance via moment rays and a dual matrix bound."""
    require(a.shape==(len(goal),3,3),'Shock count')
    if free:
        eigen,v=np.linalg.eigh(a[1])
        require(min(eigen)>0,'Positive output metric')
        # Change coordinates only inside the unrestricted PSD cone.
        change=v/np.sqrt(eigen)
        directions=np.vstack([np.eye(3),np.array([[1,*z] for z in product([-1.,1.],repeat=2)])])
    else:
        change=np.diag(1/np.sqrt(np.diag(a[1])))
        directions=np.eye(3)
    b=change.T@a@change
    n=len(goal)
    margin=np.linalg.eigvalsh(b[1]).min() if free else np.diag(b[1]).min()
    require(margin>.99,'Numerical scaling')
    for step in range(DIAG['cap']):
        h=np.einsum('ijk,nj,nk->in',b,directions,directions)
        obj=np.r_[np.zeros(len(directions)),1.]
        A=np.column_stack((np.vstack([h,-h]),-np.ones(2*n)))
        with warnings.catch_warnings():
            # SciPy forwards the solver's single-thread option to HiGHS.
            warnings.filterwarnings('ignore',message='Unrecognized options detected: .*threads.*',
                                    category=OptimizeWarning)
            opt=linprog(obj,A_ub=A,b_ub=np.r_[goal,-goal],method='highs',
                        options={'threads':1,'primal_feasibility_tolerance':1e-9,
                                 'dual_feasibility_tolerance':1e-9})
        require(opt.success,'Certificate solver '+str(opt.message))
        scaled=directions.T*np.sqrt(np.maximum(0.,opt.x[:-1]))
        factor=change@scaled
        w=factor@factor.T
        point=np.einsum('ijk,jk->i',a,w)
        upper=float(np.max(abs(point-goal)))
        close(upper,float(opt.fun),1e-7)
        coeff=opt.ineqlin.marginals[:n]-opt.ineqlin.marginals[n:]
        score=np.einsum('i,ijk->jk',coeff,b)
        if free:
            values,vectors=np.linalg.eigh(score)
            vio=values[-1]
        else:
            vio=max(score.diagonal())
        coeff[1]-=(max(0.,vio)+1e-11)/margin
        coeff/=max(1.,np.linalg.norm(coeff,1))
        lower=max(0.,float(coeff@goal))
        # Independent support test in the original units.
        matrix=np.tensordot(coeff,a,axes=1)
        check=np.linalg.eigvalsh(matrix)[-1] if free else max(matrix.diagonal())
        require(check<1e-12 and np.linalg.norm(coeff,1)<1.00000001 and lower<=upper+1e-8,
                'Weak duality / separating functional')
        if upper-lower<=DIAG['tol'] or step+1==DIAG['cap']:
            return dict(n=n,mode='free' if free else 'diagonal',steps=step+1,
                        lower=lower,upper=upper,closed=upper-lower<=DIAG['tol'],
                        covariance=w.tolist(),support=coeff.tolist(),moments=point.tolist())
        require(free,'Unclosed diagonal optimizer')
        directions=np.vstack([directions,vectors[:,-1]])
    raise ValueError('Empty optimization')


def shares():
    anchors=[]
    for j in range(len(PLAN['supply'])):
        p=s.parameters(dict(s=j,r=0,a=1))
        m0=s.k.LocalProjection(p).c0
        z=float(m0.commitment/m0.q)
        close(z,p.alpha_c/(p.alpha_s+p.alpha_c),1.e-12)
        anchors.append(z)
    return anchors


def split(y,lo,hi,w):
    """The commitment inherited from t-1 enters E25 at t, not when it is signed."""
    p,q=np.diff(y[lo:hi,:hi,:,:2],axis=0).transpose(3,0,1,2)
    c=np.zeros_like(y[:,:,:,3])
    c[1:]=w*y[:-1,:,:,3]
    committed=np.diff(c[lo:hi,:hi],axis=0)
    flex=q-committed
    tot=m.vector(p,q)
    den=np.sqrt(tot[0]*tot[1])
    d={}
    for name,arr in [('committed',committed),('flexible',flex)]:
        vec=m.vector(p,arr)
        d[name]=float(vec[2]/den)
        d[name+'_lead']=float(vec[5]/den)
    close(d['committed']+d['flexible'],tot[2]/den,1.e-10)
    close(d['committed_lead']+d['flexible_lead'],tot[5]/den,1.e-10)
    return d


def cases(folder,goal):
    anchors=shares()
    prior=m.lag.validate(read(m.lag.OUT))
    rows=[]
    bounds=[]
    failures=[]
    checks=[]
    certificates=[]
    responses=[]
    for i,(item,h) in enumerate(s.archived(folder)):
        key=item['case']
        if not item['ok']:
            failures.append(item)
            continue
        checks.append(dict(**key,**item['checks']))
        y=m.stacked(h[:,:3])
        row=dict(**key)
        for k,v in m.basis_expected(y).items():
            row['basis_'+k]=v
        adjusted=[]
        for j,((lo,hi),target) in enumerate(zip(PLAN['dates'],goal,strict=True)):
            part,a=m.annual(y,lo,hi,target)
            part.update(split(y,lo,hi,anchors[key['s']]))
            adjusted.append(a)
            for k,v in part.items():
                row[target['name']+'_'+k]=v
        row['switch']=row['early_rho']<0<row['late_rho']
        row['drift']=row['late_rho']-row['early_rho']
        row['jump']=row['early_rho']<=goal[0]['shape'][2] and row['late_rho']>=goal[1]['shape'][2]
        row['order_flip']=row['early_p_leads']<0<row['late_p_leads']
        row['both_shape']=max(row['late_shape_error'],row['early_shape_error'])
        rows.append(row)
        # A few signed impulse traces for understanding the effect of early information.
        if key['r']==0:
            for j in range(8):
                responses.append(dict(**key,h=j,**dict(zip(s.FIELDS,h[j,0],strict=True))))
        if key['r']==0 and key['a']==1 and key['schedule']=='current':
            adj,nu=PLAN['supply'][key['s']]
            for lo in (0,34):
                value=m.annual(y,lo,lo+35,goal[1])[0]
                historical=next(t for t in prior['ordinary'] if
                    t['adj']==adj and t['nu']==nu and t['lo']==lo)
                for label in ['rho','lag_p','lag_q','p_leads','q_leads']:
                    close(value[label],historical[label],1e-10)
        for start in [1,0]:
            A=np.concatenate(adjusted[start:])
            b=np.concatenate([np.array(z['shape']) for z in goal[start:]])
            for full in [False,True]:
                r=cone(A,b,full)
                bounds.append(dict(**key,**{k:v for k,v in r.items() if k not in
                    ('covariance','support','moments')}))
                certificates.append(dict(**key,**r,forms=A.tolist()))
                if (start and key['r']==0 and key['a']==1 and key['schedule']=='current'):
                    old=next(j for j in prior['distances']
                             if j['adj']==adj and j['nu']==nu and j['lo']==34 and
                             j['mode']==('free' if full else 'independent') and j['n']==7)
                    require(old['lower']<=r['upper']+1e-7 and r['lower']<=old['hi']+1e-7,
                            'Prior certificate outside new interval')
        if (i+1)%48==0:
            print('Local moments',i+1,flush=True)
    return rows,bounds,checks,failures,certificates,responses


def describe(rows,bounds):
    groups={'all':rows,'current':[r for r in rows if r['schedule']=='current'],
            'notices':[r for r in rows if r['schedule'].startswith('notice')],
            'order_stream':[r for r in rows if r['schedule'].startswith('orders')],
            'filtered_inputs':[r for r in rows if r['schedule'] in ('cost3','build3','both3','all3','all6')],
            'default_supply':[r for r in rows if not r['s']],
            'original_shock_scales':[r for r in rows if r['a']==1],
            'original_supply_scale':[r for r in rows if not r['s'] and r['a']==1]}
    counts={}
    for name,group in groups.items():
        if not group:
            continue
        sign=sum(r['late_rho']>0 for r in group)
        good=sum(r['late_qualitative'] for r in group)
        counts[name]=dict(n=len(group),positive=sign,qualitative=good,
            switch=sum(r['switch'] for r in group),jump=sum(r['jump'] for r in group),
            order_flip=sum(r['order_flip'] for r in group),
            largest_drift=max(abs(r['drift']) for r in group),
            min_shape=min(r['late_shape_error'] for r in group))
    extrema={}
    for label in ['late_shape_error','both_shape','late_error','late_sd_p','late_sd_q',
                  'late_rho','late_lag_p','late_lag_q','late_p_leads','drift','basis_sd_ratio']:
        rows2=sorted(rows,key=lambda x:x[label])
        extrema[label]=[[t['tag'],t[label]] for t in (rows2[0],rows2[-1])]
    certificates=[]
    for mode,n in product(['diagonal','free'],[7,14]):
        tab=[x for x in bounds if x['mode']==mode and x['n']==n]
        first=min(tab,key=lambda x:x['upper'])
        certificates.append(dict(n=n,mode=mode,count=len(tab),
            incomplete=sum(not x['closed'] for x in tab),minimum_tag=first['tag'],
            lower=min(x['lower'] for x in tab),upper=first['upper'],
            max_width=max(x['upper']-x['lower'] for x in tab)))
    keys={entry['minimum_tag'] for entry in certificates}
    keys.update(e[0] for pair in extrema.values() for e in pair)
    keys.update(r['tag'] for r in rows if r['s'] in (0,3) and r['r']==0 and r['a'] in (1,3))
    return dict(counts=counts,extrema=extrema,certificates=certificates,
                examples=[row for row in rows if row['tag'] in keys])


def run(base,folder,out):
    sig=fingerprints(FILES)
    goals,levels=m.empirical(base)
    market,data=m.basis_history(base,levels)
    rows,bounds,checks,failures,certs,impulse=cases(folder,goals)
    summary=describe(rows,bounds)
    maxima={k:max(x[k] for x in checks) for k in
            ('qz','linear','portfolio','root','state','e17','evaluations')}
    minimum={k:min(x[k] for x in checks) for k in ('slack','inventory_gap','variance')}
    summary.update(empirical=goals,market=market,invalid=failures,index=digest(folder/'index.json'),
        maximum=maxima,minimum=minimum,
        reported_failures=[x['tag'] for x in checks if not x['optimizer']],
        max_innovation_error=max(x['basis_pricing'] for x in rows))
    record=dict(sha256_lf=sig,summary=summary)
    validate(record)
    return finish(private_directory(out),record,{'moments.csv':rows,'bounds.csv':bounds,
        'certificates.csv':certs,'checks.csv':checks,'impact.csv':impulse,'calendar.csv':data})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    a=z['counts']['all']
    require(a['n']+len(z['invalid'])==len(list(s.cases()))==624 and len(z['market'])==12
            and z['maximum']['linear']<s.LIM['linear']
            and z['maximum']['portfolio']<s.LIM['portfolio']
            and z['maximum']['qz']<s.LIM['linear']
            and min(z['minimum'].values())>0 and z['max_innovation_error']<1e-10,
            'Case coverage or local residual')
    require(len(z['certificates'])==4 and all(x['count']==a['n'] and
            x['lower']<=x['upper']+1e-8 for x in z['certificates']),'Bound count')
    require(len(z['examples'])==len({x['tag'] for x in z['examples']}),'Duplicate')
    for row in z['examples']:
        for p in ['late_','early_']:
            close(row[p+'rho'],row[p+'committed']+row[p+'flexible'],1.e-10)
            close(row[p+'p_leads'],row[p+'committed_lead']+row[p+'flexible_lead'],1.e-10)
            close(row[p+'rho'],sum(row[p+k] for k in ('omega','m','pj')),1.e-10)
        close(row['drift'],row['late_rho']-row['early_rho'])
        close(row['basis_lag'],row['basis_spread']+row['basis_residual'],1e-10)
    for sample in z['market']:
        close(sample['lag'],sample['spread']+sample['residual'],1e-10)
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ('base','bank','out'):
        cli.add_argument('--'+flag,type=Path)
    x=cli.parse_args()
    require(bool(x.base)==bool(x.bank)==bool(x.out),'All three paths required')
    r=run(x.base,x.bank,x.out) if x.base else read(OUT)
    z=validate(r)
    if x.base and OUT.exists():
        require(read(OUT)==r,'Different result, retain for review')
    print(z['counts']['all'],z['certificates'])
