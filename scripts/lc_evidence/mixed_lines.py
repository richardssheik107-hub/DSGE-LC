"""Partial feed switching between owned rock routes with shared activity and shadow price."""
import argparse
import calendar
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import marginal_bounds as mb
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,months,private_directory,
                     read,require,rows,write_json)

mr = mb.mr
OUT = VERIFY/'lc_evidence_mixed_lines_20261223.json'
FILES = [*mb.FILES,mb.OUT,Path(__file__).resolve()]
DOCS = {'ji22':['2022-07-15','1214041017','d9d03e4ceb91b28fbeeb185a5e7871449b6fa30ea3bf6e7b25e8c29928bbb64f'],
        'jiIR':['2024-11-13','1221712330','06e811e868c26a3e1a595ecf25b0e496188a33b4d00417b6aed5d1087cdd2a6c']}
PLAN = dict(names=mr.MAIN,dates=mb.lim.PLAN['dates'],modes=['fixed','lagged'],rounding=5.,
            scale=45000.,depth=17,tol=1.e-8,documents=DOCS,
            note='Allow migration between owned rock pools only. Opposite signs are tested '
            'separately. One firm scale is a sensitivity benchmark, not an industry limit. '
            'Delays, mining, transfer costs and remaining equilibrium equations are relaxed.')


def evidence(folder):
    import pypdfium2 as pdf
    out = {}
    for key,(date,code,sha) in DOCS.items():
        path = folder/(key+'.pdf')
        v = read(path.with_suffix('.json'))
        url = f'https://static.cninfo.com.cn/finalpage/{date}/{code}.PDF'
        require(v['url']==url and digest(path)==sha==v['sha256'] and path.stat().st_size==v['size'],
                'Company disclosure')
        with pdf.PdfDocument(path) as doc:
            page = doc[0]
            text = page.get_textpage()
            excerpt = ''.join(text.get_text_bounded().split())
            text.close()
            page.close()
        terms = (['改造均已完成','锂辉石精矿的价格','切换锂辉石和锂云母'] if key=='ji22' else
                 ['两条锂云母','两条锂辉石/锂云母混线','共计4.5万吨/年'])
        require(all(k in excerpt for k in terms),'Disclosure text')
        out[key] = dict(v,page=1)
    return out


def intervals(q):
    r = PLAN['rounding']
    return (q-r)/q.sum(),(q+r)/q.sum()


def common_total(out,obs,cap,shift):
    # There must be ONE common ratio R = true total / printed total, so
    # lo_i <= R*s_i <= hi_i and R*abs(shift) <= cap. Eliminate R exactly.
    lo,hi = obs
    n = len(lo)
    require(min(lo)>0. and np.all(hi>=lo),'Measurement bands')
    same = (lo[:,None,None]*out[None,:,:]-hi[None,:,None]*out[:,None,:]).reshape(n*n,-1)
    if cap is not None:
        v = np.outer(lo,shift)
        same = np.vstack([same,v-cap*out,-v-cap*out])
    # R is between sum(lo) and sum(hi); explicit bounds exclude nonpositive shares.
    G = np.vstack([out,-out,out.sum(0),-out.sum(0),same])
    d = np.r_[hi/lo.sum(),-lo/hi.sum(),1.,-1.,np.zeros(len(same))]
    return G,d


def matrix(m,w,status):
    B,d,M = mb.face(m,w,False,status)
    f = w-m.ded*m.mix
    rate = (M-np.outer(m.mix,[0.,1.,0.,0.]))/f[:,None]
    # Positive fraction moves equipment from spodumene to mica, not finished tonnes.
    R = rate*np.array([-1.,1.,0.])[:,None]
    H = B[d==0]
    return B,d,M,R,H


def phase(A,b):
    """Nonnegative common relaxation. Check the LP and its support certificate."""
    k = A.shape[1]
    c = np.r_[np.zeros(k),1.]
    rows = np.vstack([np.column_stack([A,-np.ones(len(b))]),-c])
    rhs = np.r_[b,0.]
    sol = linprog(c,A_ub=rows,b_ub=rhs,bounds=(None,None),method='highs-ds',options=mb.OPT)
    require(sol.success,'Phase LP')
    x,y = sol.x,sol.ineqlin.marginals
    err = max(0.,float(max(rows@x-rhs)),float(max(y)),float(abs(y@rows-c).max()),
              abs(float(y@rhs-sol.fun)))
    require(err<=PLAN['tol'],'Numerical certificate')
    return x[:-1],max(0.,float(x[-1])),err


def hull(k,poly,obs,cap,left,right):
    # u=(1-theta)*x and v=theta*x. Only proportionality of u,v is relaxed.
    B,d,M,R,H = poly
    eye = np.eye(4)
    if left==right:
        X,Y = eye,left*eye
        g,rhs = B,d
    else:
        X,Y = np.c_[eye,eye],np.c_[left*eye,right*eye]
        zero = np.zeros_like(H)
        g = np.vstack([B@X,np.c_[H,zero],np.c_[zero,H]])
        rhs = np.r_[d,np.zeros(2*len(H))]
    out = M@X+R@Y
    G,d = common_total(out,obs,cap,k*Y[0])
    x,slack,err = phase(np.vstack([g,G]),np.r_[rhs,d])
    return X@x,Y@x,slack,err


def physical(m,w,obs,cap,x,delta):
    a,t,y,h = x
    require(a>0,'Activity')
    f = w-m.ded*m.mix+delta*np.array([-1.,1.,0.])
    rate = np.clip(m.r0+((h-m.expo*y)/a)/m.slopes,0.,m.usable)
    shares = f*a*rate+m.mix*t
    lo,hi = obs
    bounds = m.p.m_bar*np.expm1(np.array([-1.,1.])*m.p.shock_scales[1]/(1.-m.p.shock_persistence[1]))
    used = abs(delta)*a*m.usable
    if min(shares)<=0:
        return 1.,float(used)
    ratio = float(max(lo/shares))
    err = max(0.,abs(shares.sum()-1),max(lo-shares*ratio),max(shares*ratio-hi),-min(f),-t,t-m.tau,
              t-m.usable*m.ded*a,bounds[0]-y/a,y/a-bounds[1],(ratio*used-cap) if cap is not None else 0.)
    return float(err),float(used*ratio)


def decide(m,w,q,cap,pre,zero=False):
    obs = intervals(q)
    f = w-m.ded*m.mix
    pending,hits = 0,0
    worst,maxdepth,minslack = 0.,0,10.
    for key,poly in pre.items():
        cells = [(0,0.,0.)] if zero else [(0,-f[1],0.),(0,0.,f[0])]
        while cells:
            depth,l,h = cells.pop()
            x,y,s,e = hull(m.usable,poly,obs,cap,l,h)
            hits += 1
            maxdepth = max(depth,maxdepth)
            worst = max(e,worst)
            if s>PLAN['tol']:
                minslack = min(minslack,s)
                continue
            delta = float(np.clip(y[0]/x[0],l,h))
            for z in [delta,(l+h)*.5]:
                u,_,v,check = hull(m.usable,poly,obs,cap,z,z)
                hits += 1
                worst = max(worst,check)
                if v<=PLAN['tol']:
                    err,used = physical(m,w,obs,cap,u,z)
                    if err<=PLAN['tol']:
                        return dict(status='covered',face=key,fraction=float(z),equivalent=used,
                                    lp=hits,peak=max(worst,err),depth=maxdepth,unresolved=0,
                                    slack=None,state=u.tolist())
            if zero or depth>=PLAN['depth']:
                pending += 1
            else:
                med = .5*(l+h)
                cells.extend([(depth+1,l,med),(depth+1,med,h)])
    return dict(status='unresolved' if pending else 'excluded',face='',fraction=None,equivalent=None,
                lp=hits,peak=worst,depth=maxdepth,unresolved=pending,slack=minslack,state=[])


def summary(log):
    return dict(n=len(log),before=sum(z['original'] for z in log),aligned=sum(z['miss'] for z in log),
                at_scale=sum(z['company']=='excluded' for z in log),
                unrestricted=sum(z['free']=='excluded' for z in log),
                pending=sum('unresolved' in (z['company'],z['free']) for z in log),
                lp=sum(z['lp'] for z in log),depth=max(z['depth'] for z in log),
                peak=max(z['peak'] for z in log),minimum=min([z['slack'] for z in log if z['slack']] or [None]))


def cases(name,info,prior):
    seq,q,capacities = info
    m = mr.Margins(mr.design(name))
    records = []
    for mode in PLAN['modes']:
        for j,t in enumerate(seq):
            if mode=='lagged' and j==0:
                continue
            old = prior[name,mode,t]
            base = dict(name=name,month=t,mode=mode,original=bool(old>mb.TOL))
            w = m.shares if mode=='fixed' else capacities[j-1]
            pre = {k:matrix(m,w,k) for k in ['III',*[u for u in mb.PLAN['faces'] if u!='III']]}
            baseline = decide(m,w,q[j],None,pre,True)
            require(baseline['status']!='unresolved','Baseline boundary')
            base['miss'] = baseline['status']=='excluded'
            require(base['miss'] or not base['original'],'Original upper envelope')
            base['initial_solution'] = json.dumps(baseline,allow_nan=False)
            if not base['miss']:
                records.append(dict(**base,company='baseline',free='baseline',lp=baseline['lp'],depth=0,
                                    peak=baseline['peak'],slack=None,company_solution='',free_solution=''))
                continue
            y,mon = map(int,t.split('-'))
            cap = PLAN['scale']*calendar.monthrange(y,mon)[1]/(365+calendar.isleap(y))
            cap /= q[j].sum()
            a = decide(m,w,q[j],cap,pre)
            b = decide(m,w,q[j],None,pre) if a['status']!='covered' else a
            require(not (b['status']=='excluded' and a['status']=='covered'),'Nesting')
            s = [u['slack'] for u in (a,b) if u['slack'] is not None]
            records.append(dict(**base,company=a['status'],free=b['status'],lp=baseline['lp']+a['lp']+(0 if a is b else b['lp']),
                                depth=max(a['depth'],b['depth']),peak=max(baseline['peak'],a['peak'],b['peak']),
                                slack=min(s) if s else None,company_solution=json.dumps(a,allow_nan=False),free_solution=json.dumps(b,allow_nan=False)))
    out = {}
    for label,n in mb.lim.PLAN['windows'].items():
        out[label] = {k:summary([r for r in records if r['mode']==k and r['month']<=seq[n-1]])
                      for k in PLAN['modes']}
    return out,records

def validate(v):
    check_hashes(v,FILES)
    ref = mb.validate(read(mb.OUT))
    require(v['plan']==PLAN and list(v['results'])==PLAN['names'],'Dates')
    for key,(date,code,h) in DOCS.items():
        d = v['disclosures'][key]
        require(d['sha256']==h and d['url'].endswith(f'/{date}/{code}.PDF') and d['page']==1,'Sources')
    for name,t in v['results'].items():
        for label,n in mb.lim.PLAN['windows'].items():
            for k in PLAN['modes']:
                a = t[label][k]
                r = ref['cases'][name]['results'][label][k]
                require(a['n']==n-int(k=='lagged') and a['before']==r['missed'] and
                        a['peak']<=PLAN['tol'] and a['depth']<=PLAN['depth'] and
                        0<=a['unrestricted']<=a['at_scale']+a['pending']<=a['aligned']+a['pending'] and
                        a['before']<=a['aligned']<=a['n'] and
                        (a['minimum'] is None or a['minimum']>PLAN['tol']),'Support')
    return v


def run(base,source,firm,out):
    private_directory(out)
    ref = mb.validate(read(mb.OUT))
    table = rows(source/'faces.csv',ref['local_sha256']['faces.csv'])
    prior = {(r['name'],r['mode'],r['month']):float(r['distance']) for r in table if r['window']=='extension'}
    info = mb.panel(base)
    require(info[0]==months(*PLAN['dates']) and list(mr.rd.ROUTES)==['sc','mica','salt'],'Industries')
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),disclosures=evidence(firm),results={})
    log = []
    for k in PLAN['names']:
        v['results'][k],x = cases(k,info,prior)
        log.extend(x)
        print(k,v['results'][k]['extension'],flush=True)
    return finish(out,validate(v),{'switching.csv':log})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ['base','source','firm','out']:
        p.add_argument('--'+key,type=Path)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.base is None:
        require(not a.publish and a.out is None,'Inputs')
        validate(read(OUT))
    else:
        v = run(a.base,a.source,a.firm,a.out)
        if a.publish:
            write_json(OUT,v)
