"""#633. Contrast a looser stock boundary with a looser contract schedule."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from . import dispatch_restrict as start
from .record import ROOT, read, require, digest, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_boundary_20261228.json'
FILES=[*start.FILES,REG,Path(__file__).resolve()]
A,E,L,T,R=start.A,start.E,start.L,start.T,start.R
EPS=start.EPS


def dual_bound(M,b,v,y,cap):
    """For 0<=x<=cap and s>=0, Mx-vs<=b. Return a conservative float."""
    require(len(v)==len(y)==len(b)==len(M) and min(v)>=0 and cap>0,'Dual dimensions')
    z=[F(0)]*M.shape[1]
    coeff=objective=F(0)
    for j in np.flatnonzero(y<0.):
        price=F(float(y[j]))
        coeff-=price*F(float(v[j]))
        objective+=price*F(float(b[j]))
        for k in np.flatnonzero(M[j]):
            z[k]+=price*F(float(M[j,k]))
    charge=F(float(cap))*sum(max(F(0),u) for u in z)
    exact=max(F(0),objective-charge)/max(F(1),coeff)
    answer=float(exact)
    if F(answer)>exact:
        answer=float(np.nextafter(answer,0.))
    require(F(answer)<=exact,'Outward conversion')
    return answer


def solve(M,b,v,cap):
    B=np.column_stack([M,-v])
    cost=np.eye(B.shape[1])[-1]
    opt=linprog(cost,A_ub=B,b_ub=b,bounds=(0.,None),method='highs',
                options=dict(primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
    require(opt.success,'Admissible quantity system')
    x,y=opt.x,opt.ineqlin.marginals
    primal=float(x[-1])
    lower=dual_bound(M,b,v,y,cap)
    error=max(0.,max(-x),max(x[:-1])-cap,max(B@x-b),max(y),
              max(B.T@y-cost),abs(primal-lower),abs(primal-y@b))
    require(error<=EPS and np.isfinite(x).all() and np.isfinite(y).all(),'Bounded primal and dual')
    status=('positive' if lower>EPS else 'zero' if max(primal,max(-x[:-1]),max(M@x[:-1]-b))<=1.e-10
            else 'uncertain')
    return dict(opt=primal,lower=lower,status=status,check=float(error)),x[:-1]


def package(data,span,case):
    idx,q0,i0,estimates,ratio=data
    require(case in ('inclusive','title','variable') and span in (0,4),'Fixed observation bounds')
    n=len(q0)-1
    c,u,q,i=np.split(np.eye(4*n+5),[n+2,2*n+3,3*n+4])
    due=L*c[:-1]+(1.-L)*c[1:]
    reserve=E/A*due
    # U is included paid inventory plus included customer reserve. It is
    # defined at each endpoint, and disappears from the title-only case.
    client=T*reserve
    eff=u-client
    own=i-((1.-T)*reserve+u)
    sales=A*i[idx]+q[idx+1]-i[idx+1]-due[idx]+eff[idx+1]-A*eff[idx]
    reference=ratio[:,None]*q[idx]
    fresh=(1.-E)*due[idx]+reserve[idx+1]
    zero=np.zeros(n+1)
    lower=client if case=='inclusive' else np.zeros_like(client)
    top=client+2.*R*c[:-1] if case!='title' else np.zeros_like(client)
    left=[lower-u,u-top,-own,fresh-q[idx+1],-sales]
    right=[zero,zero,zero,np.zeros(len(idx)),np.zeros(len(idx))]
    for mat,x in [(q,q0),(i,i0)]:
        lo,hi=x[:,0]-span*x[:,1],x[:,0]+span*x[:,1]
        require(min(lo)>0.,'Positive quantity box')
        left.extend([-mat,mat])
        right.extend([-lo,hi])
    # Every order occurs with at least weight .25 in a due quantity.
    # I >= .5 * .25/.99 * due + U, hence C <= 31.68 max(I).
    cap=float(max(1.,64.*max(i0[:,0]+span*i0[:,1]),2.*max(q0[:,0]+span*q0[:,1])))
    left.append(np.eye(c.shape[1]))
    right.append(np.full(c.shape[1],cap))
    order=[]
    for j in range(-2,n):
        s=estimates[j]
        order.append((min(w*(v-span*t) for w,v,t in s),max(w*(v+span*t) for w,v,t in s)))
    lo,hi=np.array(order).T
    require(min(lo)>0. and min(hi-lo)>=0.,'Positive contract box')
    fhigh=ratio*(q0[idx,0]+span*q0[idx,1])
    base=np.vstack([*left,-c,c])
    rhs=np.concatenate([*right,-lo,hi])
    for key,signs in [('up',(1,)),('down',(-1,)),('both',(1,-1)),('order',(1,-1))]:
        delta=np.vstack([s*(sales-reference) for s in signs])
        M=np.vstack([base,delta])
        b=np.r_[rhs,np.zeros(len(delta))]
        if key=='order':
            v=np.r_[np.zeros(len(rhs)-2*len(c)),lo,hi,np.zeros(len(delta))]
        else:
            v=np.r_[np.zeros(len(rhs)),np.tile(fhigh,len(signs))]
        result,x=solve(M,b,v,cap)
        # Split U into included customer stock and paid first lots, explicitly
        # reconstruct the omitted customer amount and physical gate equation.
        paid=np.maximum(0.,(u-client)@x)
        omitted=np.maximum(0.,(client-u)@x)
        physical=i@x+omitted
        pickup=due[idx]@x-paid[idx+1]+A*paid[idx]
        direct=A*physical[idx]+(q@x)[idx+1]-physical[idx+1]-pickup
        require(min(pickup)>=-EPS and max(paid-2.*R*c[:-1]@x)<=EPS and
                min(physical-reserve@x-paid)>=-EPS,'Recover paid and client quantities')
        np.testing.assert_allclose(direct,sales@x,atol=EPS,rtol=0.)
        yield key,result


def evaluate(data,excluded,previous):
    original='title' if excluded else 'inclusive'
    result={}
    for scale in ('0','4'):
        row={k:dict(package(data,int(scale),k)) for k in (original,'variable')}
        for k in ('up','down','both'):
            require(abs(row[original][k]['opt']-previous['batch'][scale][k]['opt'])<EPS,
                    'Explicit physical and reduced ledgers agree')
        for k in row[original]:
            require(row['variable'][k]['opt']<=row[original][k]['opt']+EPS,
                    'Survey boundary relaxation')
            if scale=='4':
                require(all(row[j][k]['opt']<=result['0'][j][k]['opt']+EPS for j in row),
                        'Wider precision intervals')
        result[scale]=row
    return result


def project(base,root):
    raw=read(root/'restrict632.json')
    require(raw['sha256_lf']==fingerprints(start.FILES) and raw['source']==digest(root/'cohort631.json'),
            'Matched stock and contract sources')
    days=start.study.src.DATES
    inputs=start.source.levels(base.parent,'A',days)
    require(inputs==start.source.levels(base.parent,'B',days),'Two independent editions')
    outputs={}
    for rule in start.study.prev.prior.pool.RULES:
        path=root/'hull617'/(rule+'.json')
        require(digest(path)==read(root/'pool625.json')['sources'][rule],'Signed observations')
        for arm in start.P['arms']:
            key=arm+'_'+rule
            score=root/'score608'/arm/(rule+'.json')
            require(digest(score)==read(path)['seals'][arm],'Same solved quantities')
            data=start.lookup(days,inputs,read(score))
            outputs[key]=evaluate(data,arm=='joint_title',raw['results'][key])
    return outputs


def run(base,root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private receipt only')
    pins=fingerprints(FILES)
    results=project(base,root)
    require(pins==fingerprints(FILES),'Frozen sources')
    data=dict(id=633,source=digest(root/'restrict632.json'),sha256_lf=pins,results=results)
    if not out.exists():
        write_json(out,data)
    require(read(out)==data,'Stable receipt')
    print('Verified groups',len(results))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    run(**vars(cli.parse_args()))
