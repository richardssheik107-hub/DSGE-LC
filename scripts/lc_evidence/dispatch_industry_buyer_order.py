"""#886. Can revalued household consumption still support the first order?"""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_industry_receipt_cash as cash
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_buyer_order_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*cash.FILES,cash.PUBLIC,REG,Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_industry_buyer_order.py']
T,PAD,wd,debt = cash.T,cash.PAD,cash.wd,cash.debt


def code():
    require(read(REG)['id']==886,'Same buyer screen')
    return debt.support.spot.c.issue.basis.canonical(fingerprints(FILES))


def terms(z,s,P,f,I,U,F):
    l,a,r,e = (z[k] for k in ('late','loss','pickup_r','advance_share'))
    k = z['adjustment_c']
    point = np.r_[z['point1'][s],z['point2'][s]]+P-np.r_[z['P1'][s],z['P2'][s]]
    advance = point-z['share']*U+z['storage_linear']
    marginal = P[1:]+z['flex_k']*np.maximum(f[1:]-z['flex_star'],0.)
    V = z['alpha_c']/z['alpha_s']*marginal*f[1:]/z['picked2'][s]
    R = z['queue_shadow2'][s]-e/a*(advance[1:]-z['advance2'][s])
    B = k*(z['C1'][s]-z['Cprev1'][s])+(1.-l)*e/a*advance[0]
    G = ((1.-l-r)*V-(1.-l)*(1.-e)*point[1:]+l*R
         +k*(z['C2'][s]-z['C1'][s])-r*z['storage_linear'])
    m = z['M_D1'][s]*z['prob1'][s]
    h = wd.profile.p.core.direct.replay(z,s,P[0],P[1:],f[0],f[1:],I[0],I[1:])['H']
    err = abs(B-m@G-h)
    require(err<PAD,'Old reduced E05 recovered independently')
    t5,t20 = T*min(1.,z['spotref']),T*min(1.,z['pref'])
    eps = t5+(1.-l)*t20
    A = np.vstack([G-2*l*t20,-G-2*l*t20,F-P[1:]-T,np.zeros((2,8))])
    return A,np.array([B+eps,-B+eps,0.,0.,0.])+PAD,float(err)


def check_mass(A,b,lo,hi,offset):
    """Translate per-branch lower bounds. Preserve the all-zero vertex."""
    require(0.<=lo<=hi and np.min(offset)>=0. and np.isfinite(offset).all(),'Positive box')
    high = hi-offset.sum()+PAD
    if high<0.:
        return dict(status='mass',gap=float(-high))
    # LP requires a positive total. Pad totals below PAD up to PAD.
    low = max(PAD,lo-offset.sum()-PAD)
    high = max(PAD,high)
    rhs = b-A@offset+PAD*(1.+abs(A).max(1))
    proof = debt.lp.certify(low,high,A,rhs)
    status = proof['status']
    if status=='kept':
        m = np.array(proof['m'])+offset
        require(min(m-offset)>=-PAD and max(lo-m.sum(),m.sum()-hi)<4*PAD and
                np.all(A@m<=b+PAD*(2.+abs(A).max(1))),'Conservative mass witness')
    if status=='excluded':
        v = np.asarray(proof['dual'])
        margin = np.min(v@A)
        gap = min(low*margin,high*margin)-v@rhs
        require(v.min()>=0. and abs(v.sum()-1.)<=PAD and gap>=-PAD,'Dual replay')
        if gap<=PAD:
            status = 'unresolved'
    return dict(status=status,proof=proof,offset=offset.tolist(),lo=low,hi=high,rhs=rhs.tolist())


def screen(A,b,amount,q,tau,floor,top,cap,prob,beta,gamma,binding):
    require(cap.shape==(9,) and prob.shape==(8,) and np.all(cap>0.) and np.all(prob>0.)
            and q>2*tau>0. and floor<=top and min(beta,gamma)>0.,'Conditional budget')
    face = min(top,floor+T) if binding else top
    cmin = amount-max((q-tau)*face,(q+tau)*face)-T-PAD
    cmax = amount-min((q-tau)*(floor-T),(q+tau)*(floor-T))+T+PAD
    if cmin>cap[0]+PAD or cmax<0.:
        return dict(status='cash',gap=float(max(cmin-cap[0],-cmax)))
    offset = np.maximum(0.,prob*beta*(max(0.,cmin)/cap[1:])**gamma-PAD)
    return check_mass(A,b,0. if binding else q-2*tau,q+2*tau,offset)


def one(c,y,prior):
    r,s,z = c['r'],c['s'],c['b']['z']
    P,f,Q,I,H = (c[k]@y for k in ('P','f','Q','I','H'))
    u = debt.worker.measure(c,y)
    cap = wd.profile.p.audit.replay(r,s,Q,f,P,I,H)['tight']+T+PAD
    amount = cash.income(r,s,u['wage'][0],u['nd'][0],u['pb'][0]*u['yb'][0],P[0],f[0])
    floors = r['debt_floors']
    tau = T*min(1.,r['beta'])+PAD
    top = -floors[0]-floors[1]+3*T
    A,b,err = terms(z,s,P,f,I,z['u']*np.maximum(c['urgent']@y,0.),y[23])
    require(abs(cap[0]-prior['cap_first'])<PAD and
            np.max(abs(z['prob1'][s]-r['prob2'][s]))<PAD,'Same #885 caps and probabilities')
    info = [A,b,amount,u['qW'],tau,floors[2],top,cap,r['prob2'][s],r['beta'],r['gamma'][2]]
    results = {k:screen(*info,k=='floor') for k in ('floor','interior')}
    return dict(**results,A=A.tolist(),b=b.tolist(),err=err)


def count(rows):
    def total(a):
        return [len(a),len({z['address'] for z in a}),len({z['address'][0] for z in a})]
    out = dict(total=total(rows))
    for k in ('floor','interior'):
        out[k] = {v:total([z for z in rows if z[k]['status']==v])
                  for v in ('cash','mass','excluded','unresolved','kept')}
    out['either'] = total([z for z in rows if any(z[k]['status'] in ('kept','unresolved')
                                                for k in ('floor','interior'))])
    return out


def compute(lab,ed):
    signed = code()
    points = {k:v for k,v in wd._records(lab).items() if v[1]}
    keys = {'_'.join(map(str,k)) for k in points}
    path = debt.folder(lab)/f'buyer{ed}.json'
    require(digest(path)==read(cash.PUBLIC)['details'],'Private #885')
    prior = {(tuple(r['address']),r['label']):r for r in read(path)}
    require(len(prior)==3832,'Distinct records')
    rows = []
    for k,c in wd.stability.contexts(lab,ed,keys):
        address = wd._address(k)
        for label,y in zip(*points[address],strict=True):
            r = prior.pop((address,label))
            rows.append(dict(address=address,label=label,marks=r['marks'],
                             inherited=r['inherited'],**one(c,y,r)))
    require(not prior and signed==code(),'No missing points or source changes')
    output = debt.folder(lab)/f'orders{ed}.json'
    debt.support.book.save(output,rows)
    selected = [z for z in rows if z['inherited']]
    cases = {k:count([z for z in selected if z['marks'][k]]) for k in rows[0]['marks']}
    return dict(id=886,code=signed,details=digest(output),peak=max(z['err'] for z in rows),
                full=count(rows),panel={'all':count(selected),**cases})


def verify(body):
    require(body['id']==886 and body['code']==code() and 0<=body['peak']<PAD
            and len(bytes.fromhex(body['details']))==32,'Signed #886')
    earlier = read(cash.PUBLIC)['panel']
    require(body['panel'].keys()==earlier.keys(),'No selective subgroups')
    for name,row in dict(full=body['full'],**body['panel']).items():
        prev = earlier['all']['original'] if name=='full' else earlier[name]['worker_owner']
        require(row['total']==prev,'Retain #885')
        for k in ('floor','interior'):
            require(sum(v[0] for v in row[k].values())==prev[0],'Every point accounted for')
            for j in range(3):
                require(0<=row[k]['kept'][j]<=row['either'][j]<=prev[j],'Union inside group')
    return body['panel']['all']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda z:Path(z).resolve())
    p.add_argument('--edition',choices=('A','B'))
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=='B'),'A and B')
    if a.lab:
        r = compute(a.lab,a.edition)
        print(verify(r))
        debt.support.book.save(debt.folder(a.lab)/f'summary886{a.edition}.json',r)
        if a.edition=='B':
            require(r==read(debt.folder(a.lab)/'summary886A.json'),'Exact A and B')
            if a.publish:
                debt.support.book.save(PUBLIC,r)
    else:
        print(verify(read(PUBLIC)))
