"""#885. Can the buyer pay for these receipts at the common bond price?"""
from pathlib import Path
import argparse

import numpy as np

from . import dispatch_industry_joint_debt as debt
from .record import ROOT, VERIFY, digest, read, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_industry_receipt_cash_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*debt.FILES,debt.PUBLIC,REG,Path(__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_industry_receipt_cash.py']
T,PAD = debt.T,debt.GUARD
wd = debt.wd


def code():
    require(read(REG)['id']==885,'Fixed debt subcheck')
    return debt.support.spot.c.issue.basis.canonical(fingerprints(FILES))


def income(r,s,wage,nd,revenue,P,f):
    """First-month net receipts including inherited liquid wealth."""
    def x(k):
        return r[k+'1'][s]
    urgent = r['u']*max(r['share']*(x('q_point')+f)-r['loss']*x('free_prev'),0.)
    point = P+r['tau']*x('charge')
    advance = point-r['share']*urgent+r['storage_linear']
    invoice = P*f+point*x('q_point')+advance*x('q_advance')
    handling = r['storage_linear']*x('held')+.5*r['flex_k']*max(f-r['flex_star'],0.)**2
    wealth = x('old_bonds')[2]+(P-x('old_F'))*x('old_h')[1]
    net = revenue-wage*nd-invoice-x('ac')-handling
    return wealth+net


def reference(r,s):
    def x(k):
        return r[k+'1'][s]
    balance = income(r,s,x('wage'),x('nd'),x('pb')*x('yb'),x('P'),x('flex'))
    error = abs(balance-x('cons')[2]-x('bond')*x('next_bonds')[2])
    require(error<=T,'D buyer budget')
    return float(error)


def check(qW,tau,amount,right,floors,cap,prob,M,beta,gamma):
    """Conservative bounds conditional on the first worker and original face."""
    require(cap.shape==(9,) and prob.shape==M.shape==(8,) and abs(prob.sum()-1.)<PAD and
            np.isfinite(cap).all() and min(*cap,*prob,*M,beta,gamma,qW-tau)>0.,
            'Conditional positive resources and masses')
    lo,hi = qW-tau,qW+tau
    floor = floors[2]
    require(floor<=right,'Possible debt faces')
    mu = float(prob@M)
    sign = hi>=mu-tau
    forced = lo>mu+T+PAD
    top = min(right,floor+T) if forced else right
    def consumption(low,high,face):
        return (amount-max(low*face,high*face)-T-PAD,
                amount-min(low*(floor-T),high*(floor-T))+T+PAD)
    cmin,cmax = consumption(lo,hi,right)
    atmin,atmax = consumption(max(min(mu-tau,hi),lo),hi,top)
    # Gross consumption cap at the first date for a fixed downstream
    # kernel. Second-date resources are each optimistically all his.
    current = float(cap[0])
    fixed = float(min(current,np.min(cap[1:]*(M/beta)**(1./gamma))))
    flexible = float(min(current,((hi+tau)/beta/np.dot(prob,cap[1:]**(-gamma)))**(1./gamma)))
    liquid = cmax>=0.
    broad = liquid and cmin<=flexible+PAD
    fixed_pass = sign and atmax>=0. and atmin<=fixed+PAD
    require(not fixed_pass or broad,'A fixed-kernel witness fits the variable-kernel relaxation')
    return dict(sign=sign,forced=forced,positive=liquid,broad=broad,current=sign and atmax>=0.
                and atmin<=current+PAD,fixed=fixed_pass,
                max_credit=cmax,first_min=atmin,cap_fixed=fixed,cap_first=current,
                cap_flexible=flexible,broad_min=cmin)


def one(c,y,record):
    r,s = c['r'],c['s']
    P,f,Q,I,H = (c[k]@y for k in ('P','f','Q','I','H'))
    u = debt.worker.measure(c,y)
    audit = wd.profile.p.audit.replay(r,s,Q,f,P,I,H)
    cap = audit['tight']+T+PAD
    amount = income(r,s,u['wage'][0],u['nd'][0],u['pb'][0]*u['yb'][0],P[0],f[0])
    floors = r['debt_floors']
    tau = T*min(1.,r['beta'])+PAD
    top = -floors[0]-floors[1]+3*T
    result = check(u['qW'],tau,amount,top,floors,cap,r['prob2'][s],r['M2'][s,:,2],
                   r['beta'],r['gamma'][2])
    require(bool(result['sign'])==record['flags']['buyer_one_sided'],'Same old buyer price sign')
    return {k:bool(v) if k in ('sign','forced','positive','broad','current','fixed')
            else float(v) for k,v in result.items()}


def count(rows):
    def total(a):
        return [len(a),len({z['address'] for z in a}),len({z['address'][0] for z in a})]
    def subset(key):
        return total([z for z in base if z[key]])
    base = [z for z in rows if z['inherited']]
    return dict(original=total(rows),worker_owner=total(base),sign=subset('sign'),
                forced=subset('forced'),positive=subset('positive'),broad=subset('broad'),
                current=subset('current'),fixed=subset('fixed'))


def summarize(details):
    out = {'all':count(details)}
    for k in ('build','stress','old_close','old_settle','free_close','free_settle'):
        out[k] = count([z for z in details if z['marks'][k]])
    return out


def compute(lab,ed):
    signed = code()
    points = {k:v for k,v in wd._records(lab).items() if v[1]}
    keys = {'_'.join(map(str,k)) for k in points}
    path = debt.folder(lab)/f'proof{ed}.json'
    require(digest(path)==read(debt.PUBLIC)['detail'],'Same #884 point checks')
    prior = {(tuple(r['address']),r['stage']):r for r in read(path)}
    require(len(prior)==3832,'Distinct records')
    actual = []
    peak = 0.
    for k,c in wd.stability.contexts(lab,ed,keys):
        address = wd._address(k)
        peak = max(peak,reference(c['r'],c['s']))
        for label,y in zip(*points[address],strict=True):
            r = prior.pop((address,label))
            actual.append(dict(address=address,label=label,marks=r['marks'],
                               inherited=r['flags']['inherited'],**one(c,y,r)))
    require(not prior and signed==code(),'No missing points or source changes')
    output = debt.folder(lab)/f'buyer{ed}.json'
    debt.support.book.save(output,actual)
    return dict(id=885,code=signed,details=digest(output),original=peak,panel=summarize(actual))


def verify(body):
    require(body['id']==885 and body['code']==code() and body['original']<=T
            and len(bytes.fromhex(body['details']))==32,'Signed #885')
    for k,row in body['panel'].items():
        earlier = read(debt.PUBLIC)['sets'][k]
        require(row['original']==[earlier[x] for x in ('n','addresses','windows')]
                and row['worker_owner'][0]==earlier['inherited'],'Retain all #884 records')
        for j in range(3):
            for suffix in (('fixed','current','sign'),('fixed','broad','positive')):
                nums = [row[name][j] for name in [*suffix,'worker_owner','original']]
                require(sorted(nums)==nums,'Nested fiscal conditions')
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
        debt.support.book.save(debt.folder(a.lab)/f'summary885{a.edition}.json',r)
        if a.edition=='B':
            require(r==read(debt.folder(a.lab)/'summary885A.json'),'Exact A and B')
            if a.publish:
                debt.support.book.save(PUBLIC,r)
    else:
        print(verify(read(PUBLIC)))
