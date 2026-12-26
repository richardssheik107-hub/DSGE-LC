"""#493. Can the sixteen first decisions support the inherited plan and contract?"""
import argparse
from pathlib import Path
import numpy as np

from . import delivery_arrival_verify as r
from .record import (ROOT, VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read,
                     require, rows, write_json)
a,b,rr = r.a,r.b,r.rr
risk = a.ck.credit.risk
DOC = ROOT/'references/lc_evidence_delivery_parent_optimum_20261226.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = [*r.FILES,DOC,Path(__file__).resolve()]
EPS = P['tolerance']


def price_gap(h,w,volume):
    """Max one-sided normalized-price gap. A binding upper limit allows positive premia."""
    if volume is None:
        return abs(w)
    require(volume>1.e-12 and max(abs(h))<=volume+1.e-12,'Position in box')
    return np.where(h>=volume-1.e-12,np.maximum(0.,-w),
                    np.where(h<=-volume+1.e-12,np.maximum(0.,w),abs(w)))


def necessary(t,x,u):
    """Known predecessor choices are the same in all sixteen root states."""
    m = t.m
    require(m.link==0. and x.shape==(16,27) and u.shape==(16,32),'No planning cross term')
    rr.close(x[:,4:],np.repeat(x[:1,4:],16,axis=0),1.e-12)
    rr.close(x[:,:4]-x[:,:4].mean(0),np.asarray(m.p.shock_scales)*m.eps,1.e-12)
    rr.close(u[::2],u[1::2],1.e-12)
    z = t.allocation(x,u)
    levels = m.positive_anchor*np.exp(u[:,:24])
    q,spot,c = levels[:,0],levels[:,4],levels[:,7:11]
    for src,target in [(q,z['q']),(spot,z['spot']),(c,z['consumption'])]:
        rr.close(src,target,1.e-12)
    w = c[:,1:]**(-np.asarray(m.p.gamma[1:]))
    w /= w.sum(0)
    V = spot@w
    H,F = x[0,17],x[0,16]
    h = np.r_[x[0,14:16],-x[0,14:16].sum()]
    old = np.r_[x[0,11:14],-x[0,11:14].sum()]
    plan = q@w[:,0]
    dummy = dict(forward=np.array([F]),consumption=np.ones((1,4)))
    values,raw,discount = risk.pricing(m.p,dummy,z)
    rr.close(values[0],V,1.e-12)
    rr.close(raw[0]/discount[0].sum(0),V-F,1.e-12)
    rr.close(plan,discount[0,:,0]@q/discount[0,:,0].sum(),1.e-12)
    settlement = (spot-F)[:,None]*h[None,:]
    wealth = old[3]+settlement[:,2]
    rr.close(wealth,c[:,3]+z['bond_price']*z['next_bonds'][:,3],EPS)
    rr.close(settlement.sum(1),0.,1.e-12)
    margin = z['next_bonds'][:,3]*z['bond_price']-z['collateral']*spot*abs(z['h'][:,2])
    require(abs(h.sum())<=1.e-12 and abs(old.sum())<=1.e-12 and
            min(wealth.min(),margin.min())>0.,'Root clearing and solvency')
    near = t.mode=='near'
    size = t.volume if near else None
    gap = price_gap(h,V-F,size)/m.c0.spot
    if near:
        projected,err = risk.intervals(h[None,:],V[None,:],np.array([F]),size,t.unit)
        rr.close(err['regret'],np.max(size*abs(V-F)-h*(V-F)),1.e-12)
        measure = np.max(abs(projected/np.array([m.c0.spot,m.c0.q,m.c0.q])))
    else:
        measure = np.max(gap)
    err = (H-plan)/m.c0.q
    return dict(plan=float(err),plan_units=float(H-plan),quote=float(F),valuation_I=float(V[0]),
                valuation_D=float(V[1]),valuation_F=float(V[2]),
                plan_outside=int(H<q.min()-EPS*m.c0.q or H>q.max()+EPS*m.c0.q),
                gap_I=float(gap[0]),gap_D=float(gap[1]),gap_F=float(gap[2]),kkt=float(measure),
                financial_opposite=int(h[2]*(V[2]-F)<-EPS*m.c0.q*m.c0.spot),
                firm=float(max(gap[:2])),all_owners=float(max(gap)),
                min_margin=float(margin.min()),min_wealth=float(wealth.min()),
                support_q=float((q.max()-q.min())/m.c0.q),
                support_p=float((spot.max()-spot.min())/m.c0.spot))


def positive(study,t):
    _,_,y,controls = control_inputs(study,t)
    result = necessary(t,y,controls)
    peak = max(abs(result['plan']),result['all_owners'],result['kkt'])
    require(peak<=EPS and not result['plan_outside'],'On-policy control')
    return peak


def signed_roots(t,archive,month,info,indices):
    controls,states = [],[]
    for j in range(8):
        key = indices[j]
        record = key['ledger'][month]
        if not record['attempt']:
            return None
        p = a.group(archive,t.ix,t.mode,j)/month/record['attempt']
        log = next(k for k in key['events'] if k['month']==month and k['attempt']==record['attempt'])
        require(digest(p/'audit.json')==log['stamp'],'Per-root witness')
        note,v = a.load(t,p,info['amount'],2*j+1,1.,log['previous'])
        require(note['passed'] and note['artifact']==record['artifact'],'No intermediate inputs')
        for k in [2*j,2*j+1]:
            states.append(a.root(t,info['amount'],k,1.))
            controls.append(v[0][0])
    return np.stack(states),np.stack(controls)


def summarize(table):
    result = {}
    for k in ('plan','firm','all_owners','kkt'):
        y = np.array([abs(v[k]) for v in table])
        result[k] = dict(excluded=int((y>EPS).sum()),
                         maximum=float(y.max()),median=float(np.median(y)))
    broad = sum(abs(v['plan'])>EPS or v['firm']>EPS for v in table)
    return dict(n=len(table),out_of_range=sum(v['plan_outside'] for v in table),
                plan_or_firm=broad,opposite=sum(v['financial_opposite'] for v in table),**result)


def control_inputs(study,t):
    path = a.s.folder(study/'实据校核_20261225'/'提前兑现A',t.ix,t.mode,5)
    t.s = t.center.copy()
    record,x,u = a.s.read_solution(t,path,5)
    require(record['artifact']==t.origin,'Reference parent')
    z = t.allocation(x[0],u[0])
    y = t.m.successors(x[0],z)[0]
    rr.close(y[1::2],x[1])
    return t.center.copy(),z,y,np.repeat(u[1],2,axis=0)


def indices_for(t,archive,certificate):
    output = []
    for j in range(8):
        case = next(z for z in certificate['cases'] if
                    (z['ix'],z['mode'],z['pair'])==(t.ix,t.mode,j))
        path = a.group(archive,t.ix,t.mode,j)/'index.json'
        require(case['index']==digest(path) and case['setting']==t.stamp['actual_rule'],'Root index')
        output.append(read(path))
    return output


def validate(report=None):
    if report is None:
        report = read(OUT)
    check_hashes(report,[*FILES,a.OUT])
    require(report['id']==493 and len(report['results'])==4 and
            set(report['local_sha256'])=={'restrictions.csv'},'Signed results')
    for h,setting in zip(report['results'],r.keys(),strict=True):
        require((h['ix'],h['mode'])==setting and 0<=h['positive_control']<=EPS and
                0<h['n']<=26 and h['missing']+h['n']==26 and
                0<=h['out_of_range']<=h['plan']['excluded']<=h['plan_or_firm']<=h['n'] and
                0<=h['firm']['excluded']<=min(h['all_owners']['excluded'],h['plan_or_firm']) and
                0<=h['opposite']<=h['n'],'All-complete families only')
        for k in ('plan','firm','all_owners','kkt'):
            require(0<=h[k]['excluded']<=h['n'] and
                    0<=h[k]['median']<=h[k]['maximum'] and np.isfinite(h[k]['maximum']) and
                    (h[k]['maximum']>EPS)==(h[k]['excluded']>0),'Dispersion and acceptance')
    return report


def run(study,base,version,dest,public=False):
    private_directory(dest)
    archive = base/'首月创新A'
    cert = r.validate()
    table,summary = [],[]
    for ix,mode in r.keys():
        t,info = a.setup(study,base,version,ix,mode)
        peak = positive(study,t)
        indices = indices_for(t,archive,cert)
        valid = []
        for month,record in info.items():
            state = signed_roots(t,archive,month,record,indices)
            if state is not None:
                z = necessary(t,*state)
                valid.append(z)
                table.append(dict(ix=ix,mode=mode,opening=month,**z))
        require(len(valid)>0,'No complete sets of signs')
        entry = dict(ix=ix,mode=mode,missing=len(info)-len(valid),
                     positive_control=peak,**summarize(valid))
        summary.append(entry)
        print(ix,mode,len(valid),peak,entry['plan_or_firm'],flush=True)
    record = dict(sha256_lf=fingerprints([*FILES,a.OUT]),id=493,results=summary)
    validate(finish(dest,record,{'restrictions.csv':table}))
    if public:
        write_json(OUT,record)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--dest',type=Path)
    p.add_argument('--version',choices=['A','B'])
    p.add_argument('--public',action='store_true')
    args = p.parse_args()
    if args.study:
        run(**vars(args))
    else:
        require(not args.public,'Separate private replay')
        print([i['n'] for i in validate()['results']])
