"""#445. Decompose equilibrium production/stock co-movement by custody and conditioning."""
import argparse
from pathlib import Path

import numpy as np

from . import live_joint_clock as evidence, live_factor_mix as mix
from .record import ROOT, VERIFY, read, require, fingerprints, check_hashes, finish, private_directory, write_json

DOC = ROOT/'references/lc_evidence_live_stock_channels_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
x,u,m,s = evidence.x,evidence.u,evidence.m,evidence.s
FILES = list(dict.fromkeys([*evidence.FILES,evidence.OUT,x.OUT,*mix.FILES,mix.OUT,DOC,Path(__file__).resolve()]))
same = u.same


def log_slope(a,b):
    """(log a-log b)/(a-b), including an unchanged positive total."""
    require(np.all(a>0.) and np.all(b>0.),'Positive totals')
    d = (a-b)/b
    return np.divide(np.log1p(d),a-b,out=1./b,where=a!=b)


def ledger(t,states,v,j):
    z,branches,stats = x.measure(t,states,v,j)
    old = t.allocation(states[j],v[j])
    now = t.allocation(states[j+1],v[j+1])
    prev = lambda key:np.repeat(old[key],8)
    np.testing.assert_array_equal(t.m.eps,mix.ORDER)
    b,a = prev('physical'),now['physical']
    loss = (1-t.m.p.inventory_survival)*b
    q,base = now['q'],prev('q')
    delivered = now['physical_delivery']
    same(a-b,q-delivered-loss)
    same(delivered,now['ds']+now['due'])
    left = ('inv','earmarked','client')
    for w in (old,now):
        same(w['physical'],sum(w[k] for k in left))
        same(w['client'],t.m.tau*(w['client']+w['earmarked']))
        require(min(w[k].min() for k in left)>=-u.T,'Nonnegative physical stocks')
    slope = log_slope(a,b)
    comp = np.column_stack([*(now[k]-prev(k) for k in left),q,-delivered,-loss])*slope[:,None]
    same(comp[:,:3].sum(1),np.log(a/b))
    np.testing.assert_allclose(comp[:,3:].sum(1),np.log(a/b),atol=1.e-9,rtol=1.e-9)
    table = np.column_stack([np.log(q/base),np.log(a/b),comp,
          (q-base)/base,(a-b)/base,(delivered+loss)/base-1.,np.log(a/b)-np.log(q/base)])
    same(table[:,0],branches[:,1]+branches[:,3])
    same(table[:,8]-table[:,9],table[:,10])
    same(table[:,:2].reshape(-1,8,2).mean(1),z[:,4:6])
    require(np.isfinite(table).all(),'All branches')
    return z,table.reshape(-1,8,12),stats


def probabilities(z,g,b,method):
    a,h = m.P['sensitivity'][0]
    energy = np.zeros((len(g),len(z)))
    if method in ('survey','both'):
        energy += ((g[:,None]-z[:,0])/a)**2
    if method=='both':
        energy += ((b[:,None]-z[:,2])/h)**2
    raw = np.exp(-.5*(energy-energy.min(1)[:,None]))
    w = raw/raw.sum(1)[:,None]
    same(w@z,m.infer(z,g,b,method,(a,h))[0])
    require(w.min()>0.,'No state selection')
    return w


def compare(cells,w,observed):
    """Date mixture. Integrate parents once, preserving every innovation per parent."""
    n = len(observed)
    require(w.shape==(n,len(cells)) and n>2 and cells.shape[1:]==(8,12),'All dates')
    same(w.sum(1),1.)
    r = w.mean(0)
    p = np.repeat(r/8.,8)
    z = cells.reshape(-1,12)
    mean = p@z
    centered = z-mean
    cov = (centered.T*p)@centered
    std = np.sqrt(np.diag(cov))
    actual = np.cov(observed.T,ddof=0)
    norm = std[0]*std[1]
    target = np.sqrt(actual[0,0]*actual[1,1])
    require(min(norm,target)>1.e-14,'Positive covariance scales')
    mu = cells.mean(1)
    dates = w@mu
    same(dates.mean(0),mean)
    between = ((dates-mean)[:,0]@(dates-mean))/n
    parent = (r*(mu-mean)[:,0])@(mu-mean)-between
    signs = mix.ORDER[1::2,:3]
    products = np.stack([np.prod(signs[:,k],axis=1) for k in mix.FACTORS],axis=1)
    effects = np.einsum('hsk,sr->hrk',cells,products)/8.
    same(mu[:,None,:]+np.einsum('hrk,sr->hsk',effects,products),cells)
    terms = np.einsum('h,hr,hrk->rk',r,effects[:,:,0],effects)
    parts = np.vstack([between,parent,terms])
    same(parts.sum(0),cov[0])
    same(parts[:,1],parts[:,2:5].sum(1))
    same(parts[:,1],parts[:,5:8].sum(1))
    same(2*effects[:,0],(cells[:,4:]-cells[:,:4]).mean(1))
    result = dict(actual=float(actual[0,1]/target),model=float(cov[0,1]/norm),
          scaled=float(cov[0,1]/target),sd_ratio=(std[:2]/np.sqrt(actual.diagonal())).tolist(),
          split=(parts[:,1]/norm).tolist(),custody=(cov[0,2:5]/norm).tolist(),
          balance=(cov[0,5:8]/norm).tolist(),demand=(r@(2*effects[:,0,:5])).tolist(),
          cover=float(std[11]/np.std(observed[:,1]-observed[:,0])),
          flow=[float(cov[8,i]/cov[8,8]) for i in (9,10)])
    same(sum(result['flow']),1.)
    return result

def sources():
    earlier = u.validate(read(u.OUT))
    new = x.validate(read(x.OUT))
    record = evidence.validate(read(evidence.OUT))
    mix.validate(read(mix.OUT))
    plan = []
    for tag in P['trees']:
        cases = earlier['cases'] if tag=='original' else [
            c for c in x.audit.validate(read(s.OUT))['cases']
            if c['ix']==dict(front=1,half=3)[tag] and c['passed']]
        for c in cases:
            for h,j in u.P['layers']:
                if c['depth']==h:
                    mode = c['mode']
                    want = None
                    if h==5:
                        want = record['models'][tag+'_'+mode]['statistics']
                    if tag!='original':
                        key = str(c['ix'])+'_'+u.table_key(mode,h,j)
                        a = next(r for r in new['cases'] if r['name']==key)
                        require(a['source']==c['artifact'] and (not want or want==a['stats']),'Matches')
                        want = a['stats']
                    plan.append((tag,mode,h,j,c['artifact'],want))
    return plan,new['omitted']


def recovered(study,version,archive,tag,mode,h):
    if tag=='original':
        ref = next(a for a in read(u.d.OUT)['cases'] if a['mode']==mode)
        t,y,v,r = u.saved(study,version,mode,h,ref)
    else:
        ix = dict(front=1,half=3)[tag]
        t = s.system(study,ix,mode,version)
        r,y,v = s.read_solution(t,s.folder(archive,ix,mode,h),h)
        require(s.d.accepted(x.audit.verify.tree(t,y,v),r['trace'][-1]['limit']),'Same timed decisions')
    return t,y,v,r['artifact']


def run(study,version,archive):
    plan,omitted = sources()
    g,b,masks,y = m.inputs(study,version)
    quote = m.QUOTES[0]
    cases,table = [],[]
    last = None
    for tag,mode,h,j,key,expected in plan:
        if last!=(tag,mode,h):
            if last:
                del t,a,v
            t,a,v,original = recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(original==key,'Fixed policy and history')
        z,cells,r = ledger(t,a,v,j)
        require(not expected or r==expected,'Computation on saved solution')
        name = f'{tag}_{mode}_{h}_{j}'
        results = {}
        for method in P['weights']:
            weights = probabilities(z,g,b[quote],method)
            results[method] = {}
            for label in P['windows']:
                mask = masks[label]
                measure = compare(cells,weights[mask],y[quote][mask,1:3])
                if method=='none':
                    same(measure['model'],r['output_stock'])
                    same(measure['split'][1],r['dates'])
                    same(sum(measure['split'][2:]),r['conditional'])
                    same(measure['demand'][:2],r['contrast'][1:])
                results[method][label] = measure
            per_date = weights@cells.mean(1)
            table.extend(dict(model=name,method=method,month=date,**{'f'+str(i):v0 for i,v0 in enumerate(row)})
                         for date,row in zip(m.DATES[1:],per_date,strict=True))
        print('Balanced',name,len(z),flush=True)
        cases.append(dict(name=name,source=key,parents=len(z),scores=results))
    return dict(sha256_lf=fingerprints(FILES),cases=cases,omitted=omitted),table


def validate(r):
    check_hashes(r,FILES)
    plan,omitted = sources()
    require(r['omitted']==omitted and len(r['cases'])==len(plan),'Keep rejected trees')
    for case,(tag,mode,h,j,key,stats) in zip(r['cases'],plan,strict=True):
        require(case['name']==f'{tag}_{mode}_{h}_{j}' and case['source']==key
                and case['parents']==8**j and list(case['scores'])==P['weights'],'Complete plan')
        for method,series in case['scores'].items():
            require(list(series)==P['windows'],'All calendars')
            for label,d in series.items():
                require(len(d['split'])==9 and len(d['custody'])==len(d['balance'])==3 and
                        max(abs(d['model']),abs(d['actual']))<=1+1.e-12 and
                        min(*d['sd_ratio'],d['cover'])>0.,'Nondegenerate moments')
                for group in ('split','custody','balance'):
                    same(sum(d[group]),d['model'])
                same(sum(d['flow']),1.)
                same(d['model']*np.prod(d['sd_ratio']),d['scaled'])
                same(sum(d['demand'][2:]),d['demand'][1])
                same(d['actual'],r['cases'][0]['scores']['none'][label]['actual'])
                if method=='none' and stats:
                    same(d['model'],stats['output_stock'])
                    same(d['split'][1],stats['dates'])
                    same(d['demand'][:2],stats['contrast'][1:])
    return r


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--version',choices=['A','B'],required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--public',action='store_true')
    a = cli.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT),
            'Private observations')
    cert,table = run(a.study,a.version,a.archive)
    validate(cert)
    finish(private_directory(a.dest),cert,{'conditions.csv':table})
    if a.public:
        write_json(OUT,cert)
