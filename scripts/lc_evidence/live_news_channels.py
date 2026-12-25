"""#461. Attribute the price update on each still-dynamic continuation."""
import argparse
from pathlib import Path

import numpy as np

from . import live_basis_expectations as e, live_survey_bounds as sb
from .record import (ROOT, VERIFY, read, rows, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_news_channels_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*e.FILES,e.OUT,*sb.FILES,sb.OUT,DOC,Path(__file__).resolve()]))
c = e.c
equal = e.equal
FIELDS = ['spot','continuation','growth','premium','basis','jensen','future','excess',
          'quantity','stock','free','earmarked','client','cover']
TERMS = ['prior','kernel','update','parent','demand','cost','capital','interactions','parent_fixed']
SCOPE = ['paired','full','future','extension']


def check(a):
    x,k,g,r,b,j,m,z,y,u,f,h,l,cover = np.moveaxis(a,-1,0)
    equal(g,k-x)
    equal(b,g-r)
    equal(m,g-j)
    equal(z,m-b)
    equal(u,f+h+l)
    equal(cover,u-y)


def projections(a,signal,center):
    s = signal-signal.mean() if center else signal
    require(s@s>0.,'Nonconstant prices')
    return np.tensordot(s,a,axes=(0,0))/(s@s)


def expansion(array,weights,posterior):
    """Sum over each child. Changes of parent mass are valued at old child means."""
    equal(weights.sum(),1.)
    equal(posterior.sum(),1.)
    base = array.mean(1)
    mass = posterior.sum(1)
    p = weights@base
    k = np.einsum('hi,hij->j',posterior,array)
    shift = (mass-weights)@base
    signs = c.sc.mix.ORDER[1::2,:3]
    w = np.stack([np.prod(signs[:,k],axis=1) for k in c.sc.mix.FACTORS],axis=1)
    equal(w.T@w,8.*np.eye(7))
    coeff = np.einsum('hsi,sj->hji',array,w)/8.
    news = np.einsum('hj,hji->ji',posterior@w,coeff)
    equal(shift+news.sum(0),k-p)
    fixed = np.einsum('hs,hsi->i',weights[:,None]*posterior/mass[:,None],array)
    return np.vstack([p,k,k-p,shift,news[:3],news[3:].sum(0),fixed])


def primitives(z,parts,raw,stock):
    """Log growth expectations are distinct from log expected levels."""
    x,y,u,b = np.moveaxis(raw,-1,0)
    basis,mean,jensen,r,g = np.moveaxis(parts,-1,0)
    equal(b,basis)
    equal(u,stock[:,:,1])
    amount = y+z[:,0,None]
    equal(amount,stock[:,:,0])
    fields = np.stack([x,g+x,g,r,b,jensen,mean,mean-b,amount,u,
                     stock[:,:,2],stock[:,:,3],stock[:,:,4],u-amount],axis=-1)
    check(fields)
    return fields


def inputs(study,version,ref):
    local = study/'实据校核_20261225'
    dates,masks,y,quotes,_ = c.load(study,version)
    keep,delta,width = quotes['close']
    require(keep.all() and len(dates)==22 and dates[:12].tolist()==sb.m.s.T[:12]
          and dates[-1]=='2026-06' and ref['missing_future']==[dates[-1]],'Shared samples')
    windows = dict(paired=dates<='2025-08',full=keep,future=dates<dates[-1],extension=masks['extension'])
    require([int(a.sum()) for a in windows.values()]==[12,22,21,9],'Masks')
    forecast = read(c.OUT)
    values = {}
    for r in rows(local/('消息更新'+version)/'response.csv',forecast['local_sha256']['response.csv']):
        if (r['quote'],r['leg'])==('spot_close','same'):
            values[r['name'],r['month'],r['method']] = [float(r[k]) for k in ['x','quantity','stock','basis']]
    bridge = {}
    for r in rows(local/('价格预期'+version)/'details.csv',ref['local_sha256']['details.csv']):
        if r['quote']=='spot_close':
            bridge[r['name'],r['month'],r['method']] = [float(r[k]) for k in e.FIELDS]
    return dates,windows,y['spot_close'],delta[:,0],width,values,bridge


def inspect(name,z,array,sample,ledger,slopes):
    dates,windows,y,signal,width,values,bridge = sample
    w = c.sc.probabilities(z,y[:,1],y[:,0],'both')
    level = []
    for i,t in enumerate(dates):
        likely = c.likelihood(array[:,:,0],signal[i],width[i],'kernel')
        q = w[i,:,None]*likely
        revision = expansion(array,w[i],q/q.sum())
        # Replace the endogenous plan by the announcement only in forecast levels.
        correction = y[i,1]-z[:,0]
        mass = [w[i],q.sum(1)/q.sum()]
        add = np.zeros(len(TERMS))
        add[0],add[1] = [m@correction for m in mass]
        add[2] = add[3] = add[1]-add[0]
        add[-1] = add[0]
        revision[:,8] += add
        revision[:,13] -= add
        check(revision)
        equal(revision[2],revision[3:8].sum(0))
        for method,j in [('prior',0),('kernel',1),('parent_fixed',8)]:
            old = values[name,t,method]
            equal(revision[j,[0,8,9,4]],[old[0],y[i,1]+old[1],old[2],old[3]])
            if method!='parent_fixed':
                equal(revision[j,[4,6,5,3,2]],bridge[name,t,method])
        for term,row in zip(TERMS,revision,strict=True):
            ledger.append(dict(name=name,month=t,term=term,signal=signal[i],**dict(zip(FIELDS,row,strict=True))))
        level.append(revision)
    out = {}
    for k,take in windows.items():
        for kind,center in [('origin',False),('centered',True)]:
            value = projections(np.asarray(level)[take],signal[take],center)
            check(value)
            equal(value[2],value[1]-value[0])
            equal(value[2],value[3:8].sum(0))
            for term,row in zip(TERMS,value,strict=True):
                slopes.append(dict(name=name,window=k,kind=kind,term=term,**dict(zip(FIELDS,row,strict=True))))
            out[k+'_'+kind] = value
    return out

def run(study,version,archive):
    ref = e.validate(read(e.OUT))
    sb.validate(read(sb.OUT))
    observations = inputs(study,version,ref)
    chosen,_ = c.sc.sources()
    slopes,detail,stats,results = [],[],[],[]
    for record,(tag,mode,h,j,key,_) in zip(ref['cases'],chosen,strict=True):
        if record['terminal']:
            continue
        t,x,v,frozen = c.sc.recovered(study,version,archive,tag,mode,h)
        require((h,j)==(6,3) and record['key']==frozen==key,'Dynamic continuation')
        z,raw = c.layer(t,x,v,j)
        check_z,stock,_ = c.sc.ledger(t,x,v,j)
        equal(check_z,z)
        parts,certificate = e.second(t,x,v,j,mode=='near')
        require(dict(name=record['name'],key=key,**certificate)==record,'Same valuations')
        results.append(inspect(record['name'],z,primitives(z,parts,raw,stock),observations,detail,slopes))
        stats.append(record['name'])
        print(record['name'],len(detail),flush=True)
        del t,x,v
    summary = {}
    for key in results[0]:
        if key.startswith('future_'):
            continue
        series = np.stack([a[key] for a in results])
        summary[key] = dict(lo=np.round(series.min(0),4).tolist(),hi=np.round(series.max(0),4).tolist())
    return dict(sha256_lf=fingerprints(FILES),names=stats,terms=TERMS,fields=FIELDS,
                sizes=[12,22,21,9],slopes=summary),{'revisions.csv':detail,'slopes.csv':slopes}


def validate(report):
    check_hashes(report,FILES)
    ref = e.validate(read(e.OUT))
    sb.validate(read(sb.OUT))
    require(report['names']==[x['name'] for x in ref['cases'] if not x['terminal']] and
            report['terms']==TERMS and report['fields']==FIELDS and report['sizes']==[12,22,21,9],
            'Forecasts and observations')
    names = [k+'_'+kind for k in SCOPE if k!='future' for kind in ['origin','centered']]
    require(list(report['slopes'])==names,'Non-overlapping publication rule for future window')
    for row in report['slopes'].values():
        lo,hi = (np.asarray(row[k]) for k in ('lo','hi'))
        require(lo.shape==hi.shape==(len(TERMS),len(FIELDS)) and np.all(np.isfinite([lo,hi]))
                and (hi>=lo).all(),'Rounded ranges')
        def interval(l,h,a,b):
            require(np.all(a>=l-.0004) and np.all(b<=h+.0004),'Range identity')
        interval(lo[1]-hi[0],hi[1]-lo[0],lo[2],hi[2])
        interval(lo[3:8].sum(0),hi[3:8].sum(0),lo[2],hi[2])
        for k,a,b in [(2,1,0),(4,2,3),(6,2,5),(7,6,4),(13,9,8)]:
            interval(lo[:,a]-hi[:,b],hi[:,a]-lo[:,b],lo[:,k],hi[:,k])
        interval(lo[:,10:13].sum(1),hi[:,10:13].sum(1),lo[:,9],hi[:,9])
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    parser.add_argument('--public',action='store_true')
    args = parser.parse_args()
    require(all(not f.resolve().is_relative_to(ROOT) for f in [args.dest,args.archive]),'Private tables')
    result,tables = run(args.study,args.version,args.archive)
    validate(result)
    finish(private_directory(args.dest),result,tables)
    if args.public:
        write_json(OUT,result)
