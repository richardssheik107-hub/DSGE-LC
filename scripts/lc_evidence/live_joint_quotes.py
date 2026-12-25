"""#464. Add the observable delivery spread at the same bulletin cut-off."""
import argparse
from pathlib import Path

import numpy as np

from . import live_basis_expectations as e, live_survey_bounds as sb
from .record import (ROOT, VERIFY, read, months, require, fingerprints, check_hashes,
                     finish, private_directory, write_json)

DOC = ROOT/'references/lc_evidence_live_joint_quotes_20261225.json'
P = read(DOC)
OUT = VERIFY/DOC.name
FILES = list(dict.fromkeys([*e.FILES,e.OUT,*sb.FILES,sb.OUT,DOC,Path(__file__).resolve()]))
c = e.c
q = c.quote
NEW = P['methods'][2:]
equal = e.equal


def moment(inputs,field):
    days,bars = inputs[2:]
    window,used = [],[]
    for month in months(*c.P['months']):
        dates = [t for t in days if t[:7]==month]
        codes = [q.curve.src.name(month,i) for i in (1,2)]
        tape = [[q.bar(k,t,bars[k].get(t),field) for k in codes] for t in dates]
        before = len(window)
        for a,b in zip(tape,tape[1:]):
            zz,sk = [q.update(x,y) for x,y in zip(a,b,strict=True)]
            if zz[1] and sk[1]:
                window.append([zz[0],sk[0]-zz[0]])
        used.append([len(dates)-1,len(window)-before])
    w = np.array(window)
    require(len(w)>=2 and max(c.P['months'])<'2024-05','Earlier quotes')
    h = w.T@w/len(w)
    require(np.linalg.eigvalsh(h).min()>0.,'Two nondegenerate quote signals')
    return h,used


def conditioned(raw,w,signal,h,method):
    """Observe (front change, spread). Check joint law against both outright prices."""
    px = raw[:,:,[0,3]].reshape(-1,2)
    m = h if method=='joint' else np.diag(np.diag(h))
    residual = px-signal
    dist = ((residual@np.linalg.inv(m))*residual).sum(1)
    # The second observed contract, also expressed relative to the first old price.
    A = np.array([[1.,0.],[1.,1.]])
    whitened = np.linalg.solve(np.linalg.cholesky(A@m@A.T),A@residual.T)
    require(np.allclose((whitened**2).sum(0),dist,rtol=1.e-9,atol=1.e-10)
            and dist.min()>=0.,'Quotations in both bases')
    logw = np.repeat(np.log(w),8)-.5*dist
    require(np.isfinite(logw).all(),'Every branch has a finite log weight')
    posterior = np.exp(logw-logw.max())
    posterior /= posterior.sum()
    equal(posterior.sum(),1.)
    response = posterior@raw.reshape(-1,4)
    return response,1./(posterior@posterior),float(dist.min()),int((posterior==0.).sum())


def markets(study,version,source):
    raw = q.inputs(study,version)
    dates,_,_,quotes,_ = source
    output,prior = {},{}
    for field,(keep,shift,width) in quotes.items():
        h,used = moment(raw,field)
        tape = q.extract(raw,field)[0]
        signals = np.full_like(shift,np.nan)
        scale = np.zeros(len(dates))
        for i in np.flatnonzero(keep):
            r = tape[dates[i]]
            require(r['d0']<=r['b']<r['forecast'][:10]<r['d'],'No contemporaneous D prices')
            s = e.b.curve.before(r)
            require(s['ok'],'Both deliveries')
            scale[i] = r['remaining']
            signals[i] = [shift[i,0],s['spread_b']]
            equal(signals[i].sum(),np.log(r['next_b']['price']/r['same_d0']['price']))
        output[field] = (signals,scale,h)
        prior[field] = dict(used=used,n=sum(a[1] for a in used),
                daily_rms=np.round(np.sqrt(np.diag(h)),6).tolist(),
                cosine=round(float(h[0,1]/np.sqrt(h[0,0]*h[1,1])),5))
    return output,prior


def compare(y,signal,pred,indices):
    simple = np.column_stack([y[:,1],np.zeros((len(y),2))])
    current = dict(plain=simple,spread=simple+np.column_stack([np.zeros((len(y),2)),signal[:,1]]))
    for key,k in pred.items():
        current[key] = simple+k[:,1:]
    updates = current['joint']-simple
    current['all'] = current['joint']
    for i,k in enumerate(['quantity','stock','basis']):
        current[k] = simple+np.eye(3)[i]*updates
    result = c.b.assess(current,y[:,2:6],y[:,6]-signal[:,0],indices)
    return {k:result['metrics'][k] for k in P['methods']}


def calculate(record,z,raw,source,market,table,stats):
    name = record['name']
    dates,masks,data,quotes,_ = source
    indices = np.array([c.sc.m.DATES.index(t) for t in dates])
    result = {}
    for quote in P['quotes']:
        field = quote.split('_')[1]
        ok,_,width = quotes[field]
        signals,scale,h = market[field]
        y = data[quote]
        parents = c.sc.probabilities(z,y[:,1],y[:,0],'both')
        pred = {key:np.full((len(dates),4),np.nan) for key in NEW}
        for i in np.flatnonzero(ok):
            for method in NEW:
                if method=='kernel':
                    out,size = c.conditional(raw,parents[i],signals[i,0],width[i],method)
                    d = float(np.min(((raw[:,:,0]-signals[i,0])/width[i])**2))
                    lost = 0
                else:
                    out,size,d,lost = conditioned(raw,parents[i],signals[i],scale[i]*h,method)
                pred[method][i] = out
                table.append(dict(name=name,quote=quote,leg='same',method=method,month=dates[i],
                    x=out[0],quantity=out[1],stock=out[2],basis=out[3],shift=signals[i,0],
                    spread=signals[i,1],ess=size,fraction=size/(len(z)*8),
                    nearest_squared=d,underflow=lost))
        result[quote] = {}
        for key in P['windows']:
            ix = ok&masks[key]
            out = compare(y[ix],signals[ix],{k:a[ix] for k,a in pred.items()},indices[ix])
            previous = record['panels'][quote]['same']['windows'][key]
            for k in ['kernel','plain']:
                require(abs(out[k]['joint4']-previous[k]['joint4'])<5.1e-6 and
                        out[k]['linked'][:2]==previous[k]['linked'],'Unchanged one-price benchmark')
            result[quote][key] = out
            for method,v in out.items():
                stats.append(dict(name=name,quote=quote,window=key,method=method,n=int(ix.sum()),
                      quantity=v['relative'][0],stock=v['relative'][1],basis=v['relative'][2],
                      joint=v['joint4'],wins=v['wins'],stable=v['linked'][0],deletions=v['linked'][1]))
    return result

def summary(group,main):
    a = {m:np.array([[*d[m]['relative'],d[m]['joint4']] for d in group]) for m in P['methods']}
    out = {}
    for m,v in a.items():
        s = {k:(v<a[k]-1.e-10).sum(0).tolist() for k in ('plain','kernel','spread')}
        s['stable'] = sum(int(d[m]['linked'][0]==d[m]['linked'][1]) for d in group)
        if main:
            s['range'] = np.round([v.min(0),v.max(0)],4).tolist()
        out[m] = s
    return out


def run(study,version,archive):
    ref = c.validate(read(c.OUT))
    e.validate(read(e.OUT))
    sb.validate(read(sb.OUT))
    source = c.load(study,version)
    market,scales = markets(study,version,source)
    plans,_ = c.sc.sources()
    values,table,stats = [],[],[]
    last = None
    for record,(tag,mode,h,j,key,_) in zip(ref['cases'],plans,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,x,v
            t,x,v,frozen = c.sc.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(record['source']==key==frozen,'All frozen solutions')
        z,raw = c.layer(t,x,v,j)
        values.append(calculate(record,z,raw,source,market,table,stats))
        print(record['name'],len(table),flush=True)
    cases = {}
    for quote in P['quotes']:
        coverage = {}
        for key in NEW:
            block = [a for a in table if a['quote']==quote and a['method']==key]
            sizes = np.array([r['fraction'] for r in block])
            coverage[key] = dict(n=len(block),outside=sum(int(a['nearest_squared']>9.) for a in block),
                            small=int((sizes<.01).sum()),median=round(float(np.median(sizes)),4),
                            underflow=sum(r['underflow'] for r in block))
        cases[quote] = dict(coverage=coverage,windows={k:summary([r[quote][k] for r in values],
                     (quote,k)==('spot_close','early')) for k in P['windows']})
    return dict(sha256_lf=fingerprints(FILES),scales=scales,cases=cases,
                total=[len(table),len(stats)]),{'response.csv':table,'scores.csv':stats}


def validate(report):
    check_hashes(report,FILES)
    ref = c.validate(read(c.OUT))
    require(list(report['cases'])==P['quotes'] and report['total']==[3528,1120]
            and list(report['scales'])==list(q.QUOTES),'Observed panels')
    for v in report['scales'].values():
        require(v['n']==sum(x[1] for x in v['used']) and all(0<=k<=n for n,k in v['used'])
                and len(v['used'])==4 and min(v['daily_rms'])>0. and abs(v['cosine'])<1.,
                'Fixed scales')
    for quote,table in report['cases'].items():
        n = ref['cases'][0]['panels'][quote]['same']['n']*14
        require(list(table['coverage'])==NEW and list(table['windows'])==P['windows'],'Methods')
        for v in table['coverage'].values():
            require(n==v['n'] and 0<=v['small']<=n and 0<=v['outside']<=n and
                    0.<=v['median']<=1. and v['underflow']>=0,'Preserve support warnings')
        for key,methods in table['windows'].items():
            require(list(methods)==P['methods'],'All competitors')
            main = quote=='spot_close' and key=='early'
            for method,v in methods.items():
                require(set(v)=={'plain','spread','kernel','stable'}|({'range'} if main else set()) and
                        0<=v['stable']<=14 and all(len(v[k])==4 and 0<=min(v[k])<=max(v[k])<=14
                        for k in ('plain','spread','kernel')),'Comparable counts')
                if method in ('plain','spread','kernel'):
                    require(v[method]==[0,0,0,0],'Strict gains')
                if main:
                    lo,hi = np.asarray(v['range'])
                    require(lo.shape==hi.shape==(4,) and (hi>=lo).all() and lo.min()>=0.,'Main ranges')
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
