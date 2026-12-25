"""#452. Condition on bulletin-eve price information without linear extrapolation."""
import argparse
from pathlib import Path

import numpy as np

from . import live_pricing_bridge as b
from .record import ROOT, VERIFY, require, read, check_hashes, fingerprints, finish, private_directory, write_json, months

DOC = ROOT/'references/lc_evidence_live_dated_children_20261225.json'
OUT = VERIFY/DOC.name
P = read(DOC)
FILES = [*b.FILES,b.OUT,DOC,Path(__file__).resolve()]
same,sc,quote = b.same,b.sc,b.quote


def daily(inputs,field):
    days,bars = inputs[2:]
    changes,used = [],[]
    for month in months(*P['months']):
        dates = [d for d in days if d[:7]==month]
        code = quote.curve.src.name(month,1)
        observed = [quote.bar(code,d,bars[code].get(d),field) for d in dates]
        size = len(changes)
        for first,last in zip(observed,observed[1:]):
            v,valid,_ = quote.update(first,last)
            if valid:
                changes.append(v)
        used.append([len(dates)-1,len(changes)-size])
    require(sum(x[1] for x in used)>0 and max(P['months'])<'2024-05','Pre-sample daily information only')
    sigma = float(np.sqrt(np.mean(np.square(changes))))
    require(sigma>0.,'Nonzero price scale')
    return dict(used=used,rms=sigma)


def load(study,version):
    dates,masks,data = sc.evidence.observations(study,version)
    source = quote.inputs(study,version)
    quotes,cal = {},{}
    for field in quote.QUOTES:
        cal[field] = daily(source,field)
        tape = quote.extract(source,field)[0]
        n = np.asarray([tape[date]['remaining'] for date in dates])
        require(n.min()>0 and max(n)<=20,'Remainder calendar')
        keep,signals = b.shift_inputs(study,version,dates,field)
        quotes[field] = keep,signals,np.sqrt(n)*cal[field]['rms']
    return dates,masks,data,quotes,cal


def likelihood(x,signal,sigma,mode):
    require(sigma>0. and mode in P['methods'][1:],'Conditional law')
    if mode=='prior':
        return np.ones_like(x)
    if mode=='sign':
        return (np.sign(x)==np.sign(signal)).astype(float) if signal else np.ones_like(x)
    logp = -.5*((x-signal)/sigma)**2
    subtract = logp.max(1,keepdims=True) if mode=='parent_fixed' else logp.max()
    q = np.exp(logp-subtract)
    require(q.min()>0.,'No underflow probability truncation')
    if mode=='parent_fixed':
        q /= q.mean(1,keepdims=True)
    return q


def conditional(a,w,signal,sigma,mode):
    require(len(w)==len(a) and a.shape[1:]==(8,4) and w.min()>0.,'Valid tree')
    same(w.sum(),1.)
    x = a[:,:,0]
    like = likelihood(x,signal,sigma,mode)
    weight = w[:,None]*like
    total = weight.sum()
    require(total>0.,'Unsupported sign, stop and report')
    weight /= total
    if mode in ('parent_fixed','prior'):
        same(weight.sum(1),w)
    also = (like[...,None]*a).sum(1)
    result = np.einsum('hk,hkj->j',weight,a)
    same(result,w@also/(w@like.sum(1)))
    same(weight.sum(),1.)
    q = a.reshape(-1,4)
    require(np.all(result<=q.max(0)+1.e-11) and np.all(result>=q.min(0)-1.e-11),
            'Projection inside joint support')
    return result,float(1./np.square(weight).sum())


def layer(t,a,v,j):
    z,branch,meta = sc.x.measure(t,a,v,j)
    now,future = [t.allocation(a[k],v[k]) for k in (j,j+1)]
    stock = np.log(future['physical']/np.repeat(now['physical'],8))
    basis = np.log(future['forward']/future['spot'])
    raw = np.column_stack([branch[:,2:],stock,basis]).reshape(len(z),8,4)
    same(raw.mean(1),np.column_stack([z[:,3]-z[:,2],z[:,4]-z[:,0],z[:,5:7]]))
    return z,raw


def scores(y,point,pred,ix,leg,reference):
    anchor = np.column_stack([y[:,1],np.zeros((len(y),2))])
    plain = {'plain':anchor}
    for k in P['methods'][1:]:
        plain[k] = anchor+pred[k][:,1:]
    r = b.assess({**plain,'quantity':np.column_stack([plain['kernel'][:,0],anchor[:,1:]]),
             'stock':np.column_stack([anchor[:,0],plain['kernel'][:,1],anchor[:,2]]),
             'basis':np.column_stack([anchor[:,:2],plain['kernel'][:,2]]),'all':plain['kernel']},
             y[:,2:6],y[:,6]-point,ix)
    d = r['metrics']
    require(abs(d['plain']['joint4']-reference[leg+'_joint'])<1.e-6,'Identical updated comparator')
    return {k:dict(relative=[round(i,4) for i in d[k]['relative']],joint3=round(d[k]['joint3'],5),
              joint4=round(d[k]['joint4'],5),wins=d[k]['wins'],linked=d[k]['linked'][:2])
            for k in P['methods']}


def evaluate(tag,z,raw,source,reference,table):
    dates,masks,data,quotes,_ = source
    panels = {}
    # A common unconditional scale, independent of dates, signals and source.
    small = float(np.sqrt(raw[:,:,0].var(1).mean()))
    for label in P['quotes']:
        spot,field = label.split('_')
        keep,delta,width = quotes[field]
        y = data[label]
        weights = sc.probabilities(z,y[:,1],y[:,0],'both')
        calendar = np.array([sc.m.DATES.index(t) for t in dates])
        windows = {k:(masks[k]&keep) for k in P['windows']}
        local = {}
        for column,leg in enumerate(b.LEGS[:2]):
            signals = delta[:,column]
            fits = {k:np.full((len(y),4),np.nan) for k in P['methods'][1:]}
            ess = np.full((len(y),len(fits)),np.nan)
            seen = []
            for i in np.flatnonzero(keep):
                w,signal = weights[i],signals[i]
                # Conditional parent means are integrated separately from current uncertainty.
                for r,key in enumerate(fits):
                    sigma = small if key=='model_noise' else width[i]
                    out,size = conditional(raw,w,signal,sigma,key)
                    fits[key][i] = out
                    ess[i,r] = size
                    table.append(dict(name=tag,quote=label,leg=leg,method=key,month=dates[i],
                        sigma=sigma,shift=signal,ess=size,x=out[0],quantity=out[1],stock=out[2],basis=out[3]))
                same(fits['prior'][i],w@raw.mean(1))
                x = raw[:,:,0]
                seen.append(max(0.,x.min()-signal,signal-x.max()))
            windows_out = {}
            for key,mask in windows.items():
                windows_out[key] = scores(y[mask],signals[mask],{k:v[mask] for k,v in fits.items()},
                                       calendar[mask],leg,reference['cases'][field][spot][key])
            local[leg] = dict(n=len(seen),outside=int(np.sum(np.array(seen)>1.e-7)),
                  rms_gap=round(float(np.sqrt(np.mean(np.square(seen)))),4),
                  ess_fraction=np.round(ess[keep].mean(0)/(len(z)*8),4).tolist(),windows=windows_out)
        panels[label] = local
    return panels

def run(study,version,archive):
    source = load(study,version)
    original = b.validate(read(b.OUT))
    ref = quote.validate(read(quote.OUT))
    plan,_ = sc.sources()
    cases,ledger = [],[]
    last = None
    for k,(tag,mode,h,j,key,_) in zip(original['cases'],plan,strict=True):
        if last!=(tag,mode,h):
            if last:
                del t,a,v
            t,a,v,frozen = sc.recovered(study,version,archive,tag,mode,h)
            last = (tag,mode,h)
        require(frozen==key==k['source'],'Same tree and parent support')
        z,raw = layer(t,a,v,j)
        panels = evaluate(k['name'],z,raw,source,ref,ledger)
        cases.append(dict(name=k['name'],source=key,panels=panels))
        print('Conditioned',k['name'],len(ledger),flush=True)
    return dict(sha256_lf=fingerprints(FILES),calendar=source[-1],cases=cases,omitted=original['omitted']),ledger


def validate(report):
    check_hashes(report,FILES)
    original = b.validate(read(b.OUT))
    ref = quote.validate(read(quote.OUT))
    require(original['omitted']==report['omitted'] and list(report['calendar'])==quote.QUOTES,
            'No additional exclusions')
    for k,c in report['calendar'].items():
        require(len(c['used'])==4 and all(0<=a<=t for t,a in c['used']) and c['rms']>0.,
                'Earlier calibration')
    for old,new in zip(original['cases'],report['cases'],strict=True):
        require(old['name']==new['name'] and old['source']==new['source'] and
                list(new['panels'])==P['quotes'],'Frozen tree list')
        for name,calculations in new['panels'].items():
            spot,field = name.split('_')
            require(list(calculations)==b.LEGS[:2],'Only prior quotes')
            for leg,d in calculations.items():
                require(0<=d['outside']<=d['n']==ref['cases'][field][spot]['early']['n']
                   and d['rms_gap']>=0. and list(d['windows'])==P['windows']
                   and len(d['ess_fraction'])==5 and all(0<=r<=1 for r in d['ess_fraction']),
                   'Complete support')
                for group,table in d['windows'].items():
                    n = ref['cases'][field][spot][group]['n']
                    before = old['panels'][name]['fits'][leg][group]['metrics']
                    require(list(table)==P['methods'],'All comparisons')
                    for method,k in [('plain','plain'),('prior','static')]:
                        require(abs(table[method]['joint4']-before[k]['joint4'])<=1.1e-5,
                                'Same information as linear diagnostic')
                    for m,row in table.items():
                        a,c = row['linked']
                        require(0<=a<=c and n<c<=2*n and 0<=row['wins']<=n and
                              abs(np.linalg.norm(row['relative'])/np.sqrt(3.)-row['joint3'])<6.e-5,
                              'Calendar and scale')
                        q = ref['cases'][field][spot][group][leg+'_p']
                        require(abs(np.linalg.norm([q,*row['relative']])/2.-row['joint4'])<6.e-5,
                                'Same pre-release spot anchor')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--version',choices=['A','B'],required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--public',action='store_true')
    a = p.parse_args()
    require(not a.dest.resolve().is_relative_to(ROOT) and not a.archive.resolve().is_relative_to(ROOT),
            'Private histories')
    r,table = run(a.study,a.version,a.archive)
    validate(r)
    finish(private_directory(a.dest),r,{'response.csv':table})
    if a.public:
        write_json(OUT,r)
