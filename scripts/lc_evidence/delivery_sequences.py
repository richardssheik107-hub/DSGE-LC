"""#514. Joint sign support on unrestarted conditional subtrees. Private only."""
import argparse
from pathlib import Path

import numpy as np

from . import delivery_capacity_joint as join
from .record import (ROOT, check_hashes, finish, fingerprints, months, private_directory,
                     read, require)

cv,r,news = join.cv,join.r,join.news
market = news.market
DAYS = market.WINDOWS['all']
DEAD = 1.e-10
REG = ROOT/'references/lc_evidence_delivery_sequences_20261226.json'
GROUPS = dict(spot=(0,),output=(1,),stock=(2,),premium=(3,),pq=(0,1),qi=(1,2),
              pqi=(0,1,2),all=(0,1,2,3))
FILES = [*join.FILES,*cv.FILES,cv.a.OUT,REG,Path(__file__).resolve()]


def cohorts():
    result = {}
    for steps in (1,2,3):
        blocks = []
        for i in range(len(DAYS)-steps+1):
            block = DAYS[i:i+steps]
            if block==months(block[0],block[-1]) and (block[0]==news.DELAYED)+steps<4:
                blocks.append(block)
        result[steps] = blocks
    return result


def branches(t,x,v,d,ledger,steps):
    """Path index extends by one base-eight digit per successor."""
    layer = int(d==news.DELAYED)
    require(layer+steps<4,'Exclude terminal decisions')
    original = news.inspect(ledger,d,True).raw.reshape(-1,4)
    values = []
    for k in range(layer,layer+steps+1):
        n = 8**(k+1)
        require(x[k].shape==(n,27) and v[k].shape==(n,32),'Canonical compressed tree')
        z = t.allocation(x[k],v[k])
        y = np.column_stack([z[key] for key in ('spot','q','physical','forward')])
        require(np.isfinite(y).all() and np.all(y>0.),'Log domain')
        cv.rr.close(y[:,2],z['inv']+z['client']+z['earmarked'])
        if k>layer:
            parent = np.repeat(values[-1][:,2],8)
            cv.rr.close(y[:,2],parent*t.m.p.inventory_survival+y[:,1]-z['physical_delivery'])
        if k<layer+steps:
            nxt = t.move(x[k],z).reshape(-1,t.ns)
            cv.rr.close(nxt,x[k+1],1.e-11)
        values.append(y)
    result = []
    for u,w in zip(values[:-1],values[1:],strict=True):
        delta = np.log(w[:,:3]/np.repeat(u[:,:3],8,axis=0))
        result.append(np.column_stack((delta,np.log(w[:,3]/w[:,0]))))
    cv.rr.close(result[0],original,1.e-11)
    return result


def signs(y):
    y = np.asarray(y)
    require(np.isfinite(y).all(),'No missing signs')
    return (y>DEAD).astype(int)-(y<-DEAD).astype(int)


def evaluate(values,expected,reset=None):
    require(len(values) in (1,2,3) and np.shape(expected)==(len(values),4),'Full calendar')
    n = len(values[0])
    require(n in (64,512) and all(z.shape==(n*8**i,4) for i,z in enumerate(values)),
            'All successors, same tree')
    require(reset is None or (len(reset)==len(values) and all(w.shape in ((64,4),(512,4)) for w in reset)
                              and np.array_equal(reset[0],values[0])),'Unaltered reset comparator')
    expected = signs(expected)
    result = {}
    hits = [signs(obs)==e for obs,e in zip(values,expected,strict=True)]
    restarted = [signs(z)==e for z,e in zip(reset,expected,strict=True)] if reset is not None else None
    for name,axes in GROUPS.items():
        matched = [ok[:,axes].all(1) for ok in hits]
        use = matched[0]
        for j in range(1,len(hits)):
            use = np.repeat(use,8)&matched[j]
        past = all(z.any() for z in matched)
        fresh = None if reset is None else all(z[:,axes].all(1).any() for z in restarted)
        require(not use.any() or past,'Selected path matches every marginal')
        result[name] = dict(matches=int(use.sum()),total=int(len(use)),mass=float(use.mean()),
                            full=bool(use.any()),marginal=bool(past),reset=fresh)
    return result


def tally(paths):
    z = {}
    for k in GROUPS:
        data = [u[k] for u in paths]
        jointly = [v for v in data if v['reset'] is not None]
        z[k] = dict(n=len(data),any_path=sum(v['full'] for v in data),
                    distinct_choices=sum(v['marginal'] for v in data),
                    lost_chaining=sum(v['marginal'] and not v['full'] for v in data),
                    mean_mass=float(np.mean([v['mass'] for v in data])) if data else None,
                    paired=len(jointly),both=sum(v['reset'] and v['full'] for v in jointly),
                    reset_only=sum(v['reset'] and not v['full'] for v in jointly),
                    full_only=sum(not v['reset'] and v['full'] for v in jointly))
    return z


def results(series,observed):
    output = {}
    for h,blocks in cohorts().items():
        available = [d for d in blocks if d[0] in series]
        record = dict(eligible=len(blocks),missing=[q for q in blocks if q not in available])
        for output_key in ('primary','steel'):
            values = []
            for block in available:
                expected = [[observed[d][k] for k in ('spot',output_key,'stock','basis')] for d in block]
                reset = [series[d][0] for d in block] if set(block)<=set(series) else None
                values.append(evaluate(series[block[0]][:h],expected,reset))
            record[output_key] = dict(summary=tally(values),individual=dict(zip(
                (k[0] for k in available),values,strict=True)))
        output[str(h)] = record
    return output


def inputs(family):
    return [*FILES]+([cv.c.OUT] if family==495 else [])


def run(study,base,version,dest,family,archive=None):
    require(not dest.resolve().is_relative_to(ROOT) and family in (489,495) and
            (archive is None)==(family==489) and read(REG)['id']==514,'Separate private series')
    paths = inputs(family)
    before = fingerprints(paths)
    report = r.validate() if family==489 else cv.validate()
    market_data = market.panel(study,version)
    groups = {}
    maximum = {d:max(h for h,blocks in cohorts().items() if any(z[0]==d for z in blocks)) for d in DAYS}
    for ix,mode in r.keys():
        t,info,src,indices,stamp = cv.sol.inputs(study,base,version,ix,mode)
        if family==489:
            good,bad = r.observations(base,version,ix,mode,report)
            case = None
        else:
            good,bad = cv.observations(base,version,ix,mode)
            case, = [z for z in report['cases'] if (z['ix'],z['mode'])==(ix,mode)]
        recorded,failed = {},{}
        for month,item in info.items():
            use = [d for d in item['dates'] if d in DAYS]
            if not use:
                continue
            x,v,why = join.identify(t,month,item,case,family,archive,src,indices,stamp)
            for d in use:
                require((d in good)==(x is not None) and (d in bad)==(x is None),'Signed eligibility')
                if x is None:
                    failed[d] = why
                else:
                    recorded[d] = branches(t,x,v,d,good[d],maximum[d])
        require(set(recorded)|set(failed)==set(DAYS),'All original dates')
        groups[f'i{ix}_{mode}'] = dict(failed=failed,calendar=results(recorded,market_data))
        print(ix,mode,len(recorded),'of',len(DAYS),'certified dated histories',flush=True)
    require(fingerprints(paths)==before,'Upstream receipts changed')
    return finish(private_directory(dest/version),dict(id=514,family=family,version=version,
                  cases=groups,sha256_lf=before),{})


def validate(dest,family):
    a,b = [read(dest/k/'audit.json') for k in ('A','B')]
    require(a.pop('version')=='A' and b.pop('version')=='B' and a==b and
            a['id']==514 and a['family']==family and len(a['cases'])==4,'Replicate every sign count')
    check_hashes(a,inputs(family))
    return a


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('study','base','dest','archive'):
        cli.add_argument('--'+k,type=Path,required=(k=='dest'))
    cli.add_argument('--version',choices=('A','B'))
    cli.add_argument('--family',type=int,choices=(489,495),required=True)
    args = cli.parse_args()
    if args.version:
        run(**vars(args))
    else:
        print('Paired rules',len(validate(args.dest,args.family)['cases']))
