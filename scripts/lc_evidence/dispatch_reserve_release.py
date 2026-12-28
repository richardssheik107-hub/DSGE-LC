"""#679. Could new booked lots carry what free inventory cannot?"""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_reserve_inputs as inputs, dispatch_reserve_lp as lp,
               dispatch_reserve_minimum as bound, dispatch_carry_lines as lines)
from .record import ROOT, read, write_json, require, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_reserve_test_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_reserve_test_20261228.json'
FILES=list(dict.fromkeys([*inputs.FILES,*lp.FILES,*bound.FILES,*lines.FILES,lines.PUBLIC,
                           REG,Path(__file__).resolve()]))
carry=inputs.carry
ARMS=carry.ARMS
MODES=('open','dedicated','slots','feed','next')
CONVERSION=.99/(.25*.75)
KEYS=('feasible','physical','too_high','too_low')


def signature():
    return carry.advance.hash_object(fingerprints(FILES))


def versions(z,y,arm,t,s):
    b=carry.bands.rows(z,y,arm,t,False)
    require(np.all(carry.analytic.bounds(b)['high']),'Preserve all original high-cost build cases')
    h=carry.orders.cohort._orders(z,arm,'booked')
    b['batch']=h['q_floor']
    b['qlo']=np.full(len(z),np.exp(carry.bands.bands._log_band(y)[0][1]))
    inputs.same(h['q_floor']*.5,t['toll'])
    maximum=b['shi']-b['floor']
    free=2*s['now']-b['batch']
    require(np.all(free>=-1.e-7),'Signed dedicated limits')
    current=np.minimum(maximum,free)
    c=h['c']
    future=(.75*.75+.25*.25/.99)*c+.75*.25*h['c1']+h['exercise']
    ahead=(2*s['later'].min(1)-future)/((.75*.75+.25*.25/.99)*CONVERSION)
    require(np.all(ahead>=-1.e-7),'Signed original next lots fit')
    series={}
    for k,limit,cap in zip(MODES,(maximum,current,current,current,np.minimum(current,ahead)),
                            (None,None,t['slots'],t['feed'],t['feed']),strict=True):
        series[k]=dict(b,maximum=limit,ceiling=cap)
    return c,series


def summary(results):
    result=carry.orders.earlier.summary([{k:r[k] for k in KEYS} for r in results])
    mass=np.mean([r['feasible'].mean() for r in results])
    def avg(k):
        return float(np.mean([r[k].mean() for r in results])/mass)
    result['average']=None if not mass else {k:round(avg(k),7) for k in ('minimum','new','pickup','relative')}
    return result


def project(base,root):
    stamp=signature()
    lines.verify(read(lines.PUBLIC))
    data=carry.titles.panel(root)
    truth,_=carry.advance.trace.load(root)
    carry.titles.joint.stock._survey(base,truth)
    archive=carry.load(root)
    info=inputs.gather(base,root,archive)
    result={}
    checked=0
    worst=0.
    for arm in ARMS:
        out={k:[] for k in MODES}
        for i in np.flatnonzero(carry.window(truth,'build')):
            z=data[arm][i]
            c,arms=versions(z,truth[i],arm,archive[arm][i],info[arm][i])
            prior=None
            for k,row in arms.items():
                r=bound.solve(row)
                ok=r['feasible']
                q=r['minimum']
                if prior is not None:
                    require(np.all(~ok|prior['feasible']) and np.all(~ok|(q+1.e-10>=prior['minimum'])),
                            'Nested upper constraints')
                prior=r
                for j in carry.orders.sample(int(i),len(z)):
                    expected=lp.minimum({key:value[j] if value is not None else None for key,value in row.items()})
                    require((expected is not None)==ok[j],'Full LP feasibility')
                    if ok[j]:
                        worst=max(worst,abs(float(q[j])-expected))
                    checked+=1
                r.update(new=q*CONVERSION,pickup=q*CONVERSION*.65625,relative=q*CONVERSION/c)
                out[k].append(r)
        result[arm]={k:summary(seq) for k,seq in out.items()}
    body=dict(id=679,source=stamp,lp=checked,worst=worst,panels=result)
    verify(body)
    inputs.save(root,info,body)
    return body


def verify(body):
    lines.verify(read(lines.PUBLIC))
    require(body['id']==read(REG)['id']==679 and body['source']==signature() and
            0.<=body['worst']<=1.e-8 and set(body['panels'])==set(ARMS)
            and 440<=body['lp']<=660 and body['lp']%20==0,'Original sample and LP audit')
    for d in body['panels'].values():
        require(set(d)==set(MODES),'All capacity tests')
        previous=[11,11,1.]
        for k in MODES:
            v=d[k]
            require(set(v)==set(KEYS)|{'average'} and (np.asarray(v['feasible'])<=previous).all()
                    and abs(sum(v[name][2] for name in KEYS)-1.)<.0021,'Nested upper supports')
            for name in KEYS:
                count,every,mass=v[name]
                require(0<=every<=count<=11 and 0<=mass<=1 and every/11-.00051<=mass<=count/11+.00051,
                        'Remember unsupported branches')
            previous=v['feasible']
            r=v['average']
            require((r is None)==(previous[0]==0),'Empty case indicator')
            if r is not None:
                require(min(r.values())>=0 and abs(r['minimum']*CONVERSION-r['new'])<4.e-7 and
                        abs(r['new']*.65625-r['pickup'])<1.e-7,'Staging and following pickup')
    return carry.advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
