"""#622. Economic accounting at fixed roots, conditional on signed successors.

Use the underlying marginal inventory return, not a residual normalized by
the stock price or the substituted forward equation. No auxiliary equilibrium.
"""
from pathlib import Path
import argparse
from collections import Counter
import numpy as np
from . import dispatch_roll_review as audit
from .record import ROOT, fingerprints, digest, read, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_renewal_20261227.json'
P=read(REG)
roll=audit.roll
s=roll.root_audit.screen
FILES=[*audit.FILES,REG,Path(__file__).resolve()]


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-11,rtol=1.e-12,equal_nan=False)


def moments(sdf,payoff):
    """16 equiprobable draws, no sample covariance denominator."""
    m,y=map(np.asarray,(sdf,payoff))
    require(m.shape==y.shape==(16,) and np.isfinite([m,y]).all() and min(m)>0.,
            'Every shock and a positive SDF')
    return dict(m=float(m.mean()),y=float(y.mean()),
                cov=float((m-m.mean())@(y-y.mean())/16))


def split(old,new):
    x,y=old,new
    delta=dict(discount=-(y['m']-x['m'])*(y['y']+x['y'])/2,
               payoff=-(y['y']-x['y'])*(y['m']+x['m'])/2,
               covariance=x['cov']-y['cov'])
    same(sum(delta.values()),x['m']*x['y']+x['cov']-y['m']*y['y']-y['cov'])
    return delta


def context(t,key,sign):
    x=s.old.root(t,key['cover'],sign,key['ratio'],key['delta'])
    return s.model.opening(t.m,x)[None]


def snapshot(t,x,v,w,proof):
    require(t.mode=='near' and proof['sign'] in range(16) and
            w.shape==(8,32) and v.shape==(1,32),'Signed near root only')
    m=t.m
    p=m.p
    z=t.allocation(x,v)
    future=s.timed.transition(t,x,z).reshape(16,m.ns)
    f=t.allocation(future,np.repeat(w,2,axis=0))
    a=p.inventory_survival
    k=m.factor*m.c0.spot/m.c0.q
    i=z['inv'][0]
    h=a*(f['spot']+(1.-m.share)*f['U'])+k*(f['inv']-i)
    local=z['spot'][0]+p.storage_linear+p.storage_quadratic*i+k*(i-x[0,18])-m.share*z['U'][0]
    sdf=p.beta*(z['consumption'][:,1:]/f['consumption'][:,1:])**np.array(p.gamma[1:])
    pr=moments(sdf[:,0],h)
    g=local-float(sdf[:,0]@h)/16
    same(g,local-pr['m']*pr['y']-pr['cov'])
    r7=z['bond_price'][0]-pr['m']
    same(proof['raw_rows'][7],r7)
    same(proof['scaled_rows'][7],r7/p.beta)
    same(proof['maxima']['e24_wedge'],abs(a*z['forward'][0]*r7))
    scaled,raw=s.stock.kkt(i,g,m.qref,m.pref)
    same([proof['raw_rows'][19],proof['scaled_rows'][19]],[raw,scaled])
    values=np.mean(sdf*f['spot'][:,None],axis=0)/sdf.mean(0)
    expected=f['spot'].mean()
    risk=np.array([moments(sdf[:,j],f['spot'])['cov'] for j in range(3)])/sdf.mean(0)
    same(values,expected+risk)
    eq,_=s.risk.intervals(z['h'],values[None],z['forward'],t.volume,t.unit)
    same(proof['raw_rows'][10:13],eq[0])
    return dict(**pr,local=float(local),gradient=float(g),price_part=float(a*expected),
                rush=float(a*(1.-m.share)*f['U'].mean()),adjustment=float(k*(f['inv'].mean()-i)),
                expected=float(expected),quote=float(eq[0,0]),risk=risk.tolist(),
                interior=bool(i/m.qref>g/m.pref),positive_stock=bool(i>0.))


def decompose(a,b):
    require(a['local']==b['local'],'Same root, same marginal cost')
    parts=split(a,b)
    scale=-.5*(a['m']+b['m'])
    sub={k:scale*(b[k]-a[k]) for k in ('price_part','rush','adjustment')}
    same(sum(sub.values()),parts['payoff'])
    change=b['gradient']-a['gradient']
    same(sum(parts.values()),change)
    common=b['expected']-a['expected']
    quote=b['quote']-a['quote']
    risk=np.asarray(b['risk'])-np.asarray(a['risk'])
    # Near projection price is shift-equivariant and coordinatewise monotone.
    require(min(risk)-1.e-11<=quote-common<=max(risk)+1.e-11,'Projection shift interval')
    return dict(change=change,parts=parts,payoff_terms=sub,quote=quote,mean_spot=common,
                risk_projection=quote-common,inventory_face=bool(a['interior'] and b['interior']),
                positive_stock=a['positive_stock'])


def detail(t,key,v,updated,record,label):
    result=[]
    for before,after in zip(record[label],record['renewed'],strict=True):
        require(before['sign']==after['sign'],'Same root sign')
        x=context(t,key,before['sign'])
        a=snapshot(t,x,v[0],v[1],before)
        b=snapshot(t,x,v[0],updated,after)
        result.append(decompose(a,b))
    require(result[0]==result[1],'Identical pricing across collateral siblings')
    return result[0]


def children(folder,record):
    result=[]
    for child in record['children']:
        d=folder/('child'+str(child['child']))
        require(digest(d/'result.json')==child['sha'] and
                digest(d/'tree.npz')==read(d/'result.json')['sha'],'Signed successor')
        with np.load(d/'tree.npz',allow_pickle=False) as a:
            result.append(a['v0'])
    return np.vstack(result)


def summarize(items):
    def counts(key):
        c=Counter()
        for row in items:
            p=row[key]
            top=max(map(abs,p.values()))
            largest=[k for k,v in p.items() if abs(v)==top]
            c[largest[0] if len(largest)==1 else 'tie']+=1
        return dict(c)
    def avg(v):
        return float(np.mean(np.abs(v)))
    def magnitudes(k):
        return {j:avg([q[k][j] for q in items]) for j in items[0][k]}
    return dict(pairs=len(items),both_marginal=sum(r['inventory_face'] for r in items),
                positive_stock=sum(r['positive_stock'] for r in items),
                largest=counts('parts'),payoff_largest=counts('payoff_terms'),
                mean_absolute=magnitudes('parts'),payoff_mean_absolute=magnitudes('payoff_terms'),
                common_larger=sum(abs(r['mean_spot'])>abs(r['risk_projection']) for r in items),
                quote_same_direction=sum(r['mean_spot']*r['quote']>0. for r in items),
                change_mean_absolute={k:avg([q[k] for q in items]) for k in
                    ('change','mean_spot','quote','risk_projection')})


def run(base,root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private reconciliation')
    stamp=fingerprints(FILES)
    seal=root/'roll_review.json'
    signed=read(seal)
    require(signed['sha256_lf']==fingerprints(audit.FILES),'Full roll review first')
    tickets=signed['receipts']
    packet={}
    for arm in P['arms']:
        details={'d4':[],'d5':[]}
        for i in range(8):
            t,source,calendar,origin=roll.obtain(base,root,arm,i,'B')
            folder=root/'runs618'/arm/f'pair{i}'
            idx=read(folder/'index.json')
            require(idx['origin']==origin and digest(folder/'review.json')==tickets[f'roll_{arm}_{i}']
                    and digest(folder/'index.json')==read(folder/'review.json')['index'],
                    'Verified four-step roots')
            for n,d in enumerate(calendar):
                key,_,v,long,seals=source(n)
                entry=idx['entries'][n]
                require(entry['day']==d and digest(folder/d/'audit.json')==entry['sha'],'Case')
                a=read(folder/d/'audit.json')
                require(a['source']==seals and 'renewed' in a,'Complete continuation required')
                with roll.depth.model.installed(t,arm):
                    item=detail(t,key,v,children(folder/d,a),a,'four')
                details['d4'].append(item)
                if i==0:
                    path=root/'runs619'/arm/f'position{n}'
                    require(digest(path/'review.json')==tickets[f'long_{arm}_{n}'] and
                            digest(path/'index.json')==read(path/'review.json')['index'],
                            'Verified five-step roots')
                    b=read(path/'index.json')['record']
                    require('renewed' in b and a['five']==b['five'],'Matched continuation')
                    with roll.depth.model.installed(t,arm):
                        item=detail(t,key,long[1],children(path,b),b,'five')
                    details['d5'].append(item)
            print('checked',arm,i,flush=True)
        require({k:len(v) for k,v in details.items()}==P['panels'],'Full matched cases')
        packet[arm]=dict(details=details,summary={k:summarize(v) for k,v in details.items()})
    require(stamp==fingerprints(FILES) and read(seal)==signed,'Frozen inputs')
    result=dict(id=622,sha256_lf=stamp,source=digest(seal),report=packet)
    if not out.exists():
        write_json(out,result)
    require(read(out)==result,'Durable reconciliation')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('base','root','out'):
        cli.add_argument('--'+name,required=True,type=Path)
    run(**vars(cli.parse_args()))
