"""#635. Common weights as a necessary-condition test on frozen decision rows."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_activation as route, dispatch_distance as lp
from .record import ROOT, read, write_json, require, digest, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_row_support_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_row_support_20261228.json'
FILES=[*route.FILES,route.PUBLIC,route.report.PUBLIC,REG,Path(lp.__file__).resolve(),
       Path(__file__).resolve()]
EPS=route.report.review.rows.THRESHOLD
AXES=[7,21,22,23]
LABELS=('bond',*route.ROUTES)
BLOCKS={**{name:[j] for j,name in enumerate(LABELS)},'lines':[1,2,3],'joint':[0,1,2,3]}


def interval(matrix):
    x=np.asarray(matrix,dtype=float)
    require(x.shape==(16,4) and np.isfinite(x).all(),'Four rows for all sixteen branches')
    result={}
    for label,axes in BLOCKS.items():
        a=x[:,axes]
        test=lp.distance(a,np.zeros(len(axes)))
        lo,hi=float(test['lower']),float(test['upper'])
        require(0.<=lo<=hi<=float(np.max(abs(a.mean(0))))+1.e-10,'Bound and original law')
        if len(axes)==1:
            route.same(lo,max(0.,float(a.min()),-float(a.max())))
        result[label]=dict(low=lo,high=hi,stage=('excluded' if lo>EPS else
                           'compatible' if hi<=EPS else 'uncertain'))
    require(max(v['low'] for v in result.values())<=result['joint']['high'],'Joint set bound')
    return result


def matrix(t,key,v,w,proofs):
    m=t.m
    a=route.accounting
    scale=np.array([m.p.beta]+[m.marginal_scale]*3)
    require(np.min(scale)>0. and list(p['sign'] for p in proofs)==[1,0],'Same opening pair')
    twins=[]
    for p in proofs:
        x=a.context(t,key,p['sign'])
        z=t.allocation(x,v)
        future=a.s.timed.transition(t,x,z).reshape(16,m.ns)
        f=t.allocation(future,np.repeat(w,2,axis=0))
        sdf=m.p.beta*(z['consumption'][0,1]/f['consumption'][:,1])**m.p.gamma[1]
        r=np.column_stack([z['bond_price'][0]-sdf,
            *[z['entry_'+k][0]-sdf*f['change_'+k] for k in route.ROUTES]])
        for name,units in [('raw_rows',np.ones(4)),('scaled_rows',scale)]:
            route.same(r.mean(axis=0)/units,np.asarray(p[name])[AXES])
        twins.append(r/np.minimum(1.,scale))
    np.testing.assert_array_equal(*twins)
    return twins[0]


def measure(t,key,v,w,before,after,old):
    original=matrix(t,key,v[0],v[1],before)
    require(float(np.max(abs(original.mean(axis=0))))<=EPS,'Uniform positive control')
    new=matrix(t,key,v[0],w,after)
    proof=route.describe(t,key,v,w,before,after)
    require(proof==old,'Same economic decomposition')
    stock=proof['inventory']
    parts=stock['parts']
    route.same(sum(parts.values()),stock['change'])
    return dict(bounds=interval(new),inventory=dict(change=stock['change'],
                discount=parts['discount'],payoff=parts['payoff'],covariance=parts['covariance'],
                interior=stock['inventory_face'],positive=stock['positive_stock']))


def calculate(base,root,edition):
    reference=read(root/'activation634.json')
    signed=read(root/'roll628.json')
    require(reference['sha256_lf']==fingerprints(route.FILES) and
            reference['source']==digest(root/'roll628.json') and
            route.summarize(reference['details'])==read(route.PUBLIC)['summary'],
            'Exact previously checked decomposition')
    inputs=read(root/'roll_review.json')
    require(inputs['sha256_lf']==fingerprints(route.accounting.audit.FILES),'Same earlier paths')
    results={}
    for arm in route.report.ARMS:
        t,lookup,days,origin=route.roll.obtain(base,root,arm,0,edition)
        h=reference['details'][arm]
        parent=root/'runs627'/arm/'rank0'
        head=read(parent/'registration.json')
        require(head['position']==h['high'] and route.report.six.signed(parent,head)['passed'],
                'Signed high anchor')
        output={k:[] for k in ('four','five','six')}
        four=root/'runs618'/arm/'pair0'
        require(inputs['receipts'][f'roll_{arm}_0']==digest(four/'review.json') and
                read(four/'review.json')['index']==digest(four/'index.json') and
                read(four/'index.json')['origin']==origin,'Four-step source')
        for pos,d in enumerate(days):
            key,_,v,long,seals=lookup(pos)
            folder=four/d
            five=root/'runs619'/arm/f'position{pos}'
            idx=read(five/'index.json')
            require(digest(folder/'audit.json')==read(four/'index.json')['entries'][pos]['sha']
                    and idx['seals']==read(folder/'audit.json')['source']==seals and
                    inputs['receipts'][f'long_{arm}_{pos}']==digest(five/'review.json') and
                    read(five/'review.json')['index']==digest(five/'index.json'),'Same dated roots')
            with route.roll.depth.model.installed(t,arm):
                for name,values,path,proof in [('four',v,folder,read(folder/'audit.json')),
                                                 ('five',long[1],five,idx['record'])]:
                    fresh=route.accounting.children(path,proof)
                    output[name].append(measure(t,key,values,fresh,proof[name],proof['renewed'],
                                               h['details'][name][pos]))
                if pos==h['high']:
                    proof=signed[arm]
                    require(proof['accepted']==8,'No selected child subsets')
                    values=[route.action(parent,s) for s in ('v0','v1')]
                    fresh=route.signed_actions(root,arm,proof,head)
                    output['six'].append(measure(t,key,values,fresh,proof['original'],proof['renewed'],
                                                 h['details']['six'][0]))
        results[arm]=dict(high=h['high'],rows=output)
    return results


def reduce_rows(batch):
    report={}
    for k,s in batch.items():
        report[k]={}
        for depth,rows in s['rows'].items():
            h=rows[0 if depth=='six' else s['high']]
            counts={}
            for name in BLOCKS:
                b=[u['bounds'][name] for u in rows]
                counts[name]=dict(stages=[sum(v['stage']==tag for v in b)
                                 for tag in ('compatible','excluded','uncertain')],
                                 min_lower=min(v['low'] for v in b))
            report[k][depth]=dict(n=len(rows),all=counts,
                    high_bounds={j:[v['low'],v['high']] for j,v in h['bounds'].items()},
                    high_inventory=h['inventory'])
    return report


def code():
    pins=fingerprints(FILES)
    return dict(files=len(pins),sha256_lf=route.report.previous.hash_object(pins))


def verify(packet):
    route.verify(read(route.PUBLIC))
    require(packet['source']==code() and packet['id']==635 and
            set(packet['summary'])==set(route.report.ARMS),'Registered diagnostic')
    for arm,depths in packet['summary'].items():
        require(set(depths)=={'four','five','six'},'Every depth')
        for d,r in depths.items():
            require(r['n']==(1 if d=='six' else 7) and set(r['all'])==set(r['high_bounds'])==set(BLOCKS),
                    'Complete matched cases')
            stock=r['high_inventory']
            route.same(sum(stock[k] for k in ('discount','payoff','covariance')),stock['change'])
            for k,v in r['all'].items():
                lo,hi=r['high_bounds'][k]
                good,bad,uncertain=v['stages']
                require(min(good,bad,uncertain)>=0 and good+bad+uncertain==r['n']
                        and 0<=v['min_lower']<=lo<=hi and
                        (bad if lo>EPS else good if hi<=EPS else uncertain)>0,'Complete bounds')
                require(bad<=r['all']['joint']['stages'][1]+r['all']['joint']['stages'][2],
                        'Joint exclusions')
    return route.report.previous.hash_object(packet)


def project(base,root):
    require(not root.resolve().is_relative_to(ROOT),'Private output directory')
    pins=fingerprints(FILES)
    a=calculate(base,root,'A')
    b=calculate(base,root,'B')
    require(a==b and pins==fingerprints(FILES),'Recomputed signs and economic terms')
    result=dict(id=635,source=digest(root/'activation634.json'),sha256_lf=pins,details=a)
    p=root/'support635.json'
    if not p.exists():
        write_json(p,result)
    require(read(p)==result,'Private support digest')
    return dict(id=635,source=code(),summary=reduce_rows(a))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--private',type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(bool(args.base)==bool(args.private),'Two private directories')
    obj=project(args.base,args.private) if args.private else None
    if args.publish:
        require(obj is not None,'Private evidence')
        verify(obj)
        write_json(PUBLIC,obj)
    published=read(PUBLIC)
    if obj is not None:
        require(obj==published,'Recomputed economic support')
    print('Matched support replay' if obj else 'Portable checks only',verify(published))
