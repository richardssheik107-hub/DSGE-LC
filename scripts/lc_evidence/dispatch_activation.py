"""#634. Decompose renewal errors in the three plant activity conditions at fixed parents."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from . import dispatch_renewal as accounting, dispatch_six_release as report
from .record import ROOT, read, digest, fingerprints, require, write_json

REG=ROOT/'references/lc_evidence_dispatch_activation_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_activation_20261228.json'
FILES=list(dict.fromkeys([*accounting.FILES,*report.FILES,REG,Path(__file__).resolve()]))
ROUTES=('sc','mica','salt')
roll=report.six.roll
same=accounting.same


def activation(t,x,v,actions,audit):
    """Check all sixteen equally weighted states against the submitted 32 rows."""
    z=t.allocation(x,v)
    m=t.m
    future=accounting.s.timed.transition(t,x,z).reshape(16,m.ns)
    f=t.allocation(future,np.repeat(actions,2,axis=0))
    kernel=m.p.beta*(z['consumption'][0,1]/f['consumption'][:,1])**m.p.gamma[1]
    require(len(kernel)==16 and min(kernel)>0.,'Positive producer kernel')
    gap=float(z['bond_price'][0]-kernel.mean())
    same([gap,gap/m.p.beta],[audit[k][7] for k in ('raw_rows','scaled_rows')])
    cap=future[:,6]+future[:,9:11]@m.p.ramp_weights
    require(min(cap)>0.,'Positive effective capacity')
    routes={}
    for j,k in enumerate(ROUTES):
        same(future[:,20+j],np.full(16,z['a_'+k][0]))
        response=m.chi*(f['a_'+k]-future[:,20+j])/cap
        same(response,f['change_'+k])
        marginal=float(z['entry_'+k][0])
        raw=marginal-float(kernel@response/16.)
        same([raw,raw/m.marginal_scale],[audit[h][21+j] for h in ('raw_rows','scaled_rows')])
        routes[k]=dict(marginal=marginal,raw=raw,**accounting.moments(kernel,response))
    return dict(bond=gap,routes=routes)


def contrast(a,b):
    routes={}
    for k in ROUTES:
        old,new=a['routes'][k],b['routes'][k]
        require(old['marginal']==new['marginal'],'Same current activity')
        split=accounting.split(old,new)
        same(sum(split.values()),new['raw']-old['raw'])
        same(b['bond']-a['bond'],old['m']-new['m'])
        routes[k]=dict(change=new['raw']-old['raw'],terms=split)
    return routes


def describe(t,key,values,actions,old,new):
    proofs=dict(original=old,renewed=new)
    stock=accounting.detail(t,key,values,actions,proofs,'original')
    rows=[]
    for prior,after in zip(old,new,strict=True):
        require(prior['sign']==after['sign'],'Keep initial shock')
        x=accounting.context(t,key,prior['sign'])
        a=activation(t,x,values[0],values[1],prior)
        b=activation(t,x,values[0],actions,after)
        rows.append(contrast(a,b))
    require(rows[0]==rows[1],'Same interpretation on both collateral siblings')
    root=report.contrast(old,new)
    return dict(stage=root['stage'],peaks={s:root[s]['rows'] for s in ('raw','scaled')},
                inventory=stock,routes=rows[0])


def action(folder,name):
    path=folder/'tree.npz'
    require(digest(path)==read(folder/'trial.json')['sha'],'Same full tree')
    with np.load(path,allow_pickle=False) as tree:
        return tree[name]


def signed_actions(root,arm,data,head):
    require(data['meta']==dict(id=628,arm=arm,position=head['position'],
        origin=digest(root/'runs627'/arm/'rank0'/'review.json'),sha256_lf=fingerprints(report.child.FILES)),
        'Same corrected parent')
    actions=[]
    for k,h in enumerate(data['receipts']):
        folder=root/'runs628'/arm/f'child{k}'
        proof=report.six.signed(folder,dict(data['meta'],child=k))
        require(digest(folder/'review.json')==h and proof['passed'],'Accepted successor')
        actions.append(action(folder,'v0'))
    require(len(actions)==8,'All successor policies')
    return np.vstack(actions)


def project(base,root,include_six=True):
    order=read(root/'roll_review.json')
    require(order['sha256_lf']==fingerprints(accounting.audit.FILES),'Same previous schedules')
    renewal=read(root/'renewal622.json')
    require(renewal['source']==digest(root/'roll_review.json') and
            renewal['sha256_lf']==fingerprints(accounting.FILES),'Same earlier inventory diagnostics')
    result={}
    for arm in report.ARMS:
        t,get,days,origin=roll.obtain(base,root,arm,0,'B')
        parent=root/'runs627'/arm/'rank0'
        head=read(parent/'registration.json')
        high=head['position']
        require(days[high]==head['day'] and head['rank']==0 and head['arm']==arm and
                head['sha256_lf']==fingerprints(report.six.FILES) and
                report.six.signed(parent,head)['passed'],'Same accepted reference')
        four=root/'runs618'/arm/'pair0'
        require(order['receipts'][f'roll_{arm}_0']==digest(four/'review.json') and
                read(four/'review.json')['index']==digest(four/'index.json') and
                read(four/'index.json')['origin']==origin,'Four-step inputs')
        details={'four':[],'five':[],'six':[]}
        for pos,day in enumerate(days):
            key,_,v,long,seals=get(pos)
            folder=four/day
            rec=read(folder/'audit.json')
            require(rec['source']==seals and digest(folder/'audit.json')==
                    read(four/'index.json')['entries'][pos]['sha'],'Four-step continuation')
            five=root/'runs619'/arm/f'position{pos}'
            idx=read(five/'index.json')
            require(order['receipts'][f'long_{arm}_{pos}']==digest(five/'review.json') and
                    read(five/'review.json')['index']==digest(five/'index.json') and
                    idx['seals']==seals and idx['origin']==origin,'Five-step continuation')
            with roll.depth.model.installed(t,arm):
                for label,k,values,where,note in [('four','d4',v,folder,rec),
                        ('five','d5',long[1],five,idx['record'])]:
                    row=describe(t,key,values,accounting.children(where,note),note[label],note['renewed'])
                    require(row['inventory']==renewal['report'][arm]['details'][k][pos],
                            'Reconstructed prior financial and inventory decomposition')
                    details[label].append(row)
                if include_six and pos==high:
                    data=read(root/'roll628.json')[arm]
                    if data['accepted']==8:
                        values=[action(parent,name) for name in ('v0','v1')]
                        actions=signed_actions(root,arm,data,head)
                        details['six'].append(describe(t,key,values,actions,data['original'],data['renewed']))
                    else:
                        require(data['stage']=='child_rejected','No selection within branches')
        result[arm]=dict(high=high,details=details)
    return result


def leader(z):
    best=max(abs(x) for x in z.values())
    ties=[k for k,x in z.items() if abs(x)==best]
    return ties[0] if len(ties)==1 else 'tie'


def reduce_rows(rows):
    require(rows,'Completed observations only')
    def count(values):
        return dict(Counter(values))
    return dict(n=len(rows),raw_peak=count([str(r['peaks']['raw']) for r in rows]),
                scaled_peak=count([str(r['peaks']['scaled']) for r in rows]),
                inventory=count([leader(r['inventory']['parts']) for r in rows]),
                common_larger=sum(abs(r['inventory']['mean_spot'])>abs(r['inventory']['risk_projection'])
                                  for r in rows),
                routes={k:count([leader(r['routes'][k]['terms']) for r in rows]) for k in ROUTES})


def summarize(record):
    result={}
    for arm,h in record.items():
        details=h['details']
        require(len(details['four'])==len(details['five'])==7 and len(details['six'])<=1,
                'One renewal at depth six only')
        result[arm]={}
        for key,rows in details.items():
            result[arm][key]=None if not rows else dict(all=reduce_rows(rows),
                high=reduce_rows([rows[h['high'] if key!='six' else 0]]))
    return result


def run(base,root,out):
    require(out.resolve().parent==root.resolve() and not root.resolve().is_relative_to(ROOT),
            'Private output')
    stamp=fingerprints(FILES)
    details=project(base,root)
    result=dict(id=634,sha256_lf=stamp,source=digest(root/'roll628.json'),details=details,
                summary=summarize(details))
    require(stamp==fingerprints(FILES),'Same procedure')
    if not out.exists():
        write_json(out,result)
    require(read(out)==result,'Verified continuation diagnostic')
    return result['summary']


def code():
    pins=fingerprints([*FILES,report.PUBLIC])
    return dict(files=len(pins),sha256_lf=report.previous.hash_object(pins))


def verify(packet):
    prior=read(report.PUBLIC)
    report.verify(prior)
    require(packet['id']==634 and packet['source']==code()
            and set(packet['summary'])==set(report.ARMS),'Signed route scope')
    for arm,spec in packet['summary'].items():
        require(set(spec)=={'four','five','six'},'All depths listed')
        for depth,rows in spec.items():
            ref=prior['arms'][arm]['renewals'][depth]
            if ref['stage']=='child_rejected':
                require(rows is None,'No subset interpretation')
                continue
            require(set(rows)=={'all','high'},'Matched high condition')
            for group,u in rows.items():
                n=1 if depth=='six' or group=='high' else 7
                require(u['n']==n and 0<=u['common_larger']<=n and
                        set(u['routes'])==set(ROUTES),'Matched route count')
                for v in (u['raw_peak'],u['scaled_peak'],u['inventory'],*u['routes'].values()):
                    require(sum(v.values())==n and all(type(j) is int and j>=0 for j in v.values()),
                            'Each pair counted once')
                if n==1:
                    for k in ('raw','scaled'):
                        require(u[k+'_peak']=={str(ref[k]['rows']):1},'Same peak as the original equations')
    return report.previous.hash_object(packet)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for name in ('root','base','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    require(len({bool(args.root),bool(args.out),bool(args.base)})==1,'Use all three private paths together')
    result=None
    if args.root:
        result=dict(id=634,source=code(),summary=run(args.base,args.root,args.out))
    if args.publish:
        require(result is not None,'Private decomposition required')
        verify(result)
        write_json(PUBLIC,result)
    saved=read(PUBLIC)
    if result is not None:
        require(result==saved,'Reconstructed economic decomposition')
    print('Verified private decomposition' if args.root else 'Portable route checks only',verify(saved))
