"""#863. Frozen D capacity contact thresholds on signed quote paths."""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from . import dispatch_capacity_supply as supply
from . import dispatch_dated_inputs as dated
from . import dispatch_industry_roll_news as news
from . import dispatch_v2_reference as ref
from .record import ROOT, VERIFY, digest, fingerprints, require, read

ROUTES = ('sc', 'mica', 'salt')
TOL, EPS = 1.e-8, 1.e-10
LAYERS = (1, 8, 64, 512, 4096)
OWNERS = ('own', 'toll')
CONTROL = '2025-10'
DAYS = tuple(sorted((*news.STRESS, CONTROL)))
REG = ROOT/'references/lc_evidence_dispatch_industry_availability_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*news.FILES, news.PUBLIC, news.book.PUBLIC, ref.PUBLIC,
                            *dated.FILES, *supply.FILES,
                            ROOT/'docs/862_lc_dispatch_industry_decision.md',
                            REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_availability.py']))
STRESS_INPUTS = ('closest_news','closest_roll','carry_band','news_band')



def month_shift(day, delta):
    y,m = map(int,day.split('-'))
    y,m = divmod(y*12 + m - 1 + delta, 12)
    return date(y,m+1,1).strftime('%Y-%m')


def exact(actual, expected, note, epsilon=EPS):
    require(np.shape(actual)==np.shape(expected) and
            np.allclose(actual,expected,rtol=0.,atol=epsilon),note)


def stack(z, name):
    return np.column_stack([z[f'{name}_{k}'] for k in ROUTES])


def freeze_capacity(q, toll, a, own_share, toll_share, usable, shares, ore_available, c0q):
    """The hit concerns original activity and output, not a new equilibrium."""
    n = len(q)
    require(q.shape == toll.shape == a.shape == (n,3) and ore_available.shape == (n,2),
            'Three routes, two carried ores')
    own = q-toll
    baseline = np.stack((usable*a*own_share, usable*a*toll_share),axis=1)
    activity = a*shares
    slack = baseline-np.stack((own,toll),axis=1)
    require(slack.min()>=-EPS and baseline.min()>0.,'Positive slots and feasible solved quantities')
    cap_share = np.maximum(slack,0.)/baseline
    first = cap_share.min(axis=1)
    # Allow any reallocation of fixed total own volume. Ore available for
    # today's production is opening plus receipts; do not consume other
    # routes' ore in the affected route. Leave closing ore strictly positive.
    ore = np.column_stack((ore_available,np.full(n,np.inf)))
    available = np.minimum(ore,baseline[:,0])
    required = own.sum(axis=1)[:,None]-(available.sum(axis=1)[:,None]-available)
    required = np.maximum(required,0.)
    own_total = 1.-required/baseline[:,0]
    require(own_total.min()>=-EPS and np.all(own_total+EPS>=cap_share[:,0]),
            'Reallocation relaxes the frozen own split')
    joint = np.minimum(np.maximum(own_total,0.),cap_share[:,1])
    require(np.all(joint+EPS>=first),'Reallocation only raises the first physical failure')
    return dict(slack=slack, cap=baseline, frac_cells=cap_share,
                frac_first=first, frac_fixed_team=joint, loss_activity=activity*first,
                loss_activity_q0=activity*first/c0q,
                loss_output_cap_q0=usable*activity*first/c0q,
                loss_realloc_q0=activity*joint/c0q)


def measure(t,x,v,z):
    m,p = t.m,t.m.p
    n = len(x)
    hold = supply.measure(t,x,z)
    a = stack(z,'a')
    q = stack(z,'q')
    toll = hold['toll']
    cap=freeze_capacity(q,toll,a,m.other,m.ded*m.mix,m.usable,m.shares,hold['ore_available'],m.c0.q)
    dual = z['mult'].reshape(n,2,3)
    s = cap['slack']
    exact(s.reshape(n,6),z['space'],'Reconstruct all six cell slacks')
    exact(dual.reshape(n,6),v[:,26:32]*m.c0.spot,'All six absolute multipliers')
    signed_slack = s / (m.c0.q*np.stack((m.other,m.ded*m.mix)))
    norm_dual = dual/m.c0.spot
    clamped = abs(signed_slack)<=TOL
    scarcity = norm_dual>TOL
    require(np.all(np.minimum(signed_slack,norm_dual)>=-TOL)
            and np.abs(np.minimum(signed_slack,norm_dual)).max()<=TOL
            and np.all(~scarcity|clamped),'Signed D capacity KKT')
    require(abs(s*dual).max()<=TOL,'Raw complementarity products')
    K = (x[:,6]+x[:,9:11]@p.ramp_weights)[:,None]
    require(K.min()>0.,'Original weighted capital')
    op = m.cscale*K*(a/K)**m.eta/m.eta*m.shares
    adj = .5*m.chi*(a-x[:,20:23])**2/K*m.shares
    slope = np.stack((m.slopes,np.full(3,p.alpha_q*(m.c0.q/m.A)**m.b*m.b/(m.c0.q/m.A))))
    # d(MC_cell)/d(fraction) at fixed volume if the availability
    # factor hits the cost denominator too. It is zero if a shock
    # hits only the hard ceiling and that ceiling stays slack.
    raw_rate = np.stack((q-toll,toll),axis=1) / (cap['cap']/m.usable)
    return dict(cap, dual=dual, norm_dual=norm_dual, binding=clamped, scarcity=scarcity,
                rate=a/K, cap_q0=cap['cap']/m.c0.q, activity_q0=a*m.shares/m.c0.q,
                stock_q0=K*m.shares/m.c0.q, output_q0=q/m.c0.q,
                ore_end_q0=hold['ore']/m.c0.q, own_rate=raw_rate[:,0], toll_rate=raw_rate[:,1],
                dmc=slope*raw_rate/m.c0.spot,
                doperating=((m.eta-1.)*op+adj)/(m.c0.spot*m.c0.q),
                spot=z['spot'],forward=z['forward'],cons_F=z['consumption'][:,3])


def source(lab, edition):
    archive=dated.source
    solver, clock = archive.solver, archive.clock
    study=lab.parent.parent
    base, raw = study/'交付与存量_20261226', study/'交付与货权_20261227'
    t, get, origin = solver.prepare(base,archive.RULE,edition)
    clock._support(t)
    directory=raw/'runs607'
    seals=archive._lanes(directory,archive.RULE)
    signed=clock._sealed(directory,archive.RULE,origin,set(ref.PAIRS))
    schedule={d:archive.market.market.opening(d) for d in ref.DAYS}
    for d in DAYS:
        anchor=None
        for k in range(8):
            key, root, parent_sha, opening = archive._source(t,get,d,k,schedule)
            if anchor is None:
                anchor=opening
            require(archive.receipts._same(anchor,opening), 'Same dated opening')
            p=directory/archive.ARM/archive.RULE/f'lane{k%4}'/d/f'pair{k}'
            a=digest(p/'audit.json')
            require(a==signed[d,k],'Exact accepted #607 audit')
            row, controls=solver.replay(t,p,archive.ARM,key,parent_sha,False)
            clock._accepted(row,key,parent_sha)
            X,V=controls
            require(all(x.shape==(n,27) and v.shape==(n,32) for x,v,n in
                        zip(X,V,LAYERS,strict=True)) and key['layer']==1,'Original 859 tree')
            last=row['steps'][-1]
            seal=dict(id=607,arm=archive.ARM,rule=archive.RULE,day=d,pair=k,sign=key['sign'],
                      month=key['month'],layer=key['layer'],source=parent_sha,audit=a,
                      tree=last['sha'],step=last['label'],**seals[k%4])
            path=ref.path(ref.private(lab)/edition,d,k)
            record=read(path/'audit.json')
            require(record['inputs']['seal']==ref.canonical(seal)
                    and record['inputs']['code']==ref.signature(),'Same #816 pair seal')
            lane=read(ref.private(lab)/edition/f'lane{k}.json')
            require([d,k,ref.canonical(record)] in lane['items'],'Same #816 archive row')
            ref.validate((d,k),record)
            yield d,k,t,X,V,root,seal
    require(seals==archive._lanes(directory,archive.RULE),'Intact original lane headers')


def bundle(lab,edition):
    b=news.book
    roll_ref=read(news.PUBLIC)
    b_ref=read(b.PUBLIC)
    path=b.ref.private(lab)/'calendar'/f'{edition}.npz'
    require(digest(path)==b_ref['private'],'Exact #819 calendar block')
    with np.load(path,allow_pickle=False) as p:
        entire=p['book']
    require(b.certify(entire)==b_ref['layers'],'Exact 819 layer census')
    market=news.env.k.private(lab)/f'roll_news{edition}.json'
    require(digest(market)==roll_ref['private'],'Exact #859 price residuals')
    details=read(market)['10_close']['data']
    # Only two preselected month pairs use these private signals.
    return entire,{d:details[d]['real'] for d in news.STRESS},dict(book=digest(path),roll=digest(market))


def marks(blocks,bundle,t):
    b=news.book
    F,H = [],[]
    for j,n in enumerate(LAYERS[:3]):
        start=sum(LAYERS[:j])
        columns=bundle[:,start:start+n]
        v=blocks[j]
        for name, key in (('P','spot'),('F','forward')):
            raw=columns[:,:,b.rows.BOOK.index(name)]
            exact(raw,np.broadcast_to(v[key],raw.shape),'Price and both collateral signs match #819')
        F.append(v['forward'])
        H.append(columns[0,:,b.rows.BOOK.index('H')])
    for j in range(2):
        c=blocks[j]['cons_F'][:,None]
        f=F[j+1].reshape(-1,8)
        m=t.m.p.beta*(c/blocks[j+1]['cons_F'].reshape(-1,8))**t.m.p.gamma[3]
        exact(H[j],(m*f).sum(1)/m.sum(1),'Far quote = conditional child F under F SDF')
    out=dict(carry=np.repeat(np.log(H[1]/F[1]),8),
             news=np.log(F[2]/np.repeat(H[1],8)))
    out['roll']=out['carry']+out['news']
    exact(out['roll'],np.log(F[2]/np.repeat(F[1],8)),'Same-address roll decomposition')
    return out


def stats(v):
    v=np.asarray(v)
    return [float(x) for x in (v.min(),np.median(v),v.max())]


def summarize(r):
    d={}
    for i,route in enumerate(ROUTES):
        d[route]=dict(frac_first=stats(r['frac_first'][:,i]),
                      loss_activity=stats(r['loss_activity'][:,i]),
                      loss_activity_q0=stats(r['loss_activity_q0'][:,i]),
                      loss_output_cap_q0=stats(r['loss_output_cap_q0'][:,i]),
                      frac_realloc=stats(r['frac_fixed_team'][:,i]),
                      loss_realloc_q0=stats(r['loss_realloc_q0'][:,i]),
                      activity_q0=stats(r['activity_q0'][:,i]),
                      activated_over_k=stats(r['rate'][:,i]),
                      output_q0=stats(r['output_q0'][:,i]),
                      d_operating_cost=stats(r['doperating'][:,i]),
                      cells={owner:dict(touch=int(r['binding'][:,j,i].sum()),
                                       scarce=int(r['scarcity'][:,j,i].sum()),
                                       norm_dual=stats(r['norm_dual'][:,j,i]),
                                       d_marginal_cost=stats(r['dmc'][:,j,i]),
                                       loss_fraction=stats(r['frac_cells'][:,j,i]))
                             for j,owner in enumerate(OWNERS)})
    return dict(n=len(r['spot']),routes=d)


def selected(paths, sig, arrays):
    required=sig['signal']
    errors={k:np.abs(paths[k]-value) for k,value in required.items()}
    sets={'closest_news':errors['news']<=errors['news'].min()+EPS,
          'closest_roll':errors['roll']<=errors['roll'].min()+EPS,
          'carry_band':errors['carry']<=news.BAND,
          'news_band':errors['news']<=news.BAND}
    for k in ('carry','news','roll'):
        require(abs(float(errors[k].min())-sig['distance'][k])<=EPS,'Exact #859 path scores')
    def sub(layer,idx):
        return summarize({k:v[idx] for k,v in arrays[layer].items()})
    return {k:dict(n=int(mask.sum()), layers={} if not mask.any() else
                   {str(j):sub(j,idx) for j,idx in (
                       (1,np.unique(np.flatnonzero(mask)//8)),
                       (2,np.flatnonzero(mask)),
                       (3,(8*np.flatnonzero(mask)[:,None]+np.arange(8)).ravel()))})
            for k,mask in sets.items()}


def run(lab,edition):
    news.verify(read(news.PUBLIC))
    ref.verify(read(ref.PUBLIC))
    book, private, checks=bundle(lab,edition)
    all_rows={d:{j:[] for j in range(len(LAYERS))} for d in news.STRESS}
    vals={d:[] for d in news.STRESS}
    ordinary=[]
    proofs=[]
    for d,k,t,X,V,root,seal in source(lab,edition):
        with dated.source.market.model.installed(t,'both'):
            m=t.m
            exact(X[0][0],dated.source.market.model.opening(m,root),'Exact original inherited root')
            require(m.usable==.875 and t.closure=='worker' and t.nu==32,'Signed cell technology')
            coeff=dict(usable=float(m.usable),share=m.shares.tolist(),own=m.other.tolist(),
                       toll=(m.ded*m.mix).tolist(),c0q=float(m.c0.q),qref=float(m.qref),
                       c0spot=float(m.c0.spot),eta=float(m.eta),chi=float(m.chi),
                       cost=float(m.cscale),ramp=list(m.p.ramp_weights))
            blocks={}
            native_shift=m.p.shock_scales[3]*(m.eps[::2,3]-m.eps[1::2,3])
            require(np.ptp(native_shift)==0.,'Native collateral pairs differ by only one sign')
            inspected = (1,) if d==CONTROL else range(5)
            for j in inspected:
                x,v = X[j],V[j]
                z=t.allocation(x,v)
                r=measure(t,x,v,z)
                y=x.copy()
                shifts=[float(native_shift[0]*m.p.shock_persistence[3]**j)]
                if j:
                    shifts += [float(native_shift[0]),float(shifts[0]+native_shift[0])]
                for shift in shifts:
                    y[:,3]=x[:,3]+shift
                    zz=t.allocation(y,v)
                    for name in ('space','mult','q','spot','forward','consumption'):
                        exact(zz[name],z[name],'Collateral alternatives share capacities and prices')
                    for name in ('a','q','toll'):
                        exact(stack(zz,name),stack(z,name),'Collateral alternatives share route quantities')
                if j<4:
                    y=t.move(x,z).reshape(-1,27)
                    exact(y,X[j+1],'Original address transitions')
                    exact(np.repeat(x[:,6]*0.+z['planned'],8),X[j+1][:,17],
                          'Inherited plan, no later information at parent')
                blocks[j]=r
                if d==CONTROL:
                    i=ref.DAYS.index(d)
                    for name,key in (('P','spot'),('F','forward')):
                        quoted=book[8*i+k,:,1:9,news.book.rows.BOOK.index(name)]
                        exact(quoted,np.broadcast_to(z[key],quoted.shape),'Ordinary first layer signed price')
                    ordinary.append(r)
                else:
                    all_rows[d][j].append(r)
            if d!=CONTROL:
                i=ref.DAYS.index(d)
                vals[d].append(marks(blocks,book[8*i+k],t))
            proofs.append((d,k,ref.canonical(seal)))
    result={}
    for d,layers in all_rows.items():
        result[d]={}
        assembled={}
        for j,n in enumerate(LAYERS):
            a=layers[j]
            r={key:np.concatenate([v[key] for v in a]) for key in a[0]}
            require(len(r['spot'])==8*n,'One count per retained address, all eight roots')
            assembled[j]=r
            result[d][str(j)]=dict(month=month_shift(d,j-1), **summarize(r))
        prices={key:np.concatenate([v[key] for v in vals[d]]) for key in ('carry','news','roll')}
        result[d]['selected']=selected(prices,private[d],assembled)
        result[d]['priced_bounds']={k:private[d][k] for k in ('distance','interval','hull','lower')}
    require(len(proofs)==24 and len(ordinary)==8,'Exact stress and ordinary starts')
    control = summarize({key:np.concatenate([a[key] for a in ordinary]) for key in ordinary[0]})
    return dict(coefficients=coeff,windows=result,ordinary=control,
                inputs=dict(checks,trees=ref.canonical(proofs),public859=digest(news.PUBLIC),
                            public819=digest(news.book.PUBLIC),public816=digest(ref.PUBLIC)),
                code=signature())


def signature():
    p=read(REG)
    require(p['id']==863 and p['after']==[816,819,857,859,862] and tuple(p['stress'])==news.STRESS
            and p['ordinary']==dict(month=CONTROL,layer=1,retained=64)
            and p['layout']==dict(pairs=8,layers=list(LAYERS),usable=.875,threshold_scaled=TOL,
                                  identity_absolute=EPS,slot_order=[a+'_'+k for a in OWNERS for k in ROUTES]),
            'Registered original layout')
    return ref.canonical(fingerprints(FILES))


def _aggregate(group):
    fields = ('frac_first','loss_activity_q0','loss_output_cap_q0','frac_realloc',
              'loss_realloc_q0','activated_over_k','d_operating_cost')
    return dict(n=group['n'],routes={k:{field: a[field] for field in fields} |
            {'cells': {owner: {name: c[name] for name in (
                'touch','scarce','norm_dual','loss_fraction','d_marginal_cost')}
                       for owner,c in a['cells'].items()}}
                                    for k,a in group['routes'].items()})


def projection(private, sha):
    cases={}
    for day,window in private['windows'].items():
        layers={str(i):_aggregate(window[str(i)]) for i in range(5)}
        selected={k:dict(n=g['n'],layers={i:_aggregate(v) for i,v in g['layers'].items()})
                  for k,g in window['selected'].items()}
        cases[day]=dict(layers=layers,selected=selected)
    return dict(id=863,code=private['code'],upstream=ref.canonical(private['inputs']),
                private=sha,stress=cases,ordinary=dict(month=CONTROL,layer=1,
                statistics=_aggregate(private['ordinary'])))


def verify(body):
    require(body['id']==863 and body['code']==signature()
            and all(len(bytes.fromhex(body[k]))==32 for k in ('upstream','private'))
            and tuple(body['stress'])==news.STRESS
            and body['ordinary']['month']==CONTROL and body['ordinary']['layer']==1,
            'Exact archive-only release and dates')
    def check(group, expected=None):
        n=group['n']
        require(n>0 and (expected is None or n==expected)
                and tuple(group['routes'])==ROUTES,'Signed slot coverage')
        for route in group['routes'].values():
            for field in ('frac_first','frac_realloc'):
                a,mid,b=route[field]
                require(0.<=a<=mid<=b<=1.,'Valid ordered relative bounds')
            require(all(a<=b+EPS for a,b in zip(route['frac_first'],route['frac_realloc'])),
                    'Reallocation cannot tighten the frozen threshold')
            require(tuple(route['cells'])==OWNERS,'Cell order')
            for x in route['cells'].values():
                require(0<=x['scarce']<=x['touch']<=n,'Touch and positive multiplier census')
        return sum(x['scarce'] for route in group['routes'].values() for x in route['cells'].values())
    totals={}
    for day,window in body['stress'].items():
        require(tuple(window['layers'])==tuple(map(str,range(5))) and tuple(window['selected'])==STRESS_INPUTS,
                'All frozen layers and predetermined price subsets')
        totals[day]=[check(window['layers'][str(i)],8*n) for i,n in enumerate(LAYERS)]
        require(totals[day][:3]==[0,0,0],'Original first three layers have no scarcity')
        for group in window['selected'].values():
            require((group['n']==0)==(not group['layers'])
                    and 0<=group['n']<=8*LAYERS[2],'Exact subset census')
            if group['n']:
                require(tuple(group['layers'])==('1','2','3'),'Same-address parents and children')
                first=group['layers']['1']['n']
                require(first<=group['n']<=8*first,'Same parent/child address')
                for i,n in (('1',first),('2',group['n']),('3',8*group['n'])):
                    check(group['layers'][i],n)
    control=check(body['ordinary']['statistics'],64)
    return dict(stress_counts=[8*n for n in LAYERS],scarce=totals,control=64,control_scarce=control)


def compute(lab):
    home=lab/'夜间_20261229'/'可用性门槛'
    require(not home.is_relative_to(ROOT),'Private output only')
    home.mkdir(parents=True,exist_ok=True)
    a,b=(run(lab,ed) for ed in 'AB')
    require(a==b,'Exact original A/B production thresholds')
    paths=[home/f'发布863{ed}.json' for ed in 'AB']
    for file,value in zip(paths,(a,b),strict=True):
        ref.seal(file,value)
    require(digest(paths[0])==digest(paths[1]),'Byte-identical private releases')
    result=projection(a,digest(paths[0]))
    verify(result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve())
    p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    require(a.lab or not a.publish,'Private replay required to publish')
    result=compute(a.lab) if a.lab else read(PUBLIC)
    if a.publish:
        ref.seal(PUBLIC,result)
    print(json.dumps(verify(result),ensure_ascii=False))


if __name__=='__main__':
    main()
