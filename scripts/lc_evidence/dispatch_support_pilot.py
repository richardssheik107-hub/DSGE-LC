"""#967. Revalue two or three maturities on the signed #736 controls."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_industry_curve_tangent as curve, dispatch_local_audit as audit
from . import dispatch_industry_newbook as book, dispatch_industry_third as third
from . import dispatch_timing_exception as exception
from . import dispatch_v2_book_rows as two
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_csv, write_json


REG = ROOT/'references/lc_evidence_dispatch_support_pilot_20261230.json'
PUBLIC = VERIFY/REG.name
ARCHIVE = curve.archived
CASES = [(name, sign*step) for name in ARCHIVE.NAMES for step in ARCHIVE.STEPS for sign in (1, -1)]
TOL, EPS = two.TOL, two.EPS
LAYERS = ('2_0', '2_1', '2_2', '3_0', '3_1')
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_pilot.py',
         Path(audit.__file__), Path(two.__file__), Path(third.__file__), Path(book.__file__),
         VERIFY/'lc_evidence_dispatch_v2_calendar_book_20261229.json',
         VERIFY/'lc_evidence_dispatch_industry_third_20261229.json', curve.PUBLIC, exception.PUBLIC]
seal = curve.basis.canonical


def signature():
    spec = read(REG)
    require(spec['id']==967 and (spec['opening']['month'],spec['opening']['pair'])==(ARCHIVE.DAY,0)
            and tuple(spec['cases'])==ARCHIVE.NAMES and tuple(spec['log_steps'])==ARCHIVE.STEPS
            and spec['step_signs']==[1,-1] and spec['experiments']==len(CASES)==32
            and spec['collateral_twins']==2 and spec['layers']==dict(two_contracts=[0,1,2],three_contracts=[0,1]),
            'Exact registered sample and maturity layers')
    return dict(files=seal(fingerprints(FILES)), curve=curve.signature(), archive=ARCHIVE.signature())


def delay_reference():
    previous = read(exception.PUBLIC)
    exception.verify(previous)
    return dict(id=964, month='2025-10', pair=0, delay=.5, parent_two=0, parent_three=0,
                exit_two=8, numerical=previous['numerical'], financial=previous['financial'],
                hash=previous['hash'])


def vertices(gaps, h, limit):
    """Signed deviations from the solved near position, native pricing units."""
    n = gaps.shape[-1]
    require(n in (2,3) and gaps.shape[:-1]==h.shape and limit>0 and np.isfinite(gaps).all()
            and np.isfinite(h).all() and np.max(abs(h))<=limit+EPS,'Valid gross-holding simplex')
    old = gaps[...,0]*h/limit
    scores = np.concatenate((gaps,-gaps),axis=-1)-old[...,None]
    gain = scores.max(axis=-1)
    winner = abs(gaps[...,1:]).argmax(axis=-1)+1
    margin = abs(gaps[...,0])-abs(gaps[...,1:]).max(axis=-1)
    direction = np.take_along_axis(gaps,winner[...,None],axis=-1)[...,0]
    return gain, gain*limit, margin, winner+1, np.sign(direction).astype(int), scores


def conditional_values(payoffs, weights):
    """Owner-specific expectation of each exit value on the eight physical children."""
    return np.einsum('nbi,nbj->nij',weights,payoffs)/weights.sum(1)[:,:,None]


def layers(t,X,V):
    z = [t.allocation(x,v) for x,v in zip(X[:4],V[:4],strict=True)]
    # The original #819 wrapper is pinned to the baseline pickup coefficient.
    # The #964 inner book uses the same cash and pricing rules at verified
    # allocations. The signed #736 audit gates the opening and parameter.
    native = [book._two(t,X[j],V[j],z[j],X[j+1],V[j+1],z[j+1]) for j in range(3)]
    if t.m.pickup_r==.09375 and not hasattr(t.m.base_model,'_local_dispatch_shift'):
        original,_ = two.extract(t,X,V,1)
        quoted = np.column_stack([original[k] for k in two.BOOK])
        original_three = third.evaluate(t,X,V,quoted)
    else:
        original_three = None
    gamma = np.asarray(t.m.p.gamma[1:])
    payoffs = [np.column_stack((child['spot'],child['forward'])).reshape(-1,8,2) for child in z[1:]]
    weight = [child['consumption'][:,1:].reshape(-1,8,3)**(-gamma)*t.prob[None,:,None]
              for child in z[1:]]
    valuations = [conditional_values(y,w) for y,w in zip(payoffs,weight,strict=True)]
    child_H = third._future_H(t,np.concatenate([q['y'] for q in native[:2]]),
                              {k:np.concatenate([q['child'][k] for q in native[:2]])
                               for k in native[0]['child']},V).reshape(9,16)
    for j, (block,value,b) in enumerate(zip(z[:3],valuations,native,strict=True)):
        H = value[:,2,1]
        independent = value-np.column_stack((block['forward'],H))[:,None,:]
        difference = curve.near(independent,np.stack((b['d1'],b['d2']),axis=-1),
                                'Compact vs native two-maturity gaps',EPS)
        g,u,margin,winner,side,scores = vertices(independent,block['h'],t.volume)
        error = max(difference,curve.near(g,b['gain'],'Independent four normalized vertices',EPS),
                    curve.near(u,b['vertex'],'Independent four absolute gains',EPS))
        eligible = b['eligible_F'] & (b['slack']>0.)
        require(np.array_equal((abs(g)>TOL)|(abs(u)>TOL),b['owner_out']),
                '#819 support classification')
        if original_three is not None:
            ix = original['layer']==j
            error = max(error,curve.near(b['H'],original['H'][ix],'Original #819 baseline marks',EPS),
                        curve.near(g,np.column_stack([original['kkt_'+p][ix] for p in two.OWNERS]),
                                   'Original #819 baseline support',EPS))
        yield (2,j,independent,block['h'],g,u,margin,winner,side,scores,eligible,
               b['invalid'],np.zeros(8**j,dtype=bool),b['slack'],error)
        if j==2:
            continue
        end = (valuations[j+1][:,2,1]).reshape(-1,8,1)
        v3 = conditional_values(end,weight[j])[:,:,0]
        d3 = v3-v3[:,2,None]
        ix3 = slice(0,1) if j==0 else slice(1,9)
        _,far = book._three(t,block,b,native[j+1],V[j+2])
        native_v3 = (b['weight']*child_H[ix3,:,None]).sum(1)/b['weight'].sum(1)
        error = max(error,curve.near(d3,native_v3-native_v3[:,2,None],
                                    'Compact vs native third-leg valuation',EPS))
        d = np.concatenate((independent,d3[:,:,None]),axis=-1)
        g,u,margin,winner,side,scores = vertices(d,block['h'],t.volume)
        error = max(error,curve.near(g,far['gain'],'Independent six vertices',EPS),
                    curve.near(u,far['vertex'],'Independent six absolute gains',EPS),
                    curve.near(native_v3[:,2],far['J'],'Original nested quote',EPS))
        require(np.array_equal((abs(g)>TOL)|(abs(u)>TOL),far['owner_out']),'#828 support classification')
        if original_three is not None:
            error = max(error,curve.near(d3,original_three['d3'][ix3],'Original #828 baseline third-leg valuation',EPS),
                        curve.near(g,original_three['gains'][ix3],'Original #828 baseline support',EPS))
        yield (3,j,d,block['h'],g,u,margin,winner,side,scores,far['eligible_F'],far['invalid'],far['old_out'],
               far['slack'],error)


def inspect(t,X,V,key,frozen):
    root = t.s.copy()
    delta = 2*t.m.p.shock_scales[3]
    try:
        for bit in (0,1):
            t.s = root.copy()
            t.s[3] -= bit*delta
            expected = audit._opening(t.m,key,frozen['starts'][bit])
            curve.near(t.s,expected,'Independent signed cash and stock opening',audit.ck.threshold('initial'))
            rebuilt = audit.arrival.b.states(t,V)
            for j,(signed,saved) in enumerate(zip(rebuilt,X,strict=True)):
                compare = saved.copy()
                compare[:,3] -= bit*delta*t.m.p.shock_persistence[3]**j
                curve.near(signed,compare,'Signed states and controls in original address order',EPS)
            yield key['sign']-bit, list(layers(t,rebuilt,V))
    finally:
        t.s = root


def flatten(entries, label, step, limit):
    records = []
    for sign,panels in entries:
        for n,j,d,h,g,u,margin,winner,side,scores,eligible,invalid,old_out,slack,error in panels:
            for k in range(8**j):
                for i,owner in enumerate(two.OWNERS):
                    score = scores[k,i]
                    old = abs(d[k,i,0])-h[k,i]*d[k,i,0]/limit
                    records.append(dict(parameter=label,log_step=step,collateral_sign=sign,contracts=n,
                                        layer=j,address=k,owner=owner,near_h=float(h[k,i]),limit=limit,
                                        d1=float(d[k,i,0]),d2=float(d[k,i,1]),
                                        d3=float(d[k,i,2]) if n==3 else '',margin=float(margin[k,i]),
                                        far_leg=int(winner[k,i]),far_side=int(side[k,i]),
                                        vertex_scores=' '.join(format(s,'.17g') for s in score),
                                        gain=float(g[k,i]),absolute_gain=float(u[k,i]),near_gain=float(old),
                                        eligible=int(eligible[k]),invalid=int(invalid[k]),inherited_two_out=int(old_out[k]),
                                        violation=int(abs(g[k,i])>TOL or abs(u[k,i])>TOL),
                                        slack=float(slack[k]),crosscheck=float(error)))
    return records


def summarize(records):
    blocks = {}
    for tag in LAYERS:
        n,j = map(int,tag.split('_'))
        selected = [r for r in records if (r['contracts'],r['layer'])==(n,j)]
        nodes = [r for r in selected if r['owner']==two.OWNERS[0]]
        failures = {tuple(r[k] for k in ('parameter','log_step','collateral_sign','address')) for r in selected
                    if r['violation'] or not r['eligible'] or r['invalid'] or r['inherited_two_out']}
        blocks[tag] = dict(nodes=len(nodes), passed=len(nodes)-len(failures),
                           ineligible=sum(1-r['eligible'] for r in nodes),invalid=sum(r['invalid'] for r in nodes),
                           inherited_two_out=sum(r['inherited_two_out'] for r in nodes),
                           near_max=max(abs(r['near_gain']) for r in selected),
                           slack=min(r['slack'] for r in nodes),crosscheck=max(r['crosscheck'] for r in nodes),
                           owners={owner:dict(min_margin=min(r['margin'] for r in selected if r['owner']==owner),
                                              max_gain=max(abs(r['gain']) for r in selected if r['owner']==owner),
                                              max_absolute_gain=max(abs(r['absolute_gain']) for r in selected if r['owner']==owner),
                                              violations=sum(r['violation'] for r in selected if r['owner']==owner))
                                   for owner in two.OWNERS})
    return blocks


def readout(lab):
    reference,old_pilot = ARCHIVE.reference(lab)
    folder = lab/'resolve736'
    previous = read(folder/'summary.json')
    curve_case = curve.folder(lab)/'lane0'/ARCHIVE.DAY
    snapshot = read(curve_case/'B.json')
    require(snapshot==read(curve_case/'A.json') and snapshot['code']==curve.signature()
            and snapshot['prior']==old_pilot and snapshot['result']['sha']==digest(curve_case/'direction.npz'),
            'Use #868 signed comparison, no new derivatives')
    study = lab.parent.parent
    stream = curve.s.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227','B',0,8)
    try:
        day,pair,j,t,(x,v),opening,_,key = next(stream)
    finally:
        stream.close()
    require((day,pair,j)==(ARCHIVE.DAY,0,1) and opening==reference['opening'], 'Only original #736 first pair')
    t.s = x[0][0].copy()
    with curve.s.tangent.parallel._single_thread(),curve.s.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        require(curve.s.par.values(t)==reference['result']['values'] and t.measure(x,v)['limit']<=TOL,
                'Original parameters and original D equilibrium')
        comparisons = curve.comparison(t,lab,x,np.asarray(snapshot['result']['total']))
        frozen = audit.freeze(t,x[0][0],key)
        base = flatten(inspect(t,x,v,key,frozen),'D',0.,t.volume)
        solved,receipts = [],[]
        for (name,step),case in zip(CASES,previous['cases'],strict=True):
            path = ARCHIVE.address(folder,name,step)
            trial = read(path/'trial.json')
            review = read(path/'review.json')
            require((case['parameter'],case['step'])==(name,step) and case['signed'] and case['numerical']
                    and case['receipt']==digest(path/'review.json'),'Signed #736 roster and receipt')
            X,V = ARCHIVE.original.load(path/'tree.npz',trial['sha'])
            with curve.shift(t,name,step,x[0][0]) as shifted:
                curve.near(X[0][0],shifted,'Identical #868 shifted root')
                checks = audit.verify(t,X,V,key,frozen,name,step)
                ARCHIVE.validate_signs(checks)
                require(all(a['passed'] for a in checks) and review['signed'],'Original nonlinear and cash gates')
                solved.extend(flatten(inspect(t,X,V,key,frozen),name,step,t.volume))
            receipts.append(dict(parameter=name,log_step=step,sha=trial['sha'],review=case['receipt'],
                                 peak=max(a['limit'] for a in checks)))
        require(curve.s.par.values(t)==reference['result']['values'] and np.array_equal(t.s,x[0][0]),'Restored D')
    combined = base+solved
    index = {(r['collateral_sign'],r['contracts'],r['layer'],r['address'],r['owner']):r['margin'] for r in base}
    for r in combined:
        k = tuple(r[key] for key in ('collateral_sign','contracts','layer','address','owner'))
        r['margin_change_vs_D'] = r['margin']-index[k]
    return combined,receipts,max(r['peak'] for r in comparisons.values())


def run(lab):
    out = (lab/'结构续验_20261230/估值资格/已解点').resolve()
    require(out.is_relative_to(lab) and not out.is_relative_to(ROOT),'Private output only')
    src = signature()
    all_rows,receipts,check = readout(lab)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'support.csv'
    if not path.exists():
        write_csv(path,all_rows)
    else:
        import csv
        with path.open(encoding='utf-8-sig',newline='') as file:
            require(list(csv.DictReader(file))==[{k:str(v) for k,v in row.items()} for row in all_rows],
                    'Exact replay of the private rows')
    receipt = out/'audit.json'
    record = dict(source=src,rows=len(all_rows),input=receipts,csv=digest(path))
    ARCHIVE.retained(receipt,record)
    public = dict(id=967,source=src,private=digest(receipt),nonlinear=len(receipts),collateral_twins=2,
                  baseline=summarize([r for r in all_rows if r['parameter']=='D']),
                  endpoints=summarize([r for r in all_rows if r['parameter']!='D']),
                  signed_nonlin=max(r['peak'] for r in receipts),comparison_error=check,delay=delay_reference())
    return dict(public,hash=seal(public))


def verify(z):
    require(z['id']==967 and z['source']==signature() and len(bytes.fromhex(z['private']))==32
            and z['hash']==seal({k:v for k,v in z.items() if k!='hash'}) and z['delay']==delay_reference()
            and z['nonlinear']==32 and z['collateral_twins']==2 and 0<=z['signed_nonlin']<=TOL
            and 0<=z['comparison_error']<=1.e-4,'Signed replay and separate delay record')
    for name,points in (('baseline',1),('endpoints',32)):
        measures = z[name]
        require(set(measures)==set(LAYERS),'Complete maturity gates')
        for tag,a in measures.items():
            n = 2*points*8**int(tag[-1])
            require(a['nodes']==n and 0<=a['passed']<=n and 0<=a['near_max']<=TOL
                    and 0<=a['crosscheck']<=EPS and np.isfinite(a['slack'])
                    and all(0<=a[k]<=n-a['passed'] for k in ('ineligible','invalid','inherited_two_out'))
                    and set(a['owners'])==set(two.OWNERS),'Baseline and endpoints by layer')
            for owner in a['owners'].values():
                require(0<=owner['violations']<=n-a['passed']
                        and np.isfinite(list(owner.values())).all()
                        and (owner['violations']>0)==(max(owner['max_gain'],owner['max_absolute_gain'])>TOL),
                        'Preserve signed owner support failures')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda value:Path(value).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Original local archives required to publish')
    result = run(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(result==read(PUBLIC),'Unchanged published aggregate')
    for tag,a in result['endpoints'].items():
        print(tag,a['passed'],a['nodes'],{k:v['min_margin'] for k,v in a['owners'].items()})
