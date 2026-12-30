"""#979. Exact states on #973's unchanged finite control submissions."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import dispatch_support_domain as domain, dispatch_support_pilot as finance
from . import dispatch_local_audit as native, dispatch_v2_residuals as labels
from . import live_timed_verify as recorded
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_support_transport_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_transport.py',
         domain.PUBLIC, finance.PUBLIC, Path(recorded.__file__), Path(labels.__file__),
         Path(native.__file__), Path(finance.book.__file__), Path(finance.third.__file__)]
TOL, STATE, EPS = domain.TOL, domain.STATE, domain.EPS
CURVE, MIX = domain.curve, domain.mix
STEPS, SIGNS = domain.STEPS, domain.SIGNS
FIXED_OBSERVATIONS = [0,1,3,4,5]
seal = domain.seal


def signature():
    r = read(REG)
    require(r['id']==979 and tuple(r['axes'])==domain.AXES and tuple(r['steps'])==STEPS
            and tuple(r['signs'])==SIGNS and r['openings']==domain.N and r['trials']==4*domain.N
            and r['gates']==dict(equations=TOL,state=STATE,matching=EPS,peak_working_set_bytes=domain.MEMORY_LIMIT),
            'Registered prior endpoints and original thresholds')
    return dict(files=seal(fingerprints(FILES)),domain=domain.signature(),finance=finance.signature())


def actual_prior(lab, receipt):
    archive = lab/'结构续验_20261230/估值资格/混合位移/result.json'
    require(digest(archive)==receipt['private'],'Exact #973 private archive')
    r = read(archive)
    require(r['source']==receipt['source'] and r['directions']==receipt['directions']
            and len(r['rows'])==len(r['values'])==4*domain.N,'Full originally submitted endpoints')
    records = {(row['day'],row['pair'],row['h'],row['sign']):(row,values)
               for row,values in zip(r['rows'],r['values'],strict=True)}
    require(len(records)==4*domain.N,'One archived point per registered signed address')
    return records


def exact(t,root,v):
    """Compare native eight-branch transport to an independently timed full path."""
    transported = CURVE.s.propagate(t,root,v)
    state = root[None,:].copy()
    gap = []
    for j,control in enumerate(v[:-1]):
        z = t.allocation(state,control)
        state = recorded.transition(t,state,z)[:,1::2].reshape(-1,t.ns)
        gap.append(CURVE.near(state,transported[j+1],'Independent dated forward transport',STATE))
    require(np.array_equal(transported[0],root[None,:]),'Original unchanged opening')
    return transported,gap


def group(row,leaf):
    if row in labels.STATIC:
        return 'static'
    if leaf:
        if row in labels.CELLS:
            return 'leaf_capacity'
        if row in ('target_free_stock_floor','target_consumption_D_cap'):
            return 'leaf_inventory_credit'
        if row.startswith(('target_entry','target_output','target_pressure')):
            return 'leaf_operation'
        return 'leaf_policy'
    if row.startswith('bond_'):
        return 'bond_euler'
    if row.startswith(('position_','futures_')):
        return 'near_quotes'
    if row.startswith(('shadow_','investment')):
        return 'construction_values'
    if row in labels.CELLS or row.startswith(('activity_', 'ore_carry')) or row=='output':
        return 'physical_production'
    return 'orders_inventory_plan'


def row_peak(values,names):
    require(values.ndim==2 and values.shape[1]==len(names) and np.isfinite(values).all(),
            'Finite original projected equation matrix')
    magnitude = abs(values)
    i,j = np.unravel_index(np.argmax(magnitude),values.shape)
    columns = magnitude.max(0)
    return dict(peak=float(magnitude[i,j]),row=names[j],address=int(i),
                failed={k:float(x) for k,x in zip(names,columns,strict=True) if x>TOL})


def residuals(t,x,v):
    """Same raw/scaled rows as t.measure, retain the row and address of each peak."""
    detail,transitions = [],[]
    z = t.allocation(x[0],v[0])
    for j in range(4):
        child = t.allocation(x[j+1],v[j+1])
        equations = [t.equations(x[j],z,child,scaled) for scaled in (False,True)]
        detail.append({k:row_peak(r,labels.ROWS) for k,r in zip(('raw','scaled'),equations,strict=True)})
        transitions.append(float(abs(x[j+1]-t.move(x[j],z).reshape(-1,t.ns)).max()))
        z = child
    scaled = t.residual(x[-1],v[-1])
    raw = scaled.copy()
    raw[:,1] *= t.m.c0.wage
    raw[:,2] *= t.m.c0.output
    detail.append(dict(raw=row_peak(raw,labels.LEAF),scaled=row_peak(scaled,labels.LEAF)))
    return detail,transitions


def levels(detail):
    return [[a[k]['peak'] for a in detail] for k in ('raw','scaled')]


def failed_groups(detail):
    return sorted({group(row,j==4) for j,a in enumerate(detail) for block in a.values() for row in block['failed']})


def stock_change(t,affine,moved,v,target):
    """At fixed controls only the stored previous order moves survey stock."""
    m = t.m
    coefficient = m.e*m.late/m.loss+m.pickup_r
    pieces = []
    for j in (target-1,target):
        base = t.allocation(affine[j],v[j])['plant_stock']
        pieces.append(np.log1p(coefficient*(moved[j][:,5]-affine[j][:,5])/base))
    return pieces[1]-np.repeat(pieces[0],8)


def quotation(t,x,v,key,frozen):
    """Full original signed native audit before either extension can qualify."""
    before = t.s
    rows = []
    try:
        for side,start in enumerate(frozen['starts']):
            sign = key['sign']-side
            t.s = start.copy()
            current = x if side==0 else CURVE.s.propagate(t,start,v)
            if side:
                for j,(a,b) in enumerate(zip(x,current,strict=True)):
                    expected = a.copy()
                    expected[:,3] -= 2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
                    CURVE.near(b,expected,'Independent collateral root',STATE)
            audit = native._sign(t,current,v,key,sign,start)
            check = dict(sign=sign,native=audit['passed'],failed=audit['failed'],bad=audit['bad'],
                         peak=audit['limit'],quotes=None,passed=False)
            if audit['passed']:
                book = {}
                for n,j,_,_,g,u,_,_,_,_,eligible,invalid,older,slack,error in finance.layers(t,current,v):
                    refuse = np.any((abs(g)>TOL)|(abs(u)>TOL),axis=1)
                    fail = ~eligible | invalid | older | refuse
                    book[f'{n}_{j}'] = dict(failed=np.flatnonzero(fail).tolist(),eligible=int(eligible.sum()),
                                            raw_gain=float(abs(u).max()),normalized_gain=float(abs(g).max()),
                                            slack=float(slack.min()),check=error)
                check['quotes'] = book
                check['passed'] = all(not g['failed'] for g in book.values())
            rows.append(check)
    finally:
        t.s = before
    return rows


def trial(t,x,v,affine,step,vector,target,faces,key,frozen,prior):
    before,observations = prior
    allowed = tuple(q.tobytes() for q in v)
    with domain.shift(t,step*vector):
        moved,independent = exact(t,x[0][0],v)
        old,old_transition = residuals(t,affine,v)
        new,new_transition = residuals(t,moved,v)
        old_raw,old_scaled = levels(old)
        raw,scaled = levels(new)
        for k,a in (('raw',old_raw),('scaled',old_scaled),('transition',old_transition)):
            CURVE.near(a,before[k],f'Archived #973 {k}',EPS)
        prior_switch = domain.positions(faces,CURVE.s.obs.faces(t,affine,v))
        switch = domain.positions(faces,CURVE.s.obs.faces(t,moved,v))
        require(prior_switch==before['switches'] and domain.certify(old_raw,old_scaled,old_transition,prior_switch)==before['flags'],
                'Identical #973 address and classification')
        original_obs = domain.sample6(CURVE.observe(t,affine,v,target))
        updated = domain.sample6(CURVE.observe(t,moved,v,target))
        CURVE.near(original_obs,observations,'Same #973 six observations',EPS)
        difference = updated-original_obs
        fixed = difference[:,FIXED_OBSERVATIONS]
        CURVE.near(fixed,np.zeros_like(fixed),'No path effect on fixed five observations',EPS)
        proof = CURVE.near(difference[:,2],stock_change(t,affine,moved,v,target),'Independent stock difference',EPS)
        gate = domain.certify(raw,scaled,new_transition,switch)
        audit = quotation(t,moved,v,key,frozen) if gate['usable'] else None
    require(tuple(q.tobytes() for q in v)==allowed,'Same controls throughout, no projection')
    return dict(old=old,new=new,old_transition=old_transition,new_transition=new_transition,
                old_flags=before['flags'],flags=gate,old_switches=prior_switch,switches=switch,
                state_delta=[float(abs(a-b).max()) for a,b in zip(moved,affine,strict=True)],
                independent=independent,obs_peak=abs(difference).max(0).tolist(),
                stock_min=float(difference[:,2].min()),stock_max=float(difference[:,2].max()),
                stock_sse=float(difference[:,2]@difference[:,2]),stock_rows=len(difference),stock_check=proof,
                stock_delta=difference[:,2].tolist(),audit=audit,
                ready=audit is not None and all(a['passed'] for a in audit))


def run_points(lab,base,other,month,vectors,rosters,previous):
    day,pair,j,t,(x,v),stamp,ratio,key = base
    require((day,pair,j,stamp,ratio,key)==(*other[:3],*other[5:]) and
            all(np.array_equal(a,b) for a,b in zip(x+v,other[4][0]+other[4][1],strict=True)),
            'Original A/B base states, controls and opening')
    folder = CURVE.folder(lab)/f'lane{pair}'/day
    require(digest(folder/'A.json')==digest(folder/'B.json')==rosters[pair][month], 'Paired #868 receipt')
    row = read(folder/'A.json')
    archive = folder/'direction.npz'
    require((row['day'],row['lane'])==(day,pair) and digest(archive)==row['result']['sha'],'Original five-layer directions')
    with np.load(archive,allow_pickle=False) as saved, CURVE.s.model.installed(t,'both'), np.errstate(all='raise',under='ignore'):
        t.s = x[0][0].copy()
        frozen = native.freeze(t,x[0][0],key)
        faces = CURVE.s.obs.faces(t,x,v)
        for h,vector in zip(STEPS,vectors,strict=True):
            idx = 2*np.array([CURVE.NAMES.index(name) for name in domain.AXES])+CURVE.STEPS.index(h)
            dx,dv = ([domain.combination(saved[f'{kind}{i}'],idx,vector) for i in range(5)] for kind in 'xv')
            require(not np.any(dx[0]),'No changed opening coordinate')
            for s in SIGNS:
                A,V = (CURVE.s.moved(y,b,s*h) for y,b in ((x,dx),(v,dv)))
                p = trial(t,x,V,A,s*h,vector,j,faces,key,frozen,previous[day,pair,h,s])
                yield dict(day=day,pair=pair,h=h,sign=s,**p)


def peak_counts(rows,field):
    hit = Counter()
    for r in rows:
        for j,layer in enumerate(r[field]):
            for side,a in layer.items():
                if a['peak']>TOL:
                    hit[f"{side}:{j}:{a['row']}"] += 1
    return dict(sorted(hit.items()))


def aggregate(rows):
    q = [r for r in rows if r['audit'] is not None]
    sums = {k:{z:sum(r[k][z] for r in rows) for z in rows[0][k]} for k in ('old_flags','flags')}
    maxima = {k:{side:[max(r[k][j][side]['peak'] for r in rows) for j in range(5)] for side in ('raw','scaled')}
              for k in ('old','new')}
    failures = {k:dict(sorted(Counter(g for r in rows for g in failed_groups(r[k])).items())) for k in ('old','new')}
    changed = {}
    for key in ('old_switches','switches'):
        names = Counter()
        for r in rows:
            names.update({name:len(address) for name,address in r[key].items()})
        changed[key] = dict(sorted(names.items()))
    return dict(n=len(rows),counts=sums,maxima=maxima,failures=failures,
                peak_rows={k:peak_counts(rows,k) for k in ('old','new')},activity=changed,
                physical_audited=len(q),physical_passed=sum(all(z['native'] for z in r['audit']) for r in q),
                quotes_audited=sum(all(z['quotes'] is not None for z in r['audit']) for r in q),
                ready=sum(r['ready'] for r in rows),
                changed_switch_locations=sum(r['old_switches']!=r['switches'] for r in rows),
                transition={k:[max(r[k][i] for r in rows) for i in range(4)] for k in ('old_transition','new_transition','independent')},
                peak_state=max(max(r['state_delta']) for r in rows),
                peak_obs=np.max([r['obs_peak'] for r in rows],axis=0).tolist(),
                stock_range=[min(r['stock_min'] for r in rows),max(r['stock_max'] for r in rows)],
                stock_rms=(sum(r['stock_sse'] for r in rows)/sum(r['stock_rows'] for r in rows))**.5,
                stock_check=max(r['stock_check'] for r in rows))


def windows(rows,ref):
    groups = dict(full=MIX.DAYS,late=MIX.DAYS[8:],timed=tuple(d for d,a in zip(MIX.DAYS,ref['audit'],strict=True) if a))
    out = {}
    for h in STEPS:
        for k,days in groups.items():
            sample = [r for r in rows if r['h']==h and r['day'] in days]
            require(len(sample)==16*len(days),'Full original selection, no missing address')
            n = sum(r['ready'] for r in sample)
            out[f'{h}_{k}'] = dict(ready=n,total=len(sample),complete=n==len(sample))
    return out


def build(lab):
    root = (lab/'结构续验_20261230/估值资格/精确前推').resolve()
    require(lab.resolve()==lab and root.is_relative_to(lab) and not root.is_relative_to(ROOT),'Private receipt only')
    src = signature()
    prior = read(domain.PUBLIC)
    domain.verify(prior)
    finance.verify(read(finance.PUBLIC))
    previous = actual_prior(lab,prior)
    ref,vectors,rosters,_ = domain.inputs(lab)
    require([v.tolist() for v in vectors]==prior['directions'],'Exactly the registered mixed direction')
    study = lab.parent.parent
    streams = [CURVE.s.inputs.stream(study/'交付与存量_20261226',study/'交付与货权_20261227',side,0,1) for side in 'AB']
    rows = []
    for index,(base,other) in enumerate(zip(*streams,strict=True)):
        month,pair = divmod(index,8)
        require((base[0],base[1])==(MIX.DAYS[month],pair),'Whole original dated opening order')
        rows.extend(run_points(lab,base,other,month,vectors,rosters,previous))
        if pair==7:
            print(base[0],len(rows),sum(r['ready'] for r in rows),domain.memory_gate(),flush=True)
    require(len(rows)==4*domain.N,'Complete endpoint roster')
    reports = {f'{h}_{s:+d}':aggregate([r for r in rows if (r['h'],r['sign'])==(h,s)]) for h in STEPS for s in SIGNS}
    path = root/'paired.json'
    payload = dict(source=src,prior=prior['private'],rows=rows)
    if not path.exists():
        write_json(path,payload)
    require(seal(read(path))==seal(payload),'Stable private output')
    print('peak working set bytes',domain.memory_gate(),flush=True)
    body = dict(id=979,source=src,private=digest(path),n=len(rows),steps=list(STEPS),panels=reports,
                windows=windows(rows,ref),original_decision=prior['decision'],misselection_computed=False)
    return dict(body,sha=seal(body))


def verify(result):
    prior = read(domain.PUBLIC)
    require(result['id']==979 and result['source']==signature() and len(bytes.fromhex(result['private']))==32
            and result['sha']==seal({k:v for k,v in result.items() if k!='sha'}) and result['n']==4*domain.N
            and result['steps']==list(STEPS) and result['original_decision']==prior['decision']
            and not result['misselection_computed'],'Recorded transport and unchanged original decision')
    require(set(result['panels'])=={f'{h}_{s:+d}' for h in STEPS for s in SIGNS},'Original signed endpoints')
    for key,b in result['panels'].items():
        require(b['n']==domain.N and b['counts']['old_flags']==prior['panels'][key]['counts']
                and 0<=b['ready']<=b['quotes_audited']<=b['physical_passed']<=b['physical_audited']
                ==b['counts']['flags']['usable']<=domain.N
                and max(b['transition']['independent'])<=STATE and max(b['transition']['new_transition'])<=STATE
                and len(b['peak_obs'])==6 and max(b['peak_obs'][i] for i in FIXED_OBSERVATIONS)<=EPS,
                'Independent transition, mechanically fixed observations and nested gates')
    require(set(result['windows'])=={f'{h}_{w}' for h in STEPS for w in MIX.WINDOWS},'All original window gates')
    for key,a in result['windows'].items():
        require(0<=a['ready']<=a['total']==MIX.WINDOWS[key.split('_')[1]]*16 and a['complete']==(a['ready']==a['total']),
                'Only a complete original window can be referred for scoring')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Authorized complete replay for publication')
    with CURVE.s.tangent.parallel._single_thread():
        result = build(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(read(PUBLIC)==result,'Signed portable aggregation')
    print(result['windows'])
