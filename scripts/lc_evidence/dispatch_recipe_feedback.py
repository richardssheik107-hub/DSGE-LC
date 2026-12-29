"""#921. Fixed-parent feedback, seven single backward passes and one signed cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gc
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np

from scripts.lc_evidence import dispatch_hours_weights as prev
from scripts.lc_evidence.record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_recipe_feedback_20261230.json'
PUBLIC = VERIFY/REG.name
h, tr, old = prev.h, prev.h.tr, prev.old
parallel, tp = tr.parallel, tr.tp
CHECK = list(dict.fromkeys([REG,prev.PUBLIC,*prev.FILES,*h.FILES]))
FILES = [REG,prev.PUBLIC,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_recipe_feedback.py']
NEW = (0,1,2,4,5,6,7)
TOL = 1.e-8
peak, canonical = old.peak, tr.canonical


def destination(lab):
    out = lab/'结构续验_20261230'/'父子联立'/'联核'
    require(lab.is_absolute() and out.resolve()==out and not out.is_relative_to(ROOT),'Private output')
    return out


def registration():
    doc = read(REG)
    a = doc['inputs']
    require(doc['id']==921 and doc['tolerance']==TOL and doc['protection']==1.e-12 and
            doc['sweep']==dict(children=list(NEW),reuse=3,depth=6,workers=4,parity_per_child=12,
                               reserve=tr.MEMORY,shared_bytes=tr.SHARED,root_bytes=55296) and
            digest(prev.PUBLIC,True)==a['receipt916'] and digest(tr.PUBLIC,True)==a['receipt882'] and
            read(tr.PUBLIC)['result']['controls']==a['anchors'] and
            read(tr.PUBLIC)['result']['slope_cache']==a['cache'],'Frozen #921 scope and controls')
    prev.verify(read(prev.PUBLIC))
    return a


def kernel():
    # The pre-run private driver and this file share this exact acquisition prefix.
    body = Path(__file__).read_text(encoding='utf8').split('\n# END ACQUISITION')[0]
    return canonical(dict(code=body,sources=fingerprints(CHECK)))


def cached(lab,source):
    folder = lab/'transport882'
    doc = read(folder/'complete.json')
    require(digest(folder/'complete.json')==source['cache'] and
            doc['header']['base']['source']==source['anchors'] and doc['header']['child']==3 and
            doc['counts']==dict(workers=4,shared_bytes=tr.SHARED,updates=1,parity_blocks=12) and
            digest(folder/'H0.npy')==doc['files'][0],'Signed #882 root only')
    return slope(np.load(folder/'H0.npy',allow_pickle=False))


def slope(array):
    require(array.shape==(1,32,27) and array.dtype==np.float64 and np.isfinite(array).all(),
            'One finite root derivative')
    return array.copy()


def witness(lab,k):
    root = lab.parent.parent/'交付与货权_20261227'
    head = read(root/'runs670/child0/registration.json')['initial']['parent']
    earlier = read(old.prior.parent.PUBLIC)['children']
    renewed = read(old.prior.PUBLIC)['updated']
    file,sha,_ = old.child_source(root,lab,k,head,earlier,renewed)
    limit = earlier[k]['maximum'] if k<4 else renewed[k-4]['final']
    return file,sha,limit


def tree(t,lab,k,y,w):
    file,sha,limit = witness(lab,k)
    require(tr.streamed(file)==sha and limit<=TOL,'Same accepted continuation')
    t.s = y[k].copy()
    if k<4:
        X,V = old.prior.six.load(file,sha)
    else:
        V = h.kernel.controls(file,sha)
        X,V = t.init(6,V)
    parallel._layout(t,X,V)
    require(np.array_equal(X[0][0],y[k]) and np.array_equal(V[0][0],w[k]) and
            t.measure(X,V)['limit']==limit,'Inherited opening, original controls, full residual')
    return X,V,dict(child=k,tree=sha,limit=limit,opening=old.src._array_sha(y[k],w[k]))


def released(name):
    try:
        other = shared_memory.SharedMemory(name=name,create=False)
    except FileNotFoundError:
        return True
    other.close()
    return False


@contextmanager
def arena(t,lab,out):
    free = tr.memory()
    size,dims = parallel.deep.layout(t,6)
    require(size==tr.SHARED and free>=tr.MEMORY,'Require 4 GiB free before allocating shared blocks')
    area = shared_memory.SharedMemory(create=True,size=size)
    name = area.name
    try:
        write_json(out/'arena.json',dict(name=name,free=free,shared=size))
        base = lab.parent.parent/'交付与存量_20261226'
        args = (base,'both',parallel._signature(t),6,name)
        blocks = parallel.deep.access(area,dims)
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn'),
                                 initializer=tp._initialize,initargs=args) as pool:
            yield pool,blocks
    finally:
        try:
            area.close()
        finally:
            area.unlink()
        gone = released(name)
        write_json(out/'release.json',dict(name=name,released=gone))
        require(gone,'The one owned shared arena must be absent after shutdown')


def single(pool,blocks,t,lab,k,y,w,out):
    tr.log('checking accepted child',k)
    X,V,row = tree(t,lab,k,y,w)
    write_json(out/f'begin{k}.json',row)
    tr.log('once-only backward',k)
    step = parallel.deep.backward(pool,t,blocks,X,V)
    count = parallel._parity(t,blocks,6,t.block)
    H = slope(step[0][1])
    del step,X,V
    require(count==12,'Canonical first and last block at every layer')
    path = out/f'H{k}.npy'
    with path.open('xb') as f:
        np.save(f,H,allow_pickle=False)
    require(np.array_equal(slope(np.load(path,allow_pickle=False)),H),'Durable root only')
    write_json(out/f'done{k}.json',dict(**row,parity=count,sha=digest(path)))
    tr.log('saved and compared',k,count)


def acquire(lab):
    out = destination(lab)
    source = registration()
    require(not PUBLIC.exists() and not any(out.glob('*.json')) and not any(out.glob('*.npy')),
            'Only a new experiment may acquire derivatives. Never rerun interrupted work.')
    cached(lab,source)
    code = kernel()
    t,x,v,y,w,_,_,proof,_,seal = old.archive(lab,'A')
    require(seal==source['anchors'],'Accepted #722 controls')
    with parallel._single_thread(),parallel.model.installed(t,'both'),tp.terminal(t),np.errstate(
            all='raise',under='ignore'):
        for i,sign in enumerate(old.SIGNS):
            ctx = old.patch.renew._context(t,x,y,v,sign)
            require(old.patch.renew._evaluate(t,ctx,v,w,sign)==proof['renewed'][i],'#722 parent')
        gc.collect()
        tr.log('bytes available',tr.memory())
        require(tr.memory()>=tr.MEMORY,'Insufficient free physical memory')
        write_json(out/'start.json',dict(code=code,source=source))
        try:
            with arena(t,lab,out) as (pool,blocks):
                for k in NEW:
                    single(pool,blocks,t,lab,k,y,w,out)
                    gc.collect()
            require(kernel()==code,'Acquisition code and inputs unchanged')
            write_json(out/'complete.json',dict(code=code,done=[digest(out/f'done{k}.json') for k in NEW],
                       release=digest(out/'release.json'),arena=digest(out/'arena.json')))
        except BaseException as exc:
            write_json(out/'stopped.json',dict(error=type(exc).__name__,reason=str(exc)))
            raise
    tr.log('complete, shared area released')

# END ACQUISITION

UNITS = ('raw','scaled')
CASES = ('single','mixed','linear')
ORDERS = tuple((e,s) for e in 'AB' for s in (9,8))
PHYSICAL = ('a_sc','a_mica','a_salt','q')


def check_release(arena_record,release):
    name = arena_record['name']
    require(isinstance(name,str) and name and arena_record['free']>=tr.MEMORY and
            arena_record['shared']==tr.SHARED and release==dict(name=name,released=True),
            'One released arena and four GiB initial reserve')


def derivatives(lab,source,y,w):
    out = destination(lab)
    code = kernel()
    require(read(out/'start.json')==dict(code=code,source=source) and
            not (out/'stopped.json').exists() and
            read(out/'complete.json')==dict(code=code,done=[digest(out/f'done{k}.json') for k in NEW],
                       release=digest(out/'release.json'),arena=digest(out/'arena.json')),
            'Completed original once-only acquisition')
    check_release(read(out/'arena.json'),read(out/'release.json'))
    for stem,ext in [('begin','json'),('done','json'),('H','npy')]:
        require({p.name for p in out.glob(f'{stem}*.{ext}')}=={f'{stem}{k}.{ext}' for k in NEW},
                'Complete and disjoint derivative receipts')
    values = {3:cached(lab,source)}
    for k in NEW:
        file,sha,limit = witness(lab,k)
        path = out/f'H{k}.npy'
        row = dict(child=k,tree=sha,limit=limit,opening=old.src._array_sha(y[k],w[k]))
        require(tr.streamed(file)==sha and limit<=TOL and row==read(out/f'begin{k}.json') and
                read(out/f'done{k}.json')==dict(**row,parity=12,sha=digest(path)),
                'Control archive, ordered root and block parity')
        values[k] = slope(np.load(path,allow_pickle=False))
    return np.concatenate([values[k] for k in range(8)])


def candidates(H,old_w,shift,local,true):
    require(H.shape==(8,32,27) and H.dtype==np.float64 and old_w.shape==local.shape==(8,32)
            and true.shape==(1,32) and shift.shape==(8,27) and peak(shift-shift[3])<1.e-12 and
            np.isfinite(H).all() and np.isfinite(true).all() and peak(shift)>0.,
            'All eight physical addresses and the same endogenous displacement')
    predicted = old_w+np.einsum('ijk,ik->ij',H,shift)
    require(np.isfinite(predicted).all(),'Finite linear predictions')
    return dict(single=h.add_child(local,true),mixed=h.add_child(predicted,true),linear=predicted)


def interface(t,ctx,v,w):
    # At the child, keep only switches knowable without its own successors.
    x,z,y,kept,*_ = ctx
    f = t.allocation(kept,w)
    parent = tr.local.obs._layer(t,x,v,z,f)
    m = t.m
    scale = np.r_[m.other,m.ded*m.mix]*m.c0.q
    collateral = f['bond_price']*f['next_bonds'][:,3]-f['collateral']*f['spot']*abs(f['h'][:,2])
    child = dict(capacity=f['space']/scale<=f['mult']/m.c0.spot,flex=f['ds']>m.c0.flexible,
                 rush=f['hurry']>0.,collateral=collateral<=0.)
    return {**{'child_'+k:a for k,a in child.items()},**parent}


def impact(t,ctx,v,w,sign):
    x,z,y,kept,*_ = ctx
    p = t.m.p
    check = old.patch.renew._evaluate(t,ctx,v,w,sign)
    require(check['sign']==sign and check['branches']==16,'Parent sign and all branches')
    a = t.allocation(y,np.repeat(w,2,axis=0))
    require(all(peak(a[key][::2]-a[key][1::2])<1.e-12
                for key in (*PHYSICAL,'spot','consumption')),'Signed pair compression')
    m = p.beta*(z['consumption']/a['consumption'])**np.array(p.gamma)
    prob = t.m.prob
    debt = z['bond_price'][0]
    gap = debt-prob@m
    slack = z['next_bonds'][:,2]-p.debt_floors[2]
    physical,proof = prev.geometry(t,z,y,a)
    gain = a['spot']-z['forward'][0]
    quote = float(prob@(m[:,3]*gain))
    other = np.arange(16)//2!=3
    seven = float(prob[other]@m[other,1])
    payoff = float(prob[other]@(m[other,3]*gain[other]))
    units = {}
    err = 0.
    for unit in UNITS:
        scaled = unit=='scaled'
        r = np.asarray(check[unit+'_rows'])
        eq = gap.copy()/(p.beta if scaled else 1.)
        eq[2] = tr.local.live_credit.euler(slack,eq[2:3],t.m.c0.output,p.beta,scaled)[0]
        err = max(err,peak(r-t.residual(x,v,w,scaled)[0]),peak(eq-r[6:10]))
        if not scaled:
            err = max(err,peak(physical-r[[7,21,22,23,18]]))
        units[unit] = dict(peak=peak(r),E35=peak(r[6:10]),row=int(abs(r).argmax()),
                           rows=r.tolist())
    require(err<1.e-10 and abs(seven-float(proof['mass'])+gap[1])<1.e-12,
            'Direct residual, E35, conditional mass and four physical rows')
    ledgers = tr.accounting(t,y,a)
    fields = ['consumption','q','forward','spot','bond_price','output']
    minimum = min(float(a[key].min()) for key in fields)
    physical = np.column_stack([a[k][1::2] for k in PHYSICAL])
    return dict(**units,producer_seven=seven,finance_seven=payoff,payoff=quote,
                excess=float(proof['excess']),separated=bool(proof['excess']>0),
                error=err,ledgers=ledgers,minimum=minimum,passed=bool(check['passed']),
                valid=bool(not check['bad'] and minimum>0. and ledgers['bounds']<=TOL),
                failed=sorted(check['failed']),bad=sorted(check['bad']),physical=physical.tolist())


def contrast(ref,row):
    change = np.asarray(row['physical'])-np.asarray(ref['physical'])
    dmass = row['producer_seven']-ref['producer_seven']
    dvalue = row['finance_seven']-ref['finance_seven']
    before = ref['raw']['rows'][7]
    after = row['raw']['rows'][7]
    require(peak(change[3])==0. and abs(before-after-dmass)<1.e-12 and
            abs(row['payoff']-ref['payoff']-dvalue)<1.e-12,'Only seven changed, original weights')
    return dict(producer_change=dmass,producer_needed=before,producer_shortfall=after,
                payoff_change=dvalue,payoff_needed=-ref['payoff'],payoff_shortfall=-row['payoff'],
                activation=peak(change[:,:3]),output=peak(change[:,3]))


def eligible(row):
    s,r = row['single'],row['mixed']
    return bool(not r['separated'] and row['change']['producer_change']>0 and r['valid']
                and not row['switches']['mixed'] and not row['from_origin']['mixed'] and
                all(r[u]['peak']<s[u]['peak'] for u in UNITS))


def paired(t,x,v0,y0,w0,H,v,w,true,ed,sign,r):
    origin = old.patch.renew._context(t,x,y0,v0,sign)
    y = old.advance(t,x,v)
    ctx = old.patch.renew._context(t,x,y,v,sign)
    d = y-y0
    require(peak(ctx[3]-origin[3]-d)<1.e-12,'Identical collateral displacement')
    sets = candidates(H,w0,d,w,true)
    reference = interface(t,ctx,v,sets['single'])
    earlier = interface(t,origin,v0,w0)
    result = dict(ed=ed,sign=sign,shift=peak(d),single_error=peak(sets['linear'][3]-true[0]),
                  switches={},from_origin={})
    for key,policy in sets.items():
        result[key] = impact(t,ctx,v,policy,sign)
        flags = interface(t,ctx,v,policy)
        result['switches'][key] = tr.local.changes(reference,flags)
        result['from_origin'][key] = tr.local.changes(earlier,flags)
    result['change'] = contrast(result['single'],result['mixed'])
    for unit in UNITS:
        s,m,l = (result[k][unit] for k in CASES)
        require(abs(s['peak']-r['feedback'][unit]['limit'])<1.e-12 and
                s['row']==r['feedback'][unit]['row'] and
                abs(s['E35']-r['feedback'][unit]['E35'])<1.e-12,'Matched signed #915 feedback')
        result[unit+'_error'] = peak(np.subtract(l['rows'],m['rows']))
        result[unit+'_bond_error'] = peak(np.subtract(l['rows'][6:10],m['rows'][6:10]))
    require(result['single']['separated'] and result['change']['producer_needed']>0,
            'Positive #916 exclusion control')
    result['consider'] = eligible(result)
    return result


def rows(lab,source):
    prior,anchors = prev.registration()
    book,head,children,review = prev.private(lab,prior,anchors)
    require(len(review)==4,'Two complete histories and collateral signs')
    results = []
    H = identity = None
    for ed in 'AB':
        t,x,v0,y0,w0,_,_,_,_,seal = old.archive(lab,ed)
        path = book/(ed+'.npz')
        require(seal==head['old']['source']==source['anchors'] and
                digest(path)==read(path.with_suffix('.json'))['controls'],'Matched subjects')
        with np.load(path,allow_pickle=False) as f:
            v,w = f['v'],f['w']
        with parallel.model.installed(t,'both'),tp.terminal(t),np.errstate(all='raise',under='ignore'):
            model = (parallel._signature(t),old.src._array_sha(x,v0,y0,w0))
            if ed=='A':
                identity = model
                H = derivatives(lab,source,y0,w0)
                require(H.nbytes==55296 and old.src._array_sha(v,w)==head['fixed'] and
                        old.src._array_sha(old.advance(t,x,v)[3:4])==head['opening'],
                        'Only the signed corrected parent of #915')
                prediction = tr.transfer(H[3:4],w0[3:4],y0[3:4],old.advance(t,x,v)[3:4])
                require(h.match(t,x,v,h.add_child(w,prediction))==prior['initial_feedback'],
                        'Exactly the #915 child-3 linear initial feedback')
            require(identity==model,'Same #722 states, policy and equations across editions')
            for sign in old.SIGNS:
                prev.parent(t,x,v,w,children,sign,ed,review[len(results)],prior)
                item = paired(t,x,v0,y0,w0,H,v,w,children[0],ed,sign,prior)
                results.append(item)
    return H,results


def interval(values):
    a = np.asarray(list(values),float)
    require(a.shape==(4,) and np.isfinite(a).all(),'Complete paired range')
    return [float(a.min()),float(a.max())]


def summary(results):
    require(tuple((r['ed'],r['sign']) for r in results)==ORDERS,'Both editions, both signs once')
    for left,right in zip(results[::2],results[1::2],strict=True):
        for key in CASES:
            for unit in UNITS:
                require(left[key][unit]==right[key][unit],'Exact parent rows across collateral signs')
    fields = ('shift','single_error','raw_error','scaled_error','raw_bond_error','scaled_bond_error')
    ranges = {k:interval(r[k] for r in results) for k in fields}
    ranges.update({k:interval(r['change'][k] for r in results) for k in results[0]['change']})
    metrics = {}
    for key in CASES:
        points = [r[key] for r in results]
        table = dict(passed=sum(z['passed'] for z in points),domain=sum(z['valid'] for z in points),
                     separated=sum(z['separated'] for z in points),
                     signed_gap=interval(z['excess'] for z in points),
                     positive_minimum=min(z['minimum'] for z in points),
                     ledger_max={k:max(z['ledgers'][k] for z in points) for k in points[0]['ledgers']},
                     crosscheck=max(z['error'] for z in points),
                     switch_counts={k:interval(sum(r[k][key].values()) for r in results)
                                    for k in ('switches','from_origin')},
                     failures=sorted(set().union(*(set(z['failed']+z['bad']) for z in points))))
        for unit in UNITS:
            table[unit] = dict(peak=interval(z[unit]['peak'] for z in points),
                               E35=interval(z[unit]['E35'] for z in points),
                               rows=sorted({z[unit]['row'] for z in points}))
        metrics[key] = table
    return dict(checked=len(results),cases=metrics,ranges=ranges,
                consider=sum(eligible(r) for r in results),
                decision='review_only' if all(eligible(r) for r in results) else 'stop',
                nonlinear_solves=0,backwards=len(NEW),reused=1,parity=len(NEW)*12,
                released=True,root_bytes=55296)


def replay(lab):
    source = registration()
    lab = lab.resolve()
    out = destination(lab)
    H,results = rows(lab,source)
    aggregate = summary(results)
    proof = dict(acquisition=digest(out/'complete.json'),roots=old.src._array_sha(H),results=results)
    if not (out/'evidence.json').exists():
        require(not PUBLIC.exists(),'Do not replace a lost private record')
        write_json(out/'evidence.json',proof)
    require(read(out/'evidence.json')==proof,'Private measurements unchanged')
    return dict(id=921,sha256_lf=fingerprints(FILES),source=source,kernel=kernel(),
                private=digest(out/'evidence.json'),aggregate=aggregate,aggregate_sha256=canonical(aggregate))


def bounds(pair):
    require(type(pair) is list and len(pair)==2 and all(type(x) in (float,int) and np.isfinite(x)
            for x in pair) and pair[0]<=pair[1],'Finite ascending interval')
    return pair


def validate(a):
    require(a['checked']==4 and a['nonlinear_solves']==0 and a['backwards']==7 and a['reused']==1
            and a['parity']==84 and a['released'] is True and a['root_bytes']==55296 and
            set(a['cases'])==set(CASES) and a['consider'] in range(5) and
            a['decision']==('review_only' if a['consider']==4 else 'stop'),
            'Seven once-only sweeps and separate single-branch control')
    for key,z in a['cases'].items():
        require(all(type(z[k]) is int and 0<=z[k]<=4 for k in ('passed','domain','separated'))
                and z['passed']<=z['domain'] and 0<=z['crosscheck']<1.e-10 and
                all(np.isfinite(u) and u>=0. for u in z['ledger_max'].values()) and
                all(bounds(v)[0]>=0. for v in z['switch_counts'].values()),'Domain and parent coverage')
        gap = bounds(z['signed_gap'])
        require((gap[0]>0)==(z['separated']==4) and (gap[1]<=0)==(z['separated']==0),
                'Strict signed support decision')
        for unit in UNITS:
            q = z[unit]
            require(q['rows'] and all(type(i) is int and 0<=i<32 for i in q['rows'])
                    and 0<=bounds(q['E35'])[0]<=bounds(q['peak'])[0] and q['E35'][1]<=q['peak'][1]
                    and (q['peak'][0]<=TOL or z['passed']==0),'Original and scaled maxima')
    s,m = (a['cases'][k] for k in ('single','mixed'))
    r = {k:bounds(v) for k,v in a['ranges'].items()}
    require(s['separated']==4 and s['passed']==0 and s['raw']['rows']==[7] and s['scaled']['rows']==[23]
            and r['shift'][0]>0 and r['producer_needed'][0]>0 and r['payoff_needed'][0]>0 and
            0<=r['raw_bond_error'][1]<=r['raw_error'][1] and
            0<=r['scaled_bond_error'][1]<=r['scaled_error'][1],'Conditional #915 and #916 controls')
    clear_stop = (m['separated']==4 or r['producer_change'][1]<=0. or m['domain']==0 or
                  any(v[0]>0 for v in m['switch_counts'].values()) or
                  any(m[u]['peak'][0]>=s[u]['peak'][1] for u in UNITS))
    all_clear = (m['separated']==0 and r['producer_change'][0]>0. and m['domain']==4 and
                 all(v[1]==0 for v in m['switch_counts'].values()) and
                 all(m[u]['peak'][1]<s[u]['peak'][0] for u in UNITS))
    require((not clear_stop or a['consider']==0) and (not all_clear or a['consider']==4),
            'Aggregate ranges agree with the preregistered decision')



def conclusion(a):
    """Check the published direction of each comparison independently of the digest."""
    s,m,l = (a['cases'][k] for k in CASES)
    r = a['ranges']
    require(a['decision']=='stop' and a['consider']==0 and
            all(z['passed']==0 and z['domain']==z['separated']==4 and
                z['raw']['rows']==[7] and z['scaled']['rows']==[23] and
                z['positive_minimum']>0 and z['ledger_max']['physical']<TOL and
                all(c==[0.,0.] for c in z['switch_counts'].values()) for z in (s,m,l)),
            'Observed signed exclusions without interface switching')
    require(r['producer_change'][1]<0<r['producer_needed'][0] and
            r['payoff_change'][1]<0<r['payoff_needed'][0] and
            r['activation'][0]>0 and r['output'][0]>0 and
            r['producer_shortfall']==m['raw']['peak'] and
            r['producer_needed']==s['raw']['peak'] and
            all(z['signed_gap'][0]>s['signed_gap'][1] and
                all(z[u]['peak'][0]>s[u]['peak'][1] for u in UNITS) and
                min(z['ledger_max'][k] for k in ('resources','budget'))>TOL for z in (m,l)),
            'Both feedback amounts moved away from the target and both parent peaks increased')
    for u in UNITS:
        require(r[u+'_bond_error'][0]>TOL and
                all(z[u]['peak'][0]>TOL for z in (s,m,l)), 'Linear approximation misses tolerance')
    for key in ('producer','payoff'):
        target,change,missing = [r[key+'_'+k] for k in ('needed','change','shortfall')]
        require(target[0]-change[1]-1.e-12<=missing[0]<=missing[1]<=target[1]-change[0]+1.e-12,
                'Preserve the original denominator and the full missing response')

def verify(body):
    require(set(body)=={'id','sha256_lf','source','kernel','private','aggregate','aggregate_sha256'}
            and body['id']==921 and body['source']==registration() and body['kernel']==kernel()
            and body['sha256_lf']==fingerprints(FILES) and len(body['private'])==64 and
            body['aggregate_sha256']==canonical(body['aggregate']),'Portable aggregate checks')
    validate(body['aggregate'])
    conclusion(body['aggregate'])
    return dict(id=921,decision=body['aggregate']['decision'],checks=4)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--acquire',action='store_true')
    mode.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab is not None or not (args.publish or args.acquire),'Requires authorized archives')
    if args.acquire:
        acquire(args.lab.resolve())
    else:
        body = replay(args.lab) if args.lab else read(PUBLIC)
        print(verify(body))
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC,body)
        if args.lab:
            require(body==read(PUBLIC),'Exact registered repeat')

