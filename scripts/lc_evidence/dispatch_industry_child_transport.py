"""#882. Transport only #670 child 3 under the fixed #865 parent direction.

The sole derivative cache is a private float64 sequence. Only H is saved.
The affine correction column returned by the original block is never applied.
"""
import argparse
import ctypes
from datetime import datetime
import hashlib
import inspect
import os
from pathlib import Path
import shutil

import numpy as np

from . import dispatch_industry_parent_remainder as local, dispatch_renew_guard as guard
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_industry_child_transport_20261229.json'
PUBLIC = VERIFY/REG.name
old, tp = local.old, guard.projection
parallel = tp.parallel
FILES = list(dict.fromkeys([*local.FILES,local.PUBLIC,*guard.FILES,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_child_transport.py']))
canonical, peak = local.canonical, local.peak
CHILD, DEPTH, WORKERS = 3, 6, 4
TOL = 1.e-8
LEVELS = range(DEPTH+1)
SIZES = tuple(8**j for j in LEVELS)
MEMORY = 4*2**30
SHARED = sum(SIZES)*(27+32+32+32*27)*8


def log(*a):
    print(datetime.now().isoformat(timespec='seconds'),*a,flush=True)


def signature():
    plan = read(REG)
    require(plan['id']==882 and 'child index 3' in plan['scope'] and 'alpha=1 and 0.5' in plan['rule']
            and '1e-8' in plan['rule'] and '0.03468216' in plan['decision']
            and '40 min' in plan['budget'] and local.ALPHAS==(1.,.5)
            and local.TOL==TOL and guard.H==DEPTH and guard.SIGNS==old.SIGNS,
            'Single signed inherited transport')
    return canonical(fingerprints(FILES))


def memory():
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_ = [('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[
                (k,ctypes.c_uint64) for k in ('total','free','pages','unused','v','u','extra')]
        m = Memory()
        m.length = ctypes.sizeof(m)
        require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))==1,'Physical memory')
        return m.free
    return os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_AVPHYS_PAGES')


def streamed(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(lab,edition,ref,control):
    # The #865 local frame uses eight archived controls; only child 3
    # is ever opened as a six-transition continuation.
    t,x,v,y,w,u,later,proof,_,seal = old.archive(lab,edition)
    require(seal==control,'Same #865 controls')
    root = lab.parent.parent/'交付与货权_20261227'
    folder = root/'runs670/child3'
    head = read(folder/'registration.json')
    require(head['initial']['child']['child']==CHILD and head['initial']['parent']['pair']==4,
            'Single accepted child of the frozen parent')
    audit = old.prior.six.signed(folder,head)
    trial = read(folder/'trial.json')
    require(audit['trial']==digest(folder/'trial.json') and audit['passed'] and old.prior.signed(audit['checks']),
            'Signed #670 acceptance')
    with parallel.model.installed(t,'both'),tp.terminal(t):
        contexts = []
        for i,sign in enumerate(old.SIGNS):
            ctx = old.patch.renew._context(t,x,y,v,sign)
            require(old.patch.renew._evaluate(t,ctx,v,w,sign)==proof['renewed'][i],
                    'Exact #722 parent replay')
            require(local.check_point(t,ctx[0],v,ctx[3],w,u,later,ref['metrics'])==ref['local'],
                    'Exact #880 endpoints, projections and all local rows')
            contexts.append(ctx[0])
        g,dw = local.direction(t,x,v,y,w,u)
        model = parallel._signature(t)
        fingerprint = old.src._array_sha(*contexts,v,y,w,u,later,g,dw)
    seal = dict(source=seal,local=fingerprint,trial=digest(folder/'trial.json'),tree=trial['sha'],
                audit=digest(folder/'audit.json'),peak=max(a['limit'] for a in audit['checks']))
    return t,(contexts,v,w,g,dw),seal,model


def inputs(lab):
    ref = read(local.PUBLIC)
    local.verify(ref)
    metrics = dict(metrics=read(old.PUBLIC)['metrics'],local=ref['result'])
    t,frame,seal,model = prepare(lab,'A',metrics,ref['controls'])
    _,_,other,signature_b = prepare(lab,'B',metrics,ref['controls'])
    require(seal==other and model==signature_b,'Identical A/B source, model and fixed direction')
    path = lab.parent.parent/'交付与货权_20261227/runs670/child3/tree.npz'
    X,V = old.prior.six.load(path,seal['tree'])
    parallel._layout(t,X,V)
    contexts,v,w,_,_ = frame
    with parallel.model.installed(t,'both'),tp.terminal(t):
        t.s = X[0][0].copy()
        require(np.array_equal(X[0],old.advance(t,contexts[0],v)[CHILD:CHILD+1]) and
                np.array_equal(V[0],w[CHILD:CHILD+1]),'Exact continuation at inherited opening')
        require(t.measure(X,V)['limit']==seal['peak']<=TOL,'Base tree passes independently of transport')
    seal['arrays'] = old.src._array_sha(*X,*V)
    return t,frame,X,V,seal


def kernel():
    # Bind the original block, installation and exact extraction separately
    # from reporting so a later audit can read a retained single sweep.
    return canonical(dict(sources=fingerprints([*guard.FILES,*local.FILES,local.PUBLIC,REG]),
                          functions=[inspect.getsource(f) for f in (prepare,inputs,save_slopes,slopes)],
                          case=[CHILD,DEPTH,WORKERS]))


def save_slopes(folder,step):
    files = []
    for j,(_,a) in enumerate(step):
        require(a.shape==(8**j,32,27) and a.dtype==np.float64,'Every state sensitivity')
        path = folder/f'H{j}.npy'
        with path.open('xb') as f:
            for i in range(0,len(a),2048):
                require(np.isfinite(a[i:i+2048]).all(),'Finite state response')
            np.save(f,a,allow_pickle=False)
        files.append(streamed(path))
    return files


def slopes(lab,t,X,V,seal):
    folder = lab/'transport882'
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT) and folder.resolve()==folder,
            'Dedicated private slope cache')
    top = folder/'complete.json'
    header = dict(id=882,kernel=kernel(),base=seal,depth=6,child=3)
    if not top.exists():
        require(not folder.exists() and not PUBLIC.exists(),'Do not repeat an interrupted or signed sweep')
        free = memory()
        log('physical available before sweep',free,'shared bytes',SHARED)
        require(free>=MEMORY and shutil.disk_usage(lab).free>=MEMORY,'Insufficient safe reserve')
        folder.mkdir()
        write_json(folder/'start.json',header)
        base = lab.parent.parent/'交付与存量_20261226'
        log('one derivative sweep',CHILD,WORKERS)
        with tp.installed(t,base,'both',WORKERS) as counts:
            step = t.eliminate(X,V)
            hashes = save_slopes(folder,step)
            del step
        require(kernel()==header['kernel'],'Stable derivative sweep')
        write_json(top,dict(header=header,counts=counts,files=hashes))
        log('saved only H',counts)
    saved = read(top)
    require(read(folder/'start.json')==header==saved['header'] and
            saved['counts']==dict(workers=WORKERS,shared_bytes=SHARED,updates=1,parity_blocks=12)
            and len(saved['files'])==7,'One verified derivative sweep')
    for j,sha in enumerate(saved['files']):
        path = folder/f'H{j}.npy'
        require(path.resolve()==path and streamed(path)==sha,'Immutable slope block')
        a = np.load(path,mmap_mode='r',allow_pickle=False)
        require(a.shape==(8**j,32,27) and a.dtype==np.float64,'Full depth and float64 responses')
        del a
    return folder,digest(top)


def transfer(h,original,state,destination):
    """Only the derivative of policy with respect to the inherited state."""
    require(original.shape==h.shape[:2] and state.shape==destination.shape==(len(h),h.shape[2]),
            'Aligned inherited state differences')
    return original+np.einsum('nas,ns->na',h,destination-state)


def forward(t,X,V,folder,start):
    states,controls,edits = [start],[],[]
    for j,n in enumerate(SIZES):
        h = np.load(folder/f'H{j}.npy',mmap_mode='r',allow_pickle=False)
        a = transfer(h,V[j],X[j],states[j])
        del h
        require(np.isfinite(a).all(),'Finite transport')
        if j<DEPTH:
            before = a.copy()
            count = local.quota.bounded(a,t.m.npositive,t.volume)
            edits.append(dict(exceed=count,changed=int(np.any(a!=before,axis=1).sum()),
                              peak=peak(a-before)))
            y = np.empty((8*n,27))
            for i in range(0,n,512):
                y[8*i:8*(i+512)] = old.advance(t,states[j][i:i+512],a[i:i+512])
            states.append(y)
        controls.append(a)
    parallel._layout(t,states,controls)
    return states,controls,edits


def parent(t,frame,alpha,child):
    contexts,v,w,g,dw = frame
    V,_ = local.proposal(v,g,alpha,True,t.m.npositive,t.volume)
    W,_ = local.proposal(w,dw,alpha,True,t.m.npositive,t.volume)
    start = old.advance(t,contexts[0],V)
    altered = W.copy()
    altered[CHILD] = child[0]
    results = []
    for sign in old.SIGNS:
        ctx = old.patch.renew._context(t,contexts[0],start,V,sign)
        result = {}
        for label,policy in (('local',W),('transported',altered)):
            expanded = old.patch.renew._evaluate(t,ctx,V,policy,sign)
            result[label] = {}
            for unit in local.UNITS:
                a = t.residual(ctx[0],V,policy,unit=='scaled')[0]
                require(peak(a-expanded[unit+'_rows'])<1.e-10,'Direct 16-support parent feedback')
                result[label][unit] = dict(peak=peak(a),E35=peak(a[old.E35]))
        results.append(result)
    require(results[0]==results[1],'Two directly verified conditional parent responses')
    return results[0]


def accounting(t,x,z):
    e = guard.screen.accounts.detail(t,x,z)['errors']
    budget = max(peak(e[k]) for k in old.patch.BUDGET)
    flow = max(peak(e[k]) for k in ('gate_balance','order_balance','total_stock','own_stock','toll_stock'))
    domain = max(0.,float(-z['inv'].min()),float(-z['space'].min()),
                 float(abs(z['h']).max()-t.volume),
                 float((np.asarray(t.m.p.debt_floors)-z['next_bonds'][:,:3]).max()))
    return dict(budget=budget,resources=peak(e[old.patch.RESOURCE]),physical=flow,bounds=domain)


def flags(t,x,v,z,future):
    flags = local.obs._layer(t,x,v,z,future)
    if future is None:
        # Debt quantity may be near zero with a zero multiplier; use the
        # comparison actually made by the projected worker terminal equation.
        original = t.inner(x,v,None,True)
        room = z['next_bonds'][:,0]-t.m.p.debt_floors[0]
        flags['worker_projection'] = (room/t.m.c0.output<original[:,10]).astype(np.int8)
    return flags


def diagnostics(t,X,V):
    """Stream only the stored eight physical representatives for switch counts."""
    tables = []
    for j,n in enumerate(SIZES):
        width = 1024 if j==DEPTH else 128
        faces,account = {},{}
        for i in range(0,n,width):
            x,v = X[j][i:i+width],V[j][i:i+width]
            z = t.allocation(x,v)
            sub = slice(8*i,8*(i+width))
            future = None if j==DEPTH else t.allocation(X[j+1][sub],V[j+1][sub])
            for k,a in flags(t,x,v,z,future).items():
                if k not in faces:
                    faces[k] = np.empty(n,dtype=np.int8)
                faces[k][i:i+width] = a
            for k,value in accounting(t,x,z).items():
                account[k] = max(value,account.get(k,0.))
        tables.append((faces,account))
    return tables


def profile(t,X,V):
    m = t.measure(X,V)
    require(len(m['raw'])==len(m['score'])==7 and m['limit']==max(*m['raw'],*m['score']),
            'Full-depth raw and scaled residuals')
    a = t.residual(X[1],V[1],V[2],True)
    return dict(raw=m['raw'],scaled=m['score'],peak=m['limit'],salt=abs(float(a[3,23])))


def signed(check):
    r = check['maxima']
    return dict(sign=check['sign'],passed=check['passed'],branches=check['branches'],
                peak=check['limit'],failed=sorted(check['failed']),bad=sorted(check['bad']),
                worker_binding=check['worker_binding'],
                margin_failure=bool(any(a['nonpositive'] or a['over'] for a in check['margins'])),
                cash=max(r['budget'],r['resources']),constraint=max(r[k] for k in (
                    'volume','debt_floor','debt_inherited')),transition=max(r[k] for k in (
                    'initial','state_replay','transition','transition_plan','shock_all')))


def classify(row,bound):
    if 'error' in row:
        return 'failed_evaluation'
    if row['transport']['peak']>bound or any(
            max(a.values())>TOL for a in row['ledgers']) or any(
            a['bad'] or a['margin_failure'] or max(a['cash'],a['constraint'])>TOL for a in row['checks']):
        return 'exclude_transport'
    return 'child_only' if all(a['passed'] for a in row['checks']) else 'unresolved'


def assess(t,frame,X,V,folder,base,alpha):
    contexts,v,_,g,_ = frame
    shifted,_ = local.proposal(v,g,alpha,True,t.m.npositive,t.volume)
    start = old.advance(t,contexts[0],shifted)[CHILD:CHILD+1]
    states,controls,edits = forward(t,X,V,folder,start)
    p = parent(t,frame,alpha,controls[0])
    t.s = start[0].copy()
    log('fixed step',alpha,'full child profile')
    metrics = profile(t,states,controls)
    log('original and scaled peak',metrics['peak'])
    tables = diagnostics(t,states,controls)
    log('full signed #670 verification',alpha)
    checks = guard.verify(t,states,controls)
    require(checks[0]['limit']==metrics['peak'],'Same peak with inherited replay')
    return dict(alpha=alpha,transport=metrics,edits=edits,parent=p,
                ledgers=[a[1] for a in tables],checks=[signed(a) for a in checks],
                switches=[local.changes(a[0],b[0]) for a,b in zip(base,tables,strict=True)],
                arrays=old.src._array_sha(*states,*controls),full_checks=canonical(checks))


def compute(lab):
    code = signature()
    bound = read(old.PUBLIC)['metrics']['scaled']
    with parallel._single_thread(),np.errstate(all='raise',under='ignore'):
        t,frame,X,V,seal = inputs(lab)
        with parallel.model.installed(t,'both'),tp.terminal(t):
            folder,cache = slopes(lab,t,X,V,seal)
            log('signed cache checked, base child only')
            baseline = profile(t,X,V)
            base = diagnostics(t,X,V)
            require(baseline['peak']==seal['peak'] and
                    all(max(a.values())<=TOL for _,a in base),'Original tree ledgers and feasibility')
            trials = []
            for alpha in local.ALPHAS:
                try:
                    result = assess(t,frame,X,V,folder,base,alpha)
                except (ArithmeticError,RuntimeWarning) as exc:
                    result = dict(alpha=alpha,error=type(exc).__name__)
                finally:
                    t.s = X[0][0].copy()
                result['verdict'] = classify(result,bound)
                log('retained',alpha,result['verdict'])
                trials.append(result)
    require(signature()==code,'Stable private replay')
    data = dict(child=CHILD,base=baseline,base_ledger=[a[1] for a in base],
                bound=bound,signs=list(old.SIGNS),editions=['A','B'],controls=seal['source'],
                archive=canonical(seal),slope_cache=cache,trials=trials)
    return dict(id=882,code=code,scope='fixed_child_only',result=data,aggregate=canonical(data))

def verify_profile(z):
    require(set(z)=={'raw','scaled','peak','salt'} and len(z['raw'])==len(z['scaled'])==7 and
            all(old.numeric(a) for a in (*z['raw'],*z['scaled'],z['salt'])) and
            z['peak']==max(*z['raw'],*z['scaled']) and z['salt']<=z['scaled'][1]+1.e-11,
            'Complete raw and scaled trial including the worker leaf')


def verify_ledgers(rows):
    require(len(rows)==7 and all(set(r)=={'budget','resources','physical','bounds'} and
            all(map(old.numeric,r.values())) for r in rows),'One finite ledger per level')


def validate(row,ref):
    if 'error' in row:
        require(set(row)=={'alpha','error','verdict'} and row['error'] in (
            'FloatingPointError','RuntimeWarning','ArithmeticError','OverflowError','ZeroDivisionError'),
            'Retained numerical failure')
        return
    require(set(row)=={'alpha','transport','edits','parent','ledgers','checks','switches',
                       'arrays','full_checks','verdict'} and old.prior.sha(row['arrays']) and
            old.prior.sha(row['full_checks']),'Bound full private replay')
    verify_profile(row['transport'])
    verify_ledgers(row['ledgers'])
    for a,sign in zip(row['checks'],old.SIGNS,strict=True):
        require(set(a)=={'sign','passed','branches','peak','failed','bad','worker_binding',
                         'margin_failure','cash','constraint','transition'} and a['sign']==sign
                and a['branches']==guard.BRANCHES and a['failed']==sorted(set(a['failed']))
                and a['bad']==sorted(set(a['bad'])) and 0<=a['worker_binding']<=SIZES[-1]
                and all(old.numeric(a[k]) for k in ('peak','cash','constraint','transition'))
                and a['transition']<=TOL and abs(a['peak']-row['transport']['peak'])<=1.e-10
                and a['passed'] is (a['peak']<=TOL and not a['failed'] and
                                    not a['bad'] and not a['margin_failure']),
                'Full original signed dynamic and terminal verdict')
    for count,n in zip(row['edits'],SIZES[:-1],strict=True):
        require(set(count)=={'exceed','changed','peak'} and old.numeric(count['peak'])
                and 0<=count['exceed']<=count['changed']<=n and
                (count['changed']>0)==(count['peak']>0.),'Physical projection counts')
    for a,n in zip(row['switches'],SIZES,strict=True):
        require(all(type(v) is int and 0<v<=n for v in a.values()),'Observed representative changes')
    require(set(row['parent'])=={'local','transported'},'Conditional comparisons only')
    for who,metrics in row['parent'].items():
        require(set(metrics)==set(local.UNITS),'Both parent scales')
        for name,entry in metrics.items():
            require(set(entry)=={'peak','E35'} and all(map(old.numeric,entry.values()))
                    and entry['E35']<=entry['peak'],'Finite parent conditional peaks')
            if who=='local':
                require(abs(entry['peak']-ref[name]['parent']['final'])<1.e-11 and
                        abs(entry['E35']-ref[name]['parent_E35']['final'])<1.e-11,
                        'Fixed other seven siblings, same #880 reference')


def verify(body):
    ref = read(local.PUBLIC)
    local.verify(ref)
    r = body['result']
    require(body==dict(id=882,code=signature(),scope='fixed_child_only',result=r,aggregate=canonical(r))
            and set(r)=={'child','base','base_ledger','bound','signs','editions','controls',
                         'archive','slope_cache','trials'}
            and r['child']==3 and r['signs']==list(old.SIGNS) and r['editions']==['A','B']
            and r['controls']==ref['controls'] and old.prior.sha(r['archive']) and
            old.prior.sha(r['slope_cache']) and r['bound']==read(old.PUBLIC)['metrics']['scaled']
            and round(r['bound'],8)==.03468216,'Exact branch and signed aggregate')
    verify_profile(r['base'])
    verify_ledgers(r['base_ledger'])
    require(r['base']['peak']==read(old.prior.parent.PUBLIC)['children'][CHILD]['maximum']<=TOL and
            all(max(a.values())<=TOL for a in r['base_ledger']),'Accepted starting solution')
    for z,a,original in zip(r['trials'],local.ALPHAS,ref['result']['trials']['projected'],strict=True):
        require(z['alpha']==a==original['alpha'] and z['verdict']==classify(z,r['bound']),
                'Both fixed trials retained with the registered one-branch decision')
        validate(z,original['equations'])
    return [z['verdict'] for z in r['trials']]


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private source required')
    report = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if args.lab and PUBLIC.exists():
        require(report==read(PUBLIC),'Same frozen result on private replay')
