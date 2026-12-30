"""#977. Nonlinear family correction inside a six-transition line search."""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import gc

import numpy as np

from . import dispatch_timing_continuation as c
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_families_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*c.FILES,c.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_families.py']))
plan = read(REG)
kernel,parallel = c.kernel,c.parallel
seal = c.tr.canonical
N = 7


def signature():
    require(read(REG)==plan and plan['id']==977 and (plan['outer'],plan['halvings'],plan['internal'],
            plan['tolerance'],plan['trigger_layer'],plan['largest'],plan['minimum_alpha'],plan['max_inner'],
            plan['workers'])==(18,10,1.e-10,1.e-8,4,128,.25,10,4) and
            tuple(plan['order'])==c.ORDER,'Fixed algorithm')
    return seal(fingerprints(FILES))


def path(lab):
    return c.folder(lab).parent/'条件块回代'


def gate(lab):
    ref = read(c.PUBLIC)
    require(c.verify(ref)=='unverified' and ref['passed']==7 and ref['n']==8 and
            ref['steps'][-1]>=8 and ref['limits'][-1]>c.TOL,'Only failed conditional k7')
    z = [read(c.folder(lab)/f'child{k}'/'review.json') for k in c.ORDER]
    require(seal(z)==ref['records'] and all(a['passed'] for a in z[:-1]) and not z[-1]['passed'],
            'First seven fixed and the eighth numerical failure kept')
    return ref,z


def prefix(lab,t,z):
    p = c.folder(lab)/'child7'
    reg = read(p/'start.json')
    prev = digest(p/'start.json')
    status = reg['current']
    require(reg['experiment']==c.signature() and reg['opening']==c.array_sha(z[7:8]),
            'Inherited eighth conditional problem')
    t.s = z[7].copy()
    for j in range(1,N+1):
        file = p/f'step{j:02d}.json'
        node = read(file)
        require(node['number']==j and node['previous']==prev and
                digest(file.with_suffix('.npz'))==node['sha'],'Sealed prefix')
        kernel.trace(node,status)
        status,prev = node['state'],digest(file)
    v = kernel.controls(file.with_suffix('.npz'),node['sha'])
    x,v = t.init(6,v)
    require(t.measure(x,v)==status and prev==read(p/'step08.json')['previous'],'Rebuilt prefix')
    # Continue to the independently audited old endpoint without re-opening its unused controls.
    link = prev
    end = read(p/'end.json')
    for j in range(N+1,end['count']+1):
        file = p/f'step{j:02d}.json'
        item = read(file)
        require(item['previous']==link and item['number']==j,'Old trajectory suffix')
        link = digest(file)
    require(end['previous']==link and read(p/'review.json')['last']==digest(p/'end.json'),
            'Unbroken prefix through signed old end')
    return x,v,status,prev


def layers(t,x,v):
    """Per family max component of original raw, scaled and line-search residuals."""
    score = np.zeros((3,len(v[4])))
    for j in (4,5,6):
        size = 8**(j-4)
        peak = np.empty(len(x[j]))
        chunk = 2048 if j==6 else 192
        for left in range(0,len(x[j]),chunk):
            stop = min(len(x[j]),left+chunk)
            X,V = x[j][left:stop],v[j][left:stop]
            if j==6:
                actual = t.residual(X,V)
                raw = t.residual(X,V,None,False)
            else:
                w = t.allocation(X,V)
                child = t.allocation(x[j+1][8*left:8*stop],v[j+1][8*left:8*stop])
                raw = t.equations(X,w,child,False)
                actual = t.equations(X,w,child,True)
            combined = np.maximum(abs(actual).max(1),abs(raw).max(1))
            if j!=6:
                combined = np.maximum(combined,abs(actual[:,11:13]/t.adjust).max(1))
            peak[left:stop] = combined
        score[j-4] = peak.reshape(-1,size).max(1)
    require(np.isfinite(score).all(),'Complete family scores')
    return score


def cut(i):
    return [slice(i*8**j,(i+1)*8**j) for j in range(3)]


def children(t,x,w):
    return t.move(x,t.allocation(x,w)).reshape(-1,t.ns)


def subtree(t,root,values):
    x = [root]
    for w in values[:-1]:
        x.append(children(t,x[-1],w))
    return x


def local_trial(t,x,v,step,alpha):
    X,V,edits = [x[0]],[],[]
    for j,(g,h) in enumerate(step):
        u = v[j]+alpha*g+np.einsum('nas,ns->na',h,X[-1]-x[j])
        V.append(u)
        if j<2:
            edits.append(kernel.feasible.bounded(u,t.m.npositive,t.volume))
            X.append(children(t,X[-1],u))
    return X,V,edits


def solve_block(t,view,root,pred,incumbent,before):
    options = []
    for src,v in enumerate((pred,incumbent)):
        try:
            x = subtree(t,root,v)
            status = t.measure(x,v)
            options.append((status['merit'],src,x,v,status))
        except kernel.EXCEPTIONS:
            continue
    if not options:
        raise FloatingPointError('No valid local starting point')
    _,src,x,v,m = min(options,key=lambda q:q[0])
    initial = m['merit']
    steps,searches = [],[]
    for _ in range(plan['max_inner']):
        if m['merit']<=plan['internal']:
            break
        delta = view.eliminate(x,v)
        trials = []
        searches.append(trials)
        for index in range(11):
            alpha = 2.**(-index)
            try:
                X,V,edits = local_trial(t,x,v,delta,alpha)
                status = t.measure(X,V)
                trials.append([alpha,status['merit'],edits])
                if status['merit']<m['merit']:
                    steps.append([alpha,status['merit'],edits])
                    x,v,m = X,V,status
                    break
            except kernel.EXCEPTIONS as err:
                trials.append([alpha,None,type(err).__name__])
                continue
        else:
            break
    return x,v,dict(source=src,start=initial,steps=steps,end=m['merit'],searches=searches,
                    seeds=[[w[0],w[1]] for w in options],drop=bool(
        max(m['limit'],m['merit'])<before))


def patch(t,view,old,x,v,status,goal,log):
    all_scores = layers(t,x,v)
    worst = all_scores.max(0)
    ids = np.flatnonzero(worst>=goal)
    log.update(number=len(ids),peaks=all_scores.max(1).tolist(),blocks=[],ids=ids.tolist(),
               worst=worst.tolist())
    if not 0<len(ids)<=plan['largest']:
        return None
    for ident in ids:
        i = int(ident)
        spans = cut(i)
        pred = [v[4+j][sl] for j,sl in enumerate(spans)]
        orig = [old[4+j][sl] for j,sl in enumerate(spans)]
        X,V,trial = solve_block(t,view,x[4][i:i+1],pred,orig,goal)
        log['blocks'].append(dict(family=i,**trial))
        if not trial['drop']:
            return None
        for j,sl in enumerate(spans):
            v[4+j][sl] = V[j]
            if j:
                x[4+j][sl] = X[j]
    # Changing a family cannot alter ancestors' states, but changes ancestor residuals.
    X,V = t.init(6,v)
    require(all(c.peak(a-b)<=1.e-11 for a,b in zip(X,x,strict=True)),'Original nonlinear propagation')
    return X,V,t.measure(X,V)


def eligible(trial,alpha,goal):
    return (alpha>=plan['minimum_alpha'] and trial['merit']>=goal and
            max(*trial['score'][:4],*trial['raw'][:4])<goal and
            max(*trial['score'][4:],*trial['raw'][4:])>=goal)


def search(t,view,x,v,delta,prior):
    rows,attempted = [],False
    for k in range(11):
        alpha = 2.**(-k)
        try:
            X,V,edits = kernel.feasible.trial(t,x,v,delta,alpha)
            status = t.measure(X,V)
        except kernel.EXCEPTIONS as exc:
            rows.append(dict(alpha=alpha,error=type(exc).__name__))
            continue
        item = dict(alpha=alpha,edits=edits,**status)
        rows.append(item)
        if status['merit']<prior['merit']:
            return X,V,status,rows
        if not attempted and eligible(status,alpha,prior['merit']):
            attempted = True
            log = item['local'] = dict(goal=prior['merit'],blocks=[])
            try:
                updated = patch(t,view,v,X,V,status,prior['merit'],log)
            except (ArithmeticError,np.linalg.LinAlgError,RuntimeWarning) as e:
                updated = None
                log['exception'] = type(e).__name__
            if updated is not None:
                XX,VV,m = updated
                log['restored'] = m
                if m['merit']<prior['merit'] and m['limit']<prior['limit']:
                    item['uncorrected'] = status
                    item.update(m)
                    item['corrected'] = True
                    return XX,VV,m,rows
                del XX,VV,updated
        del X,V
    return x,v,prior,rows

def experiment(lab):
    ref,_ = gate(lab)
    code = signature()
    folder = path(lab)
    require(not (folder/'end.json').exists() and not list(folder.glob('step*.json')),
            'Exactly one separate experiment')
    folder.mkdir(parents=True,exist_ok=True)
    with c.case(lab,'A') as (t,x0,y,w,action,seed,z):
        x,v,status,prev = prefix(lab,t,z)
        header = dict(code=code,fixed=c.array_sha(x0,action,z),opening=c.array_sha(z[7:8]),
                      ref=ref['sha'],prefix=prev)
        c.preserve(folder/'start.json',header)
        count = N
        view = kernel.old.log.SchurView(t)
        parity,trials = [],[]
        stop = 'iterations'
        c.tr.log('prefix',N,status['limit'])
        base = lab.parent.parent/'交付与存量_20261226'
        with parallel._arena(t,6,4,kernel.old.initialize,(base,parallel._signature(t))) as (pool,blocks,size):
            while count < 18 and status['limit']>plan['internal']:
                if datetime.now()>=datetime.fromisoformat(plan['cutoff']):
                    stop = 'time'
                    break
                parallel._layout(t,x,v)
                c.tr.log('direction',count+1)
                try:
                    delta = parallel.deep.backward(pool,view,blocks,x,v)
                except kernel.EXCEPTIONS as err:
                    stop = 'direction_error'
                    c.tr.log(stop,type(err).__name__)
                    break
                try:
                    checks = parallel._parity(t,blocks,6,view.block)
                    require(checks==12,'All serial blocks')
                    parity.append(checks)
                    X,V,m,rows = search(t,view,x,v,delta,status)
                finally:
                    del delta
                c.tr.log('candidate',count+1,rows[-1]['alpha'],m['limit'],
                         [r['local'].get('number') for r in rows if 'local' in r])
                if m['merit']>=status['merit'] or (count==N and not rows[-1].get('corrected')):
                    stop = 'no_new_step' if count==N else 'backtrack'
                    trials = rows
                    break
                count += 1
                record = kernel.save(folder,count,V,m,rows,prev)
                kernel.trace(record,status)
                x,v,status,prev = X,V,m,digest(folder/f'step{count:02d}.json')
                del X,V
        if status['limit']<=plan['internal']:
            stop = 'internal'
        require(signature()==code,'Unchanged solver')
        c.preserve(folder/'end.json',dict(stop=stop,count=count,state=status,previous=prev,
                   start=digest(folder/'start.json'),parity=parity,trials=trials))
        c.tr.log(stop,count,status['limit'])


def roots(lab,rows,x,v,z,last):
    require(c.verdict(rows),'Both inherited signs of each child before parent')
    values = {}
    for row in rows:
        j = row['child']
        if j==7:
            u = last
        else:
            p = c.folder(lab)/f'child{j}'
            start = read(p/'start.json')
            end = read(p/'end.json')
            file = p/f"step{row['steps']:02d}.json"
            require(start['fixed']==c.array_sha(x,v,z) and end['previous']==digest(file)
                    and row['last']==digest(p/'end.json') and start['opening']==c.array_sha(z[j:j+1]),
                    'Original signed state')
            with np.load(file.with_suffix('.npz'),allow_pickle=False) as loaded:
                u = loaded['arr_0']
        require(c.array_sha(u)==row['control'],'Identical signed control')
        values[j] = u
    return np.vstack([values[i] for i in range(8)])


def summary(items):
    logs = [i['local'] for row in items for i in row if 'local' in i]
    return dict(inner_trials=sum(len(seq) for i in logs for b in i['blocks']
                                 for seq in b.get('searches',[])),
                attempts=len(logs),blocks=sum(len(i['blocks']) for i in logs),
                corrections=sum(len(b['steps']) for i in logs for b in i['blocks']),
                adopted=sum(1 for row in items for i in row if i.get('corrected')))


def local_audit(item,prior):
    row = item['history'][-1]
    require(row.get('corrected') or item['number']>N+1,'First step must be distinct')
    if not row.get('corrected'):
        return
    log = row['local']
    goal = prior['merit']
    worst = np.asarray(log['worst'],float)
    require(eligible(row['uncorrected'],row['alpha'],goal) and goal==log['goal'] and
            worst.shape==(4096,) and np.isfinite(worst).all() and
            abs(float(worst.max())-row['uncorrected']['merit'])<=1.e-10 and
            np.flatnonzero(worst>=goal).tolist()==log['ids']==[b['family'] for b in log['blocks']]
            and len(log['ids'])==log['number'] and 1<=log['number']<=plan['largest'] and
            log['restored']==item['state'] and
            all(row[k]<prior[k] for k in ('limit','merit')),'Original trigger and every family')
    for b in log['blocks']:
        require(b['drop'] and b['end']<goal and [b['start'],b['source']]==min(b['seeds'])
                and len(b['searches'])<=plan['max_inner'],'Full conditional trial')
        peak,updates = b['start'],[]
        for trials in b['searches']:
            require(1<=len(trials)<=11 and [t[0] for t in trials]==[2.**-j for j in range(len(trials))]
                    and all(t[1] is None or t[1]>=peak for t in trials[:-1]),'All rejected halvings')
            if trials[-1][1] is not None and trials[-1][1]<peak:
                updates.append(trials[-1])
                peak = trials[-1][1]
        require(b['steps']==updates and b['end']==peak,'Local step accounting')


def audit(lab):
    code = signature()
    ref,origin = gate(lab)
    folder = path(lab)
    end = read(folder/'end.json')
    reg = read(folder/'start.json')
    records,checks,parents = [],[],[]
    count = end['count']
    with c.case(lab,'B') as (t,x0,y,w,action,seed,z):
        x,v,status,prev = prefix(lab,t,z)
        require(reg==dict(code=code,fixed=c.array_sha(x0,action,z),opening=c.array_sha(z[7:8]),
                          ref=ref['sha'],prefix=prev) and end['start']==digest(folder/'start.json'),
                'Immutable test input')
        del x,v
        for j in range(N+1,count+1):
            file = folder/f'step{j:02d}.json'
            item = read(file)
            require(item['number']==j and item['previous']==prev and
                    digest(file.with_suffix('.npz'))==item['sha'],'Independent checkpoint chain')
            kernel.trace(item,status)
            local_audit(item,status)
            records.append(item['history'])
            prev,status = digest(file),item['state']
        if end['trials']:
            records.append(end['trials'])
        require(prev==end['previous'] and status==end['state'] and end['parity']==[12]*len(records),
                'Preserve every direction and local refusal')
        rows = origin[:-1]
        if count>N:
            x,v = t.init(6,kernel.controls(file.with_suffix('.npz'),item['sha']))
            require(t.measure(x,v)==status and np.array_equal(x[0],z[7:8]),'All states and original residuals')
            full = c.tr.guard.verify(t,x,v)
            passed = kernel.old.parent.six.review.check_pair(full,4,kernel.old.parent.six.EDGES)
            checks = [c.tr.signed(q) for q in full]
            require(sum(h['branches'] for h in checks)==1198368 and
                    status['limit']==checks[0]['peak'],'Complete independent audit')
            row = dict(child=7,passed=bool(passed),limit=status['limit'],steps=count,checks=checks,
                       control=c.array_sha(v[0]),sha=c.array_sha(*x,*v))
            rows = [*rows,row]
            root = v[0].copy()
            del x,v
            gc.collect()
        if c.verdict(rows):
            controls = roots(lab,rows,x0,action,z,root)
            parents = c.parent(t,x0,action,controls,rows)
    if parents:
        with c.case(lab,'A') as (t,x0,y,w,action,seed,z):
            second = roots(lab,rows,x0,action,z,root)
            require(np.array_equal(controls,second) and
                    c.parent(t,x0,action,second,rows)==parents,'Original parent replicated')
    c.preserve(folder/'replay.json',dict(rows=rows,parent=parents,end=digest(folder/'end.json')))
    result = dict(id=977,code=code,ref=ref['sha'],stop=end['stop'],count=count,
                  records=digest(folder/'replay.json'),decision=c.decision(rows,parents),
                  cost=summary(records),limit=status['limit'],checks=checks,parent=parents)
    return dict(result,sha=seal(result))


def verify(r):
    require(r['id']==977 and r['code']==signature() and r['ref']==read(c.PUBLIC)['sha'] and
            r['sha']==seal({k:v for k,v in r.items() if k!='sha'}) and
            N<=r['count']<=18 and r['stop'] in (
                'internal','iterations','no_new_step','time','backtrack','direction_error'),
            'Solver receipt')
    if r['count']>N:
        require(len(r['checks'])==2 and sum(q['branches'] for q in r['checks'])==1198368 and
                r['cost']['adopted']>0,'Two signs and distinct algorithm')
    ready = r['count']>N and r['limit']<=c.TOL and all(q['passed'] and q['peak']<=c.TOL for q in r['checks'])
    require(bool(r['parent'])==ready and (r['decision']=='unverified')==(not ready),'No partial closure')
    if ready:
        require([p['sign'] for p in r['parent']]==list(c.old.SIGNS) and
                (r['decision']=='local_pass')==all(p['passed'] and
                max(p[u]['limit'] for u in c.fixed.UNITS)<=c.TOL for p in r['parent']),'Original parent gate')
    return r['decision']


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda q:Path(q).resolve())
    p.add_argument('--solve',action='store_true')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.solve:
        require(a.lab and not a.publish,'One numerical test')
        experiment(a.lab)
    else:
        require(a.lab or not a.publish,'Original inputs')
        result = audit(a.lab) if a.lab else read(PUBLIC)
        print(verify(result))
        if a.publish and not PUBLIC.exists():
            write_json(PUBLIC,result)
        require(read(PUBLIC)==result,'Sealed output')
