"""Independently replay plan preparation, project starts and three-process market moments."""
import argparse
from itertools import product
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, linprog, OptimizeWarning

from . import line_aligned as la, scheduled_commitment as sc
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

OUT = VERIFY/'lc_evidence_prepared_lines_20261220.json'
FILES = list(dict.fromkeys([*la.FILES, la.OUT, *sc.FILES, Path(__file__).resolve()]))
PLAN = dict(clock=[37,64], national_audit_only=[35,63], levels=[37,69], costs=[0,.25,1,4],
            beta=.99, dimensions=3, coefficient=[.10,.10], scopes=[[3,.12],[5,.50]],
            eps=1.e-9, note='Calendar-matched paired local diagnostics. No national plan target '
            'applied to the three processes. No retuning, no nonlinear acceptance.')
DIFF = {
    'vol': ['K','R','P'],
    'price': ['P','now_Q','lag_Q','auto'],
    'joint': ['K','R','P','now_Q','lag_Q','auto'],
    'decomposition': ['K','R','P','now_Q','lag_Q','auto','now_K','now_R','offset_K'],
}
o = la.o


def replay(load, case, clock):
    """Observed months are rows. Each current/past innovation gets its own dated column."""
    require(load.shape == (69,21,4) and np.isfinite(load).all(), 'Raw impulse dimensions')
    require(np.max(abs(load[:,[0,1,4,15,16,17],3])) < 1.e-12, 'Collateral component')
    require(case['ratio'] == 1 and case['known'] in ([],[0],[0,1,2]), 'Information')
    start, end = clock
    n = end-start
    age = np.arange(start,end)[:,None]-np.arange(end)
    def at(j, offset=0):
        k = age-offset
        return np.where((k>=0)[:,:,None], load[np.maximum(0,k),j,:3], 0.)
    def delta(j, lag=0):
        return at(j,lag)-at(j,lag+1)
    p, l, q = delta(0), delta(0,1), delta(1)
    k, a, f = [delta(j) for j in (15,16,17)]
    close(abs(q-k-a-f).max(), 0., 1.e-10)
    # Reconstruct G from the month-t output by deleting only month-t news.
    # S comes from the distinct dated decision column, never from a shifted output.
    S = at(4,1)-at(1,1)
    G = np.where((age > 0)[:,:,None], q, 0.)
    u = q-G
    seen = np.zeros_like(u)
    visible = case['known']
    seen[:,:,visible] = u[:,:,visible]
    theta = .5 if visible else 0.
    # Interior FOC for early revision, conditional on the actually observed shocks.
    R = S+theta*(G+seen-S)
    ER = np.where((age>0)[:,:,None], R, 0.)
    if visible:
        close(abs((R-S)-(G+seen-R)).max(), 0., 1.e-11)
    else:
        close(abs(R-S).max(), 0., 1.e-11)
    h = case.get('organize',0.)
    beta = PLAN['beta']
    # No intermediate revision means the producer settles against actual output.
    settle = ER if visible else G
    euler = float(abs(h*S+beta*(S-settle)).max())
    s = beta*(1-theta)/(h+beta*(1-theta))
    z = theta+(1-theta)*s
    require(euler < 1.e-10 and abs(S-s*G).max() < 1.e-10 and
            abs(R-z*G-theta*seen).max() < 1.e-10 and
            abs(np.sum(l*u)) < 1.e-12 and abs(l[age==0]).max() < 1.e-13, 'Dated choices')
    x = np.stack((p,l,q,k,a,f,a+f,k+f))
    # Independently center and flatten, with the same shock identity on each date.
    def matrix(y):
        return (y-y.mean(0)).reshape(n*end,3)
    P,L,Q,T,V,Z,U = map(matrix,(p,l,q,S,R,G,u))
    expected = Z-matrix(ER)
    surprise = U-theta*matrix(seen)
    base = np.linalg.norm(Q)
    def against(y):
        return float((L*y).sum()/base**2)
    out = dict(s=s, r=z, blend=theta, euler=euler,
               G=float(np.linalg.norm(Z)/base), S=float(np.linalg.norm(T)/base),
               Rplan=float(np.linalg.norm(V)/base), miss=float(np.linalg.norm(Q-V)/base),
               corr=float((Q*V).sum()/(base*np.linalg.norm(V))),
               ratio=float(np.linalg.norm(P)/base),
               lag_gap=against(Q-V), lag_expected=against(expected), gap_surprise=against(surprise))
    for tag, price in (('now',P),('lag',L)):
        for label, y in zip(('total','prior','updated','miss','expected_miss','surprise'),
                            (Q,T,V,Q-V,expected,surprise), strict=True):
            out[tag+'_'+label] = float((y*price).sum()/(base*np.linalg.norm(price)))
    close(out['lag_gap'], out['lag_expected']+out['gap_surprise'], 1.e-9)
    return x, out


def audit_prior(entry, load, positive):
    """The 28-date reconstruction checks code timing only, not market fit."""
    _, w = replay(load, entry['case'], PLAN['national_audit_only'])
    for a,b in [('predicted','Rplan'),('miss','miss'),('correlation','corr'),('p_over_q','ratio')]:
        close(entry['tracking'][a], w[b], 1.e-9)
    for tag in ('now','lag'):
        for name in ('total','prior','updated','miss','expected_miss','surprise'):
            if not positive and name in ('expected_miss', 'surprise'):
                continue
            k = 'initial' if name=='prior' and not positive else name
            close(entry[tag][k], w[tag+'_'+name], 1.e-9)
    if positive:
        for a,b in [('target','s'),('announced','r'),('blend','blend'),('lag_miss','lag_gap')]:
            close(entry[a], w[b], 1.e-9)
    x, _ = replay(load, entry['case'], PLAN['levels'])
    v = o.scaled(x)
    for a,b in zip(('relative','effective','active','intensity','utilization','total'),
                   ('P','K','U','load','R','now_Q'), strict=True):
        close(entry['window'][a], v[b], 1.e-10)
    for j,key in enumerate(('now_K','now_U','now_load')):
        close(entry['window']['split'][j], v[key], 1.e-10)


def bound(x):
    """Independent direct generalized pencil. Also give the highest diagonal price ratio."""
    p,l,q,k = (x[:4]-x[:4].mean(1,keepdims=True)).reshape(4,-1,3)
    a,b = PLAN['coefficient']
    B = q.T@q
    H = .5*(p.T@l+l.T@p)-a*(p.T@p)-b*(k.T@k)
    values, vectors = eigh(H,B)
    cap = float(values[-1])
    u = vectors[:,-1]
    close((u@H@u)/(u@B@u),cap,1.e-9)
    require(np.linalg.eigvalsh(cap*B-H).min() >= -1.e-10*np.linalg.norm(B), 'PSD slack')
    return dict(ceiling=cap, auto=float(np.sum(p*l)/np.trace(B)),
                fixed=float(np.trace(H)/np.trace(B)),
                diagonal=float(max(np.linalg.norm(p,axis=0)/np.linalg.norm(q,axis=0))))


def case_stats(entry, file, positive):
    require('error' not in entry and entry['minimum']>0 and digest(file)==entry['pulse'],
            'Archive failed, outside support or wrong file')
    load = np.load(file,allow_pickle=False)
    audit_prior(entry,load,positive)
    x,w = replay(load,entry['case'],PLAN['clock'])
    v = o.scaled(x)
    v.update(bound(x))
    close(w['ratio'],v['P'])
    close(w['now_total'],v['now_Q'])
    close(w['lag_total'],v['lag_Q'])
    close(v['now_Q'],v['now_R']+v['now_K'])
    close(v['now_R'],v['now_U']+v['now_load'])
    close(v['fixed'],v['auto']-.10*(v['P']**2+v['K']**2))
    require(v['fixed']<=v['ceiling']+1.e-10 and v['P']<=v['diagonal']+1.e-10, 'Missed upper bound')
    v.update({'plan_'+('sdS' if k=='S' else k):y for k,y in w.items() if k not in ('ratio','now_total','lag_total')})
    return v


def panels(base, records):
    baseline = la.validate(read(la.OUT))
    data = la.inputs(base,records)
    clocks = la.price_clocks(base,data)
    out = {}
    for scope in PLAN['scopes']:
        old, = [s for s in baseline['scenarios'] if [s['px'],s['pt']]==scope]
        box, detail = la.ledger(data,*scope)
        target = la.market(box,*data[-2:])
        require(target==old['target'], 'Market fingerprint or calendar')
        for name, values in la.market(box,*clocks[0]).items():
            for x,y in zip(values,target[name],strict=True):
                close(x,y,1.e-10)
        target['auto'] = baseline['restriction']['full'][0]['cov']
        out[tuple(scope)] = (target,box,detail,old)
    return baseline,out,clocks


def distance(v, target, k):
    lo,hi = target[k]
    return max(0.,lo-v[k],v[k]-hi)


def paired(v, old, target, names):
    delta = np.array([distance(v,target,k)-distance(old,target,k) for k in names])
    tol = PLAN['eps']
    if max(delta)<-tol:
        return 'all_strict'
    if max(delta)<=tol and min(delta)<-tol:
        return 'weak'
    if min(delta)>=-tol and max(delta)<=tol:
        return 'unchanged'
    if min(delta)>=-tol:
        return 'worse'
    return 'mixed'


def trial_joint(v, target, box):
    if not la.signed(v) or any(distance(v,target,k)>1.e-10 for k in ('K','R')):
        return 'outside',None,None
    return la.joint(box,v['K'],v['R'])


def search_edge(y,lo,hi,z,beta):
    """Candidate high-energy path on a box edge at the required covariance."""
    H = la.center_matrix(len(y))
    q = H@y
    w = q@H/(q@q)
    free = np.flatnonzero((z>lo+1.e-10)&(z<hi-1.e-10))
    if len(free)>6:
        return None
    best = None
    for ends in product((False,True),repeat=len(free)):
        vertex = np.clip(z,lo,hi)
        vertex[free] = np.where(ends,hi[free],lo[free])
        for swap in [-1,*range(len(vertex))]:
            point = vertex.copy()
            if swap>=0:
                point[swap] = hi[swap]+lo[swap]-point[swap]
            for j in np.flatnonzero(abs(w)>1.e-10):
                u = point.copy()
                u[j] += (beta-w@u)/w[j]
                if lo[j]<=u[j]<=hi[j]:
                    amplitude = np.linalg.norm(H@u)/np.linalg.norm(q)
                    if best is None or best[0]<amplitude:
                        slope = ((H@u)@H[:,j])/(q@H[:,j])
                        best = amplitude,u,slope,j
    return best


def adjust_flows(box,detail,k,beta,edge):
    """Find feasible movements inside the rounding bands. No original data are edited."""
    yl,yh,kl,kh,y,lo,hi = box
    H = la.center_matrix(len(y))
    _,c,t,pivot = edge
    # Use the local slope only to select a candidate, never to exclude one.
    wc = -2*H.T@H@(c-t*y)/np.exp(c)
    wq = 2*H.T@H@(t*c+(k*k-2*t*beta)*y)/np.exp(y)
    V,W = np.eye(6).reshape(2,3,6)
    new_rows, ranges, volume = [], [], []
    for j,row in enumerate(detail):
        A,b = [], []
        def limit(var,l,h):
            A.append(-var)
            b.append(-l)
            if np.isfinite(h):
                A.append(var)
                b.append(h)
        limit(sum(V),np.exp(yl[j]),np.exp(yh[j]))
        limit(sum(W),np.exp(kl[j]),np.exp(kh[j]))
        for (q,(rate,idle,cap)),v,w in zip(row['process'],V,W,strict=True):
            limit(v,q-.5,q+.5)
            limit(w-v,*idle)
            limit(w,*cap)
            limit(v-rate[0]*w,0.,np.inf)
            limit(rate[1]*w-v,0.,np.inf)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', 'Unrecognized options detected.*', OptimizeWarning)
            fit = linprog(wc[j]*sum(W)+wq[j]*sum(V),A_ub=A,b_ub=b,method='highs-ds',
                          options={'threads':1})
        if not fit.success:
            return None
        # Move just inside the box and recompute all process-specific bounds from scratch.
        q = fit.x[:3]*.9999 + row['flows']*.0001
        bands = np.array([la.d.joint_bounds((x,x),*r[1]) for x,r in zip(q,row['process'],strict=True)])
        l,h = la.intersection([row['aggregate'],bands.sum(0)])
        if min(bands[:,1]-bands[:,0])<0 or l>=h:
            return None
        require(yl[j]-1.e-12<=np.log(q.sum())<=yh[j]+1.e-12, 'Total and recycling bridge')
        new_rows.append(dict(row,flows=q,bands=bands))
        volume.append(sum(q))
        ranges.append((l,h))
    L,U = np.log(ranges).T
    y = np.log(volume)
    v = np.where(c-lo<hi-c,L,U)
    w = (H@y)@H/np.linalg.norm(H@y)**2
    if abs(w[pivot])<1.e-11:
        return None
    v[pivot] += (beta-w@v)/w[pivot]
    if L[pivot]<=v[pivot]<=U[pivot]:
        return new_rows,y,L,U,v
    return None


def upper_cell(L,U,box,k,beta,lam):
    """Return a rigorous upper relaxation and slope for a candidate monthly box.

    H de-means the adjacent differences. At a match, ||HC||^2 - 2 lam <HC,HQ>
    - (k^2-2 lam beta)||HQ||^2 is zero. Upper-bound the last (concave)
    term by its tangent around y. The remaining objective is affine in Q
    and convex in C separately, so four states per month suffice.
    """
    yl,yh,_,_,y,*_ = box
    n = len(y)-1
    H = la.center_matrix(len(y))
    scale = (H@y)@(H@y)
    a = k*k-2*lam*beta
    require(a>0, 'Tangent sign')
    C = np.stack((L,L,U,U),axis=1)
    Q = np.stack((yl,yh,yl,yh),axis=1)
    def energy(c,u,v):
        return c*c-2*lam*c*u-a*(2*u*v-v*v)
    value = np.full((4,4),-np.inf)
    np.fill_diagonal(value,0)
    back = []
    edges = energy(C[1:,None,:]-C[:-1,:,None],Q[1:,None,:]-Q[:-1,:,None],np.diff(y)[:,None,None])
    for d in edges:
        links = value[:,:,None]+d[None,:,:]
        back.append(links.argmax(1))
        value = links.max(1)
    value -= energy(C[-1,None,:]-C[0,:,None],Q[-1,None,:]-Q[0,:,None],y[-1]-y[0])/n
    head,tail = np.unravel_index(value.argmax(),value.shape)
    score = float(value[head,tail]/scale)
    pos = [tail]
    for arr in reversed(back):
        pos.append(arr[head,pos[-1]])
    ix = (np.arange(n+1),pos[::-1])
    c,u = C[ix],Q[ix]
    dev = (H@c)@(H@u)-beta*(2*(H@y)@(H@u)-scale)
    close(energy(H@c,H@u,H@y).sum()/scale, score, 1.e-10)
    return score,c,dev


def partition(box,k,beta):
    pending = [(box[2],box[3],0)]
    checked,limit = 0,-np.inf
    while pending:
        L,U,depth = pending.pop()
        checked += 1
        radius = min(.2,.49*k*k/max(abs(beta),1.e-14))
        a,b = -radius,radius
        c0 = c1 = None
        for _ in range(22):
            lam = (a+b)*.5
            val,c,dev = upper_cell(L,U,box,k,beta,lam)
            if val < -1.e-9:
                limit = max(limit,val)
                break
            if dev>0:
                c0,a = c,lam
            else:
                c1,b = c,lam
        else:
            if c0 is None or c1 is None or depth>=35 or np.max(abs(c0-c1))<1.e-10 or checked>1000:
                return None
            j = np.argmax(abs(c0-c1))
            l,h = L.copy(),U.copy()
            l[j] = h[j] = (L[j]+U[j])/2
            pending.extend(((l,U,depth+1),(L,h,depth+1)))
    return dict(nodes=checked,upper=limit)


def refine(box,detail,k,r):
    """Boundary cases: a fully checked path or a cover of strict exclusion bounds."""
    beta = (1+k*k-r*r)/2
    y,lo,hi = box[4:]
    z,_ = la.bracket(y,lo,hi,beta,True)
    if z is not None:
        edge = search_edge(y,lo,hi,z,beta)
        if edge is not None:
            found = (detail,y,lo,hi,edge[1]) if edge[0]>=k else adjust_flows(box,detail,k,beta,edge)
            if found is not None:
                data,y,L,U,high = found
                low,_ = la.bracket(y,L,U,beta,False)
                H = la.center_matrix(len(y))
                def gap(c):
                    return np.linalg.norm(H@c)/np.linalg.norm(H@y)-k
                if low is not None and gap(low)<=0<=gap(high):
                    u = brentq(lambda w:gap(low+w*(high-low)),0.,1.)
                    return 'attained',low+u*(high-low),None,data
    cut = partition(box,k,beta)
    return ('excluded' if cut else 'unresolved'),None,cut,detail


def evaluate(vintage, summaries, old, panel, history, witnesses):
    cost = PLAN['costs'][vintage]
    results = []
    offset = (vintage-1)*288 if vintage else 0
    for (px,pt),(target,box,detail,archive) in panel.items():
        labels, comparisons = [], []
        attained, excluded, unresolved = [], [], []
        for i,(v,w) in enumerate(zip(summaries,old,strict=True)):
            idx = offset+i
            status, path, cut = trial_joint(v,target,box)
            witness = detail
            if status == 'unresolved':
                status,path,cut,witness = refine(box,detail,v['K'],v['R'])
            if status == 'attained':
                tag = f'cost{cost}_px{px}_pt{pt}'
                witnesses.extend(la.disaggregate(path,witness,v['K'],v['R'],tag,idx))
                attained.append(idx)
            elif status == 'excluded':
                excluded.append(dict(id=idx, **cut))
            elif status == 'unresolved':
                unresolved.append(idx)
            labels.append(status)
            pairs = {k:paired(v,w,target,names) for k,names in DIFF.items()}
            comparisons.append(pairs)
            diff = {k:distance(v,target,k)-distance(w,target,k) for k in DIFF['decomposition']}
            history.append(dict(px=px,pt=pt,cost=cost,id=idx,zero=i,positive=la.signed(v),
                                status=status,**pairs,**diff))
        got = [summaries[j-offset] for j in attained]
        measures = ['K','R','U','load','offset_K','P','now_Q','lag_Q','now_K','now_R',
                    'lag_K','lag_R','auto','plan_lag_gap','plan_lag_expected','plan_gap_surprise']
        if not vintage:
            require(attained == archive['attained'] and
                    [z['id'] for z in excluded] == [z['id'] for z in archive['excluded']], 'Baseline matching')
        def classification(rows):
            return {key:{kind:sum(r[key]==kind for r in rows)
                         for kind in ('all_strict','weak','unchanged','mixed','worse')} for key in DIFF}
        reached = o.ranges([{k:v[k] for k in measures} for v in got]) if got else {}
        compatible = [comparisons[i-offset] for i in attained]
        old_ids = set(archive['attained'])
        new_ids = {i-offset for i in attained}
        narrowing = [i for i in attained if comparisons[i-offset]['price']=='all_strict']
        counts = {k:sum(distance(v,target,k)<=PLAN['eps'] for v in got) for k in DIFF['decomposition']}
        results.append(dict(px=px,pt=pt,marginal=sum(x!='outside' for x in labels),
                            attained=attained,excluded=excluded,unresolved=unresolved,
                            matched_old=len(old_ids & new_ids),entrants=len(new_ids-old_ids),
                            departures=len(old_ids-new_ids),bounds=reached,hit=counts,all=classification(comparisons),
                            paired=classification(compatible),all_price_closer=narrowing))
    return results


def describe(summaries, entries):
    both = sum(map(la.signed,summaries))
    nominal = [r['case']['known'] for r in entries]
    full = []
    for n in (0,1,3):
        group = [v for v,k in zip(summaries,nominal,strict=True) if len(k)==n]
        require(len(group)==96, 'Unbalanced information')
        selected = ['plan_s','plan_r','plan_lag_gap','plan_lag_expected','plan_gap_surprise','now_Q','lag_Q']
        full.append(dict(known=n,both=sum(map(la.signed,group)),
                         limits=o.ranges([{k:v[k] for k in selected} for v in group])))
    return dict(n=len(summaries),raw_fail=sum(r['raw']['failed'] for r in entries),
                optimizer_true=sum(r['test']['optimizer'] for r in entries),
                both=both,positive=sum(v['now_Q']>0 for v in summaries),
                lag_positive=sum(v['lag_Q']>0 for v in summaries),information=full,
                bounds=o.ranges(summaries),max_id=int(np.argmax([v['ceiling'] for v in summaries])))


def check_price(group,clocks,panel,ref):
    a,b = PLAN['coefficient']
    mask = np.ones(27,dtype=bool)
    domain = la.support(panel[(5,.50)][1],mask)
    top = group['bounds']['ceiling'][1]
    checked = [la.separation(pair,mask,domain,top,'full',a,b,k) for k,pair in clocks.items()]
    for row,base in zip(checked,ref['restriction']['full'],strict=True):
        require(row['rule']==base['rule'] and row['cov']==base['cov'], 'Quote alignment')
        close(row['max_cov']-base['max_cov'],top-base['ceiling'])
    return dict(full=checked[0],last=checked[1],n=len(checked),
                separation=sum(x['gap']>1.e-8 for x in checked),
                minimum=min(x['gap'] for x in checked))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan']==PLAN and [item['cost'] for item in v['cases']]==PLAN['costs'], 'Cost grid')
    ref = la.validate(read(la.OUT))
    for i,row in enumerate(v['cases']):
        s = row['summary']
        require(s['n']==288 and 0<=s['both']<=min(s['positive'],s['lag_positive'])
                and sum(g['both'] for g in s['information'])==s['both'], 'Sign counts')
        if not i:
            require(s['both']==ref['all']['both'], 'Wrong benchmark')
            close(s['bounds']['ceiling'][1],ref['all']['bounds']['autocov_limit'][1])
        require(s['bounds']['plan_euler'][1]<1.e-10, 'First order')
        for scope,record in zip(PLAN['scopes'],row['market'],strict=True):
            require(scope==[record['px'],record['pt']], 'Chart precision')
            ids = record['attained']
            det = ids+[z['id'] for z in record['excluded']]+record['unresolved']
            require(len(set(det))==len(det)==record['marginal']<=s['both'], 'Joint partition')
            require(record['matched_old']+record['entrants']==len(ids) and
                    set(record['all_price_closer'])<=set(ids), 'Paired index')
            for key in DIFF:
                require(sum(record['paired'][key].values())==len(ids) and
                        sum(record['all'][key].values())==s['n'], 'Matched cases')
            for cut in record['excluded']:
                if 'nodes' in cut:
                    require(cut['nodes']>=1 and cut['upper']<-1.e-9,'Uncertified leaf')
                else:
                    l,h = cut['allowed']
                    require(cut['implied']<l-1.e-8 or cut['implied']>h+1.e-8,'Weak exclusion')
        for name in ('full','last'):
            z = row['price'][name]
            close(z['max_cov'],s['bounds']['ceiling'][1]+z['p']*z['price_variance'][1]+z['k']*z['capacity_limit']**2)
            close(z['gap'],z['cov'][0]-z['max_cov'])
    chosen = sorted({i%288 for row in v['cases'] for i in row['market'][0]['all_price_closer']})
    require(chosen==[sample['zero'] for sample in v['examples']], 'Display rule')
    return v


def run(base,zero,prepared,records,out):
    out = private_directory(out)
    sig = fingerprints(FILES)
    old = sc.sr.validate(read(sc.sr.OUT))
    require(sc.sr.portable(read(zero/'audit.json'))==old, 'Prior archive')
    new = sc.validate(read(prepared/'audit.json'))
    require(len(new['cases'])==864 and len(old['cases'])==288, 'Missing cases')
    require(sc.Planned(new['cases'][0]['case']).p.beta==PLAN['beta'], 'Discount factor')
    ref, panel, clocks = panels(base,records)
    cases, witnesses, history, replayed = [], [], [], []
    for block,h in enumerate(PLAN['costs']):
        entries = old['cases'] if not block else new['cases'][(block-1)*288:block*288]
        scored = []
        for j,r in enumerate(entries):
            idx = r['id'] if block else j
            if block:
                require(r['case']==dict(old['cases'][j]['case'],organize=h), 'Unmatched setup')
                path = prepared/f'group{idx:03}.npy'
            else:
                path = zero/f'load{idx:03}.npy'
            values = case_stats(r,path,block>0)
            scored.append(values)
            if not block:
                close(values['ceiling'],ref['restriction']['all_ceilings'][j],1.e-9)
            replayed.append(dict(cost=h,id=idx,baseline=j,**values))
        if not block:
            baseline = scored
        counts = describe(scored,entries)
        market = evaluate(block,scored,baseline,panel,history,witnesses)
        cases.append(dict(cost=h,summary=counts,market=market,price=check_price(counts,clocks,panel,ref)))
        print(h,counts['both'],[(len(t['attained']),len(t['excluded']),len(t['unresolved']))
                              for t in market],counts['bounds']['ceiling'][1],flush=True)
    subset = sorted({i%288 for row in cases for i in row['market'][0]['all_price_closer']})
    examples = []
    for i in subset:
        trace = [v for v in replayed if v['baseline']==i]
        examples.append(dict(zero=i,case=old['cases'][i]['case'],trace=trace))
    require(all(len({k.lower() for k in row})==len(row) for row in
                (replayed[0],history[0],witnesses[0])), 'Column casing collision')
    review = validate(dict(plan=PLAN,sha256_lf=sig,cases=cases,examples=examples,
                           prepared_archive=digest(prepared/'audit.json')))
    return finish(out,review,{'model.csv':replayed,'paired.csv':history,'witness.csv':witnesses})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base','zero','prepared','records','out'):
        cli.add_argument('--'+k,required=True,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    review = run(args.base,args.zero,args.prepared,args.records,args.out)
    if args.publish:
        write_json(OUT,review)
