"""Matched-state attribution for the unchanged R26. State probes are not replacement policies."""
import argparse
import ast
import csv
import hashlib
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import wealth_reference as wr
from .record import (VERIFY, check_hashes, digest, fingerprints, private_directory,
                     read, require, rows, write_csv, write_json)

rp, rat, rr = wr.wr.rp, wr.wr.rat, wr.rr
FILES = [*wr.FILES, wr.OUT, Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_stress_channels_20261220.json'
BLOCKS = {'W':[11,12,13,14,15,16], 'M':[1], 'K':[6,7,8,9,10], 'X':[0,2,3,4,5,17,18,19]}
MASK = [''.join(k for i,k in enumerate(BLOCKS) if n & (1<<i)) or 'anchor' for n in range(16)]
EXTRA = ['reset_bonds','reset_contracts','offset_I_with_W']
FULL = MASK[-1]
PLAN = dict(paths=40,months=69,failed=95,dates=rp.PLAN['dates'],limit=rr.PLAN['limit'],
            settlement=rr.PLAN['settlement'],replay_tol=1e-12,identity_tol=1e-12,
            blocks=BLOCKS,extra=EXTRA,order=['T7','R7'],branches=16,
            selection='Original 17 stress tapes then 24 persistent tapes in ID order. Keep first '
            'exact tape occurrence. Retain every failed visit plus fixed dates, counting overlaps once.',
            scope='Signed factorial contrasts of frozen single-center errors. No simulation from '
            'artificial states, no parameter changes, no coefficient selection, no estimating frequencies.')
EQ = {'I':rp.PRODUCER,'F':rp.EULER[3],'stock':'stock_interior',
      'dual':'E24.inventory.dual_violation','complement':'E24.inventory.complementarity',
      'mature':'E14.mature_envelope','build':'E15.construction_envelope_0',
      'output':'E09.production_foc','budget':'E33.budget_F','resource':'E38.final_resources_redundant_audit'}
SPLIT = ['I','stock','mature','build','output','budget','F']
BRIDGE = ['risk2','risk4','risk6','coordinates']


def references():
    a,b = rp.reference(),wr.validate(read(wr.OUT))
    require(a['weights']['7']==b['weight'] and a['paths']['stress']['failed_rows']==59
            and b['paths']['persistent']['failed_rows']==69, 'Reference totals')
    return a,b


def selection(original,extra):
    seen,duplicates,selected = {},[],[]
    for path,group,ref in zip((original,extra),('stress','persistent'),references(),strict=True):
        require(read(path/'audit.json')==ref,'Wrong archive')
        keys = ref['local_sha256']
        tapes = [t for t in rows(path/'tapes.csv',keys['tapes.csv']) if t['group']==group]
        require(sorted(int(t['path']) for t in tapes)==list(range(len(tapes))),'Path IDs')
        file = path/'observations.csv'
        with file.open('rb') as f:
            require(hashlib.file_digest(f,'sha256').hexdigest()==keys[file.name],'Archive SHA256')
        with file.open(encoding='utf-8-sig',newline='') as f:
            visits = []
            for t in csv.DictReader(f):
                if t['tag']==group:
                    if t['valid']=='True' and int(t['t']) not in PLAN['dates']:
                        t.pop('raw')
                    visits.append(t)
        lookup = {(int(t['path']),int(t['t'])):t for t in visits}
        require(len(visits)==len(lookup)==len(tapes)*PLAN['months']==ref['paths'][group]['audited'],
                'Incomplete visits')
        for t in sorted(tapes,key=lambda u:int(u['path'])):
            path_id = int(t['path'])
            tape = tuple(json.loads(t['tape']))
            name = group+str(path_id)
            require(float(t['initial'])==1 and len(tape)==PLAN['months'],'Initial stock or horizon')
            hist = [lookup[path_id,j] for j in range(len(tape))]
            if tape in seen:
                old,source = seen[tape]
                for r,s in zip(hist,source,strict=True):
                    require(r['sign']==s['sign'] and r['valid']==s['valid'] and
                            np.max(abs(np.array(json.loads(r['state']))-json.loads(s['state'])))<1e-12
                            and abs(float(r['peak'])-float(s['peak']))<1e-12,'Duplicated tape changed')
                duplicates.append([old,name])
                continue
            seen[tape] = (name,hist)
            for j,r in enumerate(hist):
                bad = float(r['peak'])>PLAN['limit']
                require(not r['error'] and r['valid']==str(not bad) and int(r['sign'])==tape[j]
                        and float(r['floor'])>0 and float(r['settlement'])<=PLAN['settlement'],'Row gate')
                if bad or j in PLAN['dates']:
                    selected.append(dict(path=name,t=j,bad=bad,sign=tape[j],state=json.loads(r['state']),
                        raw=ast.literal_eval(r['raw']),choice=[float(r[k]) for k in rr.FIELDS],
                        binding=r['binding'],floor=float(r['floor'])))
    require(duplicates==[['stress11','persistent14']] and len(seen)==PLAN['paths'] and
            sum(t['bad'] for t in selected)==PLAN['failed'],'Deduplicated sample')
    return selected


def variations(x,anchor):
    require(x.shape[1]==20 and sorted(sum(BLOCKS.values(),[]))==list(range(20)),'Partition')
    for mask,label in enumerate(MASK):
        y = np.tile(anchor,(len(x),1))
        for i,cols in enumerate(BLOCKS.values()):
            if mask & (1<<i):
                y[:,cols] = x[:,cols]
        yield label,y
    for name,cols in zip(EXTRA[:2],(slice(11,14),slice(14,17)),strict=True):
        y = x.copy()
        y[:,cols] = anchor[cols]
        yield name,y
    yield EXTRA[2],rp.redistribute(x,anchor,'I_W')


def decompose(f):
    """Möbius inversion on an anchored four-factor cube, with visits on axis 1."""
    require(f.shape[0]==16,'Need the complete cube')
    d = f.copy()
    for bit in (1,2,4,8):
        for i in range(16):
            if i & bit:
                d[i] -= d[i^bit]
    error = max(float(np.max(abs(f[k]-sum(d[j] for j in range(16) if j&k==j)))) for k in range(16))
    require(error<PLAN['identity_tol'],'Factor sum')
    return d,error


def sdf_split(m,z,f):
    """For A-E[M Y], isolate (bond - E[M])*E[Y]. Keep true prices, controls and M."""
    p = m.p
    n = len(z['q'])
    cond = lambda v:v.reshape(n,-1)
    mean = lambda v:v@m.prob
    w = p.beta*(cond(f['consumption'][:,1])/z['consumption'][:,1,None])**(-p.gamma[1])
    rent = p.alpha_q*p.nu_q/(1+p.nu_q)*(z['q']/z['capacity'])**(1+p.nu_q)
    terms = dict(stock=(z['spot']-m.share*z['U']+p.storage_linear+p.storage_quadratic*z['inv'],
                        m.loss*cond(f['spot']+(1-m.share)*f['U'])),
                 mature=(z['shadow'][:,0]-rent,(1-p.depreciation)*cond(f['shadow'][:,0])),
                 build=(z['shadow'][:,1]+p.congestion*z['j'],cond(f['shadow'][:,3])))
    euler = z['bond_price']-mean(w)
    values = {}
    for k,(a,y) in terms.items():
        mu = mean(y)
        cov = mean((w-mean(w)[:,None])*(y-mu[:,None]))
        values[k] = (euler*mu,a-z['bond_price']*mu-cov)
    return values


class Traced(rat.Frozen):
    """Observe final coordinates without altering the production evaluation routine."""
    def evaluate(self,z,only_price=False):
        if not only_price:
            self.captured.append(z.copy())
        return super().evaluate(z,only_price)

    def __call__(self,x):
        # Execute the same settlement and decision code, at most eight distinct
        # polynomial evaluations per block (paired collateral signs share controls).
        paired = (len(x)%2==0 and np.array_equal(x[::2,:3],x[1::2,:3]) and
                  np.array_equal(x[::2,4:],x[1::2,4:]))
        stride = 16 if paired else 8
        chunks,coords = [],[]
        for j in range(0,len(x),stride):
            part = x[j:j+stride]
            self.captured = []
            chunks.append(super().__call__(part))
            a = np.vstack(self.captured)
            require(len(part) in (len(a),2*len(a)),'Compressed branch count')
            coords.append(np.repeat(a,len(part)//len(a),axis=0))
        result = {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
        self.coords = np.vstack(coords)
        return result


def tables(m):
    # At risk order k, the unmodified Taylor state polynomial has degree 7-k.
    return [np.array([rat.pack(rat.coefficient(m.real,j,7-k,k),7-k) for j in (6,8)])
            for k in (2,4,6)]


def correction(policy,plain,coords,taylor,rational):
    """Separate R7 minus T7 at each policy's own decisions into coordinate and risk terms."""
    levels = policy.positive_anchor[[6,8]]
    m = policy.m
    pieces,dets = [],[]
    for start in range(0,len(coords),8):
        z = coords[start:start+8]
        det = rat.evaluate_table(z,policy.tables[0][[6,*rat.OWNERS]],7)
        unit = 1+det[:,1:]
        require(unit.min()>0,'Denominator')
        d = unit.prod(axis=1)
        base = levels*(1+det[:,:2])
        delta = []
        for j,exponent in enumerate(rat.POWERS):
            degree = 5-2*j
            num = rat.evaluate_table(z,policy.tables[j+1][[6,8]],degree)
            raw = rat.evaluate_table(z,plain[j],degree)
            base += levels*raw
            delta.append(levels*(num/d[:,None]**exponent-raw))
        # The compressed state of each policy incorporates its own current settlement,
        # and at t+1 also its own transition. This difference is not a risk-order term.
        delta.append(base-taylor[start:start+len(z)])
        pieces.append(np.stack(delta,axis=1))
        dets.append(np.column_stack((unit,d)))
    pieces = np.vstack(pieces)
    gap = float(np.max(abs(rational-taylor-pieces.sum(axis=1))))
    require(gap<1e-13 and m.p.gamma[1]==2,'Taylor block reconciliation')
    return pieces,np.vstack(dets),gap


def euler_bridge(prob,beta,c0,c1,f0,f1,dc,df,db):
    """Exact symmetric difference for gamma_I=2. No mixed policy enters the gate."""
    r = (c0[:,None]/f0+c1[:,None]/f1)
    u = .5*(1/f0+1/f1)[:,:,None]*dc[:,None,:]
    v = .5*((c0+c1)[:,None]/(f0*f1))[:,:,None]*df
    return db-beta*np.sum((r*prob)[:,:,None]*(u-v),axis=1)


def compare(policy,plain,now,child,coords,orig,records):
    pair = lambda z:np.column_stack((z['bond_price'],z['consumption'][:,1]))
    n = len(records)
    t,u = orig
    a,b,c,d = pair(t),pair(now),pair(u),pair(child)
    xy = np.vstack((coords,policy.coords))
    delta,den,eps = correction(policy,plain,xy,np.vstack((a,c)),np.vstack((b,d)))
    nxt = lambda col:col.reshape(n,16)
    bridge = euler_bridge(policy.m.prob,policy.p.beta,a[:,1],b[:,1],nxt(c[:,1]),nxt(d[:,1]),
                          delta[:n,:,1],delta[n:,:,1].reshape(n,16,4),delta[:n,:,0])
    table = []
    for j,r in enumerate(records):
        dc = den[n+j*16:n+(j+1)*16]
        table.append(dict(D=float(den[j,-1]),Dmin=float(min(den[j,-1],dc[:,-1].min())),
            Iratio=float(den[j,0]),Dratio=float(den[j,1]),Fratio=float(den[j,2]),
            block_gap=eps,**dict(zip(BRIDGE,bridge[j].tolist(),strict=True))))
    return table


def audit(m,policy,x,requested=None,plain=None):
    now = policy(x)
    coords = policy.coords if plain is not None else None
    future = m.successors(x,now).reshape(-1,m.ns)
    child = policy(future)
    def fixed(u):
        require(np.array_equal(u,future),'Successor mismatch')
        return child
    try:
        checks = list(rr.au.audit(m,x,fixed,now))
    except ValueError:
        # A changed inherited queue may invalidate a single row. Audit each row
        # against its own previously computed 16 successors, preserving the reason.
        checks = []
        for i in range(len(x)):
            sl = slice(16*i,16*i+16)
            row = {k:v[i:i+1] for k,v in now.items()}
            fs = {k:v[sl] for k,v in child.items()}
            def branch(u):
                require(np.max(abs(u-future[sl]))<1e-13,'Branch mismatch')
                return fs
            try:
                checks.append(next(rr.au.audit(m,x[i:i+1],branch,row)))
            except ValueError as exc:
                require('branch ' in str(exc) and plain is None,'Unexpected failure: '+str(exc))
                margin = lambda state,vals:rr.au.margin(m,vals,rr.au.amounts(m,state,vals)).min()
                checks.append(dict(error=str(exc),floor=float(min(margin(x[i:i+1],row),
                                                                    margin(future[sl],fs)))))
    require(len(checks)==len(x),'Policy coverage')
    direct = rp.bond_errors(m,now,child)
    components = sdf_split(m,now,child)
    extra = compare(policy,plain,now,child,coords,requested,checks) if plain is not None else None
    data = []
    for j,r in enumerate(checks):
        sl = slice(16*j,16*j+16)
        minimum = float(min(now['j'][j],child['j'][sl].min()))
        free = float(min(now['inv'][j],child['inv'][sl].min()))
        if 'error' in r:
            data.append((dict(valid=False,peak=None,binding='domain',floor=r['floor'],error=r['error'],
                         investment=minimum,free=free,current_j=float(now['j'][j]),identity_gap=0.,
                         settlement=float(max(now['settlement_error'][j],child['settlement_error'][sl].max())),
                         **{k:None for k in EQ}),{},[]))
            continue
        raw = r['raw']
        fields = {k:float(raw[key]) for k,key in EQ.items()}
        gap = float(np.max(abs(direct[j]-[raw[k] for k in rp.EULER])))
        for k,(mean,rest) in components.items():
            fields[k+'_mean'] = float(mean[j])
            fields[k+'_rest'] = float(rest[j])
            gap = max(gap,abs(mean[j]+rest[j]-fields[k]))
        require(gap<PLAN['identity_tol'],'SDF reconciliation')
        require(abs(fields['dual']-min(0.,fields['stock']))<1e-15,'Inventory sign')
        success = r['peak']<=PLAN['limit'] and r['floor']>0 and r['settlement']<=PLAN['settlement']
        rec = dict(valid=bool(success),peak=r['peak'],binding=r['binding'],floor=r['floor'],
                   settlement=r['settlement'],free=free,investment=minimum,current_j=float(now['j'][j]),
                   current_I=float(now['consumption'][j,1]),bond_I=float(x[j,12]),
                   identity_gap=float(gap),**fields)
        if extra is not None:
            rec.update(extra[j])
        data.append((rec,raw,[float(now[k][j]) for k in rr.FIELDS]))
    return data,(now,child)


def grouping(selected):
    bad = np.array([s['bad'] for s in selected],bool)
    return dict(failures=bad,controls=~bad)


def stats(a):
    ar = np.array(a,float)
    v = np.abs(ar[np.isfinite(ar)])
    return dict(n=len(v),peak=float(np.max(v)) if len(v) else None,
                median=float(np.median(v)) if len(v) else None,over=int(np.sum(v>PLAN['limit'])))


def metrics(data,take):
    p = [d for d,j in zip(data,take,strict=True) if j]
    col = lambda k:np.array([d[k] for d in p])
    return dict(n=len(p),failed=int(sum(~col('valid'))),peak=stats(col('peak'))['peak'],
                domain=int(sum(col('binding')=='domain')),min_j=float(col('investment').min()),
                negative_j=int(sum(col('investment')<0)),negative_current_j=int(sum(col('current_j')<0)),
                binding=dict(Counter(r['binding'] for r in p if not r['valid'])),
                floor=float(col('floor').min()),free=float(col('free').min()),
                settlement=float(col('settlement').max()),I=stats(col('I')),
                stock=stats(col('stock')),dual=stats(col('dual')),mature=stats(col('mature')))


def summary(sample,data,baseline,delta):
    groups = grouping(sample)
    table,details,mean_split,bridge = {},{},{},{}
    field = lambda a,k:np.array([r[k] for r in a],float)
    actual = data[FULL]
    for name,take in groups.items():
        table[name] = {k:metrics(a,take) for k,a in data.items()}
        table[name]['T7'] = metrics(baseline,take)
        v = lambda k:field(actual,k)[take]
        mean_split[name] = {k:dict(raw=stats(v(k)),mean=stats(v(k+'_mean')),
                              other=stats(v(k+'_rest')),agree=int(np.sum(v(k)*v(k+'_mean')>0)))
                            for k in ('stock','mature','build')}
        mean_split[name].update({k:stats(v(k)) for k in EQ if k not in mean_split[name]})
        bridge[name] = dict(parts={k:stats(v(k)) for k in BRIDGE},
            better=int(np.sum(abs(v('I'))<abs(field(baseline,'I')[take]))),
            min_den=float(v('Dmin').min()),median_den=float(np.median(v('D'))),
            max_den=float(v('D').max()),min_terms=[float(v(k).min()) for k in ('Iratio','Dratio','Fratio')])
        details[name] = {}
        for j,k in enumerate(SPLIT):
            w = delta[:,take,j]
            anchor = field(data['anchor'],k)[take]
            finance = field(data['W'],k)[take]-anchor
            real = field(data['MKX'],k)[take]-anchor
            parts = [finance,real,v(k)-finance-real-anchor]
            require(np.isfinite(parts).all(),'Incomplete financial and real split')
            diff = np.array([v(k)-field(data[MASK[15^s]],k)[take] for s in (1,2,4,8)])
            details[name][k] = dict(anchor=float(anchor[0]),financial=stats(parts[0]),real=stats(parts[1]),
                complete=int(np.sum(np.isfinite(w).all(axis=0))),
                interaction=stats(parts[2]),largest=np.bincount(
                np.argmax(np.abs(parts),axis=0),minlength=3).tolist(),
                last={n:stats(row) for n,row in zip(BLOCKS,diff,strict=True)})
    ids = sorted(set(s['path'] for s in sample if s['bad']))
    paths = {}
    for name in ids:
        take = [i for i,s in enumerate(sample) if s['bad'] and s['path']==name]
        j = max(take,key=lambda i:actual[i]['peak'])
        values = {k:actual[j][k] for k in ['bond_I','current_I','D','Dmin','stock','stock_rest','mature',
                                         'I',*BRIDGE]}
        paths[name] = dict(n=len(take),t=sample[j]['t'],worst=values,T7_I=baseline[j]['I'],
            W=data['W'][j]['I']-data['anchor'][j]['I'],real=data['MKX'][j]['I']-data['anchor'][j]['I'],
            interaction=actual[j]['I']-data['W'][j]['I']-data['MKX'][j]['I']+data['anchor'][j]['I'],
            shifted={k:data[k][j]['I'] for k in ('WKX','WMX',*EXTRA)})
    return dict(table=table,contrasts=details,discount=mean_split,bridge=bridge,paths=paths)


def input_keys():
    a,b = references()
    return dict(weight=b['weight'],first=a['local_sha256'],second=b['local_sha256'])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['source']==input_keys(),'Frozen reference')
    require(v['n']==209 and v['distinct']==184 and v['overlap']==6 and
            v['n']==PLAN['failed']+len(PLAN['dates'])*PLAN['paths']-v['overlap'],'Panel')
    require(set(v['errors'])=={'replay','mean','bridge','blocks','factor'} and
            all(0<=e<PLAN['identity_tol'] for e in v['errors'].values()),'Reconstruction')
    require(v['evaluated']==v['unique']+v['distinct'] and 0<v['unique']<=len(MASK+EXTRA)*v['n'],
            'State accounting')
    for g,n in [('failures',95),('controls',114)]:
        rows_ = v['table'][g]
        require(list(rows_)==MASK+EXTRA+['T7'],'No missing cell')
        for t in rows_.values():
            require(n==t['n'] and t['failed']==sum(t['binding'].values())<=n and
                    t['domain']==t['binding'].get('domain',0) and all(
                        t[k]['n']==n-t['domain'] and t[k]['over']<=t['failed']-t['domain'] and
                        (t[k]['peak'] is None or t[k]['peak']<=t['peak'])
                        for k in ('I','stock','mature','dual')) and
                    t['dual']['over']<=t['stock']['over'] and t['free']>=t['floor'] and
                    bool(t['failed'])==(bool(t['domain']) or t['peak']>PLAN['limit'] or t['floor']<=0 or
                                         t['settlement']>PLAN['settlement']),'Cell gate')
        a = rows_[FULL]
        require(a['failed']==(95 if g=='failures' else 0) and
                a['I']['over']==a['failed'] and a['floor']>0 and a['settlement']<=PLAN['settlement']
                and a['stock']==v['discount'][g]['stock']['raw'],'Original gate')
        require(v['bridge'][g]['min_den']>0 and 0<=v['bridge'][g]['better']<=n and
                list(v['bridge'][g]['parts'])==BRIDGE,'Rational attribution')
        require(list(v['contrasts'][g])==SPLIT,'Missing equation')
        for k,d in v['contrasts'][g].items():
            require(sum(d['largest'])==n and list(d['last'])==list(BLOCKS),'Factor counts')
    require(sum(k['n'] for k in v['paths'].values())==95 and len(v['paths'])==6,'History counts')
    for r in v['paths'].values():
        u = r['worst']
        require(abs(u['I']-r['T7_I']-sum(u[k] for k in BRIDGE))<PLAN['identity_tol'] and
                abs(u['I']-v['contrasts']['failures']['I']['anchor']-
                    sum(r[k] for k in ('W','real','interaction')))<PLAN['identity_tol'],'Worst state')
    return v


def run(folder,original,extra,out):
    target = private_directory(out)
    sig,keys = fingerprints(FILES),input_keys()
    sample = selection(original,extra)
    x = np.array([s['state'] for s in sample])
    path = folder/'order7.npz'
    require(digest(path)==keys['weight'],'Policy SHA256')
    m = rr.guard.engine().load(path)
    require(m.ns==20 and m.interior and len(m.prob)==16 and m.p.gamma[1]==2,'Design')
    policy, taylor = Traced(m,True), Traced(m,False)
    plain = tables(m)
    # Evaluate actual points first. Reuse only exact duplicate state vectors.
    points = {}
    indexes = {}
    variants = dict(variations(x,m.base))
    for name in [FULL,*[k for k in variants if k!=FULL]]:
        indexes[name] = np.array([points.setdefault(u.tobytes(),len(points)) for u in variants[name]])
    state = np.array([np.frombuffer(k,dtype=float) for k in points])
    distinct = len(set(indexes[FULL]))
    records,baseline = [],[]
    errors = dict(replay=0.,mean=0.,bridge=0.,blocks=0.,factor=0.)
    rawpath = target/'states.csv'
    with rawpath.open('x',newline='',encoding='utf-8-sig') as file:
        log = csv.writer(file,lineterminator='\n')
        log.writerow(['index','rule','state','status','n_equations','nonzero_residuals'])
        def save(j,tag,r,d):
            log.writerow([j,tag,json.dumps(state[j].tolist()),json.dumps(r,allow_nan=False),len(d),
                          json.dumps({k:v for k,v in d.items() if v!=0},allow_nan=False)])
            errors['mean'] = max(errors['mean'],r['identity_gap'])
        for start,end in ((0,distinct),(distinct,len(state))):
            for i in range(start,end,8):
                part = state[i:min(i+8,end)]
                if start==0:
                    comp,orig = audit(m,taylor,part)
                    for j,(r,d,_) in enumerate(comp,i):
                        save(j,'T7',r,d)
                        baseline.append(r)
                    out,_ = audit(m,policy,part,orig,plain)
                else:
                    out,_ = audit(m,policy,part)
                for j,(r,d,choice) in enumerate(out,i):
                    save(j,'R7',r,d)
                    if start==0:
                        errors['bridge'] = max(errors['bridge'],abs(r['I']-baseline[j]['I']-
                                                                    sum(r[k] for k in BRIDGE)))
                        errors['blocks'] = max(errors['blocks'],r['block_gap'])
                        for k in np.flatnonzero(indexes[FULL]==j):
                            s = sample[k]
                            require(d.keys()==s['raw'].keys() and r['valid']!=s['bad']
                                    and r['binding']==s['binding'],'Changed original')
                            errors['replay'] = max(errors['replay'],abs(s['floor']-r['floor']),
                                max(abs(d[b]-s['raw'][b]) for b in d),
                                float(np.max(abs(np.array(s['choice'])-choice))))
                    records.append(r)
                if i==start or (i-start)%200==0:
                    print('R7',len(records),'/',len(state),errors,flush=True)
        require(len(records)==len(state) and len(baseline)==distinct,'Incomplete run')
    panel = {k:[records[j] for j in indexes[k]] for k in variants}
    base = [baseline[j] for j in indexes[FULL]]
    cells = np.array([[[d[k] for k in SPLIT] for d in panel[t]] for t in MASK],float)
    complete = np.isfinite(cells).all(axis=(0,2))
    delta = np.full_like(cells,np.nan)
    delta[:,complete],errors['factor'] = decompose(cells[:,complete])
    rec = validate(dict(sha256_lf=sig,plan=PLAN,source=keys,n=len(x),distinct=distinct,unique=len(state),
            evaluated=len(records)+len(baseline),errors=errors,overlap=sum(s['bad'] and s['t'] in PLAN['dates']
            for s in sample),**summary(sample,panel,base,delta)))
    links = [dict(path=s['path'],t=s['t'],sign=s['sign'],bad=s['bad'],**{k:int(indexes[k][i])
             for k in variants}) for i,s in enumerate(sample)]
    factors = [dict(path=s['path'],t=s['t'],bad=s['bad'],mask=k,complete=bool(complete[i]),
                    **{key:val if np.isfinite(val) else None for key,val in zip(SPLIT,delta[j,i],strict=True)})
               for i,s in enumerate(sample) for j,k in enumerate(MASK)]
    require(sig==fingerprints(FILES) and digest(path)==keys['weight'],'Changed during evaluation')
    write_csv(target/'visits.csv',links)
    write_csv(target/'factors.csv',factors)
    rec['local_sha256'] = {}
    for name in ('states.csv','visits.csv','factors.csv'):
        with (target/name).open('rb') as file:
            rec['local_sha256'][name] = hashlib.file_digest(file,'sha256').hexdigest()
    write_json(target/'audit.json',rec)
    return rec


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','original','extra','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    args = vars(cli.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Need the frozen coefficients, two archives and a new output')
        v = run(**args)
        if publish:
            write_json(OUT,v)
        elif OUT.exists():
            require(read(OUT)==v,'Independent replay changed')
    else:
        require(not publish,'A new computation is required for publication')
        v = validate(read(OUT))
    print(v['evaluated'],v['errors'],v['table']['failures'][FULL],flush=True)
