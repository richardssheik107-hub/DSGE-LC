"""#962. Moving parent with eight stored conditional derivatives, no subtree solves."""
import argparse
from pathlib import Path
import numpy as np

from . import dispatch_bridge_debt as debt, dispatch_v2_residuals as rows
from .record import ROOT, VERIFY, read, require, fingerprints, digest, write_json

fb, old = debt.fb, debt.old
renew, peak = old.patch.renew, old.peak
REG = ROOT/'references/lc_evidence_dispatch_timing_parent_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*debt.FILES,debt.PUBLIC,*rows.FILES,*fb.FILES,*old.FILES,
                            REG,Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_timing_parent.py']))
BOUNDS = dict(raw=1.e-8,scaled=1.e-8,transition=1.e-11,check=1.e-10,steps=8,halvings=10)
TOL = BOUNDS['raw']
UNITS = ('raw','scaled')


def signature():
    spec = read(REG)
    require(spec['id']==962 and spec['bounds']==BOUNDS and
            spec['case']==dict(pair=4,arm='both',rule='i1_near',signs=[9,8],editions=['A','B'],
                               children=8,innovations=16), 'One registered high-stock parent')
    debt.verify(read(debt.PUBLIC))
    return fb.canonical(fingerprints(FILES))


def response(w,H,change):
    require(w.shape==(8,32) and H.shape==(8,32,27) and change.shape==(8,27)
            and peak(change-change[3])<=BOUNDS['transition'], 'One common endogenous transmission')
    return w+np.einsum('ijk,ik->ij',H,change)


def metrics(r):
    require(r.shape==(32,) and np.isfinite(r).all(),'All 32 parent rows')
    return dict(limit=peak(r),row=int(abs(r).argmax()),E16=abs(float(r[4])),
                E35=peak(r[6:10]),quote=peak(r[10:13]),plan=abs(float(r[18])))


def child_ledgers(t,y,a):
    """Current identities only. No predicted grandchildren or terminal rows."""
    errors = renew.screen.accounts.detail(t,y,a)['errors']
    m = t.m
    bare = rows._static(m,a)
    scaled = bare/np.array([1.,m.c0.wage,m.c0.output])
    cells = np.minimum(a['mult']/m.c0.spot,a['space']/(m.c0.q*np.r_[m.other,m.ded*m.mix]))
    values = dict(static=bare,normalized=scaled,slots=cells,
                  E33=np.column_stack([errors[k] for k in old.patch.BUDGET]),
                  E38=errors[old.patch.RESOURCE][:,None],
                  flow=np.column_stack([errors[k] for k in ('gate_balance','order_balance','total_stock')]))
    require(all(len(v)==16 for v in values.values()),'Every child and collateral twin')
    per = {key:abs(v).reshape(8,-1).max(1) for key,v in values.items()}
    limit = np.maximum.reduce(list(per.values()))
    return dict(maxima={k:peak(v) for k,v in per.items()},fails=int(np.sum(limit>TOL)),
                by_child={k:v.tolist() for k,v in per.items()})


def debt_gap(t,ctx,a):
    """#955 necessary interval at each new J, B. Record the actual fiscal residual separately."""
    x,z,y = ctx[:3]
    m,p = t.m,t.m.p
    f = debt.frac
    J = f(z['j'][0])
    W,B = -sum(map(f,x[0,11:14])),-sum(map(f,y[0,11:14]))
    require(J>TOL and B>0 and W>0 and sum(map(f,x[0,14:16]))==0
            and np.all(y[:,8]==z['j'][0]) and np.all(y[:,11:14]==z['next_bonds'][0,:3])
            and tuple(p.gamma)==(1,2,2,2) and np.all(m.prob==1./16),'Common investment, bonds and masses')
    slope = f(p.chi_j)+f(m.change)
    A = (f(p.pj_bar)*f(np.exp(x[0,2]))+f(p.congestion)*sum(map(f,x[0,7:9]))
         +slope*J-f(m.change)*f(x[0,8]))
    I,G = [[f(p.beta)/16/f(c)**2 for c in a['consumption'][:,i]] for i in (1,3)]
    L = list(map(f,a['shadow'][:,2]))
    lo,hi,_ = debt.envelope(A+debt.EPS+slope*debt.Q(1,10**11)+debt.Q(1,10**12),
                            W,B,I,G,L,debt.Q(0))
    q = f(z['bond_price'][0])
    gap = W-f(z['consumption'][0,3])-q*B
    return dict(lower=float(lo),upper=float(hi),gap=float(lo-hi),finance_budget=abs(float(gap)))


def audit(t,x0,v,y0,w0,H,origin,sign,faces):
    y = old.advance(t,x0,v)
    ctx = renew._context(t,x0,y,v,sign)
    x,z,full,kept = ctx[:4]
    move = kept-origin[3]
    require(peak(move-(y-y0))<=BOUNDS['transition'],'Identical inherited displacement')
    w = response(w0,H,move)
    a = t.allocation(full,np.repeat(w,2,axis=0))
    native = renew._evaluate(t,ctx,v,w,sign)
    residual = {k:t.residual(x,v,w,k=='scaled')[0] for k in UNITS}
    err = max(peak(r-native[k+'_rows']) for k,r in residual.items())
    require(err<=BOUNDS['check'] and native['branches']==16, 'Expanded and folded parent agree')
    switches = fb.tr.local.changes(faces,fb.interface(t,ctx,v,w))
    levels = [fb.tr.accounting(t,b,c) for b,c in ((x,z),(full,a))]
    violations = max(max(r['bounds'] for r in levels),
                     max(0.,float(-min(z['mult'].min(),a['mult'].min()))))
    m = native['maxima']
    bad = bool(native['bad'] or 'debt_over' in native['failed'] or
               min(z['consumption'].min(),a['consumption'].min())<=0. or
               violations>TOL or m['volume']>renew.screen.ck.threshold('volume'))
    test = {k:metrics(r) for k,r in residual.items()}
    limit = max(c['limit'] for c in test.values())
    child = child_ledgers(t,full,a)
    shift = dict(J=float(move[0,8]),bonds=peak(move[:,11:14]),F=float(move[0,16]),
                 plan=float(move[0,17]),all=peak(move))
    rec = dict(parent=test,limit=limit,fold=err,domain=not bad,bounds=violations,
               switches=switches,parent_ledger=levels[0],child=child,shift=shift,
               debt=debt_gap(t,ctx,a),interface=bool(native['passed'] and not child['fails']),
               native_failed=sorted(native['failed']),native_bad=sorted(native['bad']),
               controls=v[0].tolist(),children=w.tolist(),rows={k:r.tolist() for k,r in residual.items()})
    return rec


def jacobian(t,x,v,y,w,H,scaled):
    def fun(b):
        a = response(w,H,old.advance(t,x,b)-y)
        return t.residual(*old.uniform(x,b,a),scaled)[0]
    return np.column_stack([fun(v+1j*old.EPS*d[None]).imag/old.EPS for d in np.eye(32)])


def acceptable(r,current):
    return bool(r['domain'] and not r['switches'] and r['limit']<current)


def iteration(t,x0,v0,y0,w0,H,sign,prior,proof,replay=None):
    origin = renew._context(t,x0,y0,v0,sign)
    x = origin[0]
    require(renew._evaluate(t,origin,v0,w0,sign)==proof['renewed'][old.SIGNS.index(sign)],
            'Original failed #722 feedback')
    faces = fb.interface(t,origin,v0,w0)
    def at(v):
        return audit(t,x0,v,y0,w0,H,origin,sign,faces)
    v = v0.copy()
    start = current = at(v)
    require(current['domain'] and not current['switches'] and current['limit']>TOL,
            'Admissible but failed initial parent')
    history = []
    stop = 'budget'
    for step in range(BOUNDS['steps']):
        J = jacobian(t,x,v,origin[3],w0,H,True)
        r = np.array(current['rows']['scaled'])
        if not step:
            dv = np.array(prior['scaled']['dv'])
            change = old.advance(t,x,v+1j*old.EPS*dv[None]).imag/old.EPS
            require(peak(change-prior['scaled']['dy'])<=BOUNDS['check'] and
                    peak(dv-prior['raw']['dv'])<=BOUNDS['check'],'Archived #955 displacement')
            for key in UNITS:
                A = J if key=='scaled' else jacobian(t,x,v,origin[3],w0,H,False)
                require(peak(np.subtract(current['rows'][key],prior[key]['residual']))<=BOUNDS['check']
                        and peak(A@dv+current['rows'][key])<=BOUNDS['check'],'Old linear system')
        elif replay is None:
            try:
                dv = np.linalg.solve(J,-r)
            except np.linalg.LinAlgError:
                stop = 'singular'
                break
        else:
            if step==len(replay['history']) and replay['stop']=='singular':
                require(np.linalg.matrix_rank(J)<32,'Confirmed singularity')
                stop = 'singular'
                break
            dv = np.array(replay['history'][step]['direction'])
        require(peak(J@dv+r)<=BOUNDS['check'],'Replayed Newton direction')
        tries = []
        history.append(dict(direction=dv.tolist(),tries=tries))
        for cut in range(BOUNDS['halvings']+1):
            a = 2.**(-cut)
            trial = v+a*dv[None]
            try:
                nxt = at(trial)
            except (FloatingPointError,OverflowError,RuntimeWarning) as e:
                tries.append(dict(alpha=a,accepted=False,error=type(e).__name__))
                continue
            passed = acceptable(nxt,current['limit'])
            tries.append(dict(alpha=a,accepted=passed,review=nxt))
            if passed:
                v,current = trial,nxt
                break
        else:
            stop = 'no_descent'
            break
        if current['limit']<=TOL:
            stop = 'tolerance'
            break
    return dict(sign=sign,start=start,history=history,stop=stop,final=current)


def extract(row):
    p = row['parent']
    return dict(limit=row['limit'],domain=row['domain'],switches=sum(row['switches'].values()),
                raw=p['raw'],scaled=p['scaled'],parent_ledger=row['parent_ledger'],
                child=row['child']['maxima'],child_fails=row['child']['fails'],
                child_min={k:min(v) for k,v in row['child']['by_child'].items()},
                failed=row['native_failed'],
                shift=row['shift'],debt=row['debt'],interface=row['interface'],fold=row['fold'])


def aggregate(record):
    trials = [x for r in record['history'] for x in r['tries']]
    require(trials and 'review' in trials[0], 'Numerical full-step readout')
    return dict(start=extract(record['start']),full=extract(trials[0]['review']),
                end=extract(record['final']),stop=record['stop'],tries=len(trials),
                accepted=[x['alpha'] for x in trials if x['accepted']],
                limits=[x['review']['limit'] for x in trials if x['accepted']])


def folder(lab):
    home = lab/'结构续验_20261230'/'父子联立'/'缩约复核'
    require(lab.is_absolute() and home.resolve()==home and not home.is_relative_to(ROOT),
            'Private files only')
    return home


def compute(lab):
    code = signature()
    source = fb.registration()
    evidence = fb.destination(lab)/'evidence.json'
    saved = lab/'结构续验_20261230'/'接续复核'
    file = saved/'核对.json'
    inputs = read(file)
    require(digest(file)==read(REG)['direction'] and digest(saved/'check.py')==inputs['sha256']
            and digest(saved/'登记.md')==inputs['registration'] and
            digest(evidence)==inputs['receipt921']==read(fb.PUBLIC)['private'],'Archived sources')
    home = folder(lab)
    home.mkdir(exist_ok=True,parents=True)
    stores,summary = [],[]
    master = None
    for ed in 'AB':
        t,x,v,y,w,_,_,proof,_,seal = old.archive(lab,ed)
        require(seal==source['anchors'],'Original eight child controls')
        with fb.parallel.model.installed(t,'both'),fb.tp.terminal(t),np.errstate(all='raise',under='ignore'):
            if ed=='A':
                H = fb.derivatives(lab,source,y,w)
                require(old.src._array_sha(H)==read(evidence)['roots'],'Eight signed root derivatives')
            for sign in old.SIGNS:
                prior = inputs['results'][len(summary)]
                require((prior['ed'],prior['sign'])==(ed,sign),'Same private direction order')
                path = home/f'{ed}{sign}.json'
                if master is None and path.exists():
                    master = read(path)
                item = iteration(t,x,v,y,w,H,sign,prior['origin'],proof,master)
                if master is None:
                    master = item
                require(item['stop']==master['stop'] and
                        item['final']['controls']==master['final']['controls'] and
                        item['final']['children']==master['final']['children'],'Paired endpoint')
                if not path.exists():
                    write_json(path,item)
                require(read(path)==item,'Preserve failed and accepted attempts')
                stores.append(digest(path))
                summary.append(aggregate(item))
    require(len(summary)==4 and all(x==summary[0] for x in summary) and
            code==signature(),'Four matching interface readbacks')
    body = dict(id=962,code=code,private=fb.canonical(stores),sign_checks=4,
                subtree_solves=0,rolling=False,**summary[0])
    return dict(body,sha=fb.canonical(body))


def verify(z):
    require(z['id']==962 and z['code']==signature() and z['sign_checks']==4 and
            z['rolling'] is False and z['subtree_solves']==0 and len(bytes.fromhex(z['private']))==32
            and fb.canonical({k:v for k,v in z.items() if k!='sha'})==z['sha'],'Signed #962')
    require(z['stop'] in ('tolerance','singular','no_descent','budget') and
            0<=len(z['accepted'])==len(z['limits'])<=8 and len(z['limits'])<=z['tries']<=88 and
            all(a in [2.**-j for j in range(11)] for a in z['accepted']), 'Original budget')
    path = [z['start']['limit'],*z['limits']]
    require(path[0]>TOL and all(b<a for a,b in zip(path,path[1:])) and
            path[-1]==z['end']['limit'] and (path[-1]<=TOL)==(z['stop']=='tolerance'),
            'Reduced merit and termination')
    for a in (z['start'],z['full'],z['end']):
        require(a['limit']==max(a[k]['limit'] for k in UNITS) and 0<=a['fold']<=BOUNDS['check']
                and 0<=a['child_fails']<=8 and (not a['interface'] or
                (a['limit']<=TOL and not a['child_fails'])) and
                abs(a['debt']['lower']-a['debt']['upper']-a['debt']['gap'])<1.e-12,
                'Separate parent and child criteria')
        require(set(a['child'])==set(a['child_min'])=={'static','normalized','slots','E33','E38','flow'}
                and all(0<=v<=a['child'][k] for k,v in a['child_min'].items())
                and max(a[k]['E35'] for k in UNITS)<=a['limit']
                and all(0<=a[k]['row']<32 for k in UNITS), 'Eight-way ledger range and parent rows')
    last = z['end']
    require(last['domain'] and not last['switches'], 'Admissible endpoint')
    require(z['accepted']==[1.,1.] and z['tries']==2 and z['stop']=='tolerance'
            and z['full']['limit']==path[1] and z['full']['limit']>TOL and
            not last['interface'] and last['child_fails']==8 and last['debt']['gap']<0
            and all(last['child_min'][k]>TOL for k in ('static','normalized','E33','E38'))
            and set(last['failed'])=={'budget','ledger','resources'}
            and max(last['parent_ledger'].values())<=TOL,
            'Recorded parent convergence and eight distinct rejected child accounts')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    report = compute(args.lab) if args.lab else read(PUBLIC)
    verify(report)
    if args.publish:
        require(args.lab and not PUBLIC.exists(),'One original publication')
        write_json(PUBLIC,report)
    require(read(PUBLIC)==report,'Identical receipt')
    print(report['stop'],report['limits'],report['end'])
