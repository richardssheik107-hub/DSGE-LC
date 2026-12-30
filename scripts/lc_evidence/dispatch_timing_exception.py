"""#964. Two-archive verification of one dated nonlinear response after #961 stopped."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import dispatch_timing_exception_trial as trial, dispatch_screen as sc, dispatch_v2_state as ledger
from .record import ROOT, VERIFY, digest, read, require, write_json, fingerprints

s,ref,plain,DAY = trial.s,trial.ref,trial.plain,trial.DAY
REG,PUBLIC = trial.REG,VERIFY/trial.REG.name
FILES = list(dict.fromkeys([*trial.FILES,*ledger.FILES,*sc.FILES,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_timing_exception.py']))
TOL = trial.TOL
peak = sc.peak


class View:
    def __init__(self,original):
        self.original = original

    def __getattr__(self,name):
        return getattr(self.original,name)


def split(states,sigma,signs,j):
    """Independent recursion from this parent's state. No archived innovation list."""
    require(j in range(4) and len(signs)==16 and sigma>0,'Exactly one dated split')
    known = .8*states[:,0]+states[:,24]
    if j==1:
        known += states[:,0]-states[:,23]
    y = known[:,None]+(.5 if j==0 else 1.)*sigma*signs
    return known,y


def rebuild(t,key,sign,v):
    state = sc.old.root(t,key['cover'],sign,key['ratio'],key['delta'])
    x = [sc.model.opening(t.m,state)[None]]
    for j in range(4):
        a = x[-1]
        z = t.allocation(a,v[j])
        y = sc.timed.transition(t,a,z)
        known,current = split(a,t.m.primitive[0],t.m.eps[:,0],j)
        y[:,:,0],y[:,:,23] = current,known[:,None]
        require(not np.any(y[:,:,24]),'No extra future installments')
        x.append(y[:,1::2].reshape(-1,27).copy())
    return x


class Arrival(View):
    """For the unchanged #606 checks only, the first effective draw is half-sized."""
    def __init__(self,m):
        super().__init__(m)
        self.primitive = (.5*m.primitive[0],*m.primitive[1:])

    def successors(self,x,z):
        y = self.original.successors(x,z)
        y[:,:,0] -= self.primitive[0]*self.eps[:,0]
        return y


class Book(View):
    """The #875 book visits the root, its retained children and its native children."""
    def __init__(self,m,x):
        super().__init__(m)
        self.x = x

    def successors(self,x,z):
        require(len(x) in (1,8,16),'Only root and the full first siblings in #875')
        j = int(len(x)!=1)
        state = np.repeat(self.x[j],2 if len(x)==16 else 1,axis=0)
        require(peak(state[:,[0,23]]-x[:,[0,23]])<1.e-12,'Exact dated opening or first-level book')
        y = self.original.successors(x,z)
        if not j:
            y[:,:,0] -= .5*self.primitive[0]*self.eps[:,0]
        else:
            add = .5*self.primitive[0]*np.repeat(self.eps[1::2,0],len(x)//8)
            y[:,:,0] += add[:,None]
            y[:,:,23] += add[:,None]
        return y


def economic(t,x,v):
    maximum,minimum,detail = {},{},{}
    count = 0
    for j,(state,control) in enumerate(zip(x,v,strict=True)):
        z,e,low,*_ = sc.accounts.controls(t,state,control)
        sc.combine(maximum,e)
        sc.combine(minimum,low,True)
        sc.combine(detail,ledger._ledger(t.m,state,control,z))
        if j==4:
            sc.combine(maximum,sc.leaf.leaf(t,state,control,z))
            continue
        # The #911 representation adds the known installment in a scratch x24.
        # Its invariance for current allocation and equations is checked below.
        virtual,adapter = state.copy(),View(t)
        if j==0:
            adapter.m = Arrival(t.m)
        if j==1:
            virtual[:,24] += state[:,0]-state[:,23]
        alt = t.allocation(virtual,control)
        require(peak(*(z[k]-alt[k] for k in z))<=1.e-12,'Only the next transition uses x24')
        child = t.allocation(x[j+1],v[j+1])
        for scale in (True,False):
            actual = t.equations(state,z,child,scale)
            require(peak(actual-t.equations(virtual,alt,child,scale))<=1.e-12,'Unmodified current rows')
        e,low = sc.parent(adapter,virtual,z,x[j+1],v[j+1],j==3)
        restored = x[j+1].copy()
        if j==0:
            restored[:,0] += restored[:,0]-restored[:,23]
        e['shock'] = max(e['shock'],sc.signed._innovation_error(t.m,state,restored))
        e['transition'] = max(e['transition'],peak(x[j+1][:,17].reshape(len(state),8)-z['planned'][:,None]))
        sc.combine(maximum,e)
        sc.combine(minimum,low,True)
        count += len(state)*16
    require(count==9360,'Every native innovation including both collateral copies')
    tol = lambda k: sc.ck.threshold('transition' if k=='paid_carry' else k)
    failed = [k for k,a in maximum.items() if not 0<=a<=tol(k)]
    low = [k for k,a in minimum.items() if not a>0.]
    margins = sc.arrival.s.d.margins(t,x,v)
    bad = any(r['nonpositive'] or r['over'] for r in margins)
    return dict(edges=count,maxima=maximum,physical=detail,failed=failed,low=low,breach=bad,
                passed=not (failed or low or bad) and max(detail.values())<=TOL)


def sign_audit(t,X,V,key,sign):
    x = rebuild(t,key,sign,V)
    old = t.s
    try:
        t.s = x[0][0].copy()
        gap = []
        for j,(u,b) in enumerate(zip(X,x,strict=True)):
            diff = u-b
            if sign==0:
                diff[:,3] -= 2*t.m.p.shock_scales[3]*t.m.p.shock_persistence[3]**j
            gap.append(peak(diff))
        require(max(gap)<=1.e-11,'Independent 27-state replay')
        audit = economic(t,x,V)
        err = t.measure(x,V)
        audit.update(sign=sign,transition=max(gap),measure=err)
        audit['passed'] = audit['passed'] and err['limit']<=TOL
        if audit['passed']:
            view = View(t)
            view.m = Book(t.m,x)
            book = ref.book.audit(view,x,V,1)
            values = s.observe(t,x,V)
            s.marks.same(book['repricing'],values[:,8:10],'Full native third mark and reduced strip')
            audit.update(book=book,values=values)
        return plain(audit)
    finally:
        t.s = old


def receipt(home,stamp):
    r = read(home/'solve.json')
    start = read(home/'start.json')
    log = r['log']
    trace = log['trace']
    require(r['input']==start['input']==stamp and r['start']==digest(home/'start.json')
            and start['budget']==trial.CLOCK and r['transition']<=1.e-11 and
            trace[0]==dict(alpha=0.,**start['initial']) and 1<=len(trace)<=19 and
            all(b['merit']<a['merit'] for a,b in zip(trace,trace[1:])) and
            [z['merit'] for z in log['trials'] if z['accepted']]==[z['merit'] for z in trace[1:]],
            'Single numerical path and retained trials')
    return r


def run(lab,ed):
    t,x,v,key,row,stamp = trial.baseline(lab,ed)
    home = trial.folder(lab)
    r = receipt(home,stamp)
    X,V = trial.solver.read_policy(home/'policy.npz',r['policy'])
    with s.gl.parallel._single_thread(),ref.case.case.original.model.installed(t,'both'),np.errstate(
            all='raise',under='ignore'):
        baseline = s.observe(t,x,v)
        require(baseline.tolist()==row['base'] and t.measure(x,v)['limit']<=TOL,'Original #875 empirical root')
        require(t.measure(X,V)['limit']==r['log']['trace'][-1]['limit'],'Submitted solution')
        s.check_transition(x,[(a-b)/.5 for a,b in zip(X,x,strict=True)],0)
        report = [sign_audit(t,X,V,key,i) for i in (1,0)]
        print(ed,[(a['passed'],a['failed'],a['low'],a.get('book',{}).get('passed')) for a in report],flush=True)
        require(all(a['passed'] for a in report),'Full equation and accounting validation')
        exact = np.asarray(report[0]['values'])
        s.marks.same(exact,report[1]['values'],'Same sign-twin response')
        require(report[0]['book']['passed']==report[1]['book']['passed'],'Twin financial status')
        slope = np.asarray(row['delay'])
        with np.load(s.folder(lab)/f'{DAY}_0.npz',allow_pickle=False) as f:
            dx,dv = ([f[k+str(j)][0] for j in range(5)] for k in 'xv')
        change,check = s.replay(t,x,v,s.direct(x,v)[0],dx,dv,0)
        require(change.tolist()==row['delay'] and check==row['checks'][0],'Original signed tangent')
        faces = s.f.s.obs.faces(t,x,v)
        final = s.f.s.obs.faces(t,X,V)
        def at(h):
            moved = s.f.s.moved
            return s.f.s.obs.faces(t,moved(x,dx,h),moved(v,dv,h))
        half,small,tiny = (at(h) for h in (.5,.001,.0005))
        def switches(ref,actual):
            return {k:np.flatnonzero(value!=actual[k]).tolist() for k,value in ref.items()
                    if not np.array_equal(value,actual[k])}
        trigger = switches(faces,small)
        require(set(trigger)=={'leaf_flex'} and len(trigger['leaf_flex'])==1 and
                not switches(faces,tiny),'Only registered switch at the two local tests')
        history = dict(trigger=trigger,linear=switches(faces,half),
                       endpoint=switches(faces,final),difference=switches(half,final))
        amplitude = {}
        for name,a,b,d in [('state',X,x,dx),('control',V,v,dv)]:
            amplitude[name] = [peak(u-w-.5*f) for u,w,f in zip(a,b,d,strict=True)]
        parent = {}
        for name,a,b in [('D',x,v),('endpoint',X,V)]:
            z = t.allocation(a[0],b[0])
            parent[name] = [float(z[k][0]) for k in ('spot','forward','planned','q','plant_stock')]
        predicted = baseline+.5*slope
        eligible = all(a['book']['passed'] for a in report)
        metrics = None
        if eligible:
            _,market,_ = s.marks.archive(lab,ed)
            metrics = {mark:[s.metrics(z,market[DAY][mark][0]) for z in (baseline,predicted,exact)]
                       for mark in s.marks.MARKS}
        return plain(dict(stamp=stamp,solve=digest(home/'solve.json'),checks=report,faces=history,
                          layers=amplitude,parent=parent,D=baseline,linear=predicted,exact=exact,
                          actual_delta=exact-baseline,remainder=exact-predicted,metrics=metrics))


def review(lab):
    home = trial.folder(lab)
    rows = []
    for ed in 'AB':
        r = run(lab,ed)
        path = home/f'review{ed}.json'
        if not path.exists():
            write_json(path,r)
        require(read(path)==r,'Unchanged private endpoint and signed diagnostics')
        rows.append(r)
    require(rows[0]==rows[1],'Independent A and B replay equality')
    return rows[0]

def summarize(r,sol):
    checks = r['checks']
    require([a['sign'] for a in checks]==[1,0] and
            all(a['edges']==9360 and a['passed'] and not a['failed'] and not a['low']
                and not a['breach'] and a['measure']['limit']<=TOL for a in checks),
            'The numerical and resource audit must pass before any comparison')
    z,y,x = (np.asarray(r[k]) for k in ('D','linear','exact'))
    require(z.shape==x.shape==y.shape==(8,21) and np.isfinite([z,y,x]).all()
            and np.array_equal(x-y,r['remainder']) and np.array_equal(x-z,r['actual_delta']),
            'Complete paired observables')
    diagnostics = {}
    for j,name in enumerate(s.OBS):
        d,l = x[:,j]-z[:,j],y[:,j]-z[:,j]
        diagnostics[name] = dict(change=peak(d),linear=peak(l),error=peak(d-l),
                                 agreement=int((np.sign(d)==np.sign(l)).sum()))
    parent = np.log(np.array(r['parent']['endpoint'])/r['parent']['D'])
    strip = parent[0]+x[0,10:13]-z[0,10:13]
    require(abs(strip[0]-parent[1])<1.e-12,'Near price repriced at this parent')
    financial = []
    for c in checks:
        b = c['book']
        layers = {}
        for k,q in b['layers'].items():
            g,u = np.array(q['gain']),np.array(q['vertex'])
            require(np.array_equal(np.asarray(list(q['owner_out'].values())).T,
                                   (abs(g)>TOL)|(abs(u)>TOL)),'Owner support threshold')
            layers[k] = dict(n=q['n'],support=sum(q['supported']),invalid=sum(q['invalid']),
                             eligible=sum(q['eligible_F']),slack=q['min_collateral'],
                             gain=g.max(0),vertex=u.max(0),audit=max(q['max_error'].values()))
        financial.append(dict(passed=b['passed'],layers=layers))
    faces = r['faces']
    switch = {name:{k:len(a) for k,a in vals.items()} for name,vals in faces.items()}
    trigger = faces['trigger']['leaf_flex'][0] in faces['endpoint'].get('leaf_flex',[])
    log = sol['log']
    worst = lambda evaluate:max(evaluate(c) for c in checks)
    return plain(dict(steps=len(log['trace'])-1,rejected=sum(not v['accepted'] for v in log['trials']),
                      reason=log['reason'],seconds=log['seconds'],start=log['trace'][0]['limit'],
                      limits=[p['limit'] for p in log['trace'][1:]],
                      raw=worst(lambda c:max(c['measure']['raw'])),
                      scaled=worst(lambda c:max(c['measure']['score'])),
                      native=worst(lambda c:max(c['maxima'][k] for k in ('raw','scaled','leaf_raw','leaf_scaled'))),
                      accounts=worst(lambda c:max(c['maxima'][k] for k in ('budget','resources','ledger'))),
                      balance=worst(lambda c:max(c['physical'].values())),
                      transfer=worst(lambda c:max(c['transition'],c['maxima']['transition'],c['maxima']['shock'])),
                      parent=parent,strip=strip,faces=switch,trigger=trigger,layer_errors=r['layers'],
                      observations=diagnostics,books=financial,scores=r['metrics']))


def build(lab):
    home = trial.folder(lab)
    r = review(lab)
    require(r['stamp']['code']==trial.signature() and r['solve']==digest(home/'solve.json'),
            'Original registered correction')
    sol = receipt(home,r['stamp'])
    require(sol['policy']==digest(home/'policy.npz'),'Exact saved control')
    body = dict(id=964,sha256_lf=fingerprints(FILES),
                seals=dict(start=sol['start'],solve=r['solve'],policy=sol['policy'],
                           reviews=[digest(home/f'review{ed}.json') for ed in 'AB']),
                archives=2,signs=[1,0],edges_per_sign=9360,attempts=1,decision='stop',
                numerical=True,financial=False,result=summarize(r,sol))
    return dict(body,hash=s.seal(body))


def verify(body):
    require(body['id']==964 and body['sha256_lf']==fingerprints(FILES) and
            body['hash']==s.seal({k:v for k,v in body.items() if k!='hash'}) and
            len(trial.signature())==64,'Signed exception and prior inputs')
    seals = body['seals']
    require(len(seals['reviews'])==2 and seals['reviews'][0]==seals['reviews'][1] and
            all(len(bytes.fromhex(key))==32 for key in (seals['start'],seals['solve'],
                seals['policy'],seals['reviews'][0])),'Same audit on both branches of the archive')
    require(body['attempts']==1 and body['archives']==2 and body['edges_per_sign']==9360 and
            body['signs']==[1,0] and body['decision']=='stop' and body['numerical'] is True and
            body['financial'] is False,'Numerical pass with stopped financial comparison')
    return validate(body['result'])


def validate(r):
    limits = r['limits']
    require(r['steps']==len(limits)==5 and r['rejected']==0 and r['reason']=='internal'
            and 0<r['seconds']<=trial.CLOCK['seconds'] and limits[-1]==max(r['raw'],r['scaled'])
            and all(a>b>=0 for a,b in zip([r['start']]+limits,limits))
            and 0<=r['transfer']<=1.e-11 and r['scores'] is None and
            all(0<=r[k]<=TOL for k in ('raw','scaled','native','balance','accounts')),
            'No market scoring of unsupported extension and complete endpoint checks')
    require(r['trigger'] is True and r['faces']['trigger']=={'leaf_flex':1} and
            r['faces']['endpoint']==r['faces']['linear']=={'leaf_flex':64,'flex':16}
            and r['faces']['difference']=={} and len(r['books'])==2,'Exact active-set counts')
    for book in r['books']:
        require(book['passed'] is False,'Keep financial rejection')
        for k,n in (('opening_two',1),('exit_two',8),('opening_three',1)):
            a = book['layers'][k]
            require(a['n']==a['eligible']==n and a['slack']>0 and a['invalid']==0 and
                    a['support']==(n if k=='exit_two' else 0) and 0<=a['audit']<=TOL and
                    all(len(a[name])==3 and all(abs(v)>TOL if k!='exit_two' and j<2
                        else abs(v)<=TOL for j,v in enumerate(a[name])) for name in ('gain','vertex')),
                    'The parent alone fails both owner comparisons')
    require(set(r['observations'])==set(s.OBS) and len(r['parent'])==5 and len(r['strip'])==3 and
            abs(r['parent'][1]-r['strip'][0])<1.e-12 and r['parent'][1]>0 and
            all(len(r['layer_errors'][k])==5 and min(r['layer_errors'][k])>=0 for k in ('state','control')),
            'Repriced parent, all five dates and all 21 columns')
    for a in r['observations'].values():
        require(a['agreement']==8 and abs(a['change']-a['linear'])<=a['error']+1.e-12
                and 0<=a['error']<=a['change']+a['linear']+1.e-12,
                'Matched-address response bounds')
    return dict(numerical=True,financial=False,decision='stop')


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Full archive required')
    result = build(args.lab.resolve()) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if args.lab:
        require(result==read(PUBLIC),'Signed dual-archive comparison')

