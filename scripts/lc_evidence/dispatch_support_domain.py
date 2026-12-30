"""#973. Single submissions of #971's signed weak direction at stored D trees."""
import sys
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import dispatch_support_mixture as mix, dispatch_screen as screen
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_support_domain_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_domain.py',
         mix.PUBLIC, mix.curve.t.PUBLIC, mix.printout.PUBLIC, mix.data.PUBLIC]
curve, seal = mix.curve.t, mix.seal
AXES, STEPS = mix.printout.PARAMETERS, mix.printout.STEPS
SIGNS = (1,-1)
N = 176
TOL, STATE, EPS = 1.e-8, 1.e-11, 1.e-10
MEMORY_LIMIT = 500_000_000
OBS = ('spot','output','stock','basis','leg1','leg2')


def signature():
    z = read(REG)
    require(z['id']==973 and tuple(z['axes'])==AXES and tuple(z['log_steps'])==STEPS
            and tuple(z['signs'])==SIGNS and z['sample']['openings']==N==8*len(mix.DAYS)
            and z['limits']==dict(equations=TOL,transition=STATE,matching=EPS,peak_working_set_bytes=MEMORY_LIMIT)
            and screen.ck.threshold('transition')==STATE,'Registered combination and original tolerances')
    return seal(fingerprints(FILES))


def peak_memory():
    if sys.platform != 'win32':
        import resource
        size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(size if sys.platform=='darwin' else size*1024)
    from ctypes import Structure, WinDLL, byref, c_size_t, sizeof
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LPVOID
    class Counters(Structure):
        _fields_ = [('cb',DWORD),('faults',DWORD)]+[(k,c_size_t) for k in
                    ('peak','working','peak_pool','pool','peak_other','other','commit','peak_commit')]
    kernel = WinDLL('kernel32',use_last_error=True)
    proc = kernel.GetCurrentProcess
    proc.restype = HANDLE
    memory = kernel.K32GetProcessMemoryInfo
    memory.argtypes = (HANDLE,LPVOID,DWORD)
    memory.restype = BOOL
    gauge = Counters()
    gauge.cb = sizeof(gauge)
    require(memory(proc(),byref(gauge),gauge.cb) and gauge.peak>0,'Windows peak working set counter')
    return int(gauge.peak)


def memory_gate():
    peak = peak_memory()
    require(0<peak<MEMORY_LIMIT,'Single-process peak working set exceeds registered limit')
    return peak


@contextmanager
def shift(t, change):
    """Simultaneous installation without touching the opening or stored policy."""
    par = curve.s.par
    m = t.m
    b = m.base_model
    original = par.values(t)
    fixed = par._fixed(t)
    root = t.s.copy()
    previous = {k:vars(b)[k] for k in ('p','k','charge_store')}
    require(len(change)==3 and np.isfinite(change).all() and max(abs(change))<=max(STEPS)+EPS
            and '_local_dispatch_shift' not in vars(b),'One simultaneous registered log step')
    target = {name:original[name]*float(np.exp(jump)) for name,jump in zip(AXES,change,strict=True)}
    try:
        for name,value in target.items():
            par._install(m,name,value)
        require(par.values(t)==dict(original,**target) and np.array_equal(t.s,root) and par._fixed(t)==fixed,
                'Only the exact three effective parameters changed')
        yield
    finally:
        for key,value in previous.items():
            setattr(b,key,value)
        require(par.values(t)==original and np.array_equal(t.s,root) and par._fixed(t)==fixed,
                'Restore original policy, caches and root')


def normal(v):
    z = np.array(v,dtype=float)
    require(z.shape==(3,) and np.isfinite(z).all() and abs(abs(z).max()-1.)<EPS,'#775 full QS unit direction')
    return z*np.sign(z[np.flatnonzero(z)[0]])


def combination(values, indices, vector):
    return np.einsum('i,i...->...',vector,values[indices])


def positions(before,after):
    require(before.keys()==after.keys() and all(a.shape==after[k].shape for k,a in before.items()),
            'Original constraint families and addresses')
    return {k:np.flatnonzero(a!=after[k]).tolist() for k,a in before.items() if np.any(a!=after[k])}


def certify(raw,scaled,transition,switch):
    return dict(parent=max(raw[0],scaled[0])<=TOL, first=max(raw[1],scaled[1])<=TOL,
                equations=max(*raw,*scaled)<=TOL, transition=max(transition)<=STATE,
                unchanged=not switch, usable=(max(*raw,*scaled)<=TOL and max(transition)<=STATE and not switch))


def sample6(values):
    return mix.original(mix.curve.transform(values))


def evaluate(t,x,v,dx,dv,step,vector,target,faces,base,delta):
    """One finite evaluation of a submitted (X,V); no forward reinitialization."""
    X,V = (curve.s.moved(u,d,step) for u,d in ((x,dx),(v,dv)))
    require(np.array_equal(X[0],x[0]) and np.array_equal(t.s,x[0][0]),'Exact unshifted opening')
    with shift(t,step*vector):
        health = t.measure(X,V)
        transitions = [curve.s.high([f-t.move(p,t.allocation(p,q)).reshape(-1,t.ns)])
                       for p,q,f in zip(X[:-1],V[:-1],X[1:],strict=True)]
        switches = positions(faces,curve.s.obs.faces(t,X,V))
        actual = sample6(curve.observe(t,X,V,target))
    raw,scaled = health['raw'],health['score']
    require(np.isfinite([*raw,*scaled,*transitions]).all() and actual.shape==base.shape,'Finite full evaluation')
    error = actual-(base+delta)
    result = dict(raw=raw,scaled=scaled,transition=transitions,flags=certify(raw,scaled,transitions,switches),
                  switches=switches,max_error=abs(error).max(0).tolist(),sse=(error*error).sum(0).tolist(),
                  count=len(actual),max_movement=abs(actual-base).max(0).tolist())
    return result,actual


def inputs(lab):
    p = read(mix.printout.PUBLIC)
    m = read(mix.PUBLIC)
    q = read(curve.PUBLIC)
    mix.printout.verify(p)
    mix.verify(m)
    curve.verify(q)
    ref = [read(lab/'resolution775'/f'audit{a}.json') for a in 'AB']
    require(ref[0]==ref[1] and seal(ref[0])==p['private_sha'] and tuple(ref[0]['dates'])==mix.DAYS,
            'Original A/B precision direction')
    panels = curve.folder(lab)
    for lane in range(8):
        a,b = [panels/f'lane{lane}'/f'{s}.json' for s in 'AB']
        require(digest(a)==digest(b)==q['private'][lane] and read(a)['code']==q['code'], 'Original tangent A/B lane')
    books = []
    spot = read(mix.data.PUBLIC)
    mix.data.verify(spot)
    for side in 'AB':
        file = lab/'夜间_20261229'/'同码现货'/f'rows{side}.json'
        require(digest(file)==spot['private'],'Signed market calendar and native D observations')
        books.append(read(file))
    require(books[0]==books[1],'Exact A/B native observations')
    vectors = [normal(block['QS']['supporting_normal']) for block in ref[0]['proofs']['full']]
    rosters = [read(panels/f'lane{lane}'/'A.json')['roster'] for lane in range(8)]
    return ref[0],vectors,rosters,books[0]


def point(lab,a,b,day_index,ref,vectors,rosters,book):
    day,lane,j,t,(x,v),stamp,ratio,key = a
    require((day,lane,j,stamp,ratio,key)==(*b[:3],*b[5:]) and
            all(np.array_equal(u,w) for u,w in zip(x+v,b[4][0]+b[4][1],strict=True)),
            'Matching A/B date, labels and original five-layer controls and states')
    folder = curve.folder(lab)/f'lane{lane}'/day
    journal = [folder/f'{e}.json' for e in 'AB']
    require(digest(journal[0])==digest(journal[1])==rosters[lane][day_index],'Signed #868 endpoint row')
    record = read(journal[0])
    archive = folder/'direction.npz'
    require((record['day'],record['lane'])==(day,lane) and digest(archive)==record['result']['sha'],
            'Original date and full archived directions')
    moments = record['result']['total']
    start = slice(lane*8**j,(lane+1)*8**j)
    base = sample6(np.asarray(record['base']))
    require(np.max(abs(base-np.asarray(book[day]['model'])[start]))<=EPS,'Original #971 hidden-branch baseline')
    raw_obs = np.stack([sample6(np.asarray(z)) for z in moments])
    traces,actual,checks = [],[],[]
    with np.load(archive,allow_pickle=False) as arrays, curve.s.model.installed(t,'both'):
        t.s = x[0][0].copy()
        faces = curve.s.obs.faces(t,x,v)
        require(np.max(abs(sample6(curve.observe(t,x,v,j))-base))<=EPS,'Readouts reproduce archived D')
        for step,vector in zip(STEPS,vectors,strict=True):
            idx = 2*np.array([curve.NAMES.index(name) for name in AXES])+curve.STEPS.index(step)
            dx,dv = ([combination(arrays[f'{kind}{i}'],idx,vector) for i in range(5)] for kind in 'xv')
            require(not np.any(dx[0]),'No physical opening in the #971 direction')
            delta = step*combination(raw_obs,idx,vector)
            checks.append((2*step*raw_obs[idx,:,1:3].mean(1).T).tolist())
            for sign in SIGNS:
                result,end = evaluate(t,x,v,dx,dv,sign*step,vector,j,faces,base,sign*delta)
                traces.append(dict(day=day,pair=lane,h=step,sign=sign,**result))
                actual.append(end.tolist())
    memory_gate()
    return traces,actual,checks


def misselection(positive,negative,cols):
    p,n = (np.asarray(z)[:,cols] for z in (positive,negative))
    cross = cdist(p,n)
    ss,tt = (cdist(x,x) for x in (p,n))
    return (ss.mean(0)-cross.mean(1)-.5*ss.mean()+.5*tt.mean(),
            tt.mean(0)-cross.mean(0)-.5*tt.mean()+.5*ss.mean())


def sensitivity(diagnostics,observations,ref):
    windows = dict(full=mix.DAYS,late=mix.DAYS[8:],timed=tuple(d for d,a in zip(mix.DAYS,ref['audit'],strict=True) if a))
    lookup = {(r['day'],r['pair'],r['h'],r['sign']):(r['flags']['usable'],obs)
              for r,obs in zip(diagnostics,observations,strict=True)}
    result = {}
    for h in STEPS:
        for window,days in windows.items():
            cases = {d:[[lookup[d,k,h,s] for k in range(8)] for s in SIGNS] for d in days}
            key = f'{h}_{window}'
            eligible = sum(flag for panels in cases.values() for panel in panels for flag,_ in panel)
            total = 16*len(days)
            if eligible != total:
                result[key] = dict(eligible=eligible,total=total,computed=False)
                continue
            laws = [(np.concatenate([v for _,v in panels[0]]),np.concatenate([v for _,v in panels[1]]))
                    for panels in cases.values()]
            scores = {}
            for name,cols in mix.SETS.items():
                gaps = list(zip(*(misselection(*law,cols) for law in laws),strict=True))
                scores[name] = [mix.error_band(mix.align(days,row)) for row in gaps]
            result[key] = dict(eligible=eligible,total=total,computed=True,errors=scores)
    return result


def aggregate(rows):
    result = {}
    for h in STEPS:
        for s in SIGNS:
            items = [r for r in rows if (r['h'],r['sign'])==(h,s)]
            require(len(items)==N,'Every directional opening retained')
            counts = {k:sum(r['flags'][k] for r in items) for k in items[0]['flags']}
            maxima = {k:np.max([r[k] for r in items],axis=0).tolist() for k in ('raw','scaled','transition','max_error','max_movement')}
            face_positions = {}
            for r in items:
                for face,idx in r['switches'].items():
                    face_positions[face] = face_positions.get(face,0)+len(idx)
            result[f'{h}_{s:+d}'] = dict(counts=counts,maxima=maxima,faces=face_positions,
                                        rms_error=np.sqrt(np.sum([r['sse'] for r in items],axis=0)/
                                                          sum(r['count'] for r in items)).tolist())
    return result


def build(lab):
    out = (lab/'结构续验_20261230/估值资格/混合位移').resolve()
    require(lab.resolve()==lab and out.is_relative_to(lab) and not out.is_relative_to(ROOT),'Private directory')
    src = signature()
    ref,vectors,rosters,book = inputs(lab)
    work = lab.parent.parent
    streams = [curve.s.inputs.stream(work/'交付与存量_20261226',work/'交付与货权_20261227',ed,0,1) for ed in 'AB']
    rows,values,designs = [],[],[]
    for n,(a,b) in enumerate(zip(*streams,strict=True)):
        m,k = divmod(n,8)
        require(mix.DAYS[m]==a[0] and k==a[1],'Fixed 22 × 8 order')
        trace,actual,check = point(lab,a,b,m,ref,vectors,rosters,book)
        rows.extend(trace)
        values.extend(actual)
        designs.append(check)
        if k==7:
            print(a[0],len(rows),memory_gate(),flush=True)
    require(len(rows)==4*N and len(values)==4*N and len(designs)==N,'All registered submissions exactly once')
    actual = np.asarray(designs).reshape(22,8,2,2,3).mean(1).swapaxes(0,1)
    require(np.max(abs(actual-np.asarray(ref['designs'])))<=EPS,'Original #971 physical mean directions')
    cases = sensitivity(rows,values,ref)
    aggregate_rows = aggregate(rows)
    peak = memory_gate()
    private = out/'result.json'
    payload = dict(source=src,parameters=list(AXES),directions=[v.tolist() for v in vectors],rows=rows,values=values)
    if not private.exists():
        write_json(private,payload)
    require(seal(read(private))==seal(payload),'Stable full private diagnostics')
    peak = max(peak,memory_gate())
    body = dict(id=973,source=src,private=digest(private),directions=[v.tolist() for v in vectors],
                steps=list(STEPS),n=len(rows),panels=aggregate_rows,conditional=cases,
                measured_memory_ceiling=MEMORY_LIMIT,decision=read(mix.PUBLIC)['decision'])
    print('peak working set bytes',peak,flush=True)
    return dict(body,sha=seal(body))


def verify(result):
    require(result['id']==973 and result['source']==signature() and len(bytes.fromhex(result['private']))==32
            and result['sha']==seal({k:v for k,v in result.items() if k!='sha'}) and result['n']==4*N
            and result['measured_memory_ceiling']==MEMORY_LIMIT and result['steps']==list(STEPS)
            and result['decision']==read(mix.PUBLIC)['decision'],'Exact signed domain replay')
    require(len(result['directions'])==2 and all(np.array_equal(v,normal(v)) for v in result['directions']),
            'Original signed normalization')
    require(set(result['panels'])=={f'{h}_{s:+d}' for h in STEPS for s in SIGNS},'Both steps and both signs')
    for panel in result['panels'].values():
        counts = panel['counts']
        require(all(0<=q<=N for q in counts.values()) and counts['usable']<=min(counts.values())
                and bool(panel['faces'])==(counts['unchanged']<N),'Preserve residual and switch outcomes')
        require(all(len(panel['maxima'][k])==n for k,n in [('raw',5),('scaled',5),('transition',4),('max_error',6)])
                and len(panel['rms_error'])==6,'Original layer and target coordinates')
    require(set(result['conditional'])=={f'{h}_{w}' for h in STEPS for w in mix.WINDOWS},'Original sensitivity windows')
    for decision in result['conditional'].values():
        require(0<=decision['eligible']<=decision['total'] and
                decision['computed']==(decision['eligible']==decision['total'])==('errors' in decision),
                'No partial-window scoring after a gate failure')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',type=lambda x:Path(x).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Authorized replay required for publication')
    with curve.s.tangent.parallel._single_thread():
        result = build(args.lab) if args.lab else read(PUBLIC)
    verify(result)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,result)
    if PUBLIC.exists():
        require(read(PUBLIC)==result,'Unchanged public aggregate')
    print(result['panels'],result['conditional'])
