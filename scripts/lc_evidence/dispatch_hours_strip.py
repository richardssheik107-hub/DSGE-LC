"""#908 Local D exposure to inherited levels and next-period information."""
import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np

from . import dispatch_industry_curve_tangent as old, dispatch_opening_rows as history
from .record import ROOT, VERIFY, digest, fingerprints, read, require

s = old.s
gl = s.tangent
REG = ROOT/'references/lc_evidence_dispatch_hours_strip_20261230.json'
PUBLIC = VERIFY/REG.name
COLUMNS = ('past_demand', 'past_cost', 'known_demand', 'known_cost')
OBS = (*old.OBS, 'F/P', 'H/P', 'J/P', 'log_sc', 'log_mica', 'log_salt')
FILES = list(dict.fromkeys([*old.FILES,old.PUBLIC,*history.FILES,history.PUBLIC,REG,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_hours_strip.py']))


def folder(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ROOT), 'Private paths only')
    return lab/'结构续验_20261230'/'曲线识别'/'strip'


def signature():
    require(read(REG)['id']==908 and tuple(read(REG)['columns'])==COLUMNS, 'Frozen strip registration')
    return old.basis.canonical(fingerprints(FILES))


def specs(x,v,radius):
    """Only the intercept of the first transition moves for the news columns."""
    require(len(x)==len(v)==5 and x[0].shape==(1,27) and v[0].shape==(1,32)
            and x[1].shape==(8,27) and np.shape(radius)==(2,) and min(radius)>0, 'D layout')
    seeds = np.zeros((4,27))
    seeds[0,[0,23]] = radius[0]
    seeds[1,1] = radius[1]
    columns = [gl.Residual([np.zeros_like(a) for a in v],[np.zeros_like(a) for a in x[1:]])
               for _ in COLUMNS]
    for i in range(2):
        columns[2+i].transition[0][:] = -seeds[i]
    return columns,seeds


def preview(t,x,v,j):
    """All denominators are the matched parent's own levels."""
    start,now,future = [t.allocation(x[k],v[k]) for k in (j-1,j,j+1)]
    gamma = t.m.p.gamma[3]

    def back(a,child):
        weight = child['consumption'][:,3].reshape(-1,8)**(-gamma)
        return np.sum(weight*a.reshape(-1,8),1)/np.sum(weight,1)

    h1 = back(future['forward'],future)
    h0,j0 = [back(k,now) for k in (now['forward'],h1)]
    strip = np.repeat(np.column_stack([start['forward'],h0,j0])/start['spot'][:,None],8,axis=0)

    def matrix(a,fields):
        return np.column_stack([a[f] for f in fields])

    def relative(fields):
        return matrix(now,fields)/np.repeat(matrix(start,fields),8,axis=0)

    q0 = np.repeat(start['q'],8)
    series = np.column_stack((relative(('spot','q','plant_stock')),now['forward']/now['spot'],
                              np.repeat(start['planned'],8)/q0,
                              matrix(now,('gate_out','ds','c'))/q0[:,None],
                              now['forward']/np.repeat(h0,8),h1/np.repeat(j0,8),strip,
                              relative(('q_sc','q_mica','q_salt'))))
    require(series.shape==(8**j,len(OBS)) and np.isfinite(series).all() and series.real.min()>0,
            'Aligned positive strip and cell volumes')
    return np.log(series)


def displaced(t,x,v,j,dx,dv,d,h,faces):
    X,V = s.moved(x,dx,h),s.moved(v,dv,h)
    value = preview(t,X,V,j)
    changes = old.archived.switches(faces,s.obs.faces(t,X,V))
    r = gl.residual(t,X,V)
    adjusted = [a+h*b for a,b in zip(r.transition,d.transition,strict=True)]
    return value,changes,max(s.high(r.eq),s.high(adjusted))


def local(t,x,v,j,dx,dv,d,start,faces):
    linear = gl.check(t,x,v,d,dx,dv,start)['limit']
    require(linear<=1.e-8,'Direct replay of D equations and transitions')
    z = preview(t,s.moved(x,dx,1j*gl.STEP),s.moved(v,dv,1j*gl.STEP),j).imag/gl.STEP
    analytic = old.independent.calc(t,x,v,j,dx,dv,'opening')
    gap = old.near(z[:,8:10],analytic,'Two valuation derivatives')
    steps = []
    for h in (.001,.0005):
        side = [displaced(t,x,v,j,dx,dv,d,a,faces) for a in (h,-h)]
        secant = (side[0][0]-side[1][0])/(2*h)
        steps.append(dict(h=h,error=old.near(z,secant,'Finite strip readout',1.e-6),
                          peaks=[k[2] for k in side],switches=[k[1] for k in side]))
    return z,dict(linear=linear,direct=gap,steps=steps)


def pair(t,x,v,j,stats,path,edition):
    columns,seeds = specs(x,v,stats['radius'])
    faces = s.obs.faces(t,x,v)
    values = preview(t,x,v,j)
    old.near(values[:,:10],old.observe(t,x,v,j),'Original ten response columns',1.e-12)
    storage = path/'direction.npz'
    if edition=='A':
        dirs = gl.solve(t,x,v,columns,seeds)
    else:
        require(digest(storage)==read(path/'A.json')['sha'], 'Original first-replay derivative file')
        with np.load(storage,allow_pickle=False) as z:
            axes = [[z[key+str(k)] for k in range(5)] for key in 'xv']
        dirs = [tuple([a[i] for a in grid] for grid in axes) for i in range(4)]
    out = [local(t,x,v,j,dx,dv,d,r,faces)
           for (dx,dv),d,r in zip(dirs,columns,seeds,strict=True)]
    if edition=='A':
        require(not storage.exists(),'Preserve pre-existing arrays')
        np.savez(storage,**{key+str(i):np.stack([both[q][i] for both in dirs])
                            for q,key in enumerate('xv') for i in range(5)})
    return dict(sha=digest(storage),obs=values.tolist(),jac=np.stack([r[0] for r in out]).tolist(),
                diagnostics=[r[1] for r in out])


def run(lab,lane,mode):
    begin = time.perf_counter()
    code = signature()
    require(lane in range(8) and mode in ('pilot','A','B') and (mode!='pilot' or lane==0),'Lane')
    root = folder(lab)
    first = root/'lane0'/s.DAYS[0]/'A.json'
    if mode!='pilot':
        require(read(root/'pilot.json')==dict(code=code,first=digest(first)), 'Start after pilot')
    edition = 'B' if mode=='B' else 'A'
    study = lab.parent.parent
    base,dest = study/'交付与存量_20261226',study/'交付与货权_20261227'
    proposals = history.proposals(study,edition)
    _,panels = s.trace.load(dest)
    prior = old.signature()
    stream = s.inputs.stream(base,dest,edition,lane,8)
    for i,(day,k,j,t,(x,v),seal,_,key) in enumerate(stream):
        start = time.perf_counter()
        require(start-begin<10800 and k==lane and day==s.DAYS[i] and j==1+int(day=='2026-03'),
                'Signed order and time cap')
        src = old.folder(lab)/f'lane{k}'/day/(edition+'.json')
        earlier = read(src)
        stats = proposals[day]
        require(earlier['code']==prior and earlier['day']==day and earlier['lane']==k
                and key['delta']==stats['joint'] and seal['arm']=='both' and seal['rule']=='i1_near',
                'Original cases and opening projection')
        path = root/f'lane{k}'/day
        path.mkdir(parents=True,exist_ok=True)
        target = path/(edition+'.json')
        header = dict(code=code,day=day,k=k,prev=digest(src),opening=stats,tree=seal['tree'])
        phase = 'resume'
        if target.exists():
            a = read(target)
            require(all(a[p]==v0 for p,v0 in header.items()) and a['sha']==digest(path/'direction.npz'),
                    'Unchanged existing pair')
        else:
            with s.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
                t.s = x[0][0].copy()
                ref = panels['both_i1_near'][i][k*8**j:(k+1)*8**j]
                s.archive(t,x,v,j,ref)
                data = pair(t,x,v,j,stats,path,edition)
                old.near(np.array(data['obs'])[:,:10],earlier['base'],'#868 address agreement',1.e-12)
                if edition=='B':
                    require(dict(header,**data)==read(path/'A.json'),'Independent archive replay')
                old.basis.seal(target,dict(header,**data))
                phase = 'replay' if edition=='B' else 'solve'
        print(datetime.now().isoformat(),mode,lane,day,phase,round(time.perf_counter()-start,3),flush=True)
        if mode=='pilot':
            pilot = root/'pilot.json'
            if not pilot.exists():
                old.basis.seal(pilot,dict(code=code,first=digest(first)))
            return
    require(i==21,'All target months')


def review(lab):
    root = folder(lab)
    code = signature()
    signed,checks = [],[]
    for k in range(8):
        for day in s.DAYS:
            path = root/f'lane{k}'/day
            a = read(path/'A.json')
            require(a==read(path/'B.json') and a['code']==code and a['day']==day and a['k']==k and
                    a['sha']==digest(path/'direction.npz') and
                    np.shape(a['jac'])==(4,64 if day=='2026-03' else 8,len(OBS)), 'Paired signed rows')
            signed.append(digest(path/'A.json'))
            checks.extend(a['diagnostics'])
    steps = [z for r in checks for z in r['steps']]
    return dict(source=code,pairs=len(signed),directions=len(checks),private=old.basis.canonical(signed),
                linear=max(r['linear'] for r in checks),analytic=max(r['direct'] for r in checks),
                reading=max(z['error'] for z in steps),
                active=[sum(bool(c) for z in steps if z['h']==h for c in z['switches']) for h in s.STEPS],
                failed=[sum(p>1.e-8 for z in steps if z['h']==h for p in z['peaks']) for h in s.STEPS])


def verify(a):
    require(a['source']==signature() and a['pairs']==176 and a['directions']==704 and
            len(a['private'])==64 and all(0<=a[k]<=1.e-8 for k in ('linear','analytic')) and
            0<=a['reading']<=1.e-6 and all(len(a[k])==2 and all(0<=r<=1408 for r in a[k])
                                            for k in ('active','failed')), 'Complete tangent checks')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--lane',type=int,default=0)
    p.add_argument('--action',choices=('pilot','A','B','review'),default='review')
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    if a.action!='review':
        require(a.lab is not None and not a.publish,'Private pilot or lane')
        run(a.lab,a.lane,a.action)
        return
    result = review(a.lab) if a.lab else read(PUBLIC)
    verify(result)
    if a.publish:
        require(a.lab is not None and not PUBLIC.exists(),'Only a new complete private review')
        old.basis.seal(PUBLIC,result)
    require(result==read(PUBLIC),'Public and private receipts agree')
    print(result)


if __name__=='__main__':
    main()
