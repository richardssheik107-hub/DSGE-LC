"""#974. Which frozen histories fail already within one month?"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import dispatch_support_endpoints as prev
from .record import ROOT, VERIFY, require, read, fingerprints, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_separation_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prev.FILES,prev.PUBLIC,REG,Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_support_separation.py']))
DAYS,EPS,BAND = prev.DAYS,prev.EPS,prev.BAND
KEEP = .99
SEAL = prev.canonical
STAGE = ('output','stock','both','holes','pairing','possible')
KINDS = ('center','display','alternate')
MODES = ('start','widest')


def signature():
    r = read(REG)
    require(r['id']==974 and r['eps']==EPS and r['band']==BAND and r['retain']==KEEP,
            'One gate and the same market band')
    return SEAL(fingerprints(FILES))


def read_paths(lab,ed,trees):
    """Separate self-consistent openings, indexed by target date then launch date."""
    f = lab/'行业检验_20261229'/('sequence_levels'+ed+'.json')
    p = prev.signed(f,read(prev.SEQ)['levels'])
    eligible = {d:{} for d in DAYS}
    with p.open(encoding='utf8') as fp:
        require(any(s=='  "levels": {\n' for s in fp),'#850 physical book')
        for i,origin in enumerate(DAYS):
            require(next(fp).rstrip()=='    "'+origin+'": {','Chronological trees')
            lines = ['{']
            for line in fp:
                if line.startswith('    }'):
                    break
                lines.append(line)
            row = json.loads(''.join(lines)+'}')
            levels = np.stack([row[k] for k in ('q','stock','picked','flex')],axis=-1)
            require(levels.shape==(4096,4,4) and np.isfinite(levels).all(),'Gate panel')
            for offset,growth in enumerate(trees[origin]):
                date = DAYS[i+offset]
                require(len(prev.months(origin,date))==offset+1,'No bridge')
                layer = prev.depth(origin)+offset
                stride = 8**(3-layer)
                parent = levels[::stride,layer-1,:2]
                current = levels[::stride,layer]
                prev.equal(np.repeat(current,stride,axis=0),levels[:,layer])
                p0,s0 = parent.T
                q,s,x,f = current.T
                require(min(q.min(),s.min(),x.min(),parent.min())>0. and f.min()>=0.,'Gate signs')
                prev.equal(growth,np.log(current[:,:2]/parent))
                prev.equal(q+KEEP*s0,x+f+s)
                eligible[date][origin] = np.column_stack([q,s,s0,x,f])/p0[:,None]
            del row,lines
    return eligible


def limits(obs,name):
    z,small,_ = obs
    val,half = z[:,:,0],z[:,:,1]
    center = np.log(val[:,1]/val[:,0])
    if name=='display':
        lo = np.log((val[:,1]-half[:,1])/(val[:,0]+half[:,0]))
        hi = np.log((val[:,1]+half[:,1])/(val[:,0]-half[:,0]))
    else:
        require(name in KINDS,'Registered data scope')
        if name=='alternate':
            center[1] = small
        lo = hi = center
    return np.exp(lo-BAND),np.exp(hi+BAND),center


def stage(mask,hull):
    if not hull.all():
        return 'both' if not hull.any() else ('stock' if hull[0] else 'output')
    if not mask.any(0).all():
        return 'holes'
    if not mask.all(1).any():
        return 'pairing'
    return 'possible'


def classify(diff,lo,hi,center):
    take = (diff>=lo)&(diff<=hi)
    hull = (diff.min(0)<=hi)&(diff.max(0)>=lo)
    signed = (abs(np.log(diff)-center)<=BAND)&(prev.signs(np.log(diff))==prev.signs(center))
    return dict(reason=stage(take,hull),single=take.any(0).tolist(),
                signed=bool(signed.all(1).any()),passed=bool(take.all(1).any()))


def movement(low,high):
    """Union of signed displacements, no interpolation across branches."""
    good = high>=low-EPS
    if not good.any():
        return dict(side='none',bound=None,which=None)
    dist = np.maximum(0.,np.maximum(low,-high))
    k = int(np.argmin(np.where(good,dist,np.inf)))
    side = ('flat' if dist[k]<=EPS else 'up' if (low[good]>EPS).all()
            else 'down' if (high[good]<-EPS).all() else 'disjoint')
    return dict(side=side,bound=float(dist[k]),which=k)


def actions(nodes,lo,hi):
    """Q and S endpoints can move independently inside the two observation bands."""
    q,s,r,x,f = nodes.T
    gate = x+f
    a,b = lo[0]+r*(KEEP-hi[1]),hi[0]+r*(KEEP-lo[1])
    # Independent calculation in changes via the original stock identity.
    prev.equal(a-gate,lo[0]-q+s-r*hi[1])
    prev.equal(b-gate,hi[0]-q+s-r*lo[1])
    free = movement(np.maximum(a,0.)-gate,b-gate)
    fixed = movement(np.maximum(a,x)-gate,b-gate)
    # At original G, Q must belong to both its observation band and the S-induced interval.
    same_gate = np.maximum(lo[0],gate+r*(lo[1]-KEEP))<=np.minimum(hi[0],gate+r*(hi[1]-KEEP))+EPS
    require(bool(same_gate.any())==(free['side']=='flat')==(fixed['side']=='flat'),
            'Production-only check')
    same_q = (q>=lo[0])&(q<=hi[0])&(q+r*(KEEP-lo[1])>=x-EPS)
    return dict(free=free,fixed=fixed,hold_output=bool(same_q.any()),hold_gate=bool(same_gate.any()))


def scenario(m,obs,name):
    lo,hi,y = limits(obs,name)
    out = classify(np.stack([m[:,0],m[:,1]/m[:,2]],axis=1),lo,hi,y)
    out.update(actions(m,lo,hi))
    require(not out['passed'] or (out['hold_output'] and out['hold_gate']),'Unchanged gate and Q')
    return out


def summarize(rows):
    counts = dict(n=len(rows),reason={k:sum(z['reason']==k for z in rows) for k in STAGE},
                  signed=sum(r['signed'] for r in rows),hold_q=sum(r['hold_output'] for r in rows),
                  hold_g=sum(r['hold_gate'] for r in rows),either=sum(
                      r['hold_output'] or r['hold_gate'] for r in rows))
    for name in ('free','fixed'):
        m = [r[name] for r in rows]
        y = [q['bound'] for q in m if q['bound'] is not None and q['bound']>EPS]
        counts[name] = dict(sides={k:sum(q['side']==k for q in m)
                                  for k in ('flat','up','down','disjoint','none')},
                            median=float(np.median(y)) if y else None)
    return counts

def linkage(block,bank,obs,previous):
    result = {}
    for name,reference in zip(KINDS,('steel','steel_display','small'),strict=True):
        whole,local,separate,hull = [],[],[],[]
        for j,d in enumerate(block):
            lo,hi,y = limits(obs[d],name)
            for field,origins in ((local,block[:j+1]),(whole,bank[d].keys())):
                use = np.vstack([bank[d][key] for key in origins if key in bank[d]])
                r = classify(np.column_stack((use[:,0],use[:,1]/use[:,2])),lo,hi,y)
                field.append(r['passed'])
            separate.append(all(r['single']))
            hull.append(r['reason'] in ('holes','pairing','possible'))
        joined = previous[reference]['mixed']['joint']<=EPS
        sequence = [all(hull),all(separate),all(whole),all(local),joined]
        require(sequence==sorted(sequence,reverse=True),'Window relaxations are nested')
        result[name] = sequence
    return result


def edition(lab,ed):
    stamp = read(prev.PUBLIC)
    prev.verify(stamp)
    archive = read(lab/'结构续验_20261230/库存端点'/f'windows{ed}.json')
    require(SEAL(archive)==stamp['private'],'Original #972 result')
    trees,obs = prev.archive(lab,ed)
    bank = read_paths(lab,ed,trees)
    private,report = {},{}
    for mode in MODES:
        bydate = {}
        for d in DAYS:
            origins = [d] if mode=='start' else list(bank[d])
            m = np.vstack([bank[d][i] for i in origins])
            row = {k:scenario(m,obs[d],k) for k in KINDS}
            require(not row['center']['passed'] or row['display']['passed'],'Display relaxation')
            bydate[d] = dict(origins=origins,n=len(m),**row)
        private[mode] = bydate
        report[mode] = {name:summarize([v[name] for v in bydate.values()]) for name in KINDS}
        report[mode]['n'] = sum(v['n'] for v in bydate.values())
        report[mode]['joint_side'] = {k:sum(
            r['display']['free']['side']==r['alternate']['free']['side']==k for r in bydate.values())
            for k in ('up','down')}
    for k,n in ((2,20),(3,17)):
        cases = {d:linkage(DAYS[i:i+k],bank,obs,archive[str(k)][d])
                 for i,d in enumerate(DAYS) if prev.horizon(d)>=k}
        require(len(cases)==n,'Same audited windows')
        private[str(k)] = cases
        report[str(k)] = {label:np.array([a[label] for a in cases.values()]).sum(0).tolist()
                          for label in KINDS}
    return report,private


def verify(r):
    require(r['id']==974 and r['code']==signature() and r['sha']==SEAL(
        {k:v for k,v in r.items() if k!='sha'}) and len(r['private'])==64,'Signed release')
    u = r['results']
    require(u['start']['n']==1856 and u['widest']['n']==1856+13824+69632,'Original depth counts')
    for key in KINDS:
        for mode in MODES:
            v = u[mode][key]
            counts = v['reason']
            require(set(counts)==set(STAGE) and sum(counts.values())==v['n']==22 and
                    min(counts.values())>=0 and
                    counts['possible']<=min(v['hold_q'],v['hold_g'])<=v['either']<=22,
                    'Mutually exclusive causes')
            for p in ('free','fixed'):
                side = v[p]['sides']
                require(sum(side.values())==22 and side['flat']==v['hold_g'] and
                        (v[p]['median'] is None or v[p]['median']>EPS),'Physical action bounds')
        for key2,size in [('2',20),('3',17)]:
            row = u[key2][key]
            require(len(row)==5 and size>=row[0]>=row[-1]>=0 and sorted(row,reverse=True)==row,
                    'Monthly obstruction and path overhead')
        a,b = [u[arm][key] for arm in MODES]
        require(b['reason']['possible']>=a['reason']['possible'] and b['hold_g']>=a['hold_g']
                and b['hold_q']>=a['hold_q'],'Opening set expansion')
    return u['widest']['display']['reason']


def compute(lab,publish):
    require(lab.resolve()==lab and not lab.is_relative_to(ROOT),'Private archives')
    code = signature()
    a,b = (edition(lab,ed) for ed in 'AB')
    require(a==b and code==signature(),'Two independent archives')
    for ed,(_,panel) in zip('AB',(a,b),strict=True):
        p = lab/'结构续验_20261230/库存端点'/f'separation{ed}.json'
        if publish and not p.exists():
            write_json(p,panel)
        require(read(p)==panel,'Retain dated failures and witnesses')
    r = dict(id=974,code=code,results=a[0],private=SEAL(a[1]))
    return dict(r,sha=SEAL(r))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    arg = parser.parse_args()
    require(arg.lab or not arg.publish,'Signed private replay first')
    body = compute(arg.lab,arg.publish) if arg.lab else read(PUBLIC)
    print(verify(body))
    if arg.publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    require(read(PUBLIC)==body,'Existing receipt')
