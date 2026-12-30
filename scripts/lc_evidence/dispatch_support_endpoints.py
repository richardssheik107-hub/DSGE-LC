"""#972. Shared endpoint lower bounds for frozen physical growth paths."""
from argparse import ArgumentParser
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import dispatch_round_inputs as printed
from .record import ROOT, VERIFY, fingerprints, months, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_support_endpoints_20261230.json'
PUBLIC = VERIFY/REG.name
SEQ, HISTORY, SPOT, RESOLUTION = [
    VERIFY/f'lc_evidence_dispatch_{name}_20261229.json'
    for name in ('industry_sequence','industry_stock_history','industry_spot_leg','local_resolution')]
PANEL = VERIFY/'lc_evidence_dispatch_bridge_paths_20261230.json'
FILES = [REG, SEQ, HISTORY, SPOT, RESOLUTION, PANEL, *printed.FILES,
         Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_support_endpoints.py']
BAND, EPS = .01, 1.e-10
METHODS = ('carry','reset','mixed','hull','wide')
SCOPES = ('steel','small','steel_display')
DAYS = [d for d in months('2024-08','2026-06') if d!='2025-04']


def canonical(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,allow_nan=False,
                                     sort_keys=True,separators=(',',':')).encode()).hexdigest()


def signature():
    r = read(REG)
    require((r['id'],r['arm'],r['rule'],r['band'],r['align'])==(972,'both','i1_near',BAND,EPS)
            and r['counts']==[[2,20,13824],[3,17,69632]] and tuple(r['methods'])==METHODS,
            'Fixed D scope and comparison')
    return canonical(fingerprints(FILES))


def signed(path,seal):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    require(h.hexdigest()==seal,'Frozen private archive')
    return path


def equal(x,y):
    require(np.shape(x)==np.shape(y) and np.allclose(x,y,atol=EPS,rtol=0.),'Signed physical alignment')


def depth(d):
    return 2 if d=='2026-03' else 1


def horizon(d):
    block = DAYS[DAYS.index(d):][:4-depth(d)]
    return next((j for j,t in enumerate(block) if len(months(d,t))!=j+1),len(block))


def stream(path):
    """Read the signed, indented #850 file one target at a time."""
    with path.open(encoding='utf8') as f:
        require(any(line=='  "levels": {\n' for line in f),'Level archive')
        for d in DAYS:
            require(next(f).rstrip()==f'    "{d}": {{','Target order')
            lines = ['{']
            for line in f:
                if line.startswith('    }'):
                    break
                lines.append(line)
            row = json.loads(''.join(lines)+'}')
            yield d,np.stack([row[key] for key in ('q','stock')],axis=-1)
            del row,lines


def archive(lab,ed):
    base = lab/'行业检验_20261229'
    origin = signed(base/f'sequence_levels{ed}.json',read(SEQ)['levels'])
    panel = signed(lab/'结构续验_20261230/延续辨别/原树核验'/f'D{ed}.npz',read(PANEL)['panels']['sha'])
    spot = read(signed(lab/'夜间_20261229/同码现货'/f'rows{ed}.json',read(SPOT)['private']))
    history = read(signed(base/f'history{ed}.json',read(HISTORY)['private']))
    levels = printed.levels(lab.parent.parent,ed,DAYS)
    observations,trees = {},{}
    with np.load(panel,allow_pickle=False) as arrays:
        for d,x in stream(origin):
            require(x.shape==(4096,4,2) and np.isfinite(x).all() and (x>0).all(),'All physical nodes')
            trees[d] = []
            for j in range(horizon(d)):
                layer = depth(d)+j
                step = 8**(3-layer)
                pair = x[::step,layer-1:layer+1]
                equal(x[:,layer-1:layer+1],pair.repeat(step,axis=0))
                growth = np.log(pair[:,1]/pair[:,0])
                if j<2:
                    a = arrays[('first','second')[j]+d]
                    equal(pair[:,0],a[:,12:14])
                    equal(pair[:,1],a[:,10:12])
                    equal(growth,a[:,1:3])
                trees[d].append(growth)
            equal(trees[d][0],np.asarray(spot[d]['model'])[:,1:3])
            z = np.asarray(levels[d]).reshape(2,2,2)
            truth = np.log(z[:,1,0]/z[:,0,0])
            for mark in ('close','settle'):
                equal(truth,spot[d]['actual'][mark][1:3])
            versions = []
            for v in ('early_aug2023','late_aug2023'):
                link = next(t for t in history['pairs'][v] if t['right']==d)
                require(months(link['left'],d)==[link['left'],d],'Consecutive survey levels')
                values = [float(history['series'][v][u]['refinery_t']) for u in (link['left'],d)]
                versions.append((np.log(values[1]/values[0]),link['same_print']))
            require(versions[0]==versions[1],'Both #837 editions agree for this calendar')
            observations[d] = z,*versions[0]
    return trees,observations


def positions(block):
    """A complete dated innovation sequence. Each reset reuses its calendar suffix."""
    k = len(block)
    require(k in (2,3) and months(block[0],block[-1])==block and k<=horizon(block[0]),
            'No gap or terminal decision')
    m = depth(block[0])+k
    rows = np.arange(8**m)
    digits = np.unravel_index(rows,(8,)*m)
    table = {}
    for j in range(k):
        end = m-(k-1-j)
        for first in range(j+1):
            width = depth(block[first])+1+j-first
            require(width<=end<=4,'Complete incoming history')
            idx = (rows//8**(m-end))%8**width
            alternative = np.ravel_multi_index(digits[end-width:end],(8,)*width)
            require(np.array_equal(idx,alternative) and np.all(np.bincount(idx)==8**(m-width)),
                    'Exact common innovations and equal multiplicities')
            table[first,j] = idx
    return table


def schedules(block,trees):
    table = positions(block)
    cases = []
    for switches in product((False,True),repeat=len(block)-1):
        first,path = 0,[]
        for j,d in enumerate(block):
            if j and switches[j-1]:
                first = j
            series = trees[block[first]][j-first]
            path.append(series[table[first,j]])
        cases.append(np.stack(path,axis=1))
    return np.stack(cases)


def envelope(block,trees):
    bounds = []
    for d in block:
        i = DAYS.index(d)
        all_origins = np.concatenate([trees[s][i-m] for m,s in enumerate(DAYS[:i+1])
                                      if i-m<horizon(s)])
        bounds.append([all_origins.min(0),all_origins.max(0)])
    return np.asarray(bounds).transpose(1,0,2)


def forward(lo,hi,lower,upper,e):
    left,right = lower[0]-e,upper[0]+e
    alive = left<=right
    for j in range(lo.shape[-2]):
        left = np.maximum(lower[j+1]-e,left+lo[...,j,:]-BAND)
        right = np.minimum(upper[j+1]+e,right+hi[...,j,:]+BAND)
        alive = alive & (left<=right+1.e-12)
    return alive


def radius(lo,hi,lower,upper):
    """Minimum extra log radius for one observation history, by coordinate."""
    k = lo.shape[-2]
    require(lo.shape==hi.shape and lower.shape==upper.shape==(k+1,lo.shape[-1])
            and (lo<=hi).all() and (lower<=upper).all(),'Ordered bands')
    result = np.zeros_like(lo[...,0,:],dtype=float)
    for length in range(1,k+1):
        for s in range(k+1-length):
            t = s+length
            up = lo[...,s:t,:].sum(-2)+lower[s]-upper[t]
            down = -hi[...,s:t,:].sum(-2)+lower[t]-upper[s]
            result = np.maximum(result,(np.maximum(up,down)-length*BAND)/2)
        if length==1:
            separate = result.copy()
    require(forward(lo,hi,lower,upper,result).all()
            and not (forward(lo,hi,lower,upper,np.maximum(0.,result-1.e-8))
                     &(result>=1.e-8)).any(),'Independent interval recursion')
    return result,separate


def minima(r):
    q,s = np.moveaxis(r,-1,0)
    mask = q<=EPS
    return dict(q=float(q.min()),stock=float(s.min()),joint=float(np.maximum(q,s).min()),
                given_q=float(np.min(s,where=mask,initial=np.inf)) if mask.any() else None)


def signs(y):
    return (y>EPS).astype(int)-(y<-EPS).astype(int)


def nested(inner,outer):
    for key in ('stock','q','joint','given_q'):
        if inner[key] is not None:
            require(outer[key] is not None and outer[key]<=inner[key]+EPS,'Nested lower bounds')


def assess(z,wide,y,lower,upper):
    diff = z-y
    r,ind = radius(diff,diff,lower,upper)
    out = {}
    for key,idx in zip(METHODS[:3],(0,-1,slice(None)),strict=True):
        out[key] = minima(r[idx])
        out[key]['separate'] = float(ind[idx,...,1].min())
        if not np.any(upper):
            local = (abs(diff[idx])<=BAND)&(signs(z[idx])==signs(y))
            valid = local.all(-2).reshape(-1,2)
            out[key]['signed'] = [bool(v) for v in (*valid.any(0),valid.all(-1).any())]
            if len(y)==2:
                out[key]['second'] = bool(local[...,1,:].all(-1).any())
    hull = np.stack((z.min((0,1)),z.max((0,1))))
    require((wide[0]<=hull[0]).all() and (hull[1]<=wide[1]).all(),'Complete dynamic envelope')
    for key,pair in [('hull',hull),('wide',wide)]:
        a,b = pair-y
        out[key] = minima(radius(a,b,lower,upper)[0])
    for i,j in [(0,2),(1,2),(2,3),(3,4)]:
        nested(out[METHODS[i]],out[METHODS[j]])
    return out


def window(block,trees,obs):
    z = schedules(block,trees)
    wide = envelope(block,trees)
    levels = np.stack([obs[d][0] for d in block])
    equal(levels[:-1,:,1],levels[1:,:,0])
    points = np.concatenate([levels[:1,:,0],levels[:,:,1]])
    y = np.log(points[1:,:,0]/points[:-1,:,0])
    half = points[:,:,1]/points[:,:,0]
    zero = np.zeros_like(half)
    steel = assess(z,wide,y,zero,zero)
    steel_display = assess(z,wide,y,np.log1p(-half),np.log1p(half))
    for name in METHODS:
        nested(steel[name],steel_display[name])
    y[:,1] = [obs[d][1] for d in block]
    small = assess(z,wide,y,zero,zero)
    return dict(n=z.shape[1],stable=all(obs[d][2] and d not in ('2024-11','2025-02') for d in block),
                steel=steel,steel_display=steel_display,small=small)


def summary(cases):
    result = {}
    for name in METHODS:
        group = [r[name] for r in cases]
        a = np.array([[r[k] for k in ('q','stock','joint')] for r in group])
        finite = [r['given_q'] for r in group if r['given_q'] is not None]
        row = dict(zero=(a<=EPS).sum(0).tolist(),median=np.median(a,0).tolist(),
                   above_005=(a[:,1]>.05).sum().item(),given_q=min(finite,default=None))
        if name in METHODS[:3]:
            row['tightened'] = sum(r['stock']>r['separate']+EPS for r in group)
            if 'signed' in group[0]:
                row['signed'] = np.sum([r['signed'] for r in group],axis=0).tolist()
                if 'second' in group[0]:
                    row['second'] = sum(r['second'] for r in group)
        result[name] = row
    result['mixed_gain'] = sum(r['mixed']['stock']+EPS<min(r[k]['stock'] for k in METHODS[:2])
                               for r in cases)
    return result


def edition(lab,ed):
    trees,obs = archive(lab,ed)
    audit,report = {},{}
    for k,n,total in read(REG)['counts']:
        group = {d:window(DAYS[i:i+k],trees,obs) for i,d in enumerate(DAYS) if horizon(d)>=k}
        require(len(group)==n and sum(r['n'] for r in group.values())==total,'All dynamic addresses')
        audit[str(k)],report[str(k)] = group,{}
        for subset in ('full','stable'):
            selected = [r for r in group.values() if subset=='full' or r['stable']]
            report[str(k)][subset] = dict(n=len(selected),**{
                key:summary([r[key] for r in selected]) for key in SCOPES})
            report[str(k)][subset]['both_wide_stock_excluded'] = sum(
                min(r[src]['wide']['stock'] for src in ('steel','small'))>EPS for r in selected)
    return report,audit


def compute(lab,publish=False):
    require(lab.is_absolute() and not lab.is_relative_to(ROOT),'Private input directory')
    code = signature()
    a,b = [edition(lab,ed) for ed in 'AB']
    require(a==b and code==signature(),'Archive replication and source stability')
    for ed,(_,audit) in zip('AB',(a,b),strict=True):
        dest = lab/'结构续验_20261230/库存端点'/f'windows{ed}.json'
        if publish and not dest.exists():
            write_json(dest,audit)
        require(read(dest)==audit,'Frozen private comparison')
    r = dict(id=972,code=code,editions=2,solves=0,counts=read(REG)['counts'],
             private=canonical(a[1]),results=a[0])
    return dict(r,sha=canonical(r))


def verify(z):
    require(z['id']==972 and z['code']==signature() and z['editions']==2 and z['solves']==0
            and z['counts']==read(REG)['counts'] and len(z['private'])==64
            and z['sha']==canonical({k:v for k,v in z.items() if k!='sha'}),'Frozen #972 comparison')
    for k,n,_ in z['counts']:
        for label,size in [('full',n),('stable',12 if k==2 else 10)]:
            group = z['results'][str(k)][label]
            require(group['n']==size,'Window scope')
            steel,small = [group[src]['wide']['zero'][1] for src in ('steel','small')]
            require(max(0,size-steel-small)<=group['both_wide_stock_excluded']<=size-max(steel,small),
                    'Same-window wide envelope exclusions')
            for scope in SCOPES:
                cases = group[scope]
                require(0<=cases['mixed_gain']<=size and (k==3 or cases['mixed_gain']==0),
                        'Two transitions required for an intermediate schedule')
                for name in METHODS:
                    row = cases[name]
                    q,s,both = row['zero']
                    mq,ms,mj = row['median']
                    require(0<=both<=min(q,s)<=max(q,s)<=size and mj>=max(mq,ms)>=min(mq,ms)>=0.
                            and 0<=row['above_005']<=size-s and (row['given_q'] is None)==(q==0)
                            and (not q or (row['given_q']<=EPS)==(both>0)), 'Radius accounting')
                    if name in METHODS[:3]:
                        require(0<=row['tightened']<=size-s,'Shared endpoint subset')
                        if scope!='steel_display':
                            require(all(0<=x<=y for x,y in zip(row['signed'],row['zero'],strict=True)),
                                    'Signed original support')
                            if k==2:
                                require(row['signed'][2]<=row['second']<=size,'One-step support')
                                if scope=='steel' and label=='full' and name!='mixed':
                                    for mark in read(PANEL)['results']['primary'].values():
                                        require(row['second']==mark[name]['hits']['physical']['windows'],
                                                'Recover #956 second month alone')
                    if scope!='steel':
                        original = group['steel'][name]
                        if scope=='small':
                            require(q==original['zero'][0] and mq==original['median'][0],'Same Q')
                        else:
                            require(np.all(np.array(row['zero'])>=original['zero']),'Display relaxation')
                for i,j in [(0,2),(1,2),(2,3),(3,4)]:
                    a,b = cases[METHODS[i]],cases[METHODS[j]]
                    require(np.all(np.array(a['zero'])<=b['zero'])
                            and np.all(np.array(a['median'])+EPS>=b['median']),'Nested summary')


def main():
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or (opt.lab and not PUBLIC.exists()),'First private publication only')
    z = compute(opt.lab,opt.publish) if opt.lab else read(PUBLIC)
    verify(z)
    if opt.publish:
        write_json(PUBLIC,z)
    require(read(PUBLIC)==z,'Identical public receipt')
    print(z['counts'],[z['results'][k]['full']['steel']['mixed']['zero'] for k in ('2','3')])


if __name__=='__main__':
    main()
