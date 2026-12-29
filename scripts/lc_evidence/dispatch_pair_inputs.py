"""#758. Stream two actual consecutive levels of the original #607 D trees."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import (dispatch_plan_support as prior, dispatch_absorption_release as flows,
               dispatch_native_cells as cells)
from .record import ROOT, digest, fingerprints, months, read, require, write_json


REG = ROOT/'references/lc_evidence_dispatch_pair_inputs_20261229.json'
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,*flows.FILES,flows.PUBLIC,REG,Path(__file__).resolve()]))
FIELDS = ('w','q','flex','picked','batch','toll','free','stock','prev_stock','free_floor',
          'own','slots','installed','ore','ore_floor')
ROUTES = ('sc','mica','salt')
STAGES = ('first','second')
CALENDAR = tuple(prior.DAYS)
DAYS = tuple(CALENDAR[k] for k in flows.src.linked.seq.pairs())
COUNTS = dict(roots=176,windows=20,parents=216,first=1728,second=13824)
A, EPS = .99,1.e-10
close = prior.close


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def signature():
    s = read(REG)
    require(s['id']==758 and s['arm']=='both' and s['rule']=='i1_near' and s['checks']==COUNTS
            and tuple(s['fields'])==FIELDS and s['survival']==A and s['tolerance']==EPS
            and tuple(d for d in months(*s['calendar']) if d not in s['excluded'])==CALENDAR
            and s['delayed']=='2026-03' and s['excluded']==['2025-04'] and len(DAYS)==20
            and set(CALENDAR)-set(DAYS)=={'2025-03','2026-06'},'Registered #758 input contract')
    return fingerprint(fingerprints(FILES))


def third(t,x,v):
    """Second date for the original delayed opening. Include all eight leaves."""
    require(len(x)==len(v)==5 and t.m.loss==A,'Third dynamic layer of a four-step tree')
    prev = t.allocation(x[2],v[2])
    data = []
    for k in (3,4):
        state = cells.supply._real(x[k],(8**k,27),'state')
        control = cells.supply._real(v[k],(8**k,32),'control')
        z = t.allocation(state,control)
        raw = cells.supply.measure(t,state,z)
        close(state[:,25:27],np.repeat(prev['raw_end'],8,axis=0))
        close(state[:,18],np.repeat(prev['inv'],8))
        close(raw['ore_open'],np.repeat((1.+prev['raw_end'])*t.m.feed0,8,axis=0))
        require((raw['defer']==0.).all() and (raw['backlog']==0.).all() and (z['inv']>=-EPS).all(),
                'Original D material and inventory accounts')
        if k==3:
            raw.update(cells._target(state,z,prev,A))
        raw['free'] = z['inv']
        data.append(raw)
        prev = z
    a,b = data
    return dict(a,floor=np.minimum(a['ore'],b['ore'].reshape(-1,8,2).min(1)),
                free_floor=np.minimum(a['free'],b['free'].reshape(-1,8).min(1)/A))


def stage(t,x,v,j,offset,den):
    k = j+offset
    raw = third(t,x,v) if k==3 else cells.extract(t,x,v,k)
    prev = t.allocation(x[k-1],v[k-1])
    z = t.allocation(x[k],v[k])
    close(x[k][:,17],np.repeat(prev['planned'],8))
    close(x[k][:,4],np.repeat(prev['q'],8))
    w = prior.orders._forecast(t.m.p,prev['consumption'][:,1],z['consumption'][:,1],
                               prev['planned'],z['q'])
    K = x[k][:,6]+x[k][:,9:11]@t.m.p.ramp_weights
    a = np.column_stack([z['a_'+r] for r in ROUTES])
    slots = raw['own']+raw['room']
    installed = slots+t.m.usable*(K[:,None]-a)*t.m.other
    close(installed,K[:,None]*t.m.usable*t.m.other,1.e-8)
    close(slots,t.m.usable*a*t.m.other,1.e-8)
    shape = (len(den),)+(8,)*(1+offset)
    levels = dict(q=z['q'],toll=raw['toll'].sum(1),slots=slots,installed=installed,
                  ore_floor=raw['floor'])
    for key in ('flex','picked','batch','free','stock','prev_stock','free_floor','own','ore'):
        levels[key] = raw[key]
    out = {'w':w.reshape(shape)}
    for name,value in levels.items():
        u = value.reshape(shape+value.shape[1:])
        out[name] = u/den.reshape((-1,)+(1,)*(u.ndim-1))
    return out


def validate(panel,n):
    require(set(panel)==set(STAGES) and n in (1,8,64),'Both original date blocks')
    first, second = (panel[k] for k in STAGES)
    for step,r in enumerate((first,second)):
        require(set(r)==set(FIELDS),'Complete #758 ledger')
        for k,y in r.items():
            tail = (3,) if k in ('own','slots','installed') else (2,) if k in ('ore','ore_floor') else ()
            require(y.shape==(n,)+(8,)*(1+step)+tail and y.dtype.kind=='f' and np.isfinite(y).all()
                    and y.min()>=-EPS,'Ordered finite field '+k)
        close(r['w'].sum(-1),np.ones(r['w'].shape[:-1]))
        require((r['w']>0.).all() and (r['q']>0.).all() and (r['ore_floor']>0.).all()
                and (r['ore_floor']<=r['ore']+EPS).all() and (r['free_floor']<=r['free']+EPS).all()
                and (r['own']<=r['slots']+EPS).all() and (r['slots']<=r['installed']+EPS).all(),
                'Ordered inventory, weights and self-operated capacities')
        close(r['q'],r['own'].sum(-1)+r['toll'])
        close(r['stock'],A*r['prev_stock']+r['q']-r['picked']-r['flex'])
        close(r['batch'],2.*r['toll'])
    close(second['prev_stock'],np.repeat(first['stock'][...,None],8,axis=-1))
    close(second['free'],A*first['free'][...,None]+second['q']-second['batch']-second['flex'])
    close(first['ore_floor'],np.minimum(first['ore'],second['ore_floor'].min(axis=-2)))
    close(first['free_floor'],np.minimum(first['free'],second['free_floor'].min(axis=-1)/A))
    return panel


def link726(panel,data):
    ref = flows.prepare(data,data['prev_q'][:,:1])
    for j,k in enumerate(STAGES):
        r = panel[k]
        def aligned(key):
            values = ref[key][:,j]
            return (values[::8] if j==0 else values).reshape(r['q'].shape)
        for ours,theirs in [('stock','physical'),('prev_stock','prev_physical'),
                            *((s,s) for s in ('q','toll','batch','picked','flex','free'))]:
            close(r[ours],aligned(theirs))
        plan = (r['w']*r['q']).sum(-1)
        close(np.repeat(plan[...,None],8,axis=-1),aligned('plan'),1.e-8)
        close(A*aligned('prev_free')+r['q']-r['batch']-r['flex'],r['free'])


def link755(r,ref,d):
    mask = ref['day']==d
    close(r['q'],ref['q_base'][mask])
    close(r['w'],ref['w'][mask])
    close((r['q']*r['w']).sum(-1),ref['h_base'][mask],1.e-8)
    close(np.maximum.reduce((r['batch'],r['toll'],r['q']-r['free_floor'])),ref['low'][mask])
    for i,mode in enumerate(prior.MODES):
        room = r['installed' if mode in ('slots','both') else 'slots']-r['own']
        if mode in ('base','slots'):
            room[...,:2] = np.minimum(room[...,:2],r['ore_floor'])
        close(r['q']+room.sum(-1),ref['high'][mask,i])


def stream(study,lab,edition):
    prior.verify(read(prior.PUBLIC))
    flows.verify(read(flows.PUBLIC))
    base = study/'交付与存量_20261226'
    root = study/'交付与货权_20261227'
    seq = prior.archive.generate(base,root,'i1_near',edition,0,1)
    previous = flows.src.load(lab/'absorption726')
    with np.load(lab/'plan755'/(edition+'.npz'),allow_pickle=False) as file:
        ref = {k:file[k] for k in ('day','w','q_base','h_base','low','high')}
    for d in CALENDAR:
        day,_,arms = next(previous)
        require(day==d,'Whole signed #726 roster')
        parts = []
        for k in range(8):
            stamp,key,j,t,(x,v),seal = next(seq)
            require((stamp,key,j,seal['arm'])==(d,k,2 if d=='2026-03' else 1,'both'),'Signed D opening')
            with prior.archive.market.model.installed(t,'both'):
                den = t.allocation(x[j-1],v[j-1])['q']
                require((den>0.).all() and len(den)==8**(j-1),'One scale per first parent')
                a = stage(t,x,v,j,0,den)
                b = stage(t,x,v,j,1,den)
                parts.append(validate(dict(first=a,second=b),len(den)))
        result = {s:{f:np.concatenate([z[s][f] for z in parts]) for f in FIELDS} for s in STAGES}
        link726(result,arms['D'])
        link755(result['first'],ref,d)
        if d in DAYS:
            yield d,result
    require(next(seq,None) is next(previous,None) is None,'No extra tree or #726 window')


def directory(lab,edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private parent lab directory and edition')
    folder = (lab/'pair758'/edition).resolve()
    require(folder.is_relative_to(lab),'Dedicated private directory')
    return folder


def flat(panel):
    return {s+'_'+k:panel[s][k] for s in STAGES for k in FIELDS}


def unpack(path):
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)=={s+'_'+k for s in STAGES for k in FIELDS},'Exact panel fields')
        return {s:{k:f[s+'_'+k] for k in FIELDS} for s in STAGES}


def summary(source,files):
    require(tuple(files)==DAYS and all(isinstance(h,str) and len(h)==64 for h in files.values()),
            'Ordered per-window digests')
    body = dict(id=758,source=source,counts=COUNTS,sha=files)
    return dict(body,fingerprint=fingerprint(body))


def load(lab,edition):
    """Yield (first target month, {'first': ..., 'second': ...}) from the lab root."""
    folder = directory(lab,edition)
    signed = read(folder/'manifest.json')
    require(signed==summary(signature(),signed['sha']),'Local and source fingerprints')
    for day in DAYS:
        path = folder/(day+'.npz')
        require(digest(path)==signed['sha'][day],'Signed private panel '+day)
        yield day,validate(unpack(path),64 if day=='2026-03' else 8)


def build(study,lab,edition):
    source = signature()
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    compare = load(lab,'A') if edition=='B' else None
    files = {}
    for day,panel in stream(study,lab,edition):
        check = flat(panel)
        path = folder/(day+'.npz')
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**check)
        stored = flat(unpack(path))
        require(all(np.array_equal(check[k],v) for k,v in stored.items()),'Existing panel must agree')
        files[day] = digest(path)
        if compare is not None:
            earlier,other = next(compare)
            require(earlier==day and all(np.array_equal(check[k],v) for k,v in flat(other).items()),
                    'Same entries and order in A and B')
        print(edition,day,'paired',len(files),flush=True)
    require((compare is None or next(compare,None) is None) and signature()==source,'Full second archive')
    result = summary(source,files)
    f = folder/'manifest.json'
    if not f.exists():
        write_json(f,result)
    require(read(f)==result,'Private manifest is immutable')
    if compare is not None:
        require(result==read(directory(lab,'A')/'manifest.json'),'Identical two-edition file digests')
    print('Checked #758',edition,result['fingerprint'],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--lab',type=Path,required=True)
    cli.add_argument('--edition',choices=('A','B'),required=True)
    args = cli.parse_args()
    build(args.study,args.lab,args.edition)
