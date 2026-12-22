"""Independent full-state replay for the paired transmission experiments.

Evaluate every archived decision, including its inherited settlement and its
three independent bond balances. Re-evaluate the full conditional equations
at a fixed grid (and every one of their 16 children), not at every point.
"""
import argparse
from functools import lru_cache
from itertools import chain,combinations_with_replacement
from math import comb
from pathlib import Path

import numpy as np

from . import transmission_read as tr
from .record import (VERIFY,check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

tp = tr.tp
OUT = VERIFY/'lc_evidence_transmission_full_state_20261223.json'
FILES = [*tr.FILES,Path(__file__).resolve()]
PLAN = dict(paths=tp.PLAN,tolerance=1.e-11,steps=3,grid=[2,12,24,36],batch=24,
            checks='Full T6 policy and realized transitions for all archived rows. '
                   'Original evaluator and all 16 successors on 16 impacts, 16 diagonal '
                   'h=1 rows, two deterministic rows per selected date per block. '
                   'Use no recorded choice in computing policy inputs.')
KEYS = [k for k in tp.FIELDS if k not in ('premium','forecast')]
# First three exogenous coordinates, inventory/contracts and either the three
# activity coordinates or the demand installment. Collateral remains in the
# economic recovery and branch checks, as in the baseline slack policy.


@lru_cache(None)
def split_powers(d):
    """Separate the two settlement-sensitive coordinates in degree-six lexicographic order."""
    def multi(dim,degree):
        n = comb(dim+degree-1,degree)
        g = chain.from_iterable(combinations_with_replacement(range(dim),degree))
        return np.fromiter(g,np.uint8,count=degree*n).reshape(n,degree)
    require(d>=14,'Compressed state dimension')
    full = multi(d,6)
    left = (full==11).sum(1)
    right = (full==12).sum(1)
    columns = np.delete(np.arange(d),[11,12])
    maps = []
    powers = []
    total = 0
    for degree in range(7):
        rest = multi(d-2,degree)
        if degree:
            parent = np.repeat(np.arange(len(prev)),d-2-prev[:,-1] if degree>1 else [d-2])
            last = rest[:,-1]
            require(np.array_equal(prev[parent],rest[:,:-1]),'Prefix')
        else:
            parent = last = None
        groups = []
        for i in range(7-degree):
            j = 6-degree-i
            idx = np.flatnonzero((left==i)&(right==j))
            part = full[idx]
            other = part[(part!=11)&(part!=12)].reshape(len(idx),degree)
            require(np.array_equal(other,columns[rest]),'Monomial order')
            groups.append(idx)
            powers.append([i,j])
            total += len(idx)
        maps.append((parent,last,groups))
        prev = rest
    require(total==len(full),'Coverage')
    return columns,maps,np.array(powers).T


class Polynomial:
    """Group by powers of adjusted I and D wealth; settle exactly three times.

    Each non-wealth monomial is formed once. The stored level/hedge coefficient
    matrix already homogenizes the risk coordinate at one. No observed prices,
    shadow quantities, holdings or future choices enter this evaluator.
    """
    def __init__(self,m):
        self.m = m
        self.keep = np.r_[0:3,4:14,17:m.ns]
        require(len(m.real)==6 and len(m.hedges)==5 and len(self.keep)+1==m.dim and
                m.nu==m.npositive+2 and m.findex==16,'T6 format')
        self.columns,spec,self.powers = split_powers(m.dim)
        self.groups = []
        for parent,last,ids in spec:
            mat = np.vstack([m.prepared[:,i] for i in ids])
            mat.setflags(write=False)
            self.groups.append((parent,last,mat))

    def aggregate(self,z):
        u = np.ascontiguousarray(z[:,self.columns].T)
        term = np.ones((1,len(z)))
        groups = []
        for parent,last,mat in self.groups:
            if parent is not None:
                term = term[parent]*u[last]
            groups.append((mat@term).reshape(-1,self.m.nu,len(z)))
        return np.concatenate(groups)

    def solve(self,x):
        m = self.m
        z = np.ones((len(x),m.dim))
        z[:,:-1] = ((x-m.base)/m.widths)[:,self.keep]
        cap = x[:,6]+x[:,9:11]@m.p.ramp_weights
        z[:,5] = (1-m.k0/cap)*m.k0/m.widths[6]
        coef = self.aggregate(z)
        a,b = self.powers
        orig = z[:,11:13]+m.base[14:16]*(m.base[16]-x[:,16,None])/m.widths[12:14]
        extra = (x[:,14:16]-m.base[14:16])/m.widths[12:14]
        trial = orig
        for k in range(PLAN['steps']+1):
            weights = trial[:,0]**a[:,None]*trial[:,1]**b[:,None]
            if k==PLAN['steps']:
                break
            price = m.c0.spot*(1+np.sum(weights*coef[:,4],axis=0))
            trial = orig+extra*(price-x[:,16])[:,None]
        val = np.einsum('arn,an->nr',coef,weights)
        y = m.positive_anchor*(1+val[:,:m.npositive])
        hold = m.base[14:16]+val[:,m.npositive:]
        err = (trial-orig-extra*(y[:,4]-x[:,16])[:,None])*m.widths[12:14]
        return y,np.column_stack([hold,-hold.sum(1)]),np.max(abs(err),axis=1)

    def __call__(self,x):
        m = self.m
        x = np.atleast_2d(x)
        stride = 2 if (len(x)%2==0 and np.array_equal(x[::2,:3],x[1::2,:3]) and
                       np.array_equal(x[::2,4:],x[1::2,4:])) else 1
        size = PLAN['batch']*stride
        chunks = [self.solve(x[i:i+size:stride]) for i in range(0,len(x),size)]
        y,h,gap = [np.repeat(np.concatenate(c),stride,axis=0) for c in zip(*chunks,strict=True)]
        out = m.recover(x,y,h)
        out['settlement_error'] = gap
        return out


def peak(x):
    return float(np.max(np.abs(x)))


def current_fields(m,x,z,sign):
    """Observable controls apart from forecast and premium (checked separately)."""
    s = dict(z)
    s['basis'] = z['forward']-z['spot']
    s['announcement'] = m.eps[sign,0]*m.risk_scale
    s['effective'] = x[:,0]
    s['material'] = m.p.m_bar*np.exp(x[:,1])
    s['revised'] = (x[:,17]+z['q'])/2 if getattr(m,'info','locked')=='all' else x[:,17]
    for k in ('a_sc','a_mica','a_salt'):
        s.setdefault(k,z['active'])
    return np.column_stack([s[k] for k in KEYS])


def budgets(m,x,z):
    """Rebook the ordinary and early batches, avoid using recovered next_bonds."""
    B = x[:,11:14]
    stock = np.column_stack([B,-B.sum(1)])
    H = x[:,14:16]
    payoffs = np.column_stack([H,-H.sum(1)])*(z['spot']-x[:,16])[:,None]
    later = ((1-m.late)*z['c']+m.late*x[:,5])*m.e/m.loss
    ordinary = (1-m.e)*x[:,19]
    invoice = z['spot']*z['ds']+z['point_price']*ordinary+z['advance_price']*later
    industrial = (invoice-m.charge_store*later-z['w']*z['q']/m.p.al-
                  z['cq']-z['cj']-z['extra']-z['adjustment']-z['storage'])
    buyer = z['pb']*z['yb']-z['w']*z['nd']-invoice-z['ac']
    flow = np.column_stack([z['w']*z['nw'],industrial,buyer,np.zeros(len(x))])
    flow[:,1:] += payoffs
    return (stock+flow-z['consumption'])/z['bond_price'][:,None]


def state_law(m,x,z,b):
    """Independent noninnovation successor levels, including every pipeline cell."""
    require(m.l==m.r==2 and m.ns in (21,22,23),'Unsupported lag design')
    y = np.empty_like(x)
    y[:,:4] = x[:,:4]*m.p.shock_persistence
    if m.ns==22:
        require(hasattr(m,'now') and not hasattr(m,'end'),'Only two arrivals here')
        y[:,0] += m.later*(x[:,0]-x[:,21])/m.now
        y[:,21] = y[:,0]
    y[:,4],y[:,5] = z['q'],z['c']
    left = 1-m.p.depreciation
    y[:,6] = left*(x[:,6]+x[:,10])
    y[:,7],y[:,8],y[:,9],y[:,10] = x[:,8],z['j'],x[:,7],left*x[:,9]
    y[:,11:14] = b[:,:3]
    y[:,14:16] = z['h'][:,:2]
    y[:,16],y[:,17],y[:,18] = z['forward'],z['planned'],z['inv']
    y[:,19] = (1-m.late)*z['c']+m.late*x[:,5]
    if m.ns==23:
        require(not hasattr(m,'now'),'This design has three operating lines')
        y[:,20:23] = np.column_stack([z[k] for k in ('a_sc','a_mica','a_salt')])
    else:
        y[:,20] = z['active']
    return y


def grid(k,h):
    """One paired contrast per date, balanced across demand and materials."""
    i = PLAN['grid'].index(h)
    j = (5*k+3*i)%16
    s = (7*k+5*i)%16
    return np.array([16*j+s,16*j+(s^(8 if i%2==0 else 4))])


def kernel(m):
    return m.eps*np.array(m.p.shock_scales)


def full_points(m,poly,x,obs,sign):
    n = len(x)
    require(x.shape==(n,m.ns) and obs.shape==(n,tr.L) and sign.shape==(n,),'Batch shape')
    z = poly(x)
    fields = current_fields(m,x,z,sign)
    controls = peak(fields-obs[:,[tr.J[k] for k in KEYS]])
    b = budgets(m,x,z)
    base = state_law(m,x,z,b)
    # Recompute the original 16 state maps, not a second set of conditional choices.
    y = m.successors(x,z)
    maps = np.maximum(np.max(abs(y[:,:,:4]-base[:,None,:4]-kernel(m)),axis=(0,1)),0.)
    rest = np.max(abs(y[:,:,4:]-base[:,None,4:]),axis=(0,1))
    gaps = np.r_[maps,rest]
    require(np.isfinite(base).all() and np.isfinite(y).all() and np.isfinite(obs).all(),'Finite')
    return base,dict(fields=controls,maps=peak(gaps),bond=peak(z['next_bonds'][:,:3]-b[:,:3]),
                     financial=peak((z['next_bonds'][:,3]-b[:,3])*z['bond_price']),
                     settlement=peak(z['settlement_error']))


def probe_grid(m,f,checker,poly,x,obs,draw):
    calls = []
    def check(s):
        ref = f(s)
        other = poly(s)
        metric = max(peak(ref[k]-other[k]) for k in ref if k!='settlement_error')
        calls.append((len(s),metric))
        return ref
    result,bad = tp.decision(m,check,checker,x,draw)
    require(not bad,'Grid fails original equations')
    values,errors,choice = result
    require([j[0] for j in calls]==[len(x),16*len(x)],'Expected one full branch audit')
    return dict(points=len(x),children=16*len(x),controls=max(t[1] for t in calls),
                observed=peak(values-obs),raw=float(errors[:,0].max()),
                settlement=float(errors[:,1].max()),floor=float(errors[:,2].min()))


def initial(m,poly,a,probe=False):
    x0,x1 = a['x0'],a['x1']
    z0,z1 = a['a'],a['b']
    b,r0 = full_points(m,poly,x0,z0,np.arange(16))
    _,r1 = full_points(m,poly,x1,z1,np.repeat(np.arange(16),16))
    expected = np.tile(m.base,(16,1))
    expected[:,:4] += kernel(m)
    first = np.tile(b,(16,1))
    first[:,:4] += np.repeat(kernel(m),16,axis=0)
    diff = np.vstack([x0-expected,x1-first])
    pick = np.arange(0,256,17)
    points = np.vstack([x0,x1[pick]])
    obs = np.vstack([z0,z1[pick]])
    signs = np.tile(np.arange(16),2)
    if probe:
        points,obs,signs = points[:2],obs[:2],signs[:2]
    return (np.max(abs(diff),axis=0),{k:max(r0[k],r1[k]) for k in r0},
            (points,obs,signs))


def block(m,poly,a,part,tape,k,probe=False):
    count = 1 if probe else tr.H-1
    x = part['states'][:count].reshape(-1,m.ns)
    o = part['data'][:count].reshape(-1,tr.L)
    signs = np.repeat(tape[k,:,1:1+count].T,16,axis=1).ravel()
    require(len(x)==count*256,'Block length')
    before = a['x1']
    origin = poly(before)
    first = state_law(m,before,origin,budgets(m,before,origin))
    base,errors = full_points(m,poly,x,o,signs)
    y = np.vstack([first,base[:-256]])
    y[:,:4] += kernel(m)[signs]
    # h starts at 2. The h=1 sign indexes the stratum, the h=0 sign the pair.
    chosen = np.concatenate([(h-2)*256+grid(k,h) for h in PLAN['grid'] if h<=count+1])
    return np.max(abs(x-y),axis=0),errors,(x[chosen],o[chosen],signs[chosen])


PARTS = ['initial',*['block'+str(i) for i in range(tr.REP)]]
DIMS = dict(m=21,p=23,q=22,r=22)


def check_metrics(d,n,slots,grid_size):
    tol = PLAN['tolerance']
    require(d['points']==n and len(d['columns'])==slots and
            d['state']==max(d['columns']) and min(d['columns'])>=0,'Full-state count')
    g = d['grid']
    require(g['points']==grid_size and g['children']==16*grid_size,'Grid coverage')
    e = d['errors']
    v = np.array([d['state'],e['fields'],e['maps'],e['bond'],g['controls'],g['observed']])
    require(np.all((v>=0)&(v<=tol)),'Policy or transition discrepancy')
    require(0<=e['settlement']<=tp.PLAN['settlement'] and
            0<=g['settlement']<=tp.PLAN['settlement'] and
            0<=e['financial']<=tp.PLAN['limit'] and 0<=g['raw']<=tp.PLAN['limit']
            and g['floor']>0,'Original thresholds')


def check_part(v,label,tag,probe,files=None):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['label']==label and v['part']==tag and
            v['probe']==probe and (files is None or v['files']==files),'Part provenance')
    n = 272 if tag=='initial' else 256*(1 if probe else tr.H-1)
    count = 2 if probe else 32 if tag=='initial' else 2*len(PLAN['grid'])
    check_metrics(v,n,DIMS[tp.CASES[label][0]],count)
    return v


def evaluate(root,out,label,selected=None,probe=False):
    m,f,checker,policy,sha,source = tp.frozen(root,label)
    require(not f.rational and m.ns==DIMS[tp.CASES[label][0]],'Unexpected policy')
    folder = root/'共同冲击'/label
    target = out/label
    if probe or not target.exists():
        private_directory(target)
    else:
        private_directory_guard(out)
    common = {k:digest(folder/(k+'.npz')) for k in ['draws','initial']}
    def get(k,files):
        return tr.extract(folder,dict(files=files),k)
    tape = get('draws',common)['tape']
    require(np.array_equal(tape,tp.tapes()),'Incorrect draws')
    a = get('initial',common)
    poly = Polynomial(m)
    stamp = fingerprints(FILES)
    tags = ['initial','block0'] if probe else [selected] if selected else PARTS
    for tag in tags:
        path = target/(('probe_' if probe else '')+tag+'.json')
        files = dict(common)
        if tag!='initial':
            files[tag] = digest(folder/(tag+'.npz'))
        if path.exists():
            v = check_part(read(path),label,tag,probe,files)
            require(v['policy']==sha and v['source']==source,'Stale part')
            print(label,tag,'verified existing part',flush=True)
            continue
        if tag=='initial':
            gaps,errors,grid_sample = initial(m,poly,a,probe)
            count = 272
        else:
            data = get(tag,files)
            gaps,errors,grid_sample = block(m,poly,a,data,tape,int(tag[5:]),probe)
            count = 256*(1 if probe else tr.H-1)
        g = probe_grid(m,f,checker,poly,*grid_sample)
        v = dict(plan=PLAN,sha256_lf=stamp,policy=sha,source=source,label=label,part=tag,
                 files=files,probe=probe,points=count,columns=gaps.tolist(),
                 state=peak(gaps),errors=errors,grid=g)
        require(sha==digest(policy) and stamp==fingerprints(FILES),'Changed policy or code')
        # An out-of-tolerance part is retained but cannot pass the collector.
        write_json(path,v)
        check_part(v,label,tag,probe,files)
        print(label,tag,count,v['state'],errors,g,flush=True)


def private_directory_guard(out):
    from .record import ROOT
    out = out.resolve()
    require(not out.is_relative_to(ROOT) or out.is_relative_to(ROOT/'local'),'Private path')


def collect(root,out,label):
    # Existing auditor verifies each saved NPZ hash, the tape, signs, complete
    # paths and field identities. Require final receipts even for early shards.
    source = root/'共同冲击'/label
    v = read(source/'audit.json')
    old,_ = tr.collect(root,label)
    require(old['archive']==digest(source/'audit.json') and old['points']==tr.POINTS and
            old['maximum']<=tp.PLAN['limit'] and old['minimum']>0 and
            old['settlement']<=tp.PLAN['settlement'] and old['history_error']<=PLAN['tolerance'],
            'Original paired test')
    signed = {}
    parts = []
    for tag in PARTS:
        file = out/label/(tag+'.json')
        files = {k:v['files'][k] for k in ['draws','initial',tag]}
        item = check_part(read(file),label,tag,False,files)
        require(item['policy']==v['policy'] and item['source']==v['source'],'Policy pairing')
        signed[tag] = digest(file)
        parts.append(item)
    errors = {k:max(p['errors'][k] for p in parts) for k in parts[0]['errors']}
    g = {}
    for k in parts[0]['grid']:
        op = sum if k in ('points','children') else min if k=='floor' else max
        g[k] = op(p['grid'][k] for p in parts)
    return dict(archive=old['archive'],policy=v['policy'],source=v['source'],parts=signed,
                points=sum(p['points'] for p in parts),state=max(p['state'] for p in parts),
                columns=np.max([p['columns'] for p in parts],axis=0).tolist(),errors=errors,grid=g)


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==list(tp.CASES),'All transmission cases')
    for label,d in v['cases'].items():
        require(list(d['parts'])==PARTS and all(len(s)==64 for s in
                [d['policy'],d['source'],d['archive'],*d['parts'].values()]),'Receipts')
        check_metrics(d,tr.POINTS,DIMS[tp.CASES[label][0]],32+2*len(PLAN['grid'])*tr.REP)
    return v


def gather(root,out):
    private_directory_guard(out)
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    for label in tp.CASES:
        d = result['cases'][label] = collect(root,out,label)
        print(label,d['points'],d['state'],d['grid']['raw'],flush=True)
    validate(result)
    local = out/'summary.json'
    if local.exists():
        require(read(local)==result,'Different local summary')
    else:
        write_json(local,result)
    return result


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--label',choices=tp.CASES)
    cli.add_argument('--part',choices=PARTS)
    cli.add_argument('--probe',action='store_true')
    cli.add_argument('--gather',action='store_true')
    cli.add_argument('--publish',action='store_true')
    a = cli.parse_args()
    if a.gather:
        require(not any([a.part,a.probe,a.label]),'Gather all cases only')
        v = gather(a.root,a.out)
        if a.publish:
            if OUT.exists():
                require(read(OUT)==v,'Different public summary')
            else:
                write_json(OUT,v)
    else:
        require(a.label and not a.publish and not (a.probe and a.part),'Select one label')
        evaluate(a.root,a.out,a.label,a.part,a.probe)
