"""#916. Strict #915 receipt replay and a common-weight separator at the fixed #906 parent."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import math

import numpy as np

from . import dispatch_hours_inherit as h
from .record import ROOT, VERIFY, digest, read, write_json, require, fingerprints

REG = ROOT/'references/lc_evidence_dispatch_hours_weights_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = [REG, h.PUBLIC, h.splice.PUBLIC, h.tr.PUBLIC, Path(h.__file__).resolve(),
         ROOT/'tests/test_lc_dispatch_hours_weights.py']
old = h.tr.old
canonical = h.tr.canonical
UNITS = ('raw','scaled')
ROUTES = ('sc','mica','salt')
SIGNS = (9,8)
TOL = 1.e-8
TAU = F(10001,10**12)
NORMAL = tuple(F(i,10**7) for i in (-3814755,3242964,679176,-2263105))
PEAKS = ('budget','resources','physical','bounds')
VARIABLES = ('q','spot','forward','planned','plant_stock','c','gate_out','bond_price')


def number(x):
    return type(x) in (float,int) and math.isfinite(x) and x>=0.


def parent_summary(row,passed):
    require(set(row)=={'passed',*UNITS} and row['passed'] is passed,'Fixed parent verdict')
    for name in UNITS:
        r = row[name]
        require(set(r)=={'row','limit','E35'} and type(r['row']) is int and 0<=r['row']<32 and
                number(r['limit']) and number(r['E35']) and r['E35']<=r['limit'] and
                (r['limit']<=TOL)==passed and (not 6<=r['row']<=9 or r['E35']==r['limit']),
                'E35 must be a subset of the 32 original rows')
    require(abs(row['raw']['E35']-.99*row['scaled']['E35'])<1.e-12,
            'Unconstrained E35 units at this fixed parent')


def receipt(r):
    """Check the archived outcome, including exact sign order and the terminal coverage."""
    require(set(r)=={'source','first','goal','bound','initial_feedback','checks','original',
                    'child','code','tries','limits','cuts','switches','initial_accounts',
                    'final_accounts','final','changes','feedback','private'} and
            r['child']==3 and r['code']=='internal' and type(r['tries']) is int and
            r['tries']==len(r['limits'])==len(r['cuts'])==2 and r['cuts']==[0,0] and
            all(type(i) is int for i in r['cuts']) and r['switches']==[{}]*7 and
            set(r['changes'])==set(VARIABLES) and
            all(type(z) is float and math.isfinite(z) for z in r['changes'].values()),
            'Original retained step, change, switch and attempt counts')
    for key in ('first','final'):
        z = r[key]
        h.tr.verify_profile(z)
        require(number(z['peak']) and z['salt']<=z['scaled'][1]+1.e-13,
                'Terminal included in every reported peak')
    require(number(r['original']) and r['original']<=TOL and number(r['bound']) and
            all(number(v) for v in r['limits']) and
            1>r['bound']>r['first']['peak']>r['limits'][0]>TOL and
            r['limits'][-1]==r['final']['peak']<=1.e-10, 'Strict descent and last complete iterate')
    for key in ('initial_accounts','final_accounts'):
        rows = r[key]
        require(len(rows)==7 and all(set(a)==set(PEAKS) and all(number(z) for z in a.values())
                                     for a in rows),'Every layer has a finite physical and cash audit')
    require(max(max(a.values()) for a in r['final_accounts'])<=TOL,'All final account limits')
    parent_summary(r['goal'],True)
    parent_summary(r['initial_feedback'],False)
    parent_summary(r['feedback'],False)
    require((r['feedback']['raw']['row'],r['feedback']['scaled']['row'])==(7,23) and
            len(r['checks'])==2, 'Same renewal discrepancy and two signed checks')
    for a,sign in zip(r['checks'],SIGNS,strict=True):
        require(set(a)=={'sign','passed','branches','peak','failed','bad','worker_binding',
                         'margin_failure','cash','constraint','transition'} and
                type(a['sign']) is int and a['sign']==sign and type(a['branches']) is int and
                a['branches']==16*sum(8**i for i in range(6)) and
                type(a['worker_binding']) is int and 0<=a['worker_binding']<=8**6 and
                a['worker_binding']==0 and a['failed']==a['bad']==[] and
                a['margin_failure'] is False and a['passed'] is True and
                all(number(a[k]) and a[k]<=TOL for k in ('peak','cash','constraint','transition'))
                and a['peak']==r['final']['peak'] and
                a['cash']+1.e-12>=max(max(b['budget'],b['resources']) for b in r['final_accounts']),
                'Full branch census, original terminal verdict and no margin violation')
    require(r['private']==read(REG)['prior']['private'],'Frozen #915 private seal')


def registration():
    a = read(REG)
    cfg = a['certificate']
    require(a['id']==916 and cfg['rows']==[7,21,22,23,18] and
            cfg['coordinates']==['change_sc','change_mica','change_salt','output_minus_plan'] and
            tuple(F(n,cfg['denominator']) for n in cfg['numerators'])==NORMAL and
            cfg['raw_tolerance']==TOL and cfg['protection']==1.e-12 and
            digest(h.PUBLIC,True)==a['prior']['receipt_sha256_lf'],
            'Complete #915 public bytes and a fixed post hoc separator')
    r = read(h.PUBLIC)
    receipt(r)
    h.verify(r)
    h.splice.verify(read(h.splice.PUBLIC))
    h.tr.verify(read(h.tr.PUBLIC))
    return r,a['prior']


def checkpoint(status,n,prior,steps):
    """Missing parity on a resumed run is not evidence of a full check."""
    require(type(n) is int and n==2 and status['code']=='internal' and
            status['child']==3 and status['count']==n and
            status['parity']==[12]*n and all(type(i) is int for i in status['parity']) and
            status['workers']==4 and status['failed_trials']==[] and status['detail']=='' and
            status['last']==steps[-1]['state'] and status['previous']==prior,
            'Two full comparisons, no parity gap after restart')


def private(lab,r,seals):
    folder = h.directory(lab)
    trial = folder/'trial'
    review = folder/'独立审查'
    require(digest(review/'review.py')==seals['review'] and digest(review/'proof.json')==seals['proof']
            and digest(trial/'start.json')==seals['start'] and digest(trial/'end.json')==seals['end'],
            'Private witness and complete endpoint receipts')
    head = read(trial/'start.json')
    require(head['id']==915 and head['child']==3 and head['source']==h.kernel.signature()
            and head['experiment']==r['source'] and head['design']==digest(folder/'登记.md')
            and not head['reused'] and head['first']==r['first'] and head['root']==r['goal']
            and head['transported']==r['initial_feedback'] and head['ref']==r['bound']
            and head['old']['peak']==r['original'] and head['current']['limit']==r['first']['peak']
            and head['edits']==[dict(exceed=0,changed=0,peak=0.)]*6,'Frozen starting conditions')
    require({p.name for p in trial.glob('step*')}=={f'step{i:02d}.{ext}' for i in (1,2)
            for ext in ('json','npz')},'Only two complete numbered checkpoints')
    prev = seals['start']
    prior = head['current']
    steps = []
    for i in (1,2):
        path = trial/f'step{i:02d}.json'
        data = read(path)
        require(data['previous']==prev and data['number']==i and
                data['sha']==digest(path.with_suffix('.npz')) and
                len(data['history'])==1 and data['history'][0]['edits']==[0]*6 and
                data['state']['limit']==r['limits'][i-1], 'Unmodified ordered accepted steps')
        old.prior.trial(data['history'],prior,True)
        h.kernel.trace(data,prior)
        prior,prev = data['state'],digest(path)
        steps.append(data)
    checkpoint(read(trial/'end.json'),len(steps),prev,steps)
    require(prior['raw']==r['final']['raw'] and prior['score']==r['final']['scaled'] and
            prior['merit']==prior['limit']==r['final']['peak'],'Every final row norm')
    with np.load(trial/'step02.npz',allow_pickle=False) as f:
        require(f.files==[f'arr_{j}' for j in range(7)], 'Original depth and order')
        controls = [f[f'arr_{j}'] for j in range(3)]
        require(all(a.shape==(8**i,32) and a.dtype==np.float64 and np.isfinite(a).all()
                    for i,a in enumerate(controls)), 'Local controls only')
    book = folder.parent/'局部接回'
    require([digest(book/k) for k in ('登记.md','A.json','B.json')]==read(h.splice.REG)['private'],
            'Original #906 decisions')
    return book,head,controls,read(review/'proof.json')


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def separate(total,target,points,factor):
    """Necessary inequalities for arbitrary nonnegative producer weights."""
    require(total>TAU and factor>0 and len(points)==7 and len(target)==4 and
            all(len(p)==4 for p in points) and sum(map(abs,NORMAL))==1,
            'Remaining mass, seven points and l1 normalized certificate')
    b = max(dot(NORMAL,p) for p in points)
    gap = dot(NORMAL,target)-b*total
    safe = gap-TAU*(1+abs(b))
    change = max(F(0),safe)/(total+TAU)
    line = factor*sum(map(abs,NORMAL[:3]))
    output = abs(NORMAL[3])
    return dict(raw=gap,B=b,excess=safe,max_in_u=change,max_in_real=change/(line+output),
                q_if_active_fixed=change/output,active_if_q_fixed=change/line,
                ratio=factor,mass=total)

def frac(x):
    return F(float(x))


def geometry(t,z,y,a):
    # Each physical member stands for two 1/16 collateral innovations.
    p = t.m.p
    require(p.gamma[1]==2 and p.beta==.99 and np.array_equal(t.m.prob,np.full(16,1/16)) and
            np.all(a['consumption']>0) and np.all(z['consumption']>0),
            'Producer exponent, consumption and signed probability')
    x = y[7]
    coeff = frac(t.m.chi)/(frac(x[6])+dot(map(frac,x[9:11]),map(frac,p.ramp_weights)))
    beta = frac(p.beta)
    plan = frac(z['planned'][0])
    points = []
    weights = []
    for j in range(8):
        k = 2*j+1
        require(np.array_equal(y[k,[6,9,10,20,21,22]],x[[6,9,10,20,21,22]]) and
                y[k,17]==float(plan),'Common inherited activation, installed capital and plan')
        line = [coeff*(frac(a['a_'+route][k])-frac(x[20+i])) for i,route in enumerate(ROUTES)]
        require(all(abs(float(line[i])-a['change_'+route][k])<1.e-12
                    for i,route in enumerate(ROUTES)), 'Physical change definition')
        points.append((*line,frac(a['q'][k])-plan))
        weights.append(beta*(frac(z['consumption'][0,1])/frac(a['consumption'][k,1]))**2/8)
    target = [frac(z['entry_'+k][0]) for k in ROUTES]+[F(0)]
    mass = frac(z['bond_price'][0])
    original = [mass-sum(weights)]+[v-dot(weights,col) for v,col in zip(target,zip(*points),strict=True)]
    w = weights[3]
    adjusted = [v-w*b for v,b in zip(target,points[3],strict=True)]
    proof = separate(mass-w,adjusted,points[:3]+points[4:],coeff)
    return np.asarray(original,float),proof


def quote_bounds(t,z,f):
    """Fixed #906 debt price, futures quote and position. Seven branches are free."""
    p = t.m.p
    beta = frac(p.beta)
    debt = frac(z['bond_price'][0])
    offer = frac(z['forward'][0])
    require(tuple(p.gamma)==(1,2,2,2) and t.unit>0 and t.volume>0,'Original asset pricing')
    def mass(i):
        return [beta*(frac(z['consumption'][0,i])/frac(f['consumption'][j,i]))**2/16
                for j in range(16)]
    m = mass(1)
    need = debt-sum(m)-TAU
    other = sum(m[:6]+m[8:])
    require(need>0 and other>0,'Positive discount reaction in the retained scenario')
    # log(1+u) >= u/(1+u). At least one producer consumption must drop this much in logs.
    movement = need/(2*(other+need))
    w = mass(3)
    mismatch = dot(w,[frac(x)-offer for x in f['spot']])
    # Both native and scaled projection residuals. Use a clearing allowance of 1e-12.
    price = min(F(1),frac(t.m.c0.spot))*TAU
    quantity = min(F(1),frac(t.m.c0.q))*TAU
    room = 2*quantity+F(1,10**12)
    require(abs(frac(z['h'][0,2]))+room<frac(t.volume) and mismatch<0,
            'Financier must remain interior in the projected portfolio')
    cutoff = (debt+TAU)*(price+frac(t.unit)*room)+F(1,10**12)
    require(-mismatch>cutoff,'Nonzero futures correction')
    return dict(producer_mass=need,producer_log=movement,finance_payoff=-mismatch-cutoff)


def parent(t,x,v,w,children,sign,ed,prior,r):
    child,first,second = children
    inherited = old.advance(t,x,v)
    ctx = old.patch.renew._context(t,x,inherited,v,sign)
    state,z,y,kept,*_ = ctx
    old_check = old.patch.renew._evaluate(t,ctx,v,w,sign)
    require(old_check['passed'],'Positive #906 root control')
    submitted = h.add_child(w,child)
    result = old.patch.renew._evaluate(t,ctx,v,submitted,sign)
    require(not result['passed'] and not prior['feedback'] and (prior['ed'],prior['sign'])==(ed,sign),
            'Independent order and failed feedback retained')
    a = t.allocation(y,np.repeat(submitted,2,axis=0))
    raw,scaled = [np.asarray(result[k+'_rows']) for k in UNITS]
    require(np.array_equal(raw,prior['raw']) and np.array_equal(scaled,prior['scaled']),
            'Full signed vector from the private check')
    p = t.m.p
    shock = np.zeros(27)
    shock[3] = 2*p.shock_scales[3]
    require(old.peak(y[7]-y[6]-shock)<1.e-12 and np.array_equal(kept[3],y[7]),
            'Correct collateral sibling and inherited state')
    for field in ('q','a_sc','a_mica','a_salt','spot','consumption'):
        require(old.peak(a[field][::2]-a[field][1::2])<1.e-12,'Original signed compression')
    m = p.beta*(z['consumption']/a['consumption'])**np.array(p.gamma)
    q = z['bond_price'][0]
    g = q-t.m.prob@m
    require(z['next_bonds'][0,2]-p.debt_floors[2]>1.e-6 and
            old.peak(g-raw[6:10])<1.e-12 and old.peak(g/p.beta-scaled[6:10])<1.e-12,
            'Fixed parent downstream debt is slack and E35 retains both scales')
    numer = np.dot(t.m.prob,m[:,3]*(a['spot']-z['forward'][0]))
    require(abs(z['h'][0,2])<1.e-12 and
            abs(numer/(q-g[3])-raw[10])<1.e-12, 'Interior financier normalized valuation at this point')
    rows = [7,21,22,23,18]
    residual0,negative = geometry(t,z,y,t.allocation(y,np.repeat(w,2,axis=0)))
    residual,proof = geometry(t,z,y,a)
    err = max(old.peak(residual-raw[rows]),old.peak(residual0-np.asarray(old_check['raw_rows'])[rows]))
    require(err<1.e-12 and negative['excess']<=0<proof['excess'] and
            all(float(value)==prior['certificate'][key] for key,value in proof.items()),
            'Original equations, positive control and rational private certificate')
    local = 0.
    for member in (6,7):
        opening = y[member:member+1]
        next_layer = old.advance(t,opening,child)
        for normal in (False,True):
            local = max(local,old.peak(t.residual(opening,child,first,normal)),
                        old.peak(t.residual(next_layer,first,second,normal)))
    require(local<=TOL, 'First two child layers at both collateral siblings')
    for key,vector in zip(UNITS,(raw,scaled),strict=True):
        recorded = r['feedback'][key]
        require(abs(old.peak(vector)-recorded['limit'])<1.e-12
                and abs(old.peak(vector[6:10])-recorded['E35'])<1.e-12
                and int(abs(vector).argmax())==recorded['row'],'Original parent residual entries')
    if ed=='A':
        left,right = [t.allocation(kept[3:4],vv) for vv in (w[3:4],child)]
        require(all(abs(float(np.log(right[k][0]/left[k][0]))-r['changes'][k])<1.e-12
                    for k in VARIABLES),'Observed first-decision movements')
    priced = quote_bounds(t,z,a)
    require(float(priced['producer_mass'])<=abs(prior['min_aggregate'][1])+1.e-12 and
            float(priced['producer_log'])<=abs(prior['min_log_c'][1])+1.e-12 and
            float(priced['finance_payoff'])<=prior['min_reaction']*7/8+1.e-12,
            'Conservative ceilings from the private review')
    return dict(proof,**priced),err,local


def report(results):
    require(len(results)==4, 'Two methods and two signed readbacks')
    keys = ('raw','excess','max_in_u','max_in_real','q_if_active_fixed','active_if_q_fixed',
            'producer_mass','producer_log','finance_payoff')
    floors = {k:math.floor(10**12*min(p[k] for p,_,_ in results)) for k in keys}
    return dict(floor_1e12=floors,agreement=max(e for _,e,_ in results),
                local=max(a for _,_,a in results),budget=1.e-8,protection=1.e-12,
                checked=4,excluded=sum(p['excess']>0 for p,_,_ in results),
                positive_controls=4,restart='no_weight_only_repair')


def replay(lab):
    source = fingerprints(FILES)
    r,anchors = registration()
    lab = lab.resolve()
    book,head,children,review = private(lab,r,anchors)
    results = []
    require(len(review)==4,'Unabridged independent receipt')
    for ed in 'AB':
        t,x,_,_,_,_,_,_,_,seal = old.archive(lab,ed)
        path = book/(ed+'.npz')
        require(seal==head['old']['source'] and digest(path)==read(path.with_suffix('.json'))['controls'],
                'Original local solutions A and B')
        with np.load(path,allow_pickle=False) as f:
            v,w = f['v'],f['w']
        with old.prior.six.d5.model.installed(t,'both'),old.prior.parent.solve.tp.terminal(t):
            if ed=='A':
                require(old.src._array_sha(v,w)==head['fixed'] and
                        old.src._array_sha(old.advance(t,x,v)[3:4])==head['opening'],
                        'Exactly the #915 inherited opening, never a frozen old successor')
            for sign in SIGNS:
                results.append(parent(t,x,v,w,children,sign,ed,review[len(results)],r))
    aggregate = report(results)
    require(fingerprints(FILES)==source and registration()==(r,anchors),'Unchanged input receipts')
    return dict(id=916,sha256_lf=source,prior=anchors,aggregate=aggregate,
                aggregate_sha256=canonical(aggregate),nonlinear_solves=0)


def verify(body):
    _,anchors = registration()
    require(set(body)=={'id','sha256_lf','prior','aggregate','aggregate_sha256','nonlinear_solves'} and
            body['id']==916 and body['nonlinear_solves']==0 and body['sha256_lf']==fingerprints(FILES)
            and body['prior']==anchors and canonical(body['aggregate'])==body['aggregate_sha256'],
            'Sealed #915 and #916 aggregate checks')
    r = body['aggregate']
    require(set(r)=={'floor_1e12','agreement','local','budget','protection','checked',
                     'excluded','positive_controls','restart'} and
            r['checked']==r['excluded']==r['positive_controls']==4 and
            r['budget']==TOL and r['protection']==1.e-12 and 0<=r['agreement']<1.e-12 and
            0<=r['local']<=TOL and r['restart']=='no_weight_only_repair', 'Same conditional conclusion')
    d = r['floor_1e12']
    require(set(d)=={'raw','excess','max_in_u','max_in_real','q_if_active_fixed','active_if_q_fixed',
                     'producer_mass','producer_log','finance_payoff'}
            and all(type(x) is int and x>0 for x in d.values()) and d['raw']>d['excess']
            and d['max_in_real']<=min(d['active_if_q_fixed'],d['q_if_active_fixed']),
            'Positive lower bounds after both row and rounding allowances')
    return dict(id=916,excess_1e12=d['excess'],physical_1e12=d['max_in_real'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=Path)
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab is not None or not args.publish,'Private files required for first publication')
    body = replay(args.lab) if args.lab else read(PUBLIC)
    print(verify(body))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if args.lab:
        require(read(PUBLIC)==body,'Unchanged publication')

