"""#782. Two algebraic obstructions at the single signed #722 parent."""
import argparse
from math import fsum, isfinite
from pathlib import Path

import numpy as np

from . import dispatch_rolling_review as prior, live_quota as quota
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/'references/lc_evidence_dispatch_inherited_price_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*prior.FILES,prior.PUBLIC,prior.parent.PUBLIC,*quota.FILES,
                            REG,Path(__file__).resolve()]))
canonical = prior.run.canonical
renew = prior.parent.renewal
TOL = 1.e-8
TAU = dict(raw=TOL,scaled=TOL,budget=TOL,bond_clear=1.e-12,transition=1.e-11,inherited=1.e-12)
STAGES = ('original','renewed')


def signature():
    spec = read(REG)
    require(spec['id']==782 and spec['basis']==[655,670,721,722] and spec['pair']==4
            and spec['rule']=='i1_near' and spec['arm']=='both' and tuple(spec['signs'])==renew.SIGNS
            and spec['owners']==['I','D','F'] and spec['kept']==8 and spec['expanded']==16
            and spec['thresholds']==TAU and all(renew.screen.ck.threshold(k)==v for k,v in TAU.items())
            and renew.screen.ck.threshold('clearing')==TAU['bond_clear'],'Same #722 gates and address')
    return canonical(fingerprints(FILES))


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-12,atol=1.e-12,equal_nan=False)


def moments(spot,quantity,consumption,gamma,beta):
    """Only following prices, quantities and positive consumption enter the ratios."""
    P,Q,C,G = map(np.asarray,(spot,quantity,consumption,gamma))
    n = len(P)
    require(n in (8,16) and P.shape==Q.shape==(n,) and C.shape==(n,3) and G.shape==(3,)
            and all(np.isfinite(y).all() and y.min()>0. for y in (P,Q,C,G))
            and isfinite(beta) and beta>0.,'Positive support for three owners')
    weights = C**(-G)
    norm = weights/weights.sum(0)
    return dict(values=(norm.T@P).tolist(),forecast=float(norm[:,0]@Q),
                financier=float(beta*weights[:,-1].mean()))


def quote_bound(values,F,limit,unit,spot_scale,quantity_scale):
    """Envelope for the inherited quote, allowing arbitrary parent holdings.

    Write y for the projected portfolio and u*lambda for the price residual.
    Every coordinate of y-h is bounded by two quantity tolerances plus the
    clearing tolerance. If the median gap exceeds the price tolerance plus
    u times that bound, two projected coordinates must saturate the same
    endpoint. The third cannot clear. No active-set assumption is needed.
    """
    require(len(values)==3 and all(isfinite(x) and x>0. for x in
                                   (*values,F,limit,unit,spot_scale,quantity_scale)),
            'Three valuations, common symmetric positive cap and positive scales')
    price_tol = TOL*min(1.,spot_scale)
    gap_tol = 2.*TOL*min(1.,quantity_scale)+TAU['bond_clear']
    radius = price_tol+unit*gap_tol+TAU['inherited']
    middle = float(sorted(values)[1])
    return dict(median=middle,shift=middle-F,radius=radius,lower=max(0.,abs(middle-F)-radius))


def plan_bound(H,forecast,qref,old_fin,wealth,next_face,gamma,coefficient):
    """Only valid at zero inherited financier futures and fixed successor bond faces.

    If q <= 1 then the F bond row implies C_F <= ((1+tol)/coefficient)^(1/gamma).
    The budget thus puts a lower bound on q. If q > 1 use 1 instead. The
    producer bond row then bounds the mass multiplying the plan error.
    """
    require(old_fin==0. and all(isfinite(x) and x>0. for x in
            (H,forecast,qref,wealth,next_face,gamma,coefficient)),'Signed zero old F position and positive faces')
    cost = ((1.+TOL)/coefficient)**(1./gamma)
    cap = next_face+TAU['bond_clear']+3.*TAU['transition']
    qlo = min(1.,(wealth-TAU['budget']-cost)/cap)
    mass = qlo-TOL
    require(mass>0.,'Financier budget must certify positive producer discount mass')
    radius = TOL*min(1.,qref)/mass+TAU['transition']
    return dict(bond_floor=qlo,mass_floor=mass,shift=forecast-H,radius=radius,
                lower=max(0.,abs(forecast-H)-radius))


def certificate(inputs):
    a = inputs
    price = quote_bound(a['values'],a['F'],a['limit'],a['unit'],a['spot_scale'],a['quantity_scale'])
    plan = plan_bound(a['H'],a['forecast'],a['qref'],a['old_fin'],a['wealth'],a['next_face'],
                      a['gamma_F'],a['financier'])
    return dict(quote=price,plan=plan)


def archived(base,root,lab,edition):
    """Authenticate the original four and renewed four before reading their first controls."""
    folder = lab/'roll721'
    sealed = read(prior.PUBLIC)
    prior.verify(sealed)
    original = read(prior.parent.PUBLIC)
    prior.parent.verify(original)
    require(sealed['passed']==8 and sealed['parent']['passed']==0 and sealed['parent']['stage']=='root_rejected',
            'Signed #722 complete successors and original parent rejection')
    path = folder/'parent.json'
    proof = read(path)
    require(proof['stage']==sealed['parent']['stage'] and
            proof['detail']==renew.rows.summarize([proof['renewed']])
            and all(prior.parent.peak(proof['renewed'],label+'_rows')==sealed['parent'][label]
                    for label in ('raw','scaled')),'Exact signed parent checks')
    stamp = prior.run.signature()
    later = [prior.child(root,folder,k,stamp) for k in range(4,8)]
    t,x,v,header = prior.parent.src.prepare(base,root,edition)
    require((header['pair'],header['rule'],header['arm'])==(4,'i1_near','both'),'Same high opening')
    source = fingerprints(prior.parent.solve.FILES)
    first = [prior.parent.check_child(root,k,x,v,header,source) for k in range(4)]
    for k in range(4,8):
        origin = read(root/'runs670'/f'child{k}'/'registration.json')['initial']
        require(origin['parent']==header and origin['child']==header['children'][k],
                'Same #721 child address and initial state')
    require([a for a,_ in first]==original['children'][:4] and [a for a,_ in later]==sealed['updated']
            and all(a['passed'] and u.shape==(32,) for a,u in first+later),'All eight signed continuations')
    return t,x,v,np.stack([u for _,u in first+later]),proof,canonical(header)


def witness(t,ctx,act,record):
    x,z,y,kept,_,_ = ctx
    m,p = t.m,t.m.p
    require(t.mode=='near' and np.array_equal(m.prob,np.full(16,1./16))
            and np.array_equal(t.prob,np.full(8,1./8)),'Equal original probabilities only')
    full = t.allocation(y,np.repeat(act,2,axis=0))
    compact = t.allocation(kept,act)
    def block(z):
        return moments(z['spot'],z['q'],z['consumption'][:,1:],p.gamma[1:],p.beta)
    wide,narrow = block(full),block(compact)
    for key in wide:
        close(wide[key],narrow[key])
    close(wide['values'],quota.values(m,z,full)[0])
    close(full['consumption'][::2],full['consumption'][1::2])
    close(full['spot'][::2],full['spot'][1::2])
    close(full['q'][::2],full['q'][1::2])
    h = z['h'][0]
    F,H = z['forward'][0],z['planned'][0]
    plan,quote = y[0,17],y[0,16]
    close(y[:,11:18],np.broadcast_to(np.r_[z['next_bonds'][0,:3],h[:2],F,H],(16,7)))
    close(h,[-t.volume,t.volume,0.])
    require(record['minima']['collateral']>0. and record['minima']['strict']>0. and not record['bad'],
            'Actual signed collateral and strict margins')
    old_fin = -fsum(x[0,14:16])
    wealth = -fsum(x[0,11:14])
    next_face = -fsum(y[0,11:14])
    inputs = dict(**wide,old_fin=old_fin,wealth=wealth,next_face=next_face,gamma_F=float(p.gamma[3]),
                  H=float(plan),F=float(quote),qref=float(m.qref),spot_scale=float(m.c0.spot),
                  quantity_scale=float(m.c0.q),limit=float(t.volume),unit=float(t.unit))
    limits = certificate(inputs)
    # Reproduce the actual root separately from the bound over all candidate current controls.
    values = np.array(wide['values'])
    require(values[0]<values[2]<values[1],'Observed interior financier valuation order')
    price = quota.projected(h[None],np.array([F]),values[None],t.volume,t.unit)[0]
    close(price,[limits['quote']['shift'],0.,0.])
    C = z['consumption'][0,1:]
    M = p.beta*(C/full['consumption'][:,1:])**np.array(p.gamma[1:])
    close(M.T@full['spot']/M.sum(0),values)
    q = z['bond_price'][0]
    mass = M[:,0].mean()
    close([q-mass,q-M[:,-1].mean()],np.array(record['raw_rows'])[[7,9]])
    close(M[:,-1].mean(),wide['financier']*C[2]**p.gamma[3])
    close(z['next_bonds'][0,3],next_face)
    close(C[2]+q*next_face,wealth)
    raw = np.r_[price,mass*(H-wide['forecast'])]
    scale = np.array([m.c0.spot,m.c0.q,m.c0.q,m.qref])
    for label,rows in [('raw',raw),('scaled',raw/scale)]:
        close(rows,np.asarray(record[label+'_rows'])[[10,11,12,18]])
    return dict(inputs=inputs,bounds=limits,actual=dict(raw=raw.tolist(),scaled=(raw/scale).tolist(),
                holding=h.tolist(),mass=float(mass),bond=float(q),
                collateral=record['minima']['collateral'],strict=record['minima']['strict']))


def evaluate(base,root,lab,edition):
    path = lab/'roll721'/'parent.json'
    seal = digest(path)
    t,x,v,fresh,proof,header = archived(base,root,lab,edition)
    only = {}
    with prior.six.d5.model.installed(t,'both'),prior.parent.solve.tp.terminal(t):
        renew._layout(t,x,v,fresh)
        for i,sign in enumerate(renew.SIGNS):
            ctx = renew._context(t,x[0],x[1],v[0],sign)
            checks = {}
            for stage,act in zip(STAGES,(v[1],fresh),strict=True):
                record = renew._evaluate(t,ctx,v[0],act,sign)
                require(record==proof[stage][i] and record['passed']==(stage=='original'),
                        'Original and renewed full #722 parent verdicts')
                checks[stage] = witness(t,ctx,act,record)
            only[str(sign)] = checks
    require(digest(path)==seal,'Unchanged parent audit')
    return dict(parent=seal,header=header,signs=only)


def build(details):
    result = details['signs']
    a,b = [result[str(sign)] for sign in renew.SIGNS]
    for stage in STAGES:
        require(a[stage]['inputs']==b[stage]['inputs'] and a[stage]['bounds']==b[stage]['bounds'],
                'Signs give identical conditional moment restrictions')
        for field in ('raw','scaled','holding','mass','bond'):
            close(a[stage]['actual'][field],b[stage]['actual'][field])
    return dict(id=782,source=signature(),private_sha=canonical(details),signs=list(renew.SIGNS),
                branches=16,comparison=a,min_actual={k:min(r[stage]['actual'][k] for r in (a,b)
                for stage in STAGES) for k in ('strict','collateral')})


def verify(body):
    previous = read(prior.PUBLIC)
    prior.verify(previous)
    require(previous['passed']==8 and previous['parent']['passed']==0
            and set(body)=={'id','source','private_sha','signs','branches','comparison','min_actual'}
            and body['id']==782 and body['source']==signature() and prior.sha(body['private_sha'])
            and body['signs']==list(renew.SIGNS) and body['branches']==16
            and tuple(body['comparison'])==STAGES and set(body['min_actual'])=={'strict','collateral'}
            and all(isfinite(x) and x>0. for x in body['min_actual'].values()),
            'Same signed #722 parent, both signs and positive actual margins')
    original = body['comparison']['original']
    for stage,item in body['comparison'].items():
        a,actual = item['inputs'],item['actual']
        require(set(item)=={'inputs','bounds','actual'} and set(a)=={
                'values','forecast','financier','old_fin','wealth','next_face','gamma_F',
                'H','F','qref','spot_scale','quantity_scale','limit','unit'}
                and set(actual)=={'raw','scaled','holding','mass','bond','collateral','strict'}
                and all(a[k]==v for k,v in original['inputs'].items()
                        if k not in ('values','forecast','financier'))
                and all(actual[k]==original['actual'][k] for k in ('holding','bond'))
                and all(0.<actual[k]<np.inf for k in ('mass','bond','strict','collateral'))
                and all(actual[k]>=v for k,v in body['min_actual'].items()),
                'Unchanged inherited quantities, limits and original bond price')
        bounds = certificate(a)
        require(item['bounds']==bounds and all((x['lower']>0.)==(stage=='renewed') for x in bounds.values()),
                'Original passes, renewal excluded by both necessary restrictions')
        h,L = np.asarray(actual['holding']),a['limit']
        close(h,[-L,L,0.])
        require(a['values'][0]<a['values'][2]<a['values'][1],'Signed ranking for actual portfolios')
        projected = quota.projected(h[None],np.array([a['F']]),np.array([a['values']]),L,a['unit'])[0]
        raw = np.r_[projected,actual['mass']*(a['H']-a['forecast'])]
        scale = np.array([a['spot_scale'],a['quantity_scale'],a['quantity_scale'],a['qref']])
        close(raw,actual['raw'])
        close(raw/scale,actual['scaled'])
        close(raw[0],bounds['quote']['shift'])
        require(all((abs(data[k])>TOL)==(stage=='renewed') for data in (raw,raw/scale) for k in (0,3)),
                'The actual quote and plan violate both gates only after the splice')
    return canonical(body)


def run(study,lab,edition,publish):
    folder = lab.resolve()/'parent782'
    require(edition in ('A','B') and (not publish or edition=='B') and folder.resolve()==folder
            and not folder.is_relative_to(ROOT) and not study.resolve().is_relative_to(ROOT),
            'Dedicated private output and separate source editions')
    start = signature()
    details = evaluate(study/'交付与存量_20261226',study/'交付与货权_20261227',lab,edition)
    body = build(details)
    code = verify(body)
    require(body['source']==start,'Stable source digest')
    folder.mkdir(exist_ok=True)
    for key,item in [('details',details),('summary',body)]:
        path = folder/f'{key}{edition}.json'
        require(path.resolve()==path,'No redirected output')
        if not path.exists():
            write_json(path,item)
        require(read(path)==item,'Immutable private evidence')
        if edition=='B':
            require(read(folder/f'{key}A.json')==item,'Independent editions agree')
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,body)
    if PUBLIC.exists():
        require(read(PUBLIC)==body,'Published evidence matches this read')
    print(edition,code)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path)
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--edition',choices=('A','B'))
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(bool(args.study)==bool(args.lab)==bool(args.edition) and (not args.publish or args.edition=='B'),
            'No arguments for portable checks, paired archives for private checks')
    if args.lab:
        run(**vars(args))
    else:
        print('Portable certificate only',verify(read(PUBLIC)))
