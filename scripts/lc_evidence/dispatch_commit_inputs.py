"""#789. Archive original D procurement inputs on the natural adjacent windows."""
import argparse
from pathlib import Path

import numpy as np

from . import (dispatch_buyer_inputs as buyer, dispatch_carry_cap_inputs as finance,
               dispatch_pair_inputs as pairs)
from .record import ROOT, digest, fingerprints, read, require

REG = ROOT/'references/lc_evidence_dispatch_commit_inputs_20261229.json'
FILES = list(dict.fromkeys([*pairs.FILES, *finance.FILES, *buyer.FILES, REG,
                            Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_commit_inputs.py']))
DAYS = pairs.DAYS
COUNTS = dict(roots=160, windows=20, parents=216, first=1728, second=13824)
TOL, EPS = 1.e-8, 1.e-10
SUFFIXES = ('', '1', '2')
NODE = ('P flex_price fee point advance charge F planned U C Cprev due due_next q_point q_advance '
        'picked batch reserve held Q flex free free_prev stock pb yb queue_shadow adjustment cons').split()
CONSTANT = ('adjustment_c beta gamma_I gamma_D loss late advance_share share pickup_r flex_star flex_k '
            'u k_stock storage_linear storage_quadratic alpha_c alpha_s tau qref pref spotref').split()
DYNAMIC = 'M_D M_I prob E05 E20 E18'.split()
ADDRESS = ('pair', 'parent', 'lag')
ORDER = (*ADDRESS, *CONSTANT, *(k+s for s in SUFFIXES for k in NODE),
         *(k+s for s in SUFFIXES[:2] for k in DYNAMIC))
ARCHIVES = ((758, pairs), (760, finance), (768, buyer))


def signature():
    s, p = read(REG), read(pairs.REG)
    require(s['id']==789 and s['basis']==[607,758,760,768] and s['checks']==COUNTS
            and s['tolerance']==TOL and s['node'].split()==NODE and s['constant'].split()==CONSTANT
            and s['dynamic'].split()==DYNAMIC and len(DAYS)==COUNTS['windows']
            and all(s[k]==p[k] for k in ('calendar','excluded','delayed','rule','arm')),
            'Registered #789 input contract')
    return pairs.fingerprint(fingerprints(FILES))


def _close(field, actual, expected, tol=EPS):
    require(np.allclose(actual, expected, atol=tol, rtol=0.), '#789 mismatch: '+field)


def _const(r, name, depth):
    return r[name].reshape((-1,)+(1,)*depth)


def _node(t, x, z):
    keys = dict(P='spot', flex_price='flex_price', fee='fee', point='point_price',
                advance='advance_price', charge='charge', F='forward', planned='planned', U='U',
                C='c', due_next='due_next', picked='picked', held='held', Q='q', flex='ds',
                free='inv', stock='plant_stock', pb='pb', yb='yb', queue_shadow='queue_shadow',
                adjustment='ac', cons='consumption')
    out = {key:z[value] for key,value in keys.items()}
    m = t.m
    reserve = z['client']+z['earmarked']
    point_lot = (1.-m.e)*x[:,19]
    out.update(Cprev=x[:,5], due=x[:,19], q_point=point_lot,
               q_advance=m.e*z['due_next']/m.loss, batch=point_lot+reserve,
               reserve=reserve, free_prev=x[:,18])
    return out


def _dynamic(t, x, z, full):
    m, p = t.m, t.m.p
    n = len(x)
    shape = (n,16)
    expanded = {k:y.reshape((*shape,*y.shape[1:])) for k,y in full.items()}
    cons = expanded['consumption']
    M = p.beta*(z['consumption'][:,None,1:3]/cons[:,:,1:3])**np.asarray(p.gamma)[1:3]
    _close('native collateral twin kernels', M[:,::2], M[:,1::2])
    prob = m.prob.reshape(8,2).sum(1)
    _close('original physical probability', prob, t.prob)
    raw = m.conditions(x,z,expanded,False,m.prob).reshape(n,m.nu)
    return dict(M_D=M[:,1::2,1], M_I=M[:,1::2,0], prob=np.broadcast_to(prob,(n,8)),
                E05=raw[:,5], E20=raw[:,20], E18=raw[:,19])


def _constants(m, n):
    p = m.p
    data = dict(adjustment_c=p.adjustment_c, beta=p.beta, gamma_I=p.gamma[1], gamma_D=p.gamma[2],
                loss=m.loss, late=m.late, advance_share=m.e, share=m.share, pickup_r=m.pickup_r,
                flex_star=m.c0.flexible, flex_k=m.flex_k, u=m.u, k_stock=m.factor*m.c0.spot/m.c0.q,
                storage_linear=p.storage_linear, storage_quadratic=p.storage_quadratic,
                alpha_c=p.alpha_c, alpha_s=p.alpha_s, tau=m.tau, qref=m.qref, pref=m.pref,
                spotref=m.c0.spot)
    return {k:np.full(n,v,dtype=float) for k,v in data.items()}


def extract(t, x, v, j, k):
    """Recover unscaled allocations at j-1, j, j+1 and both dated transitions."""
    parent = t.allocation(x[j-1],v[j-1])
    successors = finance.settlement.rows._successors
    full, first = successors(t,x[j-1],parent,x[j],v[j])
    full1, second = successors(t,x[j],first,x[j+1],v[j+1])
    n = len(x[j-1])
    require((len(x[j-1]),len(x[j]),len(x[j+1]))==(8**(j-1),8**j,8**(j+1)),
            'Original three-layer D address')
    out = dict(pair=np.full(n,k,dtype=float), parent=np.arange(n,dtype=float),
               lag=np.full(n,j,dtype=float), **_constants(t.m,n))
    for d,(suffix,z) in enumerate(zip(SUFFIXES,(parent,first,second))):
        nshape = (n,)+(8,)*d
        node = _node(t,x[j-1+d],z)
        out.update({key+suffix:node[key].reshape((*nshape,*node[key].shape[1:])) for key in NODE})
    for d,(suffix,z,f) in enumerate(zip(SUFFIXES,(parent,first),(full,full1))):
        nshape = (n,)+(8,)*d
        dyn = _dynamic(t,x[j-1+d],z,f)
        out.update({key+suffix:dyn[key].reshape((*nshape,*dyn[key].shape[1:])) for key in DYNAMIC})
    return out


def _check_node(r, d, s):
    def c(key):
        return _const(r,key,d)
    def x(key):
        return r[key+s]
    last = x('Cprev')
    old = (x('due')-(1.-c('late'))*last)/c('late')
    require((old>0.).all() and (x('cons')>0.).all() and (x('picked')>0.).all()
            and (x('Q')>0.).all() and (x('pb')>0.).all() and (x('yb')>0.).all()
            and (x('flex')>=0.).all() and (x('free')>=-EPS).all()
            and (x('P')>0.).all() and (x('F')>0.).all(), 'Positive original #789 node support')
    _close('pickup held'+s,x('held'),c('pickup_r')*last)
    _close('due next'+s,x('due_next'),(1.-c('late'))*x('C')+c('late')*last)
    _close('pickup'+s,x('picked'),x('due')-x('held')+c('loss')*c('pickup_r')*old)
    _close('point lot'+s,x('q_point'),(1.-c('advance_share'))*x('due'))
    _close('advance lot'+s,x('q_advance'),c('advance_share')*x('due_next')/c('loss'))
    _close('prebuilt and point capacity'+s,x('batch'),x('q_point')+x('q_advance'))
    _close('prebuilt reserve'+s,x('reserve'),x('q_advance'))
    require((x('batch')<=x('Q')+TOL).all(), 'D manufacturing can cover existing dated batches')
    _close('stock boundary'+s,x('stock'),x('free')+x('held')+x('reserve'))
    _close('free flow'+s,x('free'),c('loss')*x('free_prev')+x('Q')-x('batch')-x('flex'))
    U = c('u')*np.maximum(c('share')*(x('q_point')+x('flex'))-c('loss')*x('free_prev'),0.)
    _close('urgency'+s,x('U'),U)
    _close('point price'+s,x('point'),x('P')+c('tau')*x('charge'))
    _close('advance price'+s,x('advance'),x('point')-c('share')*x('U')+c('storage_linear'))
    _close('flex price'+s,x('flex_price'),x('P')+c('flex_k')*np.maximum(x('flex')-c('flex_star'),0.))
    _close('order adjustment'+s,x('adjustment'),.5*c('adjustment_c')*(x('C')-last)**2)


def _check_dynamic(r, d, s, nxt):
    def c(key):
        return _const(r,key,d)
    def x(key):
        return r[key+s]
    def y(key):
        return r[key+nxt]
    for downstream,now in (('Cprev','C'),('due','due_next'),('free_prev','free')):
        _close('inherit '+downstream+nxt,y(downstream),x(now)[...,None])
    prob = x('prob')
    _close('physical weights'+s,prob,.125)
    for k,role in ((1,'I'),(2,'D')):
        M = x('M_'+role)
        direct = c('beta')[...,None]*(x('cons')[...,k,None]/y('cons')[...,k])**c('gamma_'+role)[...,None]
        require((M>0.).all(), 'Positive original pricing mass')
        _close('pricing kernel '+role+s,M,direct)
    disc = prob*x('M_D')
    late, survival, pickup = c('late'), c('loss'), c('pickup_r')
    spot_advance = c('advance_share')
    value = c('alpha_c')[...,None]*y('pb')*y('yb')/y('picked')
    pickup_add = 1.+survival*pickup/late
    order_add = -pickup-(1.-late)*survival*pickup/late
    income = pickup_add[...,None]*value-(1.-spot_advance[...,None])*y('point')
    order = (late[...,None]*y('queue_shadow')
             +c('adjustment_c')[...,None]*(y('C')-x('C')[...,None])
             +order_add[...,None]*value-(pickup*c('storage_linear'))[...,None])
    e20 = x('queue_shadow')+(spot_advance/survival)*x('advance')-(disc*income).sum(-1)
    e05 = (c('adjustment_c')*(x('C')-x('Cprev'))-(1.-late)*x('queue_shadow')
           -(disc*order).sum(-1))
    _close('native E05'+s,x('E05'),e05)
    _close('native E20'+s,x('E20'),e20)
    _close('E05 tolerance'+s,x('E05'),0.,TOL*np.minimum(1.,c('spotref')).min())
    _close('E20 tolerance'+s,x('E20'),0.,TOL*np.minimum(1.,c('pref')).min())
    local = (x('P')-c('share')*x('U')+c('storage_linear')+c('storage_quadratic')*x('free')
             +c('k_stock')*(x('free')-x('free_prev')))
    payoff = (survival[...,None]*(y('P')+(1.-c('share'))[...,None]*y('U'))
              +c('k_stock')[...,None]*(y('free')-x('free')[...,None]))
    g = x('E18')
    _close('native E18 carry gradient'+s,g,local-(prob*x('M_I')*payoff).sum(-1))
    I = x('free')
    require((g>=-TOL*np.minimum(1.,c('pref'))).all() and (I>=-TOL*np.minimum(1.,c('qref'))).all(),
            'Raw producer carry inequalities')
    _close('original production forecast'+s,x('planned'),
           (prob*x('M_I')*y('Q')).sum(-1)/(prob*x('M_I')).sum(-1),TOL)
    _close('raw inventory product'+s,I*g,0.,TOL)
    _close('raw carry projection'+s,np.minimum(I,g),0.,TOL)
    _close('scaled carry projection'+s,np.minimum(I/c('qref'),g/c('pref')),0.,TOL)


def validate(r, day):
    """Check coordinates, units, original support and both independent equations."""
    require(day in DAYS and tuple(r)==ORDER,'Exact #789 window and fields')
    n = 64 if day=='2026-03' else 8
    for key in (*ADDRESS,*CONSTANT):
        z = r[key]
        require(z.shape==(n,) and z.dtype.kind=='f' and np.isfinite(z).all(),'Ordered address or scalar '+key)
    _close('pair order',r['pair'],np.repeat(np.arange(8),n//8),0.)
    _close('parent order',r['parent'],np.tile(np.arange(n//8),8),0.)
    _close('lag',r['lag'],buyer.base.lag(day),0.)
    for key, value in dict(adjustment_c=.15,loss=.99,late=.25,advance_share=.25,tau=.5,pickup_r=.09375).items():
        _close('inherited '+key,r[key],value)
    for key in ('pref','qref','spotref','beta','gamma_I','gamma_D'):
        require((r[key]>0.).all(),'Positive inherited '+key)
    for d,s in enumerate(SUFFIXES):
        shape = (n,)+(8,)*d
        keys = NODE+(DYNAMIC if d<2 else [])
        for key in keys:
            tail = (4,) if key=='cons' else (8,) if key in ('M_D','M_I','prob') else ()
            a = r[key+s]
            require(a.shape==(*shape,*tail) and a.dtype.kind=='f' and np.isfinite(a).all(),
                    'Finite field at the correct layer '+key+s)
        _check_node(r,d,s)
    for d in range(2):
        _check_dynamic(r,d,SUFFIXES[d],SUFFIXES[d+1])
    return r


def _link(r, plan, buyer_data, f760):
    for key in ADDRESS:
        _close('buyer address '+key,r[key],buyer_data[key],0.)
    for d,s in enumerate(SUFFIXES[:2]):
        b = '' if d==0 else '2'
        for k in set(NODE)&set(buyer.NODE):
            _close('buyer '+k+s,r[k+s],buyer_data[k+b])
        _close('buyer free opening'+s,r['free_prev'+s],buyer_data['free0'+b])
        _close('buyer worker'+s,r['cons'+s][...,0],buyer_data['consumption_W'+b])
        _close('buyer owners'+s,r['cons'+s][...,1:],buyer_data['owner_consumption'+b])
        _close('buyer next owners'+s,r['cons'+SUFFIXES[d+1]][...,1:],buyer_data['c_next'+b])
        for key,index in (('M_I',0),('M_D',1)):
            _close('buyer '+key+s,r[key+s],buyer_data['M'+b][...,index])
    n = len(r['Q'])
    for s, b in (('1',''), ('2','2')):
        for k in ('P','Q','free','held','reserve','batch','picked','flex','U'):
            _close('#760 '+k+s,r[k+s],f760[k+b].reshape(r[k+s].shape))
    for k1,k2 in (('P','P0'),('Q','Q0'),('F1','F'),('stock','S0'),('E181','g'),
                  ('M_I1','M'),('planned1','planned'),('free','free0')):
        _close('#760 '+k1,r[k1],f760[k2].reshape(n,8,*f760[k2].shape[1:])
               if k1.endswith('1') else f760[k2][::8])
    for s,stage in zip(SUFFIXES[1:],pairs.STAGES):
        norm = r['Q'].reshape((n,)+(1,)*int(s))
        for name,k in (('q','Q'),('stock','stock'),*((f,f) for f in ('batch','picked','flex','free'))):
            _close('#758 '+name+s,r[k+s]/norm,plan[stage][name])
        M = r['M_I'+SUFFIXES[int(s)-1]]
        _close('#758 weights '+s,M/M.sum(-1,keepdims=True),plan[stage]['w'])


def stream(study, lab, edition):
    """Independently replay signed #607 allocations, retaining only #758 dates."""
    study = Path(study).resolve()
    require(not study.is_relative_to(ROOT),'Original private study archive')
    prior = finance.prior
    prior.verify(read(prior.PUBLIC))
    archive = prior.archive
    seq = archive.generate(study/'交付与存量_20261226',study/'交付与货权_20261227','i1_near',edition,0,1)
    ref = pairs.load(lab,edition)
    for d,(bday,bdata),(fday,fdata) in zip(pairs.CALENDAR,buyer.load(lab,edition),finance.load(lab,edition),strict=True):
        require(d==bday==fday,'Same signed #768 and #760 calendar')
        blocks = []
        j = buyer.base.lag(d)
        for k in range(8):
            day,pair,lag,t,(x,v),seal = next(seq)
            require((day,pair,lag)==(d,k,j) and (seal['id'],seal['arm'],seal['rule'],seal['sign'])
                    ==(607,'both','i1_near',2*k+1),'Original D attempt and dated pair')
            if d in DAYS:
                with archive.market.model.installed(t,'both'):
                    blocks.append(extract(t,x,v,j,k))
        if d in DAYS:
            planday,plan = next(ref)
            require(planday==d,'Original #758 natural neighbor')
            rows = validate({key:np.concatenate([b[key] for b in blocks]) for key in ORDER},d)
            _link(rows,plan,bdata,fdata)
            yield d,rows
    require(next(seq,None) is None and next(ref,None) is None,'Complete archive and paired roster')


def directory(lab, edition):
    lab = Path(lab).resolve()
    require(edition in ('A','B') and not lab.is_relative_to(ROOT),'Private lab and edition')
    folder = lab/'order789'/edition
    require(folder.resolve()==folder,'Dedicated private output directory')
    return folder


def _dedicated(path):
    require(path.resolve()==path,'Dedicated #789 file path')
    return path


def upstream(lab, edition):
    return {str(i):digest(_dedicated(obj.directory(lab,edition)/'manifest.json')) for i,obj in ARCHIVES}


def _manifest(source, inputs, sha):
    def valid(h):
        return isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef')
    require(tuple(sha)==DAYS and set(inputs)=={str(i) for i,_ in ARCHIVES}
            and all(valid(h) for h in (source,*inputs.values(),*sha.values())),'Signed #789 roster')
    body = dict(id=789,source=source,inputs=inputs,counts=COUNTS,sha=sha)
    return dict(body,fingerprint=pairs.fingerprint(body))


def _unpack(path):
    with np.load(path,allow_pickle=False) as f:
        require(tuple(f.files)==ORDER,'Exact signed #789 field order')
        return {k:f[k] for k in f.files}


def load(lab, edition):
    """Yield original-unit (first target month, rows) in signed address order."""
    folder = directory(lab,edition)
    sealed = read(_dedicated(folder/'manifest.json'))
    source, inputs = signature(), upstream(lab,edition)
    require(sealed==_manifest(source,inputs,sealed['sha']),'Stable #789 source and signed input editions')
    for day in DAYS:
        path = _dedicated(folder/(day+'.npz'))
        require(digest(path)==sealed['sha'][day],'Signed #789 panel '+day)
        yield day,validate(_unpack(path),day)
    require((source,inputs)==(signature(),upstream(lab,edition)),'Stable sources throughout #789 load')


def build(study, lab, edition):
    """Write an immutable private edition after exact cross-checks; compare B with A."""
    source, inputs = signature(),upstream(lab,edition)
    folder = directory(lab,edition)
    folder.mkdir(parents=True,exist_ok=True)
    comparison = load(lab,'A') if edition=='B' else None
    sha = {}
    for day,r in stream(study,lab,edition):
        if comparison is not None:
            first, a = next(comparison)
            require(first==day and all(np.array_equal(r[k],a[k]) for k in ORDER),'Identical A and B panels')
        path = _dedicated(folder/(day+'.npz'))
        if not path.exists():
            with path.open('xb') as f:
                np.savez(f,**r)
        check = _unpack(path)
        require(all(np.array_equal(r[k],check[k]) for k in ORDER),'Existing #789 panel agrees')
        sha[day] = digest(path)
        print(edition, day, 'order inputs', len(sha), flush=True)
    require((comparison is None or next(comparison,None) is None)
            and (source,inputs)==(signature(),upstream(lab,edition)),'Complete stable #789 editions')
    sealed = _manifest(source,inputs,sha)
    path = _dedicated(folder/'manifest.json')
    if not path.exists():
        try:
            with path.open('x',encoding='utf8') as f:
                import json
                json.dump(sealed,f,allow_nan=False,indent=2)
                f.write('\n')
        except FileExistsError:
            pass
    require(read(path)==sealed,'Immutable #789 manifest')
    return sealed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--lab',type=Path,required=True)
    p.add_argument('--edition',choices=('A','B'),required=True)
    a = p.parse_args()
    build(a.study,a.lab,a.edition)


if __name__=='__main__':
    main()

