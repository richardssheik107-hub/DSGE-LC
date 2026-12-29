"""#865. Post hoc linear check of one rejected frozen parent, never a tree solver."""
import argparse
from pathlib import Path

import numpy as np

from . import dispatch_roll_patch as patch
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

prior = patch.inherited.prior
src = prior.parent.src
REG = ROOT/'references/lc_evidence_dispatch_industry_parent_step_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*patch.FILES, patch.PUBLIC, REG, Path(__file__).resolve(),
                            ROOT/'tests/test_lc_dispatch_industry_parent_step.py']))
SIGNS = (9,8)
STEPS = (1.e-3,1.e-4,1.e-5)
EPS = 1.e-25
E35 = slice(6,10)


def signature():
    a = read(REG)
    require(a['id']==865 and a['basis']==[654,670,721,722,782,805]
            and a['case']==dict(arm='both',rule='i1_near',pair=4,signs=list(SIGNS),
                                branching=8,ns=27,nu=32,e35=list(range(6,10)),audit=patch.RESOURCE)
            and a['step']==EPS and tuple(a['h'])==STEPS,'Fixed single point and derivative scales')
    return patch.canonical(fingerprints(FILES))


def peak(a):
    require(np.isfinite(a).all(),'Finite local diagnostics')
    return float(np.max(abs(a)))


def uniform(*args):
    # Some state and auxiliary allocations inherit x.dtype, including on a control-only seed.
    dtype = np.result_type(*args)
    return tuple(a.astype(dtype,copy=False) for a in args)


def child_source(root,lab,k,header,original,updated):
    folder = root/'runs670'/f'child{k}'
    head = read(folder/'registration.json')
    a = head['initial']
    require(head['id']==670 and a['parent']==header and a['child']==header['children'][k]
            and a['child']['child']==k, 'Original child address and signing header')
    if k<4:
        status = prior.six.signed(folder,head)
        trial = read(folder/'trial.json')
        first = original[k]
        checks = status['checks']
        require(status['passed'] and prior.signed(checks) and first['passed'] and
                first['maximum']==max(c['limit'] for c in checks)==trial['trace'][-1]['limit']
                and first['steps']==len(trial['trace'])-1
                and first['terminal_binding']==[c['worker_binding'] for c in checks],
                'Earlier signed children')
        return folder/'tree.npz',trial['sha'],('v0','v1','v2')
    folder = lab/'roll721'/f'child{k}'
    start,end,review = (read(folder/f'{name}.json') for name in ('start','end','review'))
    file = folder/f"step{end['count']:02d}.json"
    row = updated[k-4]
    require(start['child']==end['child']==row['child']==k and start['opening']==patch.canonical(a)
            and review['last']==digest(folder/'end.json') and review['passed'] and review['edition']=='B'
            and prior.signed(review['checks']) and end['previous']==digest(file)
            and row['controls']==patch.canonical(dict(start=start['start'],final=digest(file)))
            and row['passed'] and row['final']==end['last']['limit'],'Signed final #721 iterate')
    return file.with_suffix('.npz'),read(file)['sha'],('arr_0','arr_1','arr_2')


def archive(lab,edition):
    base,root = (lab.parent.parent/p for p in ('交付与存量_20261226','交付与货权_20261227'))
    a,b = read(patch.PUBLIC),read(prior.PUBLIC)
    receipt = read(lab/'roll805'/f'details{edition}.json')
    proof = lab/'roll721'/'parent.json'
    header = read(root/'runs670/child0/registration.json')['initial']['parent']
    require(read(lab/'roll805'/f'summary{edition}.json')==a
            and patch.canonical(receipt)==a['private_sha'] and receipt['parent']==digest(proof)
            and receipt['header']==patch.canonical(header) and header['sha256_lf']==fingerprints(src.FILES)
            and (header['id'],header['arm'],header['rule'],header['pair'])==(670,'both','i1_near',4),
            'Same parent and #805 signed inputs')
    t,inputs,_ = prior.six.d5.solver.prepare(base,'i1_near',edition)
    key = inputs(header['key']['day'],4)[0]
    require({k:key[k] for k in src.KEYS}==header['key'],'Same opening history')
    p = root/'runs654/pair4'
    seals = header['source']
    file = p/'tree.npz'
    require(seals['warm_tree']==digest(file) and seals['warm_registration']==digest(p/'registration.json')
            and seals['warm_review']==digest(p/'review.json'),'Original projected parent')
    with np.load(file,allow_pickle=False) as f:
        x,v,y,old = [f[k] for k in ('x0','v0','x1','v1')]
    require(src._array_sha(v)==header['root_control_sha'] and x.shape==(1,27) and v.shape==(1,32)
            and y.shape==(8,27) and old.shape==(8,32),'Parent and eight openings')
    original = read(prior.parent.PUBLIC)['children']
    children,hashes = [],[seals['warm_tree']]
    for k in range(8):
        path,sha,names = child_source(root,lab,k,header,original,b['updated'])
        require(digest(path)==sha and src._array_sha(y[k])==header['children'][k]['opening_sha'],
                'Stored tree and inherited state')
        hashes.append(sha)
        with np.load(path,allow_pickle=False) as f:
            rows = [f[n] for n in names]
            require(all(z.shape==(8**j,32) and z.dtype==np.float64 and np.isfinite(z).all()
                        for j,z in enumerate(rows)),'Three dynamic control levels')
            if k<4:
                require(np.array_equal(f['x0'],y[k:k+1]) and peak(rows[0][0]-old[k])==original[k]['changed'],
                        'Early continuation and its original control change')
            children.append(rows)
    t.s = x[0].copy()
    return (t,x,v,y,*(np.concatenate(a) for a in zip(*children,strict=True)),
            read(proof),receipt['cases'],patch.canonical(hashes))


def advance(t,x,v):
    x,v = uniform(x,v)
    return t.move(x,t.allocation(x,v)).reshape(-1,27)


def local(t,x,v,w,u,scaled=True):
    x,v,w,u = uniform(x,v,w,u)
    y = advance(t,x,v)
    return np.r_[t.residual(x,v,w,scaled).ravel(),t.residual(y,w,u,scaled).ravel()]


def resources(t,y,w):
    return patch.renew.screen.accounts.detail(t,y,t.allocation(y,w))['errors'][patch.RESOURCE]


def bonds(t,x,v,w):
    """Unprojected E35 with all sixteen successors and their original probability masses."""
    x,v,w = uniform(x,v,w)
    z = t.allocation(x,v)
    y = t.m.successors(x,z).reshape(-1,27)
    c = t.allocation(y,np.repeat(w,2,axis=0))['consumption'].reshape(len(x),16,4)
    p = t.m.p
    pricing = p.beta*(z['consumption'][:,None,:]/c)**np.asarray(p.gamma)
    return z['bond_price'][:,None]-np.einsum('j,ijk->ik',t.m.prob,pricing)


def schur(J,r,n,k):
    """Independent direct linearization. No sibling interaction after conditioning on v."""
    m = n*(k+1)
    require(J.shape==(m,m) and r.shape==(m,) and np.isfinite(J).all() and np.isfinite(r).all(),
            'Finite complete arrow matrix')
    A,B,C,D = J[:n,:n],J[:n,n:],J[n:,:n],J[n:,n:]
    for i in range(k):
        sl = slice(n*i,n*(i+1))
        require(not np.any(D[sl,:sl.start]) and not np.any(D[sl,sl.stop:]),'Independent responses')
    S = A-B@np.linalg.solve(D,C)
    delta = np.linalg.solve(J,-r)
    f = np.linalg.solve(A,-r[:n])
    mismatch = r[n:]+C@f
    return S,delta,f,mismatch,B@np.linalg.solve(D,-mismatch)


def splice(y,h,dF,dH):
    require(y.shape==(8,27) and h.shape==(3,) and abs(h.sum())<1.e-12 and h[2]==0.,
            'Original cleared positions and zero financier holding')
    delta = np.zeros_like(y)
    delta[:,12:14] = h[:2]*dF
    delta[:,16] = dF
    delta[:,17] = dH
    return delta


def address(x):
    i,j = np.unravel_index(abs(x).argmax(),x.shape)
    return [int(i),int(j)]


def joint(t,x,v,y,w,u,later,record,case):
    require(np.array_equal(advance(t,x,v),y),'Exact propagated state')
    z = t.allocation(y,w)
    r = local(t,x,v,w,u)
    raw = local(t,x,v,w,u,False)
    for a,key in ((raw,'raw_rows'),(r,'scaled_rows')):
        require(peak(a[:32]-np.asarray(record[key]))<1.e-11 and peak(a[32:])<=1.e-8,
                'Rejected signed parent and accepted child rows')
    require(peak(bonds(t,x,v,w)[0]-raw[E35])<1.e-11 and
            peak(bonds(t,y,w,u)-raw[32:].reshape(8,32)[:,E35])<1.e-11,
            'Full probability E35, including the original slack downstream branch')
    # Zero sensitivity of stored u, but never zero sensitivity of the state it receives.
    G,H = t.block(y,w,(u.reshape(8,8,32),np.zeros((8,8,32)),np.zeros((8,8,32,27))))
    g,_ = t.block(x,v,(w[None],G[None],H[None]))
    dy = advance(t,x,v+1j*EPS*g).imag/EPS
    dw = G+np.einsum('ijk,ik->ij',H,dy)
    step = np.r_[g.ravel(),dw.ravel()]
    J = np.empty((288,288))
    for j in range(288):
        b = np.zeros(288)
        b[j] = 1.
        J[:,j] = local(t,x,v+1j*EPS*b[:32],w+1j*EPS*b[32:].reshape(8,32),u).imag/EPS
    S,direct,frozen,miss,response = schur(J,r,32,8)
    # The #805 inherited splice is a separate comparative static, not a second correction.
    delta = splice(y,t.allocation(x,v)['h'][0],case['quote']['shift'],case['plan']['shift'])
    moved = np.einsum('ijk,ik->ij',H,delta)
    initial = resources(t,y,w)
    fixed = resources(t,y+delta,w)
    require(abs(peak(fixed)-case['central_resource_peak'])<=1.e-11 and peak(initial)<=1.e-8,
            'Same #805 counterfactual expense')
    fixed_slope = -t.m.k*(y[:,17]-z['q'])*delta[:,17]
    local_splice = t.residual(*uniform(y+1j*EPS*delta,w+1j*EPS*moved,u),True).imag/EPS
    # No third set of unknowns. Evaluate the derivative of the first omitted equations only.
    def boundary(h):
        state = advance(t,advance(t,x,v+h*g),w+h*dw)
        return t.residual(*uniform(state,u,later),True)
    tail = boundary(1j*EPS).imag/EPS
    checks = []
    for h in STEPS:
        def diff(fn):
            return (fn(h)-fn(-h))/(2*h)
        checks.append(dict(h=h,
          joint=peak(diff(lambda a:local(t,x,v+a*g,w+a*dw,u))-J@step),
          boundary=peak(diff(boundary)-tail),
          fixed=peak(diff(lambda a:resources(t,y+a*delta,w))-fixed_slope),
          feedback=peak(diff(lambda a:resources(t,y+a*delta,w+a*moved)))))
    effect = lambda a:bonds(t,x,v,w+1j*EPS*a).imag[0]/EPS
    blocks = (J[32:,32:],J[:32,:32],S,J)
    return dict(ranks=[int(np.linalg.matrix_rank(b)) for b in blocks],
                condition=[float(np.linalg.cond(b)) for b in blocks],
                raw=peak(raw[:32]),scaled=peak(r[:32]),child=peak(r[32:]),
                linear=peak(J@step+r),direct=peak(direct-step),differences=checks,
                parent_step=peak(g),child_step=peak(dw),parent_gap=peak(g[0]-frozen),
                gap_column=int(np.argmax(abs(g[0]-frozen))),
                frozen_miss=peak(miss),frozen_index=address(miss.reshape(8,32)),
                feedback_E35=peak(response[E35]),joint_E35_raw=peak(effect(dw)),
                boundary=peak(tail),boundary_index=address(tail),boundary_E35=peak(tail[:,E35]),
                fixed_E38=peak(fixed),slope_E38=peak(fixed_slope),splice_child=peak(moved),
                splice_rows=peak(local_splice),splice_E35_raw=peak(effect(moved)))


def batch(lab,edition):
    t,x,v,y,w,u,later,proof,cases,seal = archive(lab,edition)
    reference = read(patch.inherited.PUBLIC)['comparison']['renewed']
    rows = []
    with prior.six.d5.model.installed(t,'both'),prior.parent.solve.tp.terminal(t):
        require(t.ns==27 and t.nu==32 and t.lam==1. and t.adjust==1.,'Unchanged original equations')
        for i,sign in enumerate(SIGNS):
            ctx = patch.renew._context(t,x,y,v,sign)
            report = patch.renew._evaluate(t,ctx,v,w,sign)
            case = cases[str(sign)]
            require(report==proof['renewed'][i] and not report['passed'] and
                    patch.case(t,ctx,w,report,reference)==case, 'Original signed #722 and #805 cases')
            rows.append(joint(t,ctx[0],v,ctx[3],w,u,later,report,case))
    require(rows[0]==rows[1],'Equal reported diagnostics for both collateral signs')
    return dict(controls=seal,metrics=rows[0])


def provenance():
    old = read(patch.PUBLIC)
    patch.verify(old)
    receipt = read(prior.PUBLIC)
    prior.verify(receipt)
    require(receipt['passed']==8 and receipt['parent']['passed']==0 and
            receipt['parent']['stage']=='root_rejected' and old['resource_excluded']==2,
            'Keep both failed frozen-parent signs')
    return old,receipt['parent']


def compute(lab):
    require(not lab.resolve().is_relative_to(ROOT),'Private archive outside repository')
    code = signature()
    provenance()
    a,b = [batch(lab,ed) for ed in 'AB']
    require(a==b and signature()==code,'Exact two-edition readback')
    return dict(id=865,code=code,signs=list(SIGNS),editions=['A','B'],scope='local_derivative_only',**a)


def numeric(v):
    return type(v) in (float,int) and np.isfinite(v) and v>=0.


def verify(body):
    old,parent = provenance()
    require(set(body)=={'id','code','controls','metrics','signs','editions','scope'} and
            body['id']==865 and body['code']==signature() and prior.sha(body['controls'])
            and body['signs']==list(SIGNS) and body['editions']==['A','B']
            and body['scope']=='local_derivative_only','Post hoc local evidence only')
    m = body['metrics']
    scalars = {'raw','scaled','child','linear','direct','parent_step','child_step','parent_gap',
               'frozen_miss','feedback_E35','joint_E35_raw','boundary','boundary_E35',
               'fixed_E38','slope_E38','splice_child','splice_rows','splice_E35_raw'}
    require(set(m)==scalars|{'ranks','condition','gap_column','frozen_index','boundary_index','differences'}
            and all(numeric(m[k]) for k in scalars) and m['ranks']==[256,32,32,288]
            and len(m['condition'])==4 and all(numeric(u) and u>=1 for u in m['condition']),
            'Finite full-rank local systems')
    require(all(abs(m[k]-parent[k])<=1.e-11 for k in ('raw','scaled'))
            and abs(m['fixed_E38']-old['resource_central_peak'])<=1.e-11
            and m['child']<=1.e-8 and m['linear']<1.e-10 and m['direct']<1.e-9
            and m['splice_rows']<1.e-10,'Frozen comparison and derivative verification')
    require(m['gap_column']==5 and m['frozen_index']==[3,23] and m['boundary_index']==[27,23]
            and m['boundary_E35']<=1.e-10 and min(m[k] for k in (
                'feedback_E35','frozen_miss','boundary','joint_E35_raw','parent_gap',
                'parent_step','child_step','splice_child','slope_E38','splice_E35_raw'))>1.e-8,
            'Reported nonzero local effects and first omitted layer')
    require(tuple(z['h'] for z in m['differences'])==STEPS,'All central comparisons')
    for z in m['differences']:
        require(set(z)=={'h','joint','boundary','fixed','feedback'} and all(map(numeric,z.values()))
                and max(z['joint'],z['boundary'])<1.e-7 and max(z['fixed'],z['feedback'])<1.e-8,
                'Independent central directional derivatives')
    return {k:m[k] for k in ('linear','feedback_E35','boundary','boundary_index')}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab',type=lambda p:Path(p).resolve())
    parser.add_argument('--publish',action='store_true')
    args = parser.parse_args()
    require(args.lab or not args.publish,'Private replays required')
    report = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(report))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,report)
    if args.lab and PUBLIC.exists():
        require(report==read(PUBLIC),'Unchanged public receipt')
