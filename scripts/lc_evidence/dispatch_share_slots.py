"""#784. Same-route sharing and the required supplemental activity."""
import argparse
from pathlib import Path
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from . import dispatch_line_reserve as src
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


EVIDENCE = ('route','joint')
KEYS = ('w','toll','toll_need','own','slots','installed','ore_floor','low','previous')
TOL = 1.e-8
REG = ROOT/'references/lc_evidence_dispatch_share_slots_20261229.json'
PUBLIC = VERIFY/REG.name
FILES = [*src.FILES,src.PUBLIC,REG,Path(__file__).resolve()]
MODES = ('dedicated','shared','installed')
EDITIONS = ('A','B')


def signature():
    spec = read(REG)
    require(spec['id']==784 and spec['basis']==[170,181,607,711,755,777]
            and tuple(spec['roster'])==src.DAYS and tuple(spec['evidence'])==EVIDENCE
            and (spec['parents'],spec['addresses'],spec['tolerance'])==(104,832,TOL)
            and spec['origin']==src.verify(read(src.PUBLIC)),'Registered #784 with signed #777')
    return src.pair.fingerprint(fingerprints(FILES))


def assigned_fraction(r):
    """Map shared throughput to original own-output equivalent activity.

    In #777 toll_need = t * own_share/toll_share. The identities below
    conserve the sum of both tasks in that same route before normalizing.
    """
    f = r['toll_need']/(r['toll_need']+r['toll'])
    src.require((f>0.).all() and (f<1.).all()
                and np.max(abs(f-f[:1]))<TOL,'Fixed installed route partitions')
    src.require(np.max(abs(f*r['toll']-(1.-f)*r['toll_need']))<TOL,'Task hours add once')
    return f


def constraints(r,realized,evidence,mode,axis=None):
    """Transform p to its reciprocal; all production and hours are model ratios."""
    require(mode in (*MODES,'standby') and evidence in EVIDENCE and realized in range(8)
            and (axis is None or (mode=='standby' and axis in range(3))),'Registered shared-hours LP')
    standby = mode=='standby'
    dims = 53 if standby else 28
    eye = np.eye(dims)
    reciprocal,b,own = eye[0],eye[1:4],eye[4:28].reshape(8,3,dims)
    floor = r['low']
    frac = assigned_fraction(r)
    own_tons = r['own']
    toll_tons = r['toll']
    totals = own.sum(1)
    toll_sum = toll_tons.sum(1)
    limits = r['installed']
    regular,pool = src.reservation(limits,r['slots'],r['day_ratio'],'both')
    cost = np.zeros(dims)
    lhs, rhs = [], []

    def bound(a,q):
        rows = np.asarray(a).reshape(-1,dims)
        lhs.append(rows)
        rhs.append(np.broadcast_to(q,np.shape(a)[:-1]).reshape(-1))

    bound(-totals,toll_sum-floor)
    bound(own[:,:2],own_tons[:,:2]+r['ore_floor'])
    if mode=='dedicated':
        bound(own,limits)
        bound(own-b,0.)
        bound(-b,-r['toll_need'].max(0))
    else:
        active_own = frac[...,None]*own
        active_toll = frac*toll_tons
        bound(active_own,limits-active_toll)
        if mode=='shared':
            bound(active_own-b,-active_toll)
        elif standby:
            g,peak = eye[28:52].reshape(8,3,dims),eye[52]
            bound(active_own-b-g,-active_toll)
            used = g.sum(1) if axis is None else g[:,axis]
            bound(used-peak,0.)
            cost[-1] = 1.
    if mode in ('dedicated','shared','standby'):
        bound(b,regular)
        bound(b.sum(0),pool)

    j = realized
    if evidence=='route':
        lower,upper = r['rates']*r['previous']
        bound(-own[j],toll_tons[j]-lower)
        bound(own[j],upper-toll_tons[j])
        p = (1.,1.)
    else:
        p_obs,h,q = r['steel'].T
        p = (1./p_obs[1],1./p_obs[0])
        w = r['w']
        H, H_toll = w@totals, float(w@toll_sum)
        bound(h[0]*reciprocal-H,H_toll)
        bound(H-h[1]*reciprocal,-H_toll)
        bound(q[0]*reciprocal-totals[j],toll_sum[j])
        bound(totals[j]-q[1]*reciprocal,-toll_sum[j])
        normal = r['day_ratio']*r['previous']
        sign = r['sign']
        bound(-sign[:,None]*own[j],sign*(toll_tons[j]-normal))
    return np.concatenate(lhs),np.concatenate(rhs),[p]+[(0.,None)]*(dims-1),cost



def _audit_lp(a,b,bounds,cost,x,dual):
    """Audit the exact normalized constraints and the chosen dual lower bound."""
    require(np.isfinite(x).all() and x[1:].min()>=-TOL
            and bounds[0][0]-TOL<=x[0]<=bounds[0][1]+TOL,'Finite primal bounds')
    primal = max(0.,float(np.max(a@x-b)))
    require(primal<=TOL,'Original primal inequalities')
    y,lower,upper = dual
    require(all(np.isfinite(t).all() for t in dual),'Finite dual multipliers')
    sign = max(0.,float(max(y.max(),-lower.min(),upper.max(),abs(upper[1:]).max())))
    stationarity = float(np.max(abs(a.T@y+lower+upper-cost)))
    value = float(cost@x)
    dual_lower = float(b@y+bounds[0][0]*lower[0]+bounds[0][1]*upper[0])
    gap = abs(value-dual_lower)
    require(max(sign,stationarity,gap)<=TOL,'Dual feasibility and objective gap')
    return dict(primal=primal,sign=sign,stationarity=stationarity,gap=gap,
                lower_bound=dual_lower,value=value)


def lp(problem,phase=False,prove=False):
    a,b,bounds,cost = problem
    if phase:
        require(not prove and not cost.any(),'Phase I for physical feasibility only')
        a = np.column_stack((a,-np.ones(len(b))))
        cost = np.r_[cost,1.]
        bounds = bounds+[(0.,None)]
    result = linprog(cost,A_ub=a,b_ub=b,bounds=bounds,method='highs-ds',
                     options=dict(threads=1,primal_feasibility_tolerance=1.e-9,
                                  dual_feasibility_tolerance=1.e-9))
    if not phase and not prove and result.status==2:
        return None,None
    require(result.success and np.isfinite(result.x).all(),'Completed primal solution')
    if phase or prove:
        dual = (result.ineqlin.marginals,result.lower.marginals,result.upper.marginals)
        checks = _audit_lp(a,b,bounds,cost,result.x,dual)
        if phase:
            if checks['lower_bound']>TOL:
                return None,None
            require(result.fun<=TOL and np.max(a[:,:-1]@result.x[:-1]-b)<=TOL,
                    'Original physical face witness')
            return result.x[:-1],None
        proof = dict(x=result.x.tolist(),dual=[d.tolist() for d in dual],checks=checks)
        return result.x,proof
    require(np.max(a@result.x-b)<=TOL and result.x[1:].min()>=-TOL
            and bounds[0][0]-TOL<=result.x[0]<=bounds[0][1]+TOL,'A physical witness')
    return result.x,None


def replay(problem,proof):
    a,b,bounds,cost = problem
    x = np.asarray(proof['x'])
    dual = [np.asarray(d) for d in proof['dual']]
    checks = _audit_lp(a,b,bounds,cost,x,dual)
    require(set(proof)=={'x','dual','checks'}
            and all(abs(proof['checks'][k]-v)<=TOL for k,v in checks.items()),'Replay signed dual witness')
    return checks


def evaluate(panel,old,edition):
    rows = {key:[] for key in EVIDENCE}
    certificates = {key:{} for key in EVIDENCE}
    with catch_warnings():
        filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
        for i in range(len(panel['w'])):
            r = {k:y[i] if k in KEYS else y for k,y in panel.items()}
            for j in range(8):
                for key in EVIDENCE:
                    original,_ = lp(constraints(r,j,key,'dedicated'),phase=edition=='B')
                    expected = bool(old['cases']['daily']['both']['keep'][key][i,j])
                    require((original is not None)==expected,'Exact original #777 daily partition')
                    shared,_ = lp(constraints(r,j,key,'shared'),phase=edition=='B')
                    state = dict(dedicated=expected,shared=shared is not None)
                    require(not expected or state['shared'],'Shared route includes its dedicated subsets')
                    if state['shared']:
                        state.update(installed=True,peak=0.,line=[0.,0.,0.])
                    else:
                        installed,_ = lp(constraints(r,j,key,'installed'),phase=edition=='B')
                        state['installed'] = installed is not None
                        if installed is None:
                            state.update(peak=None,line=None)
                        else:
                            problems = [constraints(r,j,key,'standby',axis) for axis in (None,0,1,2)]
                            solved = [lp(problem,prove=True) for problem in problems]
                            x = solved[0][0]
                            actual = assigned_fraction(r)*(x[4:28].reshape(8,3)+r['toll'])
                            supplements = np.maximum(actual-x[1:4],0.)
                            peak = float(x[-1])
                            line = [float(xi[-1]) for xi,_ in solved[1:]]
                            require(peak>0. and abs(supplements.sum(1).max()-peak)<=TOL
                                    and np.max(actual-r['installed'])<=TOL and max(line)<=peak+TOL,
                                    'Attained peak without reusing installed route time')
                            state.update(peak=peak,line=line)
                            certificates[key][str(8*i+j)] = [proof for _,proof in solved]
                    rows[key].append(state)
    return rows,certificates


def summarize(rows):
    out = {}
    for case,records in rows.items():
        retained = [r for r in records if r['installed'] and not r['shared']]
        peak = None
        if retained:
            values = np.array([r['peak'] for r in retained])
            lines = np.array([r['line'] for r in retained])
            peak = dict(min=float(values.min()),median=float(np.median(values)),max=float(values.max()),
                        line_positive=np.count_nonzero(lines>TOL,axis=0).tolist())
        out[case] = dict(n=len(records),dedicated=sum(r['dedicated'] for r in records),
                         shared=sum(r['shared'] for r in records),additional=len(retained),
                         installed_unresolved=sum(not r['installed'] for r in records),peak=peak)
    return out


def proof_summary(record):
    names = ('primal','sign','stationarity','gap')
    maximum = dict.fromkeys(names,0.)
    count = 0
    for rows in record.values():
        for proofs in rows.values():
            require(len(proofs)==4,'Joint peak plus three route minima')
            for proof in proofs:
                check = proof['checks']
                require(set(check)==set(names)|{'lower_bound','value'},'Complete private proof')
                count += 1
                for k in names:
                    maximum[k] = max(maximum[k],check[k])
    return dict(proofs=count,max_error=maximum)


def verify(body):
    require(set(body)=={'id','source','exploration','source_panel','rows','proofs','fingerprint'}
            and body['id']==784 and body['source']==signature()
            and body['exploration']==read(REG)['exploratory_seal'] and src._hash(body['source_panel'])
            and tuple(body['rows'])==src.DAYS and
            body['fingerprint']==src.pair.fingerprint({k:v for k,v in body.items() if k!='fingerprint'}),
            'Signed portable #784 aggregation')
    proof_count = 0
    for day,data in body['rows'].items():
        require(tuple(data)==EVIDENCE,'Both measurement comparisons')
        n = 512 if day=='2026-03' else 64
        for r in data.values():
            require(set(r)=={'n','dedicated','shared','additional','installed_unresolved','peak'}
                    and all(type(v) is int and 0<=v<=n for k,v in r.items() if k!='peak')
                    and r['n']==n and r['dedicated']<=r['shared']
                    and r['shared']+r['additional']+r['installed_unresolved']==n,'Nested support counts')
            proof_count += 4*r['additional']
            if r['additional']:
                p = r['peak']
                require(set(p)=={'min','median','max','line_positive'}
                        and 0.<p['min']<=p['median']<=p['max'] and np.isfinite(p['max'])
                        and len(p['line_positive'])==3
                        and all(type(y) is int and 0<=y<=r['additional'] for y in p['line_positive']),
                        'Only aggregate activity bounds')
            else:
                require(r['peak'] is None,'No supplemental bound needed')
    proof = body['proofs']
    require(set(proof)=={'proofs','max_error'} and proof['proofs']==proof_count
            and set(proof['max_error'])=={'primal','sign','stationarity','gap'}
            and all(np.isfinite(v) and 0.<=v<=TOL for v in proof['max_error'].values()),
            'All registered dual comparisons audited')
    return body['fingerprint']


def directory(lab):
    lab = Path(lab).resolve()
    folder = lab/'slots784'/'certified'
    require(not lab.is_relative_to(ROOT) and folder.resolve()==folder,'Dedicated private archive')
    return folder


def exploration(lab):
    folder = directory(lab).parent
    a,b = (read(folder/(edition+'.json')) for edition in EDITIONS)
    seal = read(REG)['exploratory_seal']
    require(a==b and src.pair.fingerprint(a)==seal and a['code']==digest(folder/'shared_hours.py')
            and a['registration']==digest(folder/'plan.json'),'Preserve both original exploratory editions')
    return a,seal


def run(lab,edition,publish=False):
    lab = Path(lab).resolve()
    require(edition in EDITIONS and (not publish or edition=='B'),'Publish only after independent B')
    folder = directory(lab)
    source = signature()
    trial,exploratory_seal = exploration(lab)
    rows,certs = {},{}
    for day,panel,old in src.load(lab,edition):
        rows[day],certs[day] = evaluate(panel,old,edition)
        require(rows[day]==trial['rows'][day],'Formal audit reproduces the exploratory masks and bounds')
        print(edition,day,'shared slots',flush=True)
    require(tuple(rows)==src.DAYS and signature()==source,'Stable complete formal trial')
    archived = dict(id=784,source=source,exploration=exploratory_seal,rows=rows,certificates=certs)
    path = folder/(edition+'.json')
    require(path.resolve()==path,'Dedicated signed edition')
    if not path.exists():
        write_json(path,archived)
    require(read(path)==archived,'Immutable formal edition')
    if edition=='B':
        require(read(folder/'A.json')==archived,'Complete A/B rows and lower-bound witnesses agree')
    summary = {day:summarize(records) for day,records in rows.items()}
    details = [proof_summary(certs[day]) for day in src.DAYS]
    worst = {k:max(v['max_error'][k] for v in details) for k in details[0]['max_error']}
    body = dict(id=784,source=source,exploration=exploratory_seal,
                source_panel=src.manifest(lab,edition)['seal'],rows=summary,
                proofs=dict(proofs=sum(v['proofs'] for v in details),max_error=worst))
    published = dict(body,fingerprint=src.pair.fingerprint(body))
    stamp = verify(published)
    if publish and not PUBLIC.exists():
        write_json(PUBLIC,published)
    if PUBLIC.exists():
        require(read(PUBLIC)==published,'Same portable aggregation')
    print('Checked #784',edition,stamp,flush=True)
    return stamp


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--lab',type=Path)
    cli.add_argument('--edition',choices=EDITIONS)
    cli.add_argument('--publish',action='store_true')
    requested = cli.parse_args()
    if requested.lab is None:
        require(requested.edition is None and not requested.publish,'Portable aggregate verification')
        print('Checked #784',verify(read(PUBLIC)))
    else:
        run(requested.lab,requested.edition,requested.publish)
