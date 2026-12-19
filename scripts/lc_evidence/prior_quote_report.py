"""Do the fixed sibling decisions satisfy the previous owners' E22 conditions?"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.shocks import kernel
from model.dsge.state import next_state
from . import quote_ledger as ledger_fix, prior_quote_check as check, edge_quote_check as edge, pre_capacity as cap
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

high_audit = check
spec = check.trial
PLAN = spec.PLAN
FILES = list(dict.fromkeys([*ledger_fix.FILES,*check.FILES,*edge.FILES,*cap.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_prior_quote_20261220.json'
EDGE = VERIFY/'lc_evidence_edge_quote_20261220.json'
OWNERS = ('I','D','F_before_margin')


def coordinates(p):
    """In each possible family the realized innovation must deliver exactly z=0."""
    law = kernel(p)
    rho = np.asarray(p.shock_persistence)
    scale = np.asarray(p.shock_scales)
    out = {}
    for i,(pr,actual) in enumerate(law):
        prev = -actual*scale/rho
        require(pr==1/16 and np.max(abs(prev))<=.015,'Previous state')
        batch = []
        for prob,e in law:
            coord = tuple(map(int,e-actual))
            require(prob==1/16 and np.max(abs(rho*prev+e*scale-scale*coord))<1e-15,'Innovation')
            batch.append(coord)
        require(batch[i]==(0,)*4 and len(set(batch))==16,'Realized member')
        out[i] = batch
    require(set().union(*out.values())==set(product((-2,0,2),repeat=4)) and len(out)==16,'Siblings')
    return out


def normalized(p,price,decisions):
    """An unobserved previous consumption and beta cancel within each owner."""
    cons = np.array([z['consumption'] for z in decisions])
    spots = np.array([z['spot'] for z in decisions])
    require(cons.shape==(16,4) and min(spots)>0 and cons.min()>0,'SDF domain')
    weights = cons**(-np.asarray(p.gamma))
    values = (weights.T@spots)/weights.sum(axis=0)
    require(min(values)>=spots.min()-1e-14 and max(values)<=spots.max()+1e-14,'Convex hull')
    out = dict(quote=price,minimum=float(min(spots)),maximum=float(max(spots)),
               min_abs_hull_gap=float(max(0.,price-max(spots),min(spots)-price)),
               mean=float(spots.mean()))
    for j,key in enumerate(OWNERS,1):
        out[key] = float(values[j])
        out['gap_'+key] = float(values[j]-price)
    return out


def previous(row,p,st,decisions):
    # If E33.W, E34.W and E35.W,I,D hold exactly, then c_W_previous>.40 and
    # E M_I = E M_D = E M_W. No such equality imposed on the constrained trader.
    require(st['bonds'][0]<=0 and min(np.array(st['bonds'][:3])-p.debt_floors)>0 and
            p.gamma[0]==1. and p.debt_floors[0]==-.5 and .4**2+.5*.4<.61**2,'W budget bound')
    row.update(normalized(p,st['old_forward'],decisions))
    qmin = p.beta*.40*np.mean([1/g['consumption'][0] for g in decisions])
    row.update(q_lower=float(qmin))
    for name in OWNERS[:2]:
        row['raw_floor_'+name] = float(qmin*abs(row['gap_'+name]))
    return row


def baseline(m):
    """Independent positive control. Recover the raw E22 terms at the original frozen root."""
    f = spec.s.frozen
    st = m.unpack_state(m.base)
    z,raw,settle = f.at_point(m,st)
    require(raw['passed'] and settle<=PLAN['settle'] and z.collateral_multiplier==0.,'B reference')
    law = kernel(m.p)
    xs = np.stack([m.pack_state(next_state(st,z,e,m.p)) for _,e in law])
    choices = m.controls(None,xs)
    vals = normalized(m.p,z.forward,[f.unpack(m,choices,k).as_dict() for k in range(16)])
    for i,(name,key) in enumerate(zip(OWNERS,('I','D','F_subgradient'),strict=True),1):
        observed = raw['residuals']['E22.futures_'+key]
        close(observed,vals['gap_'+name]*raw['diagnostics']['sdf_means'][i],1e-13)
        vals['raw_'+name] = observed
    return vals


def extract(k,model,z,record,rows,spec=spec):
    require(z['index']==k and record['index']==k and record['policy']==model[1]['policy'] and
            record['x']==spec.inherited(model[0],spec.TRIPLES[k]).tolist(),'Coordinates')
    entry = dict(index=k,passed=z['passed'],reason=z.get('error',z.get('reason')),failures=z.get('failures'))
    if z['passed']:
        require(record['target'] and [len(v) for v in z['nodes']]==[1,16,256,4096] and
                all(e['passed'] for v in z['nodes'] for e in v.values()) and z['probe']['passed'],
                'Node totals')
        group = [e for v in z['nodes'] for e in v.values()]
        for kappa in (-2,0,2):
            v = z['roots'][str(kappa)]
            a,b = v['at_root'],v['at_leaf']
            require(a['passed'] and b['passed'] and a['state']==model[0].unpack_state(
                    spec.inherited(model[0],spec.TRIPLES[k],kappa)[0]).as_dict(),'Sibling validation')
            group.extend([a,b])
            rows[(*spec.TRIPLES[k],kappa)] = a
        entry.update(peak=max(v['peak'] for v in group),settlement=max(v['settlement'] for v in group),
                     collateral=min(v['margin']['collateral'] for v in group),scaled=z['scaled'],
                     decision_error=z['decision_error'],link=z['link'])
    return entry


def validate(rec):
    check_hashes(rec,FILES)
    require(rec['case'] in (spec.KEY,edge.trial.KEY),'Origin case')
    key = rec['case']
    checker = edge if key==edge.trial.KEY else high_audit
    originals = ledger_fix.original_sources(checker) if rec['reindexed'] else fingerprints(checker.FILES)
    require(rec['audited_sources']=={k:v for k,v in originals.items() if k.endswith('quote_check.py')},
            'Verifier source signature')
    require(rec['q_multiple']==spec.trial.PLAN['grid'][key][0],'Case ratio')
    require(rec['policy']==spec.report.validate(read(spec.report.OUT))['policy'],'B weights')
    checks = rec['audits']
    require([row['index'] for row in checks]==list(range(27)),'Highest collateral')
    available = set()
    for z in checks:
        if z['passed']:
            require(z['failures']==[0,0,0,0] and z['peak']<=PLAN['raw'] and
                    z['settlement']<=PLAN['settle'] and z['collateral']>0 and z['scaled']<=PLAN['target'] and
                    max(z['link'],z['decision_error'])<=PLAN['identity'],'Original thresholds')
            available.update((*spec.TRIPLES[z['index']],k) for k in (-2,0,2))
        else:
            require(z['reason'] or z['failures'] is not None,'No record')
    for name in OWNERS:
        require(abs(rec['baseline']['raw_'+name])<=PLAN['raw'],'Original control')
    ref = coordinates(Parameters())
    require([v['family'] for v in rec['families']]==list(ref),'All families')
    for row in rec['families']:
        require(row['missing']==sum(x not in available for x in ref[row['family']]),'Missing member')
        if row['missing']:
            require('quote' not in row,'Selection')
            continue
        lo,hi = row['minimum'],row['maximum']
        close(row['min_abs_hull_gap'],max(0.,row['quote']-hi,lo-row['quote']),1e-14)
        for key in OWNERS:
            require(lo-1e-14<=row[key]<=hi+1e-14,'Convex hull')
            close(row[key]-row['quote'],row['gap_'+key],1e-14)
            if key in OWNERS[:2]:
                close(row['raw_floor_'+key],row['q_lower']*abs(row['gap_'+key]),1e-14)
    return rec


def run(base,root,source,lab,out,near=False):
    check = edge if near else high_audit
    spec = check.trial
    folder = '临界报价' if near else '前期报价'
    sig = fingerprints(FILES)
    cap.ec.certify()
    model = spec.d.header(base,root,source)
    m,ref = model
    spec.seed(m,lab)
    folders = [lab/folder/name for name in ('联立','原式')]
    idx,log = (read(p/'index.json') for p in folders)
    check_hashes(idx,spec.FILES)
    ledger_fix.validate(log,check)
    require(read(folders[1]/'design.json')==log['sha256_lf'],'Audit design')
    require(log['solves']==digest(folders[0]/'index.json') and log['policy']==ref['policy'] and
            set(log['files'])==set(idx['files'])=={spec.label(k) for k in range(27)},'Audit identity')
    roots,ledger = {},[]
    for k in range(27):
        name = spec.label(k)
        z,b = [spec.report.cs.old.read_case(p,name,file) for p,file in zip(folders,(idx,log),strict=True)]
        check_hashes(z,spec.FILES)
        require(b['solution']==idx['files'][name],'Different decision')
        ledger.append(extract(k,model,b,z,roots,spec))
    center = roots.get((0,)*4)
    if center:
        obs = spec.report.validate(read(spec.report.OUT))['cases'][spec.KEY]
        for col,key in (('P','spot'),('F','forward'),('Q','q'),('stock','inventory')):
            close(center['choice'][key],obs[col],PLAN['identity'])
    families,detail = [],[]
    for family,group in coordinates(m.p).items():
        line = dict(family=family,missing=sum(x not in roots for x in group))
        if not line['missing']:
            g = [roots[x]['choice'] for x in group]
            previous(line,m.p,center['state'],g)
            for k,z in enumerate(g):
                detail.append(dict(family=family,innovation=k,coordinates=str(group[k]),price=z['spot'],
                                   inventory=z['inventory'],q=z['q'],cW=z['consumption'][0],
                                   cI=z['consumption'][1],cD=z['consumption'][2],cF=z['consumption'][3]))
        families.append(line)
    result = validate(dict(sha256_lf=sig,case=spec.KEY,q_multiple=spec.PLAN['q_multiple'],
                           policy=ref['policy'],solves=log['solves'],
                           audit=digest(folders[1]/'index.json'),
                           audited_sources={k:v for k,v in log['sha256_lf'].items() if k.endswith('quote_check.py')},
                           reindexed='indexer' in log,baseline=baseline(m),audits=ledger,
                           families=families,positive=sum(x['choice']['inventory']>0 for x in roots.values())))
    keys = list(dict.fromkeys(k for a in families for k in a))
    tables = {'families.csv':[{k:v.get(k) for k in keys} for v in families]}
    if detail:
        tables['members.csv'] = detail
    return finish(private_directory(out),result,tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('base','root','source','lab','out'):
        cli.add_argument('--'+name,type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--near',action='store_true')
    args = vars(cli.parse_args())
    near = args.pop('near')
    dest = EDGE if near else OUT
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'Paths')
        rec = run(**args,near=near)
        if publish:
            write_json(dest,rec)
    else:
        require(not publish,'Publish from actual run')
        rec = validate(read(dest))
    require(rec['case']==(edge.trial.KEY if near else spec.KEY),'Wrong archive')
    print(sum(z['passed'] for z in rec['audits']),rec['positive'])
    for z in rec['families']:
        print(z['family'],z['missing'],z.get('gap_I'),z.get('gap_D'))
