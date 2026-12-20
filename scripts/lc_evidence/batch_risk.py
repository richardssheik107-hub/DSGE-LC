"""Frozen validation and paired, conditional means for the selected batch economy."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import batch_audit as audit, batch_ratios as rat
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, write_json)

jets = rat.jets
PLAN = audit.batch.PLAN
FILES = list(dict.fromkeys([*audit.FILES,*jets.FILES,Path(rat.__file__).resolve(),Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_batch_risk_20261220.json'
FIELDS = ['spot','forward','q','own','toll','planned','c','due','open_book','inv',
          'delivered','ds','j','capacity','fee','consumption_i','consumption_d','mix_cost']
CHECK_MONTHS = (0,34,68)


def checked(row):
    return row['peak']<=PLAN['raw'] and row['settlement']<=PLAN['settlement'] and row['floor']>0


def summary(rows):
    worst = max(rows,key=lambda r:r['peak'])
    failed = [r for r in rows if not checked(r)]
    def key(v):
        return [v['path'],v['t'],v['binding']]
    return dict(n=len(rows),failed=len(failed),peak=worst['peak'],worst=key(worst),
                first=key(failed[0]) if failed else None,
                settlement=max(r['settlement'] for r in rows),floor=min(r['floor'] for r in rows),
                maximum={k:max(abs(r['raw'][k]) for r in rows) for k in
                ['E03.downstream_technology','processing_market','processing_foc','E09.production_foc',
                 'book_flow','book_transition','due_shadow','E23.procurement_foc','stock_interior',
                 'E25.LC_market','E33.budget_I','E33.budget_D','E38.final_resources_redundant_audit']})


def step(m,control,x,which,t,signs,rows):
    z = control(x)
    z['consumption_i'],z['consumption_d'] = z['consumption'][:,1:3].T
    for i,r in enumerate(audit.audit(m,x,control,z)):
        rows.append(dict(group=which,path=i,t=t,sign=int(signs[i]),state=json.dumps(x[i].tolist()),
                         **{k:float(z[k][i]) for k in FIELDS},**r))
    return z


def path_stats(v):
    def col(k):
        return v[:,:,FIELDS.index(k)]
    def changes(k):
        a = np.diff(np.log(col(k)[:,34:]))
        return a-a.mean(1,keepdims=True)
    def corr(p,q):
        return float(np.sum(p*q)/np.linalg.norm(p)/np.linalg.norm(q))
    p,q,o = map(changes,['spot','q','own'])
    norm = np.linalg.norm(p)*np.linalg.norm(q)
    stock = col('inv')/col('q')
    return dict(pooled=corr(p,q),own=corr(p,o),corr=[corr(i,j) for i,j in zip(p,q,strict=True)],
                p_leads=float(np.sum(p[:,:-1]*q[:,1:])/norm),
                q_leads=float(np.sum(q[:,:-1]*p[:,1:])/norm),
                p_sd=float(np.sqrt(np.sum(p*p)/(len(p)*33))),q_sd=float(np.sqrt(np.sum(q*q)/(len(p)*33))),
                stock_mean=float(stock[:,34:].mean()),stock_peak=float(stock.max()),
                order_peak=float((col('c')/col('q')).max()),
                toll_peak=float((col('toll')/col('q')).max()),
                initial_stock=[float(stock[:,0].min()),float(stock[:,0].max())])


def path(m,f,tape,stock,tag,output,twostep):
    x = np.tile(m.base,(len(tape),1))
    x[:,18] *= stock
    x[:,:4] += m.eps[tape[:,0]]*np.array(m.p.shock_scales)
    rows,values = [],[]
    for t,signs in enumerate(tape.T):
        z = step(m,f,x,tag,t,signs,rows)
        values.append(np.column_stack([z[k] for k in FIELDS]))
        if tag=='anchor' and t in CHECK_MONTHS:
            raw = audit.two_step(m,x[:1],f)[0]
            twostep.append(dict(t=t,path=0,branches=256,absolute=float(abs(raw))))
        if t+1<tape.shape[1]:
            x = m.successors(x,z)[np.arange(len(x)),tape[:,t+1]]
        if (t+1)%12==0:
            print(tag,t+1,max(r['peak'] for r in rows),flush=True)
    output.extend(rows)
    values = np.stack(values,axis=1)
    diag = summary(rows)
    if tape.shape[1]==69:
        diag.update(path_stats(values))
    return diag,values


def excited_tape(m,j):
    # Balance all eight initial settings of the other signs in each block.
    # Subsequent shocks are shared by both members of a pair, including sign j.
    count,T = PLAN['paired_histories'],PLAN['response_months']
    require(count%8==0,'Complete balanced blocks')
    tape = np.random.default_rng(PLAN['paired_seed']).integers(16,size=(count,T))
    plus,minus = (np.flatnonzero(m.eps[:,j]==s) for s in [1,-1])
    require(np.array_equal(np.delete(m.eps[plus],j,1),np.delete(m.eps[minus],j,1)),'Bad pairing')
    result = np.vstack((tape,tape))
    result[:,0] = np.r_[np.tile(plus,count//8),np.tile(minus,count//8)]
    return result


def response(v,name):
    plus,minus = np.split(v,2)
    out = []
    for t in range(plus.shape[1]):
        diff = (plus[:,t]-minus[:,t])/2
        # Stratified standard error with two or more future histories per initial sign set.
        strata = diff.reshape(-1,8,len(FIELDS))
        se = np.sqrt(np.var(strata,axis=0,ddof=1).mean(axis=0)/len(plus))
        for j,k in enumerate(FIELDS):
            a,b = plus[:,t,j].mean(),minus[:,t,j].mean()
            out.append(dict(shock=name,month=t,variable=k,plus=float(a),minus=float(b),
                            base=float((a+b)/2),response=float(diff[:,j].mean()),mc_se=float(se[j])))
    return out


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and v['case']==PLAN['chosen'] and
            set(v['weights'])=={str(n) for n in range(2,8)},'Version')
    require(set(v['impact'])=={'T2','T3','T4','T5','T6','T7','R7'},'Truncation ladder')
    sizes = dict.fromkeys(['anchor','other0','other1','other1.5'],PLAN['paths']*PLAN['months'])
    sizes.update(dict.fromkeys(['demand','material'],2*PLAN['paired_histories']*PLAN['response_months']))
    require(v['paths'].keys()==sizes.keys(),'Missing paths')
    for key,t in {**v['paths'],**v['impact']}.items():
        require(t['n']==sizes.get(key,16) and 0<=t['failed']<=t['n'] and
                max(t['maximum'].values())<=t['peak'] and t['settlement']<=t['peak'] and
                (t['failed']==0)==checked(t) and (t['first'] is None)==checked(t),'Gate accounting')
        if key in sizes and key not in ['demand','material']:
            require(len(t['corr'])==PLAN['paths'] and abs(t['pooled'])<=1,'Path correlation')
    require([t['t'] for t in v['direct']]==list(CHECK_MONTHS) and
            all(t['branches']==256 for t in v['direct']),'Explicit two-period audit')
    for tag in ['demand','material']:
        seq = [r for r in v['responses'] if r['shock']==tag]
        require([(r['month'],r['variable']) for r in seq]==
                [(i,k) for i in range(PLAN['response_months']) for k in FIELDS],'Response coverage')
        for row in seq:
            close(row['response'],row['plus']-row['base'],1e-13)
            close(row['base'],(row['plus']+row['minus'])/2,1e-13)
            require(row['mc_se']>=0,'MC variance')
        for i in range(PLAN['response_months']):
            def at(k,j=i):
                return next(r['response'] for r in seq if r['variable']==k and r['month']==j) if j>=0 else 0.
            r = PLAN['chosen']['second']
            close(at('due'),(1-r)*at('c',i-1)+r*at('c',i-2),1e-13)
            close(at('toll'),PLAN['chosen']['processing']*at('due'),1e-13)
            close(at('q'),at('own')+at('toll'),1e-13)
            close(at('open_book'),at('open_book',i-1)+at('c')-at('due'),1e-13)
    passed = all(checked(r) for r in [v['impact']['R7'],*v['paths'].values()]) and all(
        t['absolute']<=PLAN['raw'] for t in v['direct'])
    require(v['selected_pass']==passed,'Incorrect acceptance flag')
    return v


def run(folder,out):
    out = private_directory(out)
    hashes = fingerprints(FILES)
    weights,impact,paths = {},{},{}
    raw,ds,answers = [],[],[]
    for n in [2,3,4,5,6,7,7]:
        w = folder/f'order{n}.npz'
        m = jets.load(w)
        weights[str(n)] = digest(w)
        tag = 'R7' if 'T7' in impact else f'T{n}'
        f = rat.Frozen(m,tag=='R7')
        x = np.tile(m.base,(16,1))
        x[:,:4] += m.eps*np.array(m.p.shock_scales)
        sub = []
        step(m,f,x,tag,-1,np.arange(16),sub)
        impact[tag] = summary(sub)
        raw.extend(sub)
        print(tag,impact[tag]['peak'],flush=True)
    for key,seed,stocks in [('anchor',PLAN['seed'],[1]),('other',PLAN['sensitivity_seed'],PLAN['initial_stock'])]:
        tape = np.random.default_rng(seed).integers(16,size=(PLAN['paths'],PLAN['months']))
        for k in stocks:
            name = key+str(k) if key=='other' else key
            paths[name],_ = path(m,f,tape,k,name,raw,ds)
    for j,key in enumerate(['demand','material']):
        paths[key],v = path(m,f,excited_tape(m,j),1,key,raw,ds)
        answers.extend(response(v,key))
    passed = all(checked(t) for t in [impact['R7'],*paths.values()]) and all(t['absolute']<=PLAN['raw'] for t in ds)
    rec = validate(dict(sha256_lf=hashes,plan=PLAN,weights=weights,case=jets.CASE,
                        reexpansion=f.meta,impact=impact,paths=paths,direct=ds,
                        responses=answers,selected_pass=passed))
    return finish(out,rec,{'paths.csv':raw,'paired.csv':answers})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','out'):
        cli.add_argument('--'+k,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.folder or opt.out:
        require(opt.folder and opt.out,'Supply both paths')
        rec = run(opt.folder,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute before publishing')
        rec = validate(read(OUT))
    print(rec['selected_pass'],{k:v['peak'] for k,v in rec['paths'].items()})
