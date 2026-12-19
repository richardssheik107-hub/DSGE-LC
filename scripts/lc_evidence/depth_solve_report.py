"""Verify saved bridge decisions, acceptance by generation and old residual attribution."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import depth_solve_audit as audit, depth_solve_cross as cross, depth_solve_witness as proof
from .record import (VERIFY,check_hashes,close,digest,fingerprints,finish,private_directory,
                     read,require)

d=audit.d
PLAN=d.PLAN
OUT=VERIFY/'lc_evidence_depth_solve_20261220.json'
FILES=[*audit.FILES,*proof.FILES,Path(cross.__file__).resolve(),Path(__file__).resolve()]
T=PLAN['raw']
S=PLAN['settlement']
G=d.GOAL


def stages(core):
    v={r['ratio']:r for r in core}
    require(list(v)==PLAN['primary'],'Primary grid')
    result=['core']
    if any(v[q]['passed'] for q in [.075,.15]):
        result.append('stress')
    if (all(v[q]['target'] and v[q]['first']['passed'] and v[q]['second']['passed'] for q in [.15,.2])
            and v[.15]['E24']*v[.2]['E24']<0):
        result.append('interior')
    return result


def stage_files(folder,files,policy):
    row=read(folder/'index.json')
    check_hashes(row,files)
    names={x.name for x in folder.glob('*.json') if x.name!='index.json'}
    require(row['policy']==policy and set(row['files'])==names,'Index or policy')
    return row


def read_case(folder,key,meta):
    require(digest(folder/key)==meta['files'][key],'Case digest')
    return read(folder/key)


def generation(nodes,size):
    require(len(nodes)==size,'Number of states')
    for r in nodes:
        require(r['passed']==(r['peak']<=T and r['settlement']<=S and min(r['margin'].values())>0),
                'Recomputed acceptance')
        if 'residuals' in r:
            eq=r['residuals']
            require(len(eq)==431 and max(map(abs,eq.values()))==r['peak'] and
                    r['choice']['inventory']==0 and r['e35']==eq[d.s.rp.E35[1]],'Raw condition mismatch')
            close(eq['E24.inventory.dual_violation'],min(0,r['E24']),1e-14)
        else:
            require(r['passed'],'Failed record omitted')
    bad=Counter(r['reason'] for r in nodes if not r['passed'])
    top=max(nodes,key=lambda r:r['peak'])
    return dict(n=size,passed=not bad,failed=sum(bad.values()),reason=dict(bad),
                peak=top['peak'],worst=top['worst_other'] if top['nonstock']==top['peak'] else 'E24',
                peak_other=max(r['nonstock'] for r in nodes),
                settlement=max(r['settlement'] for r in nodes),slack=min(min(r['margin'].values()) for r in nodes),
                E24_min=min(r['E24'] for r in nodes),e35=max(abs(r['e35']) for r in nodes))


def row(sol,check,benchmark,p):
    h=check['current']
    first=list(check['first'].values())
    second=list(check['second'].values())
    require(set(check['first'])==set(map(str,range(d.N))) and
            set(check['second'])=={f'{i}_{j}' for i in range(d.N) for j in range(d.N)},'Innovation grid')
    scores=[x['size'] for x in sol['history']]
    require(all(x>y for x,y in zip(scores,scores[1:])) and sol['target']==check['target']
            and sol['target']==(scores[-1]<=G),'Newton record')
    u=h['choice']
    b=check['baseline']
    same=[r['same_state_B'] for r in first]
    def delta(key,v):
        return max(abs(x['choice'][key]-x['same_state_B'][v]) for x in first)
    initial=h['state']['inventory_prev']
    close(u['q']+.99*initial,u['flexible']+h['state']['commitment_prev'],T)
    if benchmark:
        for k,key in [('P','spot'),('Q','q'),('F','forward')]:
            close(benchmark[k],b[key],1e-14)
    return dict(stage=sol['stage'],draw=sol['draw'],ratio=sol['ratio'],target=sol['target'],
                passed=check['passed'],opening=initial,raw_start=scores[0],scaled=check['scaled'],
                newton_steps=len(scores)-1,updates=len(sol['jacobians']),rejected=len(sol['rejections']),
                derivative=max([x['directional'] for x in sol['jacobians']],default=0.),
                condition=max([max(x['schur_condition'],x['max_child_condition']) for x in sol['history'][1:]],default=0.),
                current=generation([h],1),first=generation(first,16),second=generation(second,256),
                decimal=max([x['decimal'] for x in [h,*first]]+[check['scalar']['decimal_gap']]),
                witness=proof.witness(check,p) if initial else None,
                old_pass=benchmark['passed'] if benchmark else None,
                old_first=benchmark['successors']['peak'] if benchmark else None,
                same_state_B_e35=max(abs(x['e35']) for x in same),
                same_state_B_bad=sum(x['peak']>T for x in same),
                max_dcI=max(abs(x['choice']['consumption'][1]-x['same_state_B']['cI']) for x in first),
                max_dP1=delta('spot','P'),max_dQ1=delta('q','Q'),
                P=u['spot'],F=u['forward'],Q=u['q'],J=u['investment'],C=u['commitment'],
                E24=h['E24'],E09=h['E09'],E25=h['E25'],
                dP_old=u['spot']-b['spot'],dF_old=u['forward']-b['forward'],dQ_old=u['q']-b['q'],
                dI_bonds_old=u['next_bonds'][1]-b['next_bonds'][1],
                dI_h_old=u['positions'][0]-b['positions'][0])


def report_stage(parent,stage,policy,benchmarks,p):
    a=parent/stage
    b=parent/(stage+'_audit')
    x=stage_files(a,d.FILES,policy)
    y=stage_files(b,audit.FILES,policy)
    require(x['stage']==y['stage']==stage and y['solves']==digest(a/'index.json') and
            set(x['files'])==set(y['files'])=={d.name(*k) for k in d.grid(stage)},'Archive')
    rows=[]
    for num,r in d.grid(stage):
        key=d.name(num,r)
        sol=read_case(a,key,x)
        check=read_case(b,key,y)
        require(check['draw']==sol['draw']==num and check['ratio']==sol['ratio']==r,'Case ID')
        require('error' not in sol and 'error' not in check,'Incomplete or undefined case, inspect archive')
        rows.append(row(sol,check,benchmarks.get((num,r)),p))
    return rows,[digest(a/'index.json'),digest(b/'index.json')]


def rms(y):
    return float(np.sqrt(np.mean(y*y)))


def old_error(folder,policy):
    meta=stage_files(folder,cross.SOURCES,policy)
    require(meta['coordinates']==cross.COORD and
            set(meta['files'])=={d.name(None,r) for r in PLAN['primary'][1:]},'Subset grid')
    lines=[]
    report=[]
    for ratio in PLAN['primary'][1:]:
        c=read_case(folder,d.name(None,ratio),meta)
        nodes=c['nodes']
        require([(z['branch'],z['mask']) for z in nodes]==[(i,j) for i in range(16) for j in range(32)],
                'Mixed inputs')
        vals=np.array([z['euler'] for z in nodes]).reshape(16,32)
        impacts=cross.shapley(vals)
        require(np.allclose(impacts,c['shapley'],atol=1e-15,rtol=0.),'Decomposition')
        for i in range(16):
            lines.append(dict(ratio=ratio,innovation=i,reference=vals[i,0],full=vals[i,-1],
                              difference=vals[i,-1]-vals[i,0],**dict(zip(cross.COORD,impacts[i]))))
        base=vals[:,0]
        full=vals[:,-1]
        coordinates={}
        for j,(key,ids) in enumerate(cross.COORD.items()):
            col=impacts[:,j]
            only=vals[:,1<<j]
            without=vals[:,31-(1<<j)]
            coordinates[key]=dict(rms=rms(col),minimum=float(min(col)),maximum=float(max(col)),
                mean=float(np.mean(col)),peak_only=d.peak(only),peak_without=d.peak(without),
                failed_only=int((abs(only)>T).sum()),failed_without=int((abs(without)>T).sum()),
                max_input_shift=d.peak(np.array(c['delta'])[:,ids]),
                beyond=sum(any(k in r['outside'] for k in ids) for r in nodes if r['mask']==31))
        report.append(dict(ratio=ratio,peak_base=d.peak(base),peak_full=d.peak(full),
                 lag_q_range=[meta['lower'][4],meta['upper'][4]],
                 lag_q_shift=c['delta'][0][4],
                 negative=int((full<0).sum()),change_rms=rms(full-base),groups=coordinates,
                 identity=d.peak(impacts.sum(axis=1)-full+base)))
    return report,lines


def totals(rows):
    prior=[x for x in rows if x['old_pass'] is not None]
    return dict(n=len(rows),target=sum(x['target'] for x in rows),
        passed=sum(x['passed'] for x in rows),
        passed_positive=sum(x['passed'] and x['ratio']>0 for x in rows),
        rejected_by_E24=sum(x['E24']<=0 for x in rows),
        maximum_scaled=max(x['scaled'] for x in rows),
        maximum_current_except_stock=max(x['current']['peak_other'] for x in rows),
        maximum_second=max(x['second']['peak'] for x in rows),
        maximum_first=max(x['first']['peak'] for x in rows),
        maximum_settlement=max(x['second']['settlement'] for x in rows),
        raw_peak_accepted=max(x[k]['peak'] for x in rows if x['passed'] for k in ['current','first','second']),
        first_failed=sum(x['first']['failed'] for x in rows),
        second_failed=sum(x['second']['failed'] for x in rows),
        earlier=len(prior),formerly_failed=sum(not x['old_pass'] for x in prior),
        now_passed=sum(x['passed'] and not x['old_pass'] for x in prior),
        now_failed=sum(x['old_pass'] and not x['passed'] for x in prior),
        max_derivative=max(x['derivative'] for x in rows),
        max_decimal=max(x['decimal'] for x in rows))


def validate(rec):
    check_hashes(rec,FILES)
    v=rec['summary']
    previous=d.old.validate(read(d.old.OUT))
    old={(z['draw'],z['ratio']):z for z in previous['grid']}
    rows=v['grid']
    require(v['policy']==previous['policy'] and v['counts']==totals(rows),'Policy and aggregates')
    expected=stages([r for r in rows if r['stage']=='core'])
    require(list(v['archives'])==expected and [(r['stage'],r['draw'],r['ratio']) for r in rows]
            ==[(stage,j,t) for stage in expected for j,t in d.grid(stage)],'Grid')
    for r in rows:
        b=old.get((r['draw'],r['ratio']))
        if b:
            require(r['old_pass']==b['passed'] and r['old_first']==b['successors']['peak'],'Prior result')
            for k in ['P','F','Q']:
                close(r[k]-r['d'+k+'_old'],b[k],1e-14)
        else:
            require(r['stage']=='interior' and r['old_pass'] is None,'No prior')
        for k,n in [('current',1),('first',16),('second',256)]:
            g=r[k]
            require(g['n']==n and g['failed']==sum(g['reason'].values()) and 0<=g['failed']<=n
                    and g['passed']==(not g['failed']) and
                    g['passed']==(g['peak']<=T and g['settlement']<=S and g['slack']>0),
                    'Raw acceptance')
        require(r['target']==(r['scaled']<=G) and
                r['passed']==(r['target'] and all(r[k]['passed'] for k in ('current','first','second')))
                and r['decimal']<2e-14 and r['derivative']<PLAN['direction_tolerance']
                and r['E24']==r['current']['E24_min'],'Joint acceptance')
        close(r['opening'],previous['anchor_Q']*r['ratio'],1e-14)
        if r['opening']:
            w=r['witness']
            close(w['quantity'],.99*r['opening']*proof.PLAN['retain_fraction_of_available'],1e-15)
            require(w['slack']>0 and max(w[k] for k in ['error_now','error_future','payoff'])<proof.PLAN['precision']
                    and w['improves']==(w['gain']>proof.PLAN['precision']),'Self-financing check')
            close(w['gain'],-w['locked']*w['quantity']-.025*w['quantity']**2,1e-15)
        else:
            require(r['witness'] is None,'Zero opening')
    require([x['ratio'] for x in v['attribution']]==PLAN['primary'][1:],'Crossed origins')
    for x in v['attribution']:
        require(x['identity']<=1e-14 and list(x['groups'])==list(cross.COORD),'Additivity')
        require(all(0<=g[k]<=16 for g in x['groups'].values()
                    for k in ('beyond','failed_only','failed_without')),'Coordinate diagnostics')
        close(x['peak_full'],old[None,x['ratio']]['successors']['peak'],PLAN['comparison'])
        q=old[None,x['ratio']]['Q']
        close(x['lag_q_shift'],q-old[None,0.]['Q'],1e-14)
        low,high=x['lag_q_range']
        require(x['groups']['production']['beyond']==16*int(q<low-1e-12 or q>high+1e-12),
                'Previous production support')
    return v


def run(base,root,folder,out):
    sig=fingerprints(FILES)
    prior=d.old.validate(read(d.old.OUT))
    policy=prior['policy']
    m,meta=d.s.rp.policy.load(base,root)
    require(meta['weights']==policy,'Inputs')
    bench={(r['draw'],r['ratio']):r for r in prior['grid']}
    core,first=report_stage(folder,'core',policy,bench,m.p)
    table=core.copy()
    archives={'core':first}
    for stage in stages(core)[1:]:
        v,sign=report_stage(folder,stage,policy,bench,m.p)
        table.extend(v)
        archives[stage]=sign
    attribution,lines=old_error(folder/'subsets',policy)
    facts=dict(policy=policy,archives=archives,subsets=digest(folder/'subsets/index.json'),
              counts=totals(table),grid=table,attribution=attribution)
    rec=dict(summary=facts,sha256_lf=sig)
    validate(rec)
    grid=[]
    generations=[]
    deviations=[]
    for r in table:
        groups=['current','first','second']
        grid.append({k:v for k,v in r.items() if k not in groups and k!='witness'})
        if r['witness']:
            deviations.append(dict(draw=r['draw'],ratio=r['ratio'],E24=r['E24'],**r['witness']))
        for g in groups:
            generations.append(dict(draw=r['draw'],ratio=r['ratio'],level=g,**r[g]))
    return finish(private_directory(out),rec,{'cases.csv':grid,
                  'generations.csv':generations,'attribution.csv':lines,'deviations.csv':deviations})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','folder','out'):
        cli.add_argument('--'+key,type=Path)
    args=cli.parse_args()
    require(bool(args.base)==bool(args.root)==bool(args.folder)==bool(args.out),'Supply all private directories or none')
    r=run(args.base,args.root,args.folder,args.out) if args.folder else read(OUT)
    print(validate(r)['counts'])
