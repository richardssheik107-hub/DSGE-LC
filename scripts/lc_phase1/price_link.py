"""Price-link sensitivity of the COST OBSERVATION. Keep the dated local DSGE solution fixed."""
from release_signal import (CFG, H, J, K, T, D, HERE, inputs, build_schedules,
                            filters, risk, generate)
from rounding_projection import integrated, rounding_terms
from release_clock import load, calendar, ensure, read_csv, ROOT
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import pandas as pd

DESIGN = json.loads((HERE/'price_link_design.json').read_text(encoding='utf8'))
CHECK = DESIGN['tests']


def sources():
    data = {r['key']:r for r in read_csv(ROOT/'references/lc_phase1_sources_20261216.csv')}
    return {v['key']:{key:data[v['key']][key] for key in ['name','url','sha256']} for v in DESIGN['sources']}


def error_change(channel):
    out = np.zeros((T,D))
    out[:,channel::7] = np.eye(T)
    return np.diff(out,axis=0)


def linked_matrix(matrix, form, reference, lag, sd, gamma):
    """Modify only M and the observable relative price. The underlying targets never change."""
    ensure(form in DESIGN['forms'] and reference in DESIGN['reference_prices'], 'Unknown mapping')
    ensure(lag in (0,1) and 0 <= gamma <= 1 and sd > 0, 'Unknown sensitivity')
    eps_m = error_change(6)
    state = matrix[H:2*H]-CFG['levels_error_sd']['M']*eps_m
    p = matrix[:H].copy()
    if reference=='separate_quote':
        p -= CFG['levels_error_sd']['P']*error_change(4)
    if lag:
        p = np.vstack((np.zeros_like(p[0]),p[:-1]))
    loading = 1.-gamma if form=='substitution' else 1.
    m = loading*state+gamma*p+sd*eps_m
    if lag:
        # Unobservable first change. Both M and R are excluded in this case.
        m[0] = 0.
    z = matrix.copy()
    z[H:2*H] = m
    z[2*H:3*H] = z[:H]-m
    if lag:
        z[2*H] = 0.
    ensure(np.array_equal(z[3*H:],matrix[3*H:]), 'Changed outputs or production')
    return z


def schedules_for(lag, index):
    schedules, info = build_schedules(index)
    planned = {(0,t,p) for p,t in DESIGN['schedules']}
    planned.update((0,t,DESIGN['reference_plan']) for _,t in DESIGN['schedules'])
    out = {}
    for key in sorted(planned):
        out[key] = [tuple(j for j in ids if not (lag and j in (H,2*H))) for ids in schedules[key]]
    return out,info


def update_covariance(z, g0, q_mixed):
    """Reuse the exact Q quantization moments; no Q response depends on the observation loading."""
    sl = slice(4*H,5*H)
    g = z@z.T
    g[sl,:] = q_mixed@z.T
    g[:,sl] = g[sl,:].T
    g[sl,sl] = g0[sl,sl]
    return g


def zero_crossing(grid, gain):
    # Frozen predictor is affine in g. Its mean square error is convex.
    grid = np.asarray(grid)
    gain = np.asarray(gain)
    b = np.polynomial.polynomial.polyfit(grid,gain,2)
    gap = np.max(np.abs(np.polynomial.polynomial.polyval(grid,b)-gain))
    ensure(gap < CHECK['curvature_abs'] and b[2] < CHECK['curvature_abs'], 'Not a concave gain')
    if b[0] <= CHECK['identity_abs']:
        return b, gap, None, 'no_positive_start'
    if gain[-1] > CHECK['identity_abs']:
        return b, gap, None, 'positive_through_one'
    if abs(gain[-1]) <= CHECK['identity_abs']:
        return b, gap, 1., 'zero_at_one'
    from scipy.optimize import brentq
    root = brentq(lambda x: np.polynomial.polynomial.polyval(x,b),0.,1.,xtol=1.e-13)
    return b, gap, root, 'crosses'


def verify_mc(samples, w, expected):
    y = samples[:,J:]
    den = np.sum(y.reshape(len(y),H,K)**2,axis=1)
    loss = np.sum((y-samples[:,:J]@w).reshape(len(y),H,K)**2,axis=1)
    score = 1-loss.mean(axis=0)/den.mean(axis=0)
    se = (loss-(1-score)*den).std(axis=0,ddof=1)/np.sqrt(len(y))/den.mean(axis=0)
    distance = abs(score-expected)/(se+1.e-12)
    ensure(distance.max() < CHECK['mc_abs_z'], 'Prediction loss discrepancy')
    return score,se,distance


def run(folder, synthetic):
    ensure(not folder.exists(), 'Use a new output directory')
    ensure(CFG['targets']==DESIGN['targets'] and H==DESIGN['monthly_changes'], 'Review targets')
    matrix, _, _, hashes = inputs(synthetic)
    state = matrix[J:].reshape(H,K,D)[:,CFG['targets'].index('z_m')]
    expected = np.diff(state,axis=0)
    ensure(np.max(abs(expected-(matrix[H+1:2*H]-error_change(6)[1:]*CFG['levels_error_sd']['M']))) < 1.e-13,
           'Observation is not the expected differenced state')
    index = load()
    digits = np.array([r['rate_decimals'] for r in calendar(index)[1:]],dtype=float)
    g0, bound, _ = integrated(matrix,digits,CHECK['covariance_modes'])
    q = matrix[3*H:4*H]
    mixed,_ = rounding_terms(q,10.**(-2-digits),np.arange(D)%7<4,CHECK['covariance_modes'])
    q_mixed = q + mixed
    ensure(np.max(abs(update_covariance(matrix,g0,q_mixed)-g0))<1e-16,'Reference moments')
    records = []
    verification = []
    worst = 0.
    n_fit = 0
    reference = pd.read_csv(ROOT/'docs/validation/lc_phase1_integrated_scores_20261216.csv',
                            dtype={'cutoff':str}).set_index(['hold','cutoff','plan','target'])
    for lag in DESIGN['lags']:
        plans, info = schedules_for(lag,index)
        initial = linked_matrix(matrix,'additive','same_quote',lag,DESIGN['reference_error_sd'],0.)
        start = update_covariance(initial,g0,q_mixed)
        fixed, _ = filters(plans,info,start,start)
        anchor = {k:risk(start,w) for k,w in fixed.items()}
        if lag==0:
            for key, value in anchor.items():
                old = [reference.at[(*key,t),'integrated_score'] for t in CFG['targets']]
                ensure(max(abs(old-value)) < CHECK['identity_abs'], 'Dated baseline changed')
        # The no-input comparator has no M or R columns and remains identical across the grid.
        for key, w in fixed.items():
            if key[2]==DESIGN['reference_plan']:
                ensure(not w[H:3*H].any(),'Comparator uses the cost proxy')
        changed_plans = {k:v for k,v in plans.items() if k[2]!=DESIGN['reference_plan']}
        for form, ref, sd, gamma in product(DESIGN['forms'],DESIGN['reference_prices'],
                                             DESIGN['measurement_error_sd'], DESIGN['grid']):
            z = linked_matrix(matrix,form,ref,lag,sd,gamma)
            g = update_covariance(z,g0,q_mixed)
            informed, details = filters(changed_plans,info,g,g)
            n_fit += 1
            worst = max(worst, max(u['orthogonality'] for u in details))
            for key,w in informed.items():
                _,cutoff,name = key
                label = dict(form=form,price=ref,lag=lag,sd=sd,gamma=gamma,plan=name,cutoff=cutoff)
                no_m = anchor[0,cutoff,DESIGN['reference_plan']]
                right = risk(g,w)
                wrong = risk(g,fixed[key])
                ensure(min(right-no_m)>-CHECK['identity_abs'], 'Input information decreased optimal score')
                d = w - fixed[key]
                extra = np.sum((g[:J,:J]@d)*d,axis=0).reshape(H,K).sum(axis=0)
                loss = extra / g.diagonal()[J:].reshape(H,K).sum(axis=0)
                ensure(max(abs(right-wrong-loss))<CHECK['identity_abs'], 'Excess loss identity')
                if ref=='same_quote' and name=='PQM_round':
                    if form=='additive' and sd==DESIGN['reference_error_sd']:
                        ensure(max(abs(right-anchor[key]))<CHECK['identity_abs'],'Shared price not removed')
                    if form=='substitution' and gamma==1:
                        ensure(max(abs(right-no_m))<CHECK['identity_abs'],'Pure repeat added information')
                for j,target in enumerate(CFG['targets']):
                    records.append(dict(**label,target=target, without_M=no_m[j], informed=right[j],
                        fixed=wrong[j], informed_gain=right[j]-no_m[j], fixed_gain=wrong[j]-no_m[j],
                        excess_error=loss[j]))
                if (gamma in CHECK['validation_g'] and sd==CHECK['validation_sd']
                        and [name,cutoff]==CHECK['validation_schedule']):
                    draws = generate(CHECK['mc_seed'],CHECK['mc_n'],z,digits)
                    for rule, policy, score in [('informed',w,right),('fixed',fixed[key],wrong)]:
                        empirical,err,stat = verify_mc(draws,policy,score)
                        for j,target in enumerate(CFG['targets']):
                            verification.append(dict(**label,target=target,rule=rule,theory=score[j],
                                evaluation=empirical[j],mc_path_se=err[j],abs_z=stat[j]))
                    del draws
        print('Observation lag evaluated',lag,flush=True)
    df = pd.DataFrame(records)
    mc = pd.DataFrame(verification)
    names = ['form','price','lag','sd','plan','cutoff','target']
    roots = []
    for key, group in df.groupby(names):
        a = group.sort_values('gamma')
        ensure(a.gamma.tolist()==DESIGN['grid'],'Missing scenarios')
        b,gap,point,flag = zero_crossing(a.gamma,a.fixed_gain)
        roots.append(dict(**dict(zip(names,key,strict=True)),constant=b[0],linear=b[1],quadratic=b[2],
                          interpolation_error=gap,zero_at=point,status=flag))
    roots = pd.DataFrame(roots)
    ensure(len(verification)==192 and len(df)==1920 and len(roots)==384, 'Incomplete scenario grid')
    directory = folder.resolve()
    directory.mkdir(parents=True,exist_ok=False)
    for file, frame in [('link_scores',df),('link_break_even',roots),('link_mc',mc)]:
        frame.to_csv(directory/(file+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.15g')
    audit = dict(sources=sources(),input_hashes=hashes,integral_error_bound_before_roundoff=bound,
       mappings=n_fit,score_rows=len(df),grid_comparisons=len(roots),mc_checks=len(verification),
       seed=CHECK['mc_seed'],mc_paths=CHECK['mc_n'],simulation_max_z=float(mc.abs_z.max()),
       max_quadratic_gap=float(roots.interpolation_error.max()),max_normal_equation_gap=worst,
       uncertainty='Measurement mappings only. No estimated price weight, no actual exposure assignment.',
       assumed_known_coefficient='informed',baseline_rules_unchanged='fixed',
       inputs_from_empirical_series=False,parameter_updates=0,nonlinear_gate_passed=False)
    (directory/'link_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+'\n',
                                             encoding='utf8',newline='\n')
    print(json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.out.resolve(),args.synthetic)
