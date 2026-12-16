"""Public finite-history experiment, using dates and synthetic local responses only."""
import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path
from functools import lru_cache

for thread in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[thread] = '1'
import numpy as np
import pandas as pd
from release_clock import load, calendar, month_end, ensure

HERE = Path(__file__).resolve().parent
DESIGN = HERE / 'release_signal_design.json'
CFG = json.loads(DESIGN.read_text(encoding='utf8'))
T, H, D = CFG['T'], CFG['T']-1, 7*CFG['T']
K = len(CFG['targets'])
RULES = CFG['cutoffs_numeric']
NAMES = ('P','M','R','Q','printed')
J = H*len(NAMES)


def printed_change(x, digits):
    # A first-order output log change is also its first-order proportional change.
    scale = np.power(10., 2+np.asarray(digits))
    return np.sign(x)*np.floor(np.abs(x)*scale+.5)/scale


def inputs(synthetic):
    """Reuse the separate public run_synthetic.py output, never read the private monthly panel."""
    synthetic = synthetic.resolve()
    os.environ['LC_OUTPUT'] = str(synthetic/'centers')
    os.environ['LC_COST_OUTPUT'] = str(synthetic/'diagnostics')
    from distinguish import waves
    from cost_store import take, read, result
    from verify_release import validate
    validate()
    audit = result('synthetic_audit')
    ensure(not audit['used_observed_prices'] and audit['used_only_public_calendar']
           and not audit['nonlinear_gate_passed'] and not audit['changed_defaults'], 'Reference audit')
    ensure(audit['nonlinear_threshold'] == CFG['nonlinear_threshold'], 'Threshold drift')
    points = take('局部扰动配置')
    centers = points.loc[(points.L==CFG['L']) & (points.term=='center')]
    ensure(len(centers)==1, 'Center')
    p = centers.iloc[0]
    ensure(p.rho_m==CFG['rho_m'] and p.sigma_m==CFG['sigma'] and p.linear<1e-9
           and p.res_h<1e-7 and p.states==p.strict_fail==140 and p.domain==0, 'Unexpected reference')
    irf = read('irf_mean')
    base = irf[irf.id==CFG['anchor']]
    ensure(len(base)==4*69 and base.sigma.eq(CFG['sigma']).all(), 'Impulse configuration')
    sig, targets, noise, _ = waves(irf, CFG['L'])
    ensure(list(targets)==CFG['targets'] and all(x.shape == (T,D) for x in targets.values()), 'Targets')
    bound = np.abs(sig['U']).sum(axis=1)
    mean = 100*p.ss_Q/p.ss_K_effective
    lo, hi = mean*(1-bound.max()), mean*(1+bound.max())
    ensure(np.floor(lo+.5)==np.floor(hi+.5)==32., 'Utilization would no longer be constant')
    continuous = {k:np.diff(sig[k]+CFG['levels_error_sd'][k]*noise[k], axis=0) for k in 'PQM'}
    ensure(CFG['cost_loading']==1 and CFG['price_feedback']==0, 'Unimplemented observation mapping')
    continuous['R'] = continuous['P']-continuous['M']
    y = np.stack([targets[k][1:] for k in CFG['targets']],axis=1).reshape(-1,D)
    # Placeholder rows never used in a population covariance: simulated Q replaces these below.
    x = np.vstack([continuous[k] for k in NAMES[:-1]]+[np.zeros((H,D))])
    for t in range(1,T):
        ensure(not x[t-1:J:H,7*(t+1):].any(), 'Anticipating observations')
        ensure(not y[K*(t-1):K*t,7*(t+1):].any(), 'Anticipating target')
    ref = take('成本冲击分离')
    old = ref.loc[(ref.L==CFG['L']) & (ref.plan=='PQM_10bp') & (ref['mode']=='filter')]
    ensure(len(old)==K, 'Missing earlier results')
    files = ['centers/irf_mean.csv','diagnostics/局部扰动配置.csv','diagnostics/成本冲击分离.csv',
             'diagnostics/synthetic_audit.json']
    return (np.vstack((x,y)), old.set_index('target').linear_r2.to_dict(),
            dict(upper_pct=hi, lower_pct=lo, integer_pct=32),
            {s:hashlib.sha256((synthetic/s).read_bytes()).hexdigest() for s in files})


def selectors(rows, t, cutoff, q_mode, m_mode):
    """Observe changes dated s<=t if the specified publication exists by the cutoff."""
    day = rows[t]['end']
    if cutoff=='next_end':
        limit = month_end((day + timedelta(days=1)).isoformat()[:7])
    else:
        limit = day + timedelta(days=int(cutoff))
    out = []
    for s in range(1,t+1):
        r = rows[s]
        def visible(name):
            return r[name] is not None and r[name] <= limit
        def include(channel):
            out.append(H*NAMES.index(channel)+s-1)
        if q_mode=='immediate':
            include('P')
            include('Q')
            if s<t and r['M']:
                include('M')
            continue
        if visible('P'):
            include('P')
        if m_mode!='none':
            if visible('M'):
                include('M')
            elif m_mode=='MR' and visible('relative_PM'):
                include('R')
        if q_mode=='printed':
            if visible('Q_late'):
                include('printed')
        elif q_mode!='none' and visible(q_mode):
            include('Q')
    return tuple(sorted(out))


def generate(seed, size, matrix, digits):
    # Four independent Rademacher innovations and three independent observation errors per date.
    rng = np.random.default_rng(seed)
    z = np.empty((size,matrix.shape[0]))
    for i in range(0,size,CFG['memory_batch']):
        n = min(CFG['memory_batch'],size-i)
        a = np.empty((n,T,7))
        a[:,:,:4] = 2*rng.integers(0,2,size=(n,T,4),dtype=np.int8)-1
        a[:,:,4:] = rng.standard_normal((n,T,3))
        v = z[i:i+n]
        v[:] = a.reshape(n,D)@matrix.T
        v[:,4*H:5*H] = printed_change(v[:,3*H:4*H], digits)
    return z


def gram(z):
    return z.T@z/len(z)


def normalized_solve(g, ids, t):
    # Normalize by RMS first. A simulated release that is always zero has zero weight.
    ix = np.array(ids,dtype=int)
    target = np.arange(J+K*(t-1), J+K*t)
    sy = np.sqrt(g.diagonal()[target])
    scale = np.sqrt(g.diagonal()[ix])
    valid = scale>0.
    ii = ix[valid]
    w = np.zeros((J,K))
    if not len(ii):
        return w, 0, 0., len(ix)
    scale = scale[valid]
    A = g[np.ix_(ii,ii)]/scale[:,None]/scale[None,:]
    b = g[np.ix_(ii,target)]/scale[:,None]/sy[None,:]
    # e_m(t) is independent of the entire history when no date-t observation has arrived.
    if not np.any(ii%H == t-1):
        b[:,0] = 0.
    vals, vec = np.linalg.eigh(A)
    keep = vals > RULES['standardized_eigen_ratio']*vals[-1]
    B = vec[:,keep]@((vec[:,keep].T@b)/vals[keep,None])
    resid = np.abs(A@B-b).max()
    ensure(resid < RULES['max_orthogonality'], 'Normal equations')
    w[ii] = B*sy[None,:]/scale[:,None]
    ensure(not np.any(w[np.arange(J)%H>=t]), 'Later reference month included')
    return w, int(keep.sum()), float(resid), int((~valid).sum())


def filters(schedules, dictionary, population, sample):
    """Cache identical row sets to share exact calculations across plans."""
    stats = []
    weights = {}
    @lru_cache(None)
    def solve(ids,t):
        rounded = any(i>=4*H for i in ids)
        g = sample if rounded else population
        return normalized_solve(g,ids,t)
    for key,sets in schedules.items():
        ws = []
        for t,ids in enumerate(sets,1):
            w, rank, gap, zeros = solve(ids,t)
            ws.append(w)
            row = dict(**dictionary[key], t=t, observations=len(ids), rank=rank, orthogonality=gap,
                       zero_columns=zeros, current_signals=sum(i%H==t-1 for i in ids))
            row.update({'n_'+name:sum(i//H==j for i in ids) for j,name in enumerate(NAMES)})
            stats.append(row)
        weights[key] = np.hstack(ws)
    solve.cache_clear()
    return weights, stats


def risk(g,w):
    """Ratio of total squared losses, with all 34 reference months kept."""
    y = g.diagonal()[J:]
    e = y + ((g[:J,:J]@w - 2*g[:J,J:])*w).sum(axis=0)
    return 1-e.reshape(H,K).sum(axis=0)/y.reshape(H,K).sum(axis=0)


def build_schedules(base):
    schedules = {}
    info = {}
    for hold in CFG['hold_days']:
        rows = calendar(base,hold)
        for cutoff in CFG['cutoffs']:
            for name,q,m in CFG['plans']:
                if hold and q not in ('Q_table','QU'):
                    continue
                if q=='immediate' and cutoff!=0:
                    continue
                key = hold,str(cutoff),name
                schedules[key] = [selectors(rows,t,cutoff,q,m) for t in range(1,T)]
                info[key] = dict(hold=hold,cutoff=str(cutoff),plan=name,rounded=(q=='printed'))
    return schedules,info


def monthly_errors(a):
    return np.square(a.reshape(len(a),H,K)).sum(axis=1)


def marks(key, row):
    return dict(row, target=key)


def evaluate_paths(z, g_eval, exact, decisions, info, trial, alt):
    y = z[:,J:]
    denominator = monthly_errors(y)
    avg = denominator.mean(axis=0)
    results = []
    influence = {}
    scores = {}
    for key, w in decisions.items():
        # All evaluation paths are independent of the simulated projection weights.
        estimated = risk(g_eval,w)
        prediction = z[:,:J]@w
        loss = monthly_errors(y-prediction)
        mc = 1-loss.mean(axis=0)/avg
        ensure(np.max(abs(estimated-mc))<1.e-9, 'Path versus matrix loss')
        if key[1]=='0' and key[2]!='legacy':
            ensure(np.max(abs(prediction[:,::K]))==0. and abs(mc[0])<1.e-12, 'End-of-month leakage')
        infl = ((1-mc)*denominator-loss)/avg
        influence[key] = infl
        se = infl.std(axis=0,ddof=1)/np.sqrt(len(z))
        theory = None if info[key]['rounded'] else risk(exact,w)
        scores[key] = mc
        if theory is not None:
            ensure(np.max(abs(mc-theory)/(se+1.e-12))<RULES['mc_se_checks'], 'MC versus continuous')
        for j,target in enumerate(CFG['targets']):
            results.append(dict(**marks(target,info[key]), eval_score=float(mc[j]),
                conditional_mc_se=float(se[j]),exact_continuous=None if theory is None else float(theory[j]),
                short_fit_score=float(trial[key][j]),alternate_fit_score=float(alt[key][j])))
    contrasts = []
    for day in CFG['cutoffs']:
        for a,b in CFG['pairs']:
            i,j = (0,str(day),a),(0,str(day),b)
            delta = scores[i]-scores[j]
            paired = (influence[i]-influence[j]).std(axis=0,ddof=1)/np.sqrt(len(z))
            for k,target in enumerate(CFG['targets']):
                contrasts.append(dict(cutoff=str(day),plan=a,reference=b,target=target,
                    score_difference=delta[k],conditional_paired_mc_se=paired[k],
                    short_fit_difference=trial[i][k]-trial[j][k],alternate_fit_difference=alt[i][k]-alt[j][k]))
    return pd.DataFrame(results),pd.DataFrame(contrasts)


def experiment(folder, synthetic):
    ensure(not folder.exists(), 'Choose a new local directory')
    index = load()
    matrix, previous, utilization, hashes = inputs(synthetic)
    rows = calendar(index)
    ensure([rows[0]['month'],rows[-1]['month']]==CFG['window'], 'Date mismatch')
    digits = [r['rate_decimals'] for r in rows[1:]]
    schedules, info = build_schedules(index)
    exact = matrix@matrix.T
    n0,n1 = CFG['training_draws']
    a,b = CFG['training_seeds']
    ensure(len({a,b,CFG['evaluation_seed']})==3, 'Independent seeds')
    z = generate(a,n1,matrix,digits)
    short = gram(z[:n0])
    full = gram(z)
    del z
    other = gram(generate(b,n1,matrix,digits))
    z = generate(CFG['evaluation_seed'], CFG['evaluation_draws'], matrix, digits)
    g_eval = gram(z)
    print('All design and holdout samples generated', flush=True)
    precision = []
    for j, row in enumerate(rows[1:]):
        raw = z[:,3*H+j]
        printed = z[:,4*H+j]
        precision.append(dict(month=row['month'], decimals=digits[j], release_after_month=bool(row['Q_late']),
             share_nonzero=float(np.mean(printed!=0)), exact_rms_pp=100*np.sqrt(np.mean(raw**2)),
             rounding_rms_pp=100*np.sqrt(np.mean((printed-raw)**2))))
    # Different sizes and seeds change only the projection of rounded observations.
    reduced = {k:v for k,v in schedules.items() if info[k]['rounded']}
    def sensitivity(g):
        test, _ = filters(reduced,info,exact,g)
        return {k:risk(g_eval,w) for k,w in test.items()}
    trial = sensitivity(short)
    alt = sensitivity(other)
    w, cells = filters(schedules, info, exact, full)
    for k, weights in w.items():
        if k not in reduced:
            trial[k] = alt[k] = risk(g_eval,weights)
    legacy = risk(exact,w[0,'0','legacy'])
    gap = max(abs(legacy[k]-previous[target]) for k, target in enumerate(CFG['targets']))
    ensure(gap < RULES['legacy_gap'], 'Legacy timing comparison did not match')
    for r in cells:
        r['month'] = rows[r['t']]['month']
    print('Projection and prior benchmark checked', gap, flush=True)
    scores, contrasts = evaluate_paths(z,g_eval,exact,w,info,trial,alt)
    plain = scores.query('not rounded and plan!="legacy"')
    order = {str(d):i for i,d in enumerate(CFG['cutoffs'])}
    for _, g in plain.groupby(['plan','hold','target']):
        v = g.sort_values('cutoff',key=lambda x:x.map(order)).exact_continuous
        ensure(v.diff().min()>-1.e-9, 'More continuous information reduced exact score')
    check = scores[scores.rounded]
    lr = scores[scores.plan=='legacy'].set_index('target').exact_continuous.to_dict()
    summary = dict(design_sha256_lf=hashlib.sha256(DESIGN.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        model=CFG['model'], model_inputs=hashes, T=T, target_dates=H, evaluation_paths=len(z),
        engine='L=3 local first-order responses and time-stamped observation masks',
        integer_utilization=utilization, legacy_scores=lr, max_legacy_gap=gap,
        n_schedules=len(w), n_scores=len(scores), n_contrasts=len(contrasts), n_month_rows=len(cells),
        max_normal_equation_gap=max(x['orthogonality'] for x in cells),
        max_zero_columns=max(x['zero_columns'] for x in cells),
        max_check_vs_exact=float(abs(plain.eval_score-plain.exact_continuous).max()),
        max_short_fit_change=float(abs(check.short_fit_score-check.eval_score).max()),
        max_alternate_fit_change=float(abs(check.alternate_fit_score-check.eval_score).max()),
        max_conditional_mc_se=float(scores.conditional_mc_se.max()),
        sse_denominator='Same 34 target dates and fixed initial state for all schedules',
        used_market_levels=False, estimated_industry_parameters=False, nonlinear_gate_passed=False)
    folder.mkdir(parents=True,exist_ok=False)
    for name, frame in [('scores',scores),('paired_comparisons',contrasts),('release_precision',pd.DataFrame(precision)),
                        ('information_by_month',pd.DataFrame(cells))]:
        frame.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.15g',lineterminator='\n')
    (folder/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                                     encoding='utf8',newline='\n')
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic',type=Path,required=True,help='Existing public run_synthetic.py output')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    experiment(args.out.resolve(), args.synthetic)
