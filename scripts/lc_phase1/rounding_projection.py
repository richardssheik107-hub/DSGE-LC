"""Rounded-release cross moments in the dated, local linear E09 diagnostic.

This follow-up was designed AFTER observing two negative simulation scores. It
does not replace them or change their samples. It integrates the same quantizer
against four sign innovations and three normal measurement errors per month.
"""
from release_signal import (CFG, H, J, K, D, HERE, inputs, build_schedules,
                            filters, risk, generate, gram)
from release_clock import calendar, load, ensure
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import json

MODES = (14, 22)
SEEDS = (20261222, 20261223)
VALIDATION_N = 48000


def phi(v, sign):
    """Characteristic function at the rows of v, for independent standardized draws."""
    g = v[...,~sign]
    return np.prod(np.cos(v[...,sign]), axis=-1)*np.exp(-.5*np.sum(g*g,axis=-1))


def sin_moments(v, sign):
    """E[e sin(v'e)] = -gradient phi(v). Prefix products also handle zero cosines."""
    c = np.cos(v[:,sign])
    g = np.exp(-.5*np.sum(v[:,~sign]**2,axis=1))
    out = np.zeros_like(v)
    prod = np.sin(v[:,sign])
    prod[:,1:] *= np.cumprod(c[:,:-1],axis=1)
    prod[:,:-1] *= np.cumprod(c[:,1:][:,::-1],axis=1)[:,::-1]
    out[:,sign] = prod*g[:,None]
    out[:,~sign] = v[:,~sign]*(g*np.prod(c,axis=1))[:,None]
    return out


def rounding_terms(q, steps, sign, modes):
    """Return E[delta(e)e'], E[delta delta'] for delta=round_h(qe)-qe.

    Delta(x) = h/pi sum_k (-1)^k sin(2 pi k x/h)/k.
    Its square has a separate cosine series h^2/12 + h^2/pi^2 sum_k
    (-1)^k cos(2 pi k x/h)/k^2. Do not truncate the diagonal double sum.
    """
    q = np.asarray(q,dtype=float)
    steps = np.asarray(steps,dtype=float)
    ensure(np.all(steps>0) and q.shape==(len(steps),len(sign)), 'Quantizer dimensions')
    # Nonzero continuous error rules out any probability mass at a rounding tie.
    k = np.arange(1,modes+1,dtype=float)
    v = q[:,None,:]*(2*np.pi*k[None,:,None]/steps[:,None,None])
    c = (steps[:,None]/np.pi)*((-1.)**k/k)[None,:]
    first = np.empty_like(q)
    second = np.zeros((len(steps),len(steps)))
    for i, step in enumerate(steps):
        first[i] = c[i]@sin_moments(v[i],sign)
        second[i,i] = step**2*(1/12 + np.dot((-1.)**k/k**2,phi(v[i],sign))/np.pi**2)
        for j in range(i):
            a,b = v[i,:,None,:],v[j,None,:,:]
            cross = .5*(phi(a-b,sign)-phi(a+b,sign))
            second[i,j] = second[j,i] = c[i]@cross@c[j]
    return first, second


def tail_bound(q, steps, sign, max_loading, modes):
    """Upper bound for a missing raw covariance term, before floating-point error.

    The measurement covariance of any two different monthly changes is positive
    definite. Their independent Gaussian part damps every sine cross product by
    exp[-a(k^2+l^2)] even for adjacent months. For a single derivative use
    u exp(-u^2/4) <= 1 to absorb its extra u into the remaining Gaussian factor.
    """
    g = q[:,~sign]@q[:,~sign].T
    minimum = min(np.linalg.eigvalsh(g[np.ix_([i,j],[i,j])])[0]
                  for i in range(len(q)) for j in range(i))
    ensure(minimum>0., 'Degenerate joint measurement error')
    h = max(steps)
    a = .5*(2*np.pi/h)**2*min(minimum,.5*g.diagonal().min())
    first = modes+1
    tail = np.exp(-a*first**2)/first/(-np.expm1(-a*(2*first+1)))
    whole = np.exp(-a)/(-np.expm1(-3*a))
    derivative = max_loading*(np.sqrt(sign.sum())+1)*h/np.pi*tail
    cross = 2*(h/np.pi)**2*tail*whole
    diagonal = (h/np.pi)**2*tail/first
    return float(2*derivative + max(cross,diagonal))


def integrated(matrix,digits,modes):
    kq, kr = slice(3*H,4*H), slice(4*H,5*H)
    sign = np.arange(D)%7<4
    q = matrix[kq]
    steps = 10.**(-2-np.asarray(digits,dtype=float))
    tail = tail_bound(q,steps,sign,np.max(np.linalg.norm(matrix,axis=1)),modes)
    ensure(tail<1.e-18,'Fourier tail')
    mixed, squared = rounding_terms(q,steps,sign,modes)
    g = matrix@matrix.T
    g[kr,:] = (q+mixed)@matrix.T
    g[:,kr] = g[kr,:].T
    adjust = mixed@q.T
    g[kr,kr] = q@q.T + adjust + adjust.T + squared
    ensure(np.all(g.diagonal()>0.), 'Unexpected zero variance')
    scale = np.sqrt(g.diagonal())
    norm = g/scale[:,None]/scale[None,:]
    # R=P-M creates exact linear dependencies, so the full covariance need not be invertible.
    minimum = np.linalg.eigvalsh(norm).min()
    ensure(minimum > -1.e-9 and np.max(np.abs(norm-norm.T))<1.e-10, 'Invalid covariance')
    return g, tail, minimum


def check_direct(g, matrix, digits):
    # Independent marginal calculation. For the earliest observation of each
    # precision, integrate over a sign mixture using deterministic quadrature
    # on the density's Fourier transform, not the quantizer's Fourier series.
    from scipy.integrate import quad
    from scipy.special import ndtr
    result = []
    sign = np.arange(D)%7<4
    for d in sorted(set(digits)):
        i = digits.index(d)
        q = matrix[3*H+i]
        sd = np.linalg.norm(q[~sign])
        # First-order sign contribution as a vector of scaled independent signs.
        a = q[sign]/sd
        b = 10.**(-2-d)/sd
        last = int(np.ceil((np.abs(a).sum()+10)/b))
        def phi_scalar(t):
            return np.prod(np.cos(t*a))*np.exp(-.5*t*t)
        # For Y=quantized X, E[Y^2] is a sum of tail probabilities.
        def two_sided(x):
            def f(t):
                return phi_scalar(t)*(np.sin(t*x)/t if t else x)
            integral = quad(f,0,12,epsabs=2.e-13,epsrel=2.e-13,limit=250)[0]
            return 1-2*integral/np.pi
        # At small steps use one sine polynomial by summing the inside of the integral.
        ns = np.arange(1,last+1,dtype=float)
        w = 2*ns-1
        threshold = (ns-.5)*b
        if last<80:
            probability = np.array([two_sided(x) for x in threshold])
            moment = np.dot(w,probability)*(sd*b)**2
        else:
            def f(t):
                return phi_scalar(t)*(np.dot(w,np.sin(t*threshold))/t if t else np.dot(w,threshold))
            integral = quad(f,0,12,epsabs=1.e-8,epsrel=1.e-12,limit=500)[0]
            moment = (w.sum()-2*integral/np.pi)*(sd*b)**2
        reference = g[4*H+i,4*H+i]
        gap = abs(moment-reference)
        ensure(gap < 1.e-13 and ndtr(-10)<1.e-22,'Threshold moment check')
        result.append(dict(decimals=int(d),t=i+1,second_moment=reference,by_tail_probability=moment,absolute_gap=gap))
    return result


def validation(g, weights, eval_z):
    y = eval_z[:,J:]
    den = np.sum(y.reshape(len(y),H,K)**2,axis=1)
    ref = den.mean(axis=0)
    out = {}
    for key,w in weights.items():
        estimate = eval_z[:,:J]@w
        err = np.sum((y-estimate).reshape(len(y),H,K)**2,axis=1)
        value = 1-err.mean(axis=0)/ref
        se = (err-(1-value)*den).std(axis=0,ddof=1)/np.sqrt(len(y))/ref
        distance = np.abs(value-risk(g,w))/(se+1e-12)
        ensure(distance.max()<CFG['cutoffs_numeric']['mc_se_checks'], 'Independent simulation mismatch')
        out[key] = (value,se,distance)
    return out


def install_weights(matrix, index, digits):
    schedules, info = build_schedules(index)
    plain = matrix@matrix.T
    low, bound0, _ = integrated(matrix,digits,MODES[0])
    g, bound, minimum = integrated(matrix,digits,MODES[1])
    gap = np.max(np.abs(g-low))
    ensure(gap < 1.e-16, 'Unstable rounded moments')
    weights, cells = filters(schedules,info,plain,g)
    w0,_ = filters(schedules,info,plain,low)
    drift = max(np.max(abs(risk(low,w0[k])-risk(g,weights[k]))) for k in weights)
    ensure(drift<1.e-9, 'Mode sensitivity')
    ensure(max(c['zero_columns'] for c in cells)==0, 'Inoperative population observation')
    checked = check_direct(g,matrix,digits)
    # Evaluate the already committed finite-simulation weights under the integrated moments.
    n = CFG['training_draws'][-1]
    old = gram(generate(CFG['training_seeds'][0],n,matrix,digits))
    earlier,_ = filters(schedules,info,plain,old)
    audit = dict(modes=MODES, covariance_tail_bounds=[bound0,bound], max_raw_mode_gap=gap,
                 max_score_mode_gap=drift, minimum_standardized_eigenvalue=minimum,
                 marginal_crosscheck=checked, max_normal_equation_gap=max(c['orthogonality'] for c in cells))
    return g,weights,earlier,info,audit


def run(folder, synthetic):
    ensure(not folder.exists(), 'Use a fresh output directory')
    matrix, reference, _, hashes = inputs(synthetic)
    index = load()
    digits = [r['rate_decimals'] for r in calendar(index)[1:]]
    g, weights, earlier, info, audit = install_weights(matrix, index, digits)
    historical = HERE.parents[1]/'docs/validation/lc_phase1_signal_scores_20261216.csv'
    first = pd.read_csv(historical, dtype={'cutoff':str}).set_index(['hold','cutoff','plan','target'])
    print('Second moments checked under two truncations', audit['max_score_mode_gap'],flush=True)
    targets = CFG['targets']
    score = {k:risk(g,w) for k,w in weights.items()}
    for i,name in enumerate(targets):
        ensure(abs(reference[name]-score[0,'0','legacy'][i])<1.e-9, 'Earlier reference')
    sim = []
    for seed in SEEDS:
        ensure(seed not in CFG['training_seeds']+[CFG['evaluation_seed']], 'Overlapping seeds')
        sim.append(validation(g,weights,generate(seed,VALIDATION_N,matrix,digits)))
        print('Independent check complete',seed,flush=True)
    records = []
    for key, w in weights.items():
        old = risk(g,earlier[key])
        # Orthogonal projection: excess error equals the squared distance between the two predictors.
        d = earlier[key]-w
        diff = ((g[:J,:J]@d)*d).sum(axis=0).reshape(H,K).sum(axis=0)
        relative = diff / g.diagonal()[J:].reshape(H,K).sum(axis=0)
        ensure(np.max(abs(score[key]-old-relative))<1.e-10,'Excess-risk identity')
        ensure(score[key].min()>=-1.e-12 and score[key].max()<=1.+1.e-12, 'Invalid score')
        for j, target in enumerate(targets):
            rec = dict(**info[key], target=target, integrated_score=score[key][j],
                       original_mc=first.at[(*key,target),'eval_score'],
                       original_weights_expected_score=old[j], excess_error=relative[j])
            for it, values in enumerate(sim,1):
                u, s, z = values[key]
                rec.update({f'score_{it}':u[j],f'mc_se_{it}':s[j],f'abs_z_{it}':z[j]})
            records.append(rec)
    # Monotonicity applies when the information sets are nested, not to arbitrary substitutions.
    for hold,day,plan in score:
        if plan=='legacy':
            continue
        times = [score[hold,str(k),plan] for k in CFG['cutoffs']]
        ensure(np.diff(times,axis=0).min()>=-1.e-10, 'Lost information with later date')
        if day=='0':
            ensure(abs(score[hold,day,plan][0]) < 1.e-11,'Contemporaneous innovation leak')
        if hold:
            ensure((score[0,day,plan]-score[hold,day,plan]).min()>=-1.e-10, 'Timing reversal')
    pairs = []
    for t in CFG['cutoffs']:
        for added, base in CFG['pairs']:
            diff = score[0,str(t),added]-score[0,str(t),base]
            if (added,base)!=('PQM_round','PQM'):
                ensure(diff.min()>=-1.e-10, 'Non-nested information')
            pairs.extend(dict(cutoff=str(t),plan=added,reference=base,target=target,
                              score_change=diff[i]) for i,target in enumerate(targets))
    table = pd.DataFrame(records)
    neg = table.loc[table.original_mc<0]
    ensure(len(neg)==2, 'Keep both original negatives')
    audit.update(dict(prior_study_commit='284534266c31c7ea7f9f7c08ccd50a18d9aed283',
        designed_after_negative_results=True, seeds=SEEDS, validation_paths_each=VALIDATION_N,
        signed_shocks_per_month=4, measurement_errors_per_month=3,
        reference_hashes=hashes, comparisons=len(pairs), tested_scores=len(records),
        mc_checks=len(records)*len(SEEDS), max_mc_z=float(table[['abs_z_1','abs_z_2']].to_numpy().max()),
        earlier_negative_cells=neg[['cutoff','plan','target','original_mc','integrated_score',
                                   'original_weights_expected_score','excess_error']].to_dict('records'),
        score_type='Linear projection over 34 dated changes in the local synthetic model',
        structural_parameters_estimated=False, changed_equations=False, nonlinear_gate_passed=False))
    folder.mkdir(parents=True,exist_ok=False)
    for name,x in [('integrated_scores',table),('integrated_pairs',pd.DataFrame(pairs))]:
        x.to_csv(folder/(name+'.csv'),encoding='utf-8-sig',lineterminator='\n',index=False,float_format='%.15g')
    (folder/'integrated_audit.json').write_text(json.dumps(audit,ensure_ascii=False,allow_nan=False,
                                          indent=2)+'\n', encoding='utf8', newline='\n')
    print(json.dumps(audit,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--synthetic',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    run(args.out.resolve(), args.synthetic)
