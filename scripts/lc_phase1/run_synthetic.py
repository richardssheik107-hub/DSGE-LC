"""Public E09/E31 diagnostics. No source workbooks, monthly price levels, network or fitting.
Example: python scripts/lc_phase1/run_synthetic.py --out local/lc_probes
"""
from pathlib import Path
import os, argparse, json
def calendar(root):
    import pandas as pd
    registry=pd.read_csv(root/'references/lc_phase1_sources_20261216.csv')
    issues=set(registry.loc[registry.category=='国家统计局旬报','key'])
    dates=pd.period_range('2022-11','2025-09',freq='M').astype(str)
    keep=pd.Series([all(f'issue_{m}_{i}' in issues for i in [1,2,3]) for m in dates])
    return pd.DataFrame(dict(month=dates,complete=keep,complete_change=keep&keep.shift(fill_value=False)))
def run(folder):
    if not __debug__:raise RuntimeError('Do not disable assertion checks.')
    folder=folder.resolve()
    if folder.exists() and any(folder.iterdir()):raise ValueError('Run in an empty destination')
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
    os.environ['LC_OUTPUT']=str(folder/'centers')
    os.environ['LC_COST_OUTPUT']=str(folder/'diagnostics')
    import pandas as pd
    from dataclasses import replace
    from common import REPO,write,CFG
    from cost_store import result,take,emit,save
    from model_tests import cases,calc,setup
    import probe_runs,probe_moments,precision_check,distinguish
    from run_observations import check_registry
    check_registry()
    dates=calendar(REPO)
    emit(dates,'public_availability')
    out=[]
    ref=pd.read_csv(REPO/'results/cost_sensitivity_20261210/cost_irfs.csv')
    for c in cases():
        if c['id'] not in {'L3_base_75_C40_s1000','L12_base_75_C40_s1000'}:continue
        p=replace(setup(c),congestion=.10/(c['L']-1))
        diag,impulses,_,_=calc(c,p,ref)
        assert diag['linear_ok'] and diag['domain_ok']
        out.append(impulses)
    assert len(out)==2
    write(pd.concat(out,ignore_index=True),'irf_mean')
    probe_runs.main()
    probe_moments.main()
    precision_check.main(dates.month)
    distinguish.run(dates)
    diagnostics=result('目标矩复核')
    points=take('局部扰动原式复核')
    assert len(points)==diagnostics['n_state']==8120
    assert int((~points.passed).sum())==diagnostics['strict_fail']
    assert diagnostics['max_linear']<=1e-9 and diagnostics['max_portfolio']<=1e-7
    assert diagnostics['n_step_bad']==0 and diagnostics['domain_errors']==0
    assert result('分离核对')['max_gap']<1.e-12
    status=dict(input_commit=CFG['git'],scope='35-month synthetic local linear diagnostics; no estimation',
        used_observed_prices=False,used_only_public_calendar=True,n_complete_differences=int(dates.complete_change.sum()),
        linear=diagnostics,projection=result('分离核对'),nonlinear_threshold=1.e-8,
        nonlinear_gate_passed=bool(points.passed.all()),changed_defaults=False)
    save(status,'synthetic_audit')
    print(json.dumps(status,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
