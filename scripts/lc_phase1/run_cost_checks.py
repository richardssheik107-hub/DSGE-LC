"""Recompute offline in a new folder. Optional --base is a completed run_all.py output."""
from pathlib import Path
import argparse,sys,os,subprocess
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--base',type=Path,default=Path(os.environ.get('LC_PHASE1_HOME',HERE.parents[1]/'local/lc_phase1'))/'计算结果')
    p.add_argument('--repo',type=Path)
    a=p.parse_args()
    target=a.out.resolve()
    if target.exists() and any(target.iterdir()):raise ValueError('Choose an empty destination')
    for f in ('months_local.csv','irf_mean.csv','audit.json','source_check.json'):
        if not (a.base/f).is_file():raise FileNotFoundError(f)
    target.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,LC_OUTPUT=str(a.base.resolve()),LC_COST_OUTPUT=str(target),OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if a.repo:env['LC_REPO']=str(a.repo.resolve())
    for script in ('cost_store','official_inputs','company_checks','vintage_checks','probe_runs','probe_moments',
                   'precision_check','operating_check','daily_link','distinguish','source_bridge','measurement','quality'):
        print('RUN',script,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8',script+'.py'],cwd=HERE,env=env,check=True)
    print('COST REPLAY COMPLETE',target,flush=True)
if __name__=='__main__':main()
