"""Replay in an empty directory. No files are downloaded and no private inputs are copied."""
from pathlib import Path
import argparse,sys,os,subprocess,time,platform
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--pairs',type=Path)
    a=p.parse_args()
    target=a.out.resolve()
    if target.exists() and any(target.iterdir()): raise ValueError('Choose an unused result directory to preserve prior evidence.')
    target.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,LC_OUTPUT=str(target),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for v,k in [(a.repo,'LC_REPO'),(a.data,'LC_ORIG'),(a.pairs,'LC_PAIRS')]:
        if v:env[k]=str(v.resolve())
    stages=[['inputs.py'],['measure.py'],['model_tests.py'],['curvature.py'],
        ['model_tests.py','--mean'],['field_checks.py'],['-c',"from curvature import run;run('mean')"],['audit_cases.py'],['finite.py'],['matched.py'],
        ['decisions.py'],['project_test.py'],['risk_mix.py'],['check_extra.py'],['validate.py']]
    for cmd in stages:
        print('RUN',' '.join(cmd),flush=True)
        subprocess.run([sys.executable,'-X','utf8','-B']+cmd,cwd=HERE,env=env,check=True)
    print('REPLAY COMPLETE',target,flush=True)
if __name__=='__main__':main()
