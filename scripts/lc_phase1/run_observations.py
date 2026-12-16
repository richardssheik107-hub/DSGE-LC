"""Run without arguments for a portable registry check. Add --out DIR for an authorized offline replay."""
from pathlib import Path
import csv, hashlib, json, os, re, sys, argparse, subprocess
from urllib.parse import urlsplit
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def check_registry():
    path=ROOT/'references/lc_phase1_sources_20261216.csv'
    with path.open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=244 or len(set(r['key'] for r in rows))!=244:raise ValueError('Missing or duplicate source')
    for r in rows:
        u=urlsplit(r['url'])
        if u.scheme not in ('http','https') or u.username or not u.hostname or not re.fullmatch(r'[0-9a-f]{64}',r['sha256']):
            raise ValueError(r['key'])
    nbs=[r for r in rows if r['category']=='国家统计局旬报']
    all_keys={f'issue_{y:04d}-{m:02d}_{s}' for y in range(2022,2026) for m in range(1,13)
               if (2022,11)<=(y,m)<=(2025,9) for s in (1,2,3)}
    actual={r['key'] for r in nbs}
    if actual != all_keys-{'issue_2023-01_3','issue_2024-02_2','issue_2025-01_3'}:
        raise ValueError('Unexpected NBS issue coverage')
    if any(urlsplit(r['url']).hostname!='www.stats.gov.cn' for r in nbs):raise ValueError('Unexpected NBS host')
    if len([r for r in rows if r['category']=='月度发布'])!=34:raise ValueError('Dated vintages')
    # Only use public project quantities. Do not infer a historical quote convention.
    if 154598/20000!=7.7299 or abs(154598/164466-.94)>1e-6:raise ArithmeticError('Mass basis')
    return dict(registered=len(rows),nbs_issues=len(nbs),production_releases=34,empty_API_replies=2,
                registered_only=True,raw_files_verified=False,archive_required_for_replay=True)
def run(a):
    print(json.dumps(check_registry(),ensure_ascii=False))
    if a.out is None:return
    output=a.out.resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use an empty destination')
    home=Path(os.environ.get('LC_PHASE1_HOME',ROOT/'local/lc_phase1'))
    env=dict(os.environ,LC_OUTPUT=str(output/'计算结果'),LC_COST_OUTPUT=str(output/'经营成本核对'),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for key,v in [('LC_ARCHIVE',a.archive),('LC_ORIG',a.data),('LC_PAIRS',a.pairs)]:
        if v:env[key]=str(v.resolve())
    required=[Path(env.get('LC_ARCHIVE',home/'来源原件'))/'SMM月报索引.csv',
              Path(env.get('LC_ORIG',ROOT/'data/licensed')),Path(env.get('LC_PAIRS',home/'逐合约对照_仅限本地.csv')),
              ROOT/'data/public_downloads/local_only/usd_cny_cfets_pbc_daily.csv']
    if any(not f.exists() for f in required):raise FileNotFoundError('Local inputs required. Check --data, --pairs, --archive and public_downloads/local_only.')
    for script in ('inputs','measure','cost_store','official_inputs','company_checks','vintage_checks','operating_check','daily_link'):
        subprocess.run([sys.executable,'-B','-X','utf8',script+'.py'],cwd=HERE,check=True,env=env)
    print('Local observation replay complete')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('out','data','pairs','archive'):p.add_argument('--'+k,type=Path)
    run(p.parse_args())
