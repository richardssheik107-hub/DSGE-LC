"""Check public code, source registries and result commitments, optionally hashing a private run."""
import argparse,hashlib,json,re
from pathlib import Path
from run_observations import check_registry

ROOT=Path(__file__).resolve().parents[2]
VALID=ROOT/'docs/validation'
def load(label):
    return json.loads((VALID/f'lc_phase1_{label}_20261216.json').read_text(encoding='utf8'))
def validate(folder=None):
    registry=check_registry()
    info=load('measurement')
    summary=load('synthetic')
    if info['input_commit']!=summary['public_replay']['input_commit']:raise ValueError('Different model versions')
    for metadata in (info,summary):
        for rel,h in metadata['sha256_lf'].items():
            p=(ROOT/rel).resolve()
            if not p.is_relative_to(ROOT):raise ValueError(rel)
            if hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h:raise ValueError(rel)
    for name,count in [('计算结果',106),('经营成本核对',72)]:
        entries=info['local_output_sha256'][name]
        if len(entries)!=count:raise ValueError(name)
        for filename,digest in entries.items():
            if Path(filename).name!=filename or not re.fullmatch('[0-9a-f]{64}',digest):raise ValueError(filename)
        if folder:
            d=folder/name
            files=set(f.name for f in d.iterdir() if f.is_file())
            if files!=set(entries):raise ValueError(f'Output list differs in {name}')
            for f,h in entries.items():
                if hashlib.sha256((d/f).read_bytes()).hexdigest()!=h:raise ValueError(f)
    aug=info['supplement_2024_08']
    if (aug['origin_t'] is not None or aug['origin_mom_pct']!=-6 or
        aug['origin_yoy_pct']!=36 or not aug['compatible_with_both_later_tables']):
        raise ValueError('Incorrect treatment of a rate-only release')
    status=info['counts']
    if [status[k] for k in ['months','paired_utilization','full_input_months','input_changes','joint_changes','with_basis']]!=[35,33,32,28,27,17]:
        raise ValueError('Unexpected empirical coverage')
    if summary['public_replay']['nonlinear_gate_passed'] or info['fitted_to_market_data']:
        raise ValueError('Unverified estimate or nonlinear claim')
    return dict(registry=registry,commodity_brief_supplements=1,registered_output_hashes=178,
                private_outputs_checked=178 if folder else 0,private_replay_performed=False,
                claims='provenance and integrity checks only',nonlinear_gate_passed=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,help='Local directory with both 计算结果 and 经营成本核对.')
    print(json.dumps(validate(p.parse_args().folder),ensure_ascii=False,indent=2))
