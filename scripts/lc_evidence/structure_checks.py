"""Reconcile the design, operating data and parameter recovery experiments."""
import argparse
from pathlib import Path
from . import load_test, material_test, observability, site_cost, solo_recovery
from .record import check_hashes, digest, fingerprints, finish, private_directory, read, require

FILES = list(dict.fromkeys([Path(__file__).resolve(),*load_test.FILES,*material_test.FILES,
                            *site_cost.FILES,*observability.FILES]))


def solo(path):
    a = read(path/'audit.json')
    check_hashes(a,solo_recovery.FILES)
    require(a['plan']==solo_recovery.PLAN and a['scope_sha256_lf']==digest(solo_recovery.SPEC,True)
            and len(a['metrics'])==38 and all(digest(path/k)==v for k,v in a['local_sha256'].items())
            and set(a['local_sha256'])=={'solo_metrics.csv','solo_paths.csv'},'Unverified solo')
    return a


def run(base,folder):
    out = private_directory(folder/'实物与识别')
    previous = solo(folder/'单参数')
    hashes = fingerprints(FILES)
    ex = base/'第一阶段_产业依据与方程检验/研究复核/实证准备_20261216'
    results,tables = {},{}
    for name,func,args in [('site',site_cost.run,()),('material',material_test.run,(base,)),
                           ('load',load_test.run,(base,)),
                           ('observation',observability.run,(ex,previous['metrics']))]:
        summary,local = func(*args)
        print(name,{k:len(v) for k,v in local.items()},flush=True)
        require(not (local.keys() & tables.keys()),'Table collision')
        results[name] = summary
        tables.update(local)
    require(hashes==fingerprints(FILES),'Changed files')
    finish(out,dict(sha256_lf=hashes,solo=digest(folder/'单参数/audit.json'),**results),tables)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--folder',type=Path,required=True)
    a=cli.parse_args()
    run(a.base,a.folder)
