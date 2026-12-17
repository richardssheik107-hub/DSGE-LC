"""Third research stage. Replay the authorized local evidence without editing the model."""
import argparse
from pathlib import Path

from . import buildout as core
from . import buildout_market as market, buildout_firms as firms, buildout_cross as cross
from . import buildout_extremes as extremes
from .record import HERE, VERIFY, finish, fingerprints, private_directory, read, require

RECEIPT = VERIFY/"lc_evidence_buildout_20261217.json"
FILES = list(dict.fromkeys([HERE/"buildout_run.py", HERE/"buildout.py", HERE/"buildout_extremes.py",
                            *core.FILES, *market.FILES, *firms.FILES, *cross.FILES]))


def build(home):
    a = dict(parent=core.CFG["parent"], sha256_lf=fingerprints(FILES), estimated=False,
             model_changed=False, last_month="2025-09")
    data = {}
    for key, fn in [("project",core.build), ("frontier",lambda h: extremes.build(core.inputs(h)[1])),
                    ("brine",firms.build), ("accounting",cross.build), ("market",market.build)]:
        a[key], local = fn(home)
        require(not data.keys() & local.keys(), "Overlapping table names")
        data.update(local)
    a["row_counts"]={k:len(v) for k,v in data.items()}
    return a,data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    a,t=build(args.home)
    finish(private_directory(args.out),a,t)
    if RECEIPT.exists():
        require(read(args.out/"audit.json")==read(RECEIPT),"Different version from the published receipt")
    print(len(t),sum(a["row_counts"].values()),a["project"]["max_residual"])


if __name__=="__main__":
    main()
