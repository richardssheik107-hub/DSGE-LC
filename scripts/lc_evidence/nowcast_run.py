"""Reproduce paired historical and separate synthetic information checks."""
import argparse
from pathlib import Path
from . import nowcast, nowcast_precision, nowcast_synthetic
from .record import HERE, VERIFY, finish, fingerprints, private_directory, read, require

RECEIPT = VERIFY/"lc_evidence_nowcast_20261217.json"
FILES=list(dict.fromkeys([HERE/"nowcast_run.py",*nowcast.FILES,*nowcast_precision.FILES,*nowcast_synthetic.FILES]))


def build(home):
    r,t=nowcast.build(home)
    a=dict(parent=nowcast.S["parent"],sha256_lf=fingerprints(FILES),historical=r,
           model_changed=False,estimated_structural_parameters=False)
    for key,(result,detail) in [
            ("precision",nowcast_precision.build(home,t)),("synthetic",nowcast_synthetic.build(home))]:
        a[key]=result
        require(not t.keys() & detail.keys(),"Conflicting tables")
        t.update(detail)
    a["row_counts"]={k:len(v) for k,v in t.items()}
    return a,t


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("--home","--out"):
        parser.add_argument(arg,type=Path,required=True)
    args=parser.parse_args()
    audit,tables=build(args.home)
    finish(private_directory(args.out),audit,tables)
    if RECEIPT.exists():
        require(read(args.out/"audit.json")==read(RECEIPT),"Changed receipt")
    print(len(tables),sum(audit["row_counts"].values()),audit["historical"]["robust_gain"])
