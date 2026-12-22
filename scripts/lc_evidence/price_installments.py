"""Replay the published accounting on a third installment without changing other source hashes."""
import argparse
import importlib.util
from pathlib import Path

from . import price_identity as pi, three_month_audit as ta


def separate():
    spec = importlib.util.spec_from_file_location(__package__+'._price_third',pi.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MODULE = dict(t=ta)
    mod.PLAN = dict(mod.PLAN,designs=dict(t=list(ta.PLAN['designs'])))
    mod.FOLDER = dict(t=['三期政策','三期冻结'])
    mod.FILES = list(dict.fromkeys([*pi.FILES,*ta.FILES,Path(__file__).resolve()]))
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--key',choices=ta.PLAN['designs'],required=True)
    separate().run(group='t',**vars(cli.parse_args()))
