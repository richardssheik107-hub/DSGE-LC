"""Project local market-fit audits onto portable metrics before staging.

The original receipts and solution files stay in the study folder. This is a
one-way publication step: it never fabricates observations or fills omissions.
"""
import argparse
from copy import deepcopy
from pathlib import Path

from .record import ROOT,VERIFY,read,digest,require,private_directory,write_json

NAMES = ('roll','roll_failure','credit','dated_opening','inherited_plan')


def path(name):
    return VERIFY/f'lc_evidence_live_{name}_20261225.json'


def keep_relative(stats):
    return {k:stats[k] for k in ('relative','joint')}


def public(name,source):
    result = deepcopy(source)
    if name=='roll':
        for c in result['cases']:
            for s in c['scenarios']:
                if 0<s.get('months',0)<3:
                    s['matched'] = keep_relative(s['matched'])
    elif name=='dated_opening':
        # The two masks differ by just one date. Suppress nested raw moments.
        for c in result['runs']:
            for s in c['scores']:
                for key in ('cover','root','turnover','rmse'):
                    s.pop(key,None)
    elif name=='inherited_plan':
        for c in result['cases']:
            for s in c['panels'].values():
                for k in ('baseline','revision'):
                    s[k] = keep_relative(s[k])
    return result


def project(source,dest):
    source = source.resolve()
    require(not source.is_relative_to(ROOT),'Use a local study archive')
    private_directory(dest)
    parent = path('roll')
    key = parent.relative_to(ROOT).as_posix()
    for name in NAMES:
        f = source/path(name).name
        result = public(name,read(f))
        if name in ('roll_failure','credit'):
            # Only the public #411 parent link changes. Retain every
            # code fingerprint and verify that the archived inputs agree.
            links = result['original' if name=='credit' else 'sha256_lf']
            require(links[key]==digest(source/parent.name,True),'Private parent mismatch')
            links[key] = digest(dest/parent.name,True)
        write_json(dest/f.name,result)


def audit():
    for name in NAMES:
        data = read(path(name))
        require(data==public(name,data),'Unfiltered market fields: '+name)
        if name in ('roll_failure','credit'):
            field = 'original' if name=='credit' else 'sha256_lf'
            require(data[field][path('roll').relative_to(ROOT).as_posix()]==digest(path('roll'),True),
                    'Public parent mismatch')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    p.add_argument('--dest',type=Path)
    a = p.parse_args()
    if a.source or a.dest:
        require(a.source and a.dest,'Provide both private directories')
        project(a.source,a.dest)
    else:
        audit()
