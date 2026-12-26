"""Authenticate every #544 start and pair before releasing #546 direction counts."""
import argparse
import json
from pathlib import Path

from . import delivery_informed as src, delivery_informed_score as market
from .delivery_history_release import validate_counts
from .record import ROOT, read, require, check_hashes, digest, fingerprints, private_directory, write_json

REG = ROOT/'references/lc_evidence_delivery_informed_report_20261226.json'
FILES = list(dict.fromkeys([*src.FILES,*market.FILES,ROOT/'scripts/lc_evidence/delivery_history_release.py',
                            REG,Path(__file__).resolve()]))
PUBLIC = ROOT/'docs/validation/lc_evidence_delivery_informed_report_20261226.json'


def evaluate(base,dest,ix,mode,edition):
    study = base.parent
    t,info,news,archive,indices,stamp = src.system(study,base,ix,mode,edition)
    path = src.b.group(base/'实报排产544',ix,mode,src.a.H)
    index = read(path/'index.json')
    review = read(path/'review.json')
    signed = {(z['month'],z['pair']):z for z in index['events']}
    require(index==dict(**stamp,events=index['events']) and len(signed)==len(index['events'])==168
            and list(signed)==[(m,n) for m in sorted(news) for n in range(8)]
            and review==dict(edition='B',first=digest(path/'index.json'),
                             accepted=sum(s['passed'] for s in signed.values())),'All witnesses signed')
    seen = set()
    checks = []
    def loader(m,number):
        key = (m,number)
        require(key in signed and key not in seen,'One load of each original pair')
        seen.add(key)
        z,tree = src.process(t,archive,info,news,indices,stamp,path,m,number,'read')
        require(signed[key]==z and z['passed']==(tree is not None),'No changed attempt')
        if z['passed']:
            selected = read(path/m/f'pair{number}'/z['selected']/'audit.json')
            checks.extend(selected['checks'])
        return tree
    panel = market.seq.market.panel(study,edition)
    scored = market.score(t,loader,info,panel,base)
    require(seen==set(signed) and len(checks)==2*review['accepted'],'No missing pairs')
    actual = [z['scan'] for z in checks]
    stats = dict(candidates=len(signed),accepted=review['accepted'],
                 retries=sum(z['selected']=='retry' for z in signed.values()),
                 intermediate=sum(len(z['events'])>1 for z in signed.values()),
                 branches=sum(z['branches'] for z in actual),
                 **{'max_'+k:max((z[k] for z in actual),default=None)
                    for k in ('raw','scaled','initial','plan_inherited')})
    note = dict(scored=scored,stats=stats,index=review['first'],sha256_lf=fingerprints(FILES))
    file = dest/f'i{ix}_{mode}'/edition/'audit.json'
    if not file.exists():
        write_json(private_directory(file.parent)/file.name,note)
    require(read(file)==note,'Stable authenticated market report')
    return note


def release(base):
    stamp = fingerprints(FILES)
    inputs = src.data.run(base.parent)
    require(inputs.pop('replicas_match') and inputs.pop('id')==544,'Survey calendars matched')
    dest = base/'排产比较547'
    groups = {}
    for ix,mode in src.h.r.keys():
        a,b = [evaluate(base,dest,ix,mode,edition) for edition in 'AB']
        require(a==b,'Identical scoring from both editions')
        groups[f'i{ix}_{mode}'] = dict(audit=a['stats'],market=market.summary(a['scored']))
    require(fingerprints(FILES)==stamp,'Frozen sources and checks')
    return dict(id=547,sha256_lf=stamp,vintage=inputs,groups=groups)


def portable(a):
    require(read(REG)['id']==a['id']==547 and set(a)=={'id','sha256_lf','vintage','groups'}
            and set(a['groups'])=={f'i{i}_{m}' for i,m in src.h.r.keys()},'Registered cases')
    check_hashes(a,FILES)
    validate_counts(a['vintage'])
    for row in a['groups'].values():
        require(set(row)=={'audit','market'},'No branch records')
        z = row['audit']
        require(set(z)=={'candidates','accepted','retries','intermediate','branches',
                         'max_raw','max_scaled','max_initial','max_plan_inherited'}
                and 0<=z['accepted']<=z['candidates']==168
                and 0<=z['retries']<=z['intermediate']<=168
                and z['branches']==z['accepted']*18720,'Full signed cohort')
        for k in ('raw','scaled','initial','plan_inherited'):
            bound = src.a.ck.threshold('transition' if k=='plan_inherited' else k)
            x = z['max_'+k]
            require((0<=x<=bound if z['accepted'] else x is None),'Original uncertainty limits')
        validate_counts(row['market'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--base',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    require(args.base or args.check,'Authorized files needed for new results')
    a = release(args.base) if args.base else read(PUBLIC)
    portable(a)
    if args.check:
        require(a==read(PUBLIC),'Original aggregate unchanged')
        print('Checked #547','authorized' if args.base else 'portable')
    else:
        print(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False))
