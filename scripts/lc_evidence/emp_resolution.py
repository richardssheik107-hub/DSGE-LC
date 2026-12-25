"""Read finite paths under frozen projection versions and retain each failed state."""
import argparse
from pathlib import Path

import numpy as np

from . import emp_refine as high,emp_proposals as long,emp_retained as original
from .record import VERIFY,check_hashes,digest,fingerprints,finish,private_directory,read,require,write_json

pair = original.pair
FILES = list(dict.fromkeys([*high.FILES,*long.FILES,*pair.FILES,pair.OUT,
                            Path(original.__file__),Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_emp_resolution_20261225.json'
CASE = ('rock_replay','mix_fresh','rock_fresh','long_replay','long_comparison','long_untouched')
KEYS = ['spot','forward','q','inv','physical','q_sc','q_mica','q_salt','j','c']


def metrics(z):
    result = []
    for name in pair.VIEWS:
        x,flags = pair.paths(z,name)
        for ix,w in enumerate(pair.TEST['inventory']):
            vals = pair.metrics(x,ix)
            result.append(dict(period=name,stock=w,marked=int(flags.sum()),
                         n=len(x),median=np.median(vals,axis=0).tolist()))
    return result


def delta(z,other):
    np.testing.assert_array_equal(z['sign'],other['sign'])
    a = other['passed'].astype(bool)
    b = z['passed'].astype(bool)
    changes = {}
    for k in KEYS:
        require(z[k].min()>0. and other[k].min()>0.,'Positive levels '+k)
        d = np.abs(np.log(z[k]/other[k]))
        changes[k] = dict(maximum=float(d.max()),rms=float(np.sqrt(np.mean(d**2))))
    return dict(pass_both=int((a&b).sum()),fail_both=int((~a&~b).sum()),
                recovered=int((~a&b).sum()),new_fail=int((a&~b).sum()),changes=changes)


def pull(root,version,label,design,tag):
    if version==root:
        r,z,f = original.check_path(root,label)
    elif tag.startswith('long'):
        r,z,f = long.unpack(root,version,design)
    else:
        r,z,f = high.unpack(root,version,label,design)
    directory = version/'histories'/label/design
    receipt = read(directory/'audit.json')
    raw,flags,tape = [],[],[]
    for block in receipt['blocks']:
        p = directory/('t%d.npz'%block['time'])
        require(digest(p)==block['sha'],'Block registry')
        with np.load(p,allow_pickle=False) as x:
            require(x['raw'].shape==(12,16,560),'Full original equation audit')
            worst = np.max(abs(x['raw']),axis=2)
            valid = (worst<=1.e-8)&(x['floor']>0)&(x['settlement']<=1.e-12)
            raw.append(worst)
            flags.append(valid)
            tape.append(x['sign'])
    obs = np.vstack(flags).T
    np.testing.assert_array_equal(obs,z['passed'])
    np.testing.assert_array_equal(np.vstack(tape).T,z['sign'])
    np.testing.assert_array_equal(np.vstack(raw).T,z['peak'])
    require(len(f)==int((~obs).sum()) and r['complete']==int(obs.all(1).sum()) and
            r['first']==(int(np.where(~obs)[1].min()) if len(f) else None),'First failure')
    return r,z,f


def run(root,expanded,proposed,out):
    cert = original.validate(read(pair.OUT))
    private_directory(out)
    prior,data,_ = pull(root,root,'rock','paired','base')
    require(prior==cert['paths'][-1],'Baseline archive')
    panels = {'base':data}
    comparisons,records,failures,details = {},[],[],[]
    for tag in CASE:
        name,design = tag.split('_')
        label = 'mix' if name=='mix' else 'rock'
        folder = proposed if name=='long' else expanded
        a,z,failed = pull(root,folder,label,design,tag)
        test = long.TESTS[design] if name=='long' else high.PLAN[design]
        n,h,seed = test
        rng = np.random.default_rng(seed)
        np.testing.assert_array_equal(z['sign'],np.c_[np.arange(n),rng.integers(16,size=(n,h-1))])
        failures.extend(dict(tag=tag,**r) for r in failed)
        for i in range(n):
            q = z['passed'][i].astype(bool)
            details.append(dict(tag=tag,path=i,months=h,failures=int((~q).sum()),
                  first=int(np.flatnonzero(~q)[0]) if not q.all() else '',
                  peak=float(z['peak'][i].max()),cash=float(z['settlement'][i].max()),
                  floor=float(z['floor'][i].min())))
        record = dict(tag=tag,seed=seed,**a,checks=metrics(z))
        records.append(record)
        if design=='replay':
            comparisons[tag+'_vs_initial'] = delta(z,data)
        if tag=='long_comparison':
            comparisons['long_vs_rock_fresh'] = delta(z,panels['rock_fresh'])
        if tag=='rock_fresh':
            comparisons['rock_vs_mix_fresh'] = delta(z,panels['mix_fresh'])
        panels[tag] = z
        print(tag,a['complete'],a['peak'],a['failures'],flush=True)
    setup = []
    for folder,model in ((expanded,high),(proposed,long)):
        rule = folder/'rule'
        meta = read(rule/'metadata.json')
        check_hashes(meta,model.FILES)
        require(meta['plan']==model.PLAN and meta['sample']==digest(rule/'training.npz')
                and meta['correction']==digest(rule/'rule.npz'),'Training ancestry')
        setup.append(dict(policy=meta['policy'],rule=meta['correction'],training=meta['sample'],
                          fit=meta['metrics']))
    info = dict(sha256_lf=fingerprints(FILES),baseline=prior,records=records,comparison=comparisons,
                columns=list(pair.scr.COLS),training=setup,
                failures=[{k:r[k] for k in ['tag','path','t','peak','binding']} for r in failures],
                identified=False,estimated=False)
    files = {'detail.csv':details}
    if failures:
        files['failed.csv'] = failures
    return finish(out,info,files)


def validate(v):
    check_hashes(v,FILES)
    require(list(v['columns'])==list(pair.scr.COLS) and not v['identified'] and not v['estimated']
            and [r['tag'] for r in v['records']]==list(CASE),'Version map')
    for r in v['records']:
        name,design = r['tag'].split('_')
        n,h,seed = long.TESTS[design] if name=='long' else high.PLAN[design]
        failed = [x for x in v['failures'] if x['tag']==r['tag']]
        require(r['seed']==seed and r['points']==n*h and r['complete']==n-len({x['path'] for x in failed})
                and r['failures']==len(failed) and (not failed)==(r['peak']<=1.e-8 and
                r['floor']>0 and r['settlement']<=1.e-12),'Residual gate')
        if name!='mix':
            cert = v['training'][int(name=='long')]
            require(r['correction']==cert['rule'] and r['training']==cert['training']
                    and r['policy']==cert['policy']==v['baseline']['policy'],'Frozen correction')
        for x in r['checks']:
            require(x['n']==64 and np.isfinite(x['median']).all() and 0<=x['marked']<=64,
                    'Common 325 observation windows')
    return v


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','expanded','proposed','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    a = p.parse_args()
    v = validate(run(a.root,a.expanded,a.proposed,a.out))
    if a.publish:
        write_json(OUT,v)
    else:
        require(read(OUT)==v,'Fresh reconstruction')
