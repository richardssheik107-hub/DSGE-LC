"""Audit the switch panel under the joint C decisions, and localize its tail error."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from model.dsge.state import next_state
from . import stress_tail as tail, stress_joint_report as parent, region_policy
from .record import VERIFY, check_hashes, digest, fingerprints, finish, private_directory, read, require, write_json

PLAN, joint, audit = tail.PLAN, tail.joint, parent.old
FILES = list(dict.fromkeys([*tail.FILES,*parent.FILES,parent.OUT,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_stress_tail_20261220.json'


def first_hit(rows):
    """Reconstruct leaf codes from the entire set of interior records."""
    require(rows.shape==(4680,9) and np.isfinite(rows).all(),'Tail dimensions')
    first = np.full(4096,99)
    by_time = []
    seen = set()
    for h in range(65,69):
        z = rows[rows[:,1]==h]
        z = z[z[:,0].argsort()]
        require(np.array_equal(z[:,0],np.arange(8**(h-64))),'Prefix set')
        ok = (z[:,3]<=PLAN['raw']) & (z[:,4]<=PLAN['settlement'])
        require(np.min(z[:,5:])>0 and np.array_equal(ok,z[:,2]),'Check raw and slack failures')
        first[(first==99) & np.repeat(~ok,4096//len(z))] = h
        seen.update((h,int(i)) for i in z[~ok,0])
        by_time.append(dict(h=h,n=len(z),failed=int(sum(~ok)),first=int(sum(first==h)),
                            peak=float(z[:,3].max())))
    return first,seen,by_time


def compare(m,cases,arm,tape):
    """Run the identical event on B, starting from B's own initial decisions."""
    x = np.array(cases[f'{arm}_85']['state'])
    x[:4] = x[:4]*m.p.shock_persistence+m.eps[5]*m.p.shock_scales
    state = m.unpack_state(x)
    checks = []
    for h,sign in enumerate(tape,3):
        if h>3:
            state = next_state(state,z,m.eps[sign],m.p)
        z,v = tail.inspect(m,state)
        checks.append(dict(arm=arm,h=h,peak=v['peak'],passed=bool(v['passed']),worst=v['worst'],
                           gap=v['E24'],collateral=v['margin']['collateral'],settlement=v['settlement']))
    return checks


def paired_signs(first):
    """Post hoc localization only. Each pair differs in exactly one non-collateral sign."""
    y = first<99
    require(y.shape==(4096,),'Leaves')
    codes = np.arange(len(y))
    rows = []
    for j in range(12):
        bit = 1<<(11-j)
        left = codes[(codes & bit)==0]
        right = left | bit
        rise = int(np.sum(~y[left] & y[right]))
        fall = int(np.sum(y[left] & ~y[right]))
        total = int(y[right].sum()+y[left].sum())
        require(total==sum(y) and rise-fall==y[right].sum()-y[left].sum(),'Matched contrasts')
        rows.append(dict(h=65+j//3,driver=('demand','input','construction')[j%3],
                         minus=int(y[left].sum()),plus=int(y[right].sum()),
                         rise=rise,fall=fall,changed=rise+fall))
    return rows


def tree(folder,ledger,m,arm,tape):
    key = ledger['trees'][str(arm)]
    fn,loss = folder/f'arm{arm}.npz',folder/f'loss{arm}.json'
    require(key['tape']==digest(fn) and key['bad']==digest(loss) and key['peak']<=PLAN['raw'],'Tree files')
    with np.load(fn,allow_pickle=False) as data:
        z = data['rows']
        first,seen,layers = first_hit(z)
        require(np.array_equal(first,data['first']),'First hits')
    bad = read(loss)
    require(len(bad)==len(seen)==len(set((r['h'],r['tail']) for r in bad)) and
            set((r['h'],r['tail']) for r in bad)==seen,'All rejected nodes')
    reasons = Counter()
    table = {(int(row[1]),int(row[0])):row for row in z}
    for r in bad:
        v = r['check']
        row = table[r['h'],r['tail']]
        vals = v['residuals']
        require(r['arm']==arm and not v['passed'] and len(vals)==431 and abs(vals[v['worst']])==
                max(map(abs,vals.values()))==v['peak']==row[3] and v['settlement']==row[4] and
                v['E24']==row[8] and v['margin']['collateral']==row[5],'Rejected equations')
        reasons.update(v['reasons'])
    tag = f'switch{arm:02d}_0_1013'
    with np.load(folder/tag/'history.npz',allow_pickle=False) as data:
        a = data['data']
        series = audit.audit.table(a)
        path_first,n = 99,0
        require(np.all(series['accepted'][:-4]==1) and
                abs(series['raw_max'][:-4].max()-key['peak'])<2e-13,'Matched prefix')
        for h,sign in enumerate(tape[-4:],65):
            n = n*8+int(sign)//2
            row = table[h,n]
            require(abs(series['raw_max'][h-3]-row[3])<2e-13 and
                    series['accepted'][h-3]==row[2],'Full collateral path')
            if not row[2]:
                path_first = min(h,path_first)
                audit.audit.scalar(m,a,h-3,tag,'event')
        require(first[n]==path_first,'Realized path')
    return dict(arm=arm,layers=layers,flips=paired_signs(first),n=len(z),failed=len(seen),lost=int((first<99).sum()),
                peak=float(z[:,3].max()),settlement=float(z[:,4].max()),reasons=dict(reasons),
                slack=float(z[:,5].min()),min_cons=float(z[:,6].min()),wealth=float(z[:,7].min()),
                gap=float(z[:,8].min()),event=None if path_first==99 else path_first)


def validate(v):
    check_hashes(v,FILES)
    ref = parent.validate(read(parent.OUT))
    require(ref['weights']==v['weights']==PLAN['weights'] and ref['original']==v['original']
            and v['parent']==ref['archive'],'Freeze')
    require(len(v['groups'])==len(v['trees'])==len(v['event'])==7,'Arm coverage')
    for i,(g,t,e) in enumerate(zip(v['groups'],v['trees'],v['event'],strict=True)):
        require(g['arm']==t['arm']==e['arm']==i and g['mode']=='switch' and g['paths']==64
                and g['n']==64*66 and g['min_slack']>0 and g['lag']<1e-12 and
                g['accounting']<1e-12 and g['settlement']<=PLAN['settlement'] and
                (g['failed']==0)==(g['peak']<=PLAN['raw']),'Switches')
        require(t['n']==4680 and t['settlement']<=PLAN['settlement'] and
                min(t[k] for k in ('slack','min_cons','wealth','gap'))>0 and
                t['failed']==sum(r['failed'] for r in t['layers']) and
                t['peak']==max(r['peak'] for r in t['layers']) and
                (t['failed']==0)==(t['peak']<=PLAN['raw']) and
                0<=t['lost']==sum(r['first'] for r in t['layers'])<=4096,'Tree accounting')
        require(len(t['layers'])==4 and t['event']==e['first_C'] and
                e['failed_C']<=g['failed'] and e['peak_C']<=g['peak'],'Observed turn')
        require(len(t['flips'])==12,'All four dates')
        for j,a in enumerate(t['flips']):
            require(a['h']==65+j//3 and a['driver']==('demand','input','construction')[j%3]
                    and a['plus']+a['minus']==t['lost'] and a['plus']-a['minus']==a['rise']-a['fall']
                    and a['changed']==a['rise']+a['fall'] and
                    0<=a['rise']<=min(2048-a['minus'],a['plus']) and
                    0<=a['fall']<=min(2048-a['plus'],a['minus']),'Flip table')
        for h,k in enumerate(t['layers'],65):
            require(k['n']==8**(h-64) and k['h']==h and 0<=k['first']<=k['failed']*8**(68-h)
                    and (k['peak']<=PLAN['raw'])==(k['failed']==0),'Layer')
    require(v['failed']==sum(g['failed'] for g in v['groups']) and
            v['rejected']==sum(g['rejected'] for g in v['groups']) and
            v['lost']==sum(g['lost'] for g in v['trees']) and
            v['passed']==(ref['passed'] and not v['failed'] and not v['lost']),'Overall scope')
    return v


def report(base,root,lab,out):
    sig = fingerprints(FILES)
    m,meta = joint.new.trainer.load(base,lab)
    b,original = region_policy.load(base,root)
    folder = lab/'切换末端'
    design,ledger = read(folder/'design.json'),read(folder/'index.json')
    source = lab/'扩展重解/验证'
    a = read(source/'design.json')
    check_hashes(design,tail.FILES)
    check_hashes(a,joint.FILES)
    require(design['plan']==PLAN and design['source']==digest(source/'design.json') and
            ledger['design']==digest(folder/'design.json') and a['weights']==meta['weights'] and
            read(source/'index.json')['design']==design['source'],'Switch inputs')
    ref = parent.validate(read(parent.OUT))
    older = lab/'扩展验证'
    old = read(older/'index.json')
    require(ref['archive']==digest(source/'index.json') and
            read(audit.OUT)['archive']==digest(older/'index.json'),'Associated audits')
    for tag,part in ledger['parts'].items():
        require(old['parts'][tag]['history']==digest(older/tag/'history.npz'),'Prior trace')
        with np.load(older/tag/'history.npz') as earlier,np.load(folder/tag/'history.npz') as later:
            require(np.array_equal(earlier['seq'],later['seq']),'Paired innovations')
    groups,counts = audit.blocks(m,folder,ledger,a,suite=tail)
    _,prior = tail.path.design(b,lab/'三期复核')
    trees,events,contrast = [],[],[]
    for mode,arm,k,pair,seed,seq in tail.tasks()[:7]:
        tape = seq[0]
        require(k==1013 and pair==85 and tape.tolist()==[5]*61+[10,13,5,14,1],'Observed event')
        trees.append(tree(folder,ledger,m,arm,tape))
        series = compare(b,prior,arm,tape)
        contrast.extend(series)
        tag = f'switch{arm:02d}_0_1013'
        row = dict(arm=arm,peak_B=max(j['peak'] for j in series),failed_B=sum(not j['passed'] for j in series),
                   first_B=next((j['h'] for j in series if not j['passed']),None))
        for key,src in (('transfer',old),('C',ledger)):
            d = src['parts'][tag]['stats']
            row['peak_'+key],row['failed_'+key] = d['peak'],d['failed']
            row['first_'+key] = None if d['first'] is None else d['first']+3
        events.append(row)
    failed = sum(g['failed'] for g in groups)
    lost = sum(z['lost'] for z in trees)
    result = validate(dict(sha256_lf=sig,groups=groups,trees=trees,event=events,
                           failed=failed,rejected=sum(g['rejected'] for g in groups),lost=lost,
                           parent=ref['archive'],original=original['weights'],weights=meta['weights'],
                           archive=digest(folder/'index.json'),passed=ref['passed'] and not failed and not lost))
    return finish(private_directory(out),result,{'matched.csv':counts,'event_B.csv':contrast,
                                                 'comparison.csv':events})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','lab','out'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--publish',action='store_true')
    args = vars(p.parse_args())
    publish = args.pop('publish')
    if any(args.values()):
        require(all(args.values()),'All inputs')
        rec = report(**args)
        if publish:
            write_json(OUT,rec)
    else:
        require(not publish,'Run required')
        rec = validate(read(OUT))
    print(rec['passed'],rec['failed'],rec['lost'])
