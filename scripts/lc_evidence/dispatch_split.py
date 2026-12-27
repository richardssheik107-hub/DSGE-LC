"""#614. Stock-flow attribution with paired reclassification on the same solved trees.

Private #608/612 records, including masks, are never serialized by this module.
A census of the upstream tree receipts is a separate requirement for release.
"""
from pathlib import Path
import numpy as np
from . import dispatch_market605 as src
from .record import ROOT, read, require, check_hashes, digest

REG = ROOT/'references/lc_evidence_dispatch_split_20261227.json'
FILES = [*src.FILES, REG, Path(__file__).resolve()]
DAYS = src.DATES
sign = src.market.seq.signs
DEAD = src.market.seq.DEAD
EXCLUDED = ('title','joint_title')


def projections(u,v):
    """Symmetric allocation of the cross term, with and without a constant."""
    u,v = np.asarray(u,dtype=float),np.asarray(v,dtype=float)
    d = u+v
    require(d.ndim==1 and len(d)>=2 and d.shape==u.shape==v.shape
            and np.isfinite([u,v,d]).all(), 'Paired finite errors')
    def shares(q,e):
        s = q+e
        norm = s@s
        if norm<=1.e-20:
            return None
        a,b = q@s/norm,e@s/norm
        require(np.isclose(a+b,1.,atol=1.e-9,rtol=0.), 'Stock attribution must add up')
        return float(a)
    return dict(bias=[float(x.mean()) for x in (d,u,v)],
                level=shares(u,v),variation=shares(u-u.mean(),v-v.mean()))


def arm(y, f, excluded, groups):
    actual = np.asarray(y,dtype=float)
    require(actual.shape==(22,3) and len(f)==len(groups)==22 and np.isfinite(actual).all(),
            'One full steel survey calendar')
    q,h,exit_obs = actual.T
    take = lambda k:np.array([r[k] for r in f])
    output,change = take('output'),take('observed')
    shift = take('held')+take('toll_change') if excluded else np.zeros_like(q)
    ship = take('gate')
    book = ship+take('loss')+shift
    np.testing.assert_allclose([q-h,output-book,take('physical')-shift],
                               [exit_obs,change,change],atol=1.e-10,rtol=0.)
    u,v = output-q,exit_obs-book
    np.testing.assert_allclose(u+v,change-h,atol=1.e-10,rtol=0.)
    up,down = sign(h)>0,sign(h)<0
    miss = up & (sign(change)<0)
    def summarize(mask):
        n = int(mask.sum())
        if n<6:
            return dict(n=n)
        stats = projections(u[mask],v[mask])
        # Only full or broad-group moments, expressed in percentage points.
        return dict(n=n,bias_pp=[round(x*100.,3) for x in stats['bias']],
                    **{k:None if stats[k] is None else round(100.*stats[k],2)
                       for k in ('level','variation')})
    def sensitivity(tests):
        results = [projections(u[idx],v[idx]) for idx in tests]
        return dict(windows=len(results),negative_bias=sum(r['bias'][0]<-DEAD for r in results),
                    q_bias_larger=sum(abs(r['bias'][1])>abs(r['bias'][2])+DEAD for r in results),
                    q_larger_centered=sum(r['variation'] is not None and r['variation']>.5+DEAD
                                          for r in results),
                    q_smaller_centered=sum(r['variation'] is not None and r['variation']<.5-DEAD
                                           for r in results))
    group = np.asarray(groups)
    months = np.array([int(m[:4])*12+int(m[5:]) for m in DAYS])
    spans = np.cumsum(np.r_[0,np.diff(months)>1])
    require(len(set(group))==21 and set(spans)=={0,1},'Frozen calendar and opening groups')
    omit = lambda series:sensitivity([series!=z for z in np.unique(series)])
    return dict(full=summarize(up|~up),build=summarize(up),draw=summarize(down),
                omit_opening=omit(group),omit_segment=omit(spans),
                normalized_draw=int((sign(change)<0).sum()),
                normalized_build=int((sign(change)>0).sum()),
                log_draw=int((sign(take('log_own' if excluded else 'log_total'))<0).sum()),
                miss=int(miss.sum()),fixed_output_still_draw=int((miss & (sign(q-book)<0)).sum()),
                fixed_output_zero_loss_still_draw=int((miss & (sign(q-ship-shift)<0)).sum()))


def ownership(y, before, after):
    require(len(y)==len(before)==len(after)==22,'Paired decisions only')
    target = sign(np.asarray(y,dtype=float)[:,1])
    # A and B differ in measurement only, A and C in opening/re-solution only.
    a,b,c,d = [np.array([r[k] for r in f]) for f in (before,after) for k in ('log_total','log_own')]
    require(np.isfinite([a,b,c,d]).all(),'Finite conditional means')
    def compare(l,r):
        return dict(switch=int((sign(l)!=sign(r)).sum()),higher=int((sign(r-l)>0).sum()),
                    lower=int((sign(r-l)<0).sum()))
    return dict(hits=[int((sign(x)==target).sum()) for x in (a,b,c,d)],
                draws=[int((sign(x)<0).sum()) for x in (a,b,c,d)],
                measurement_first=compare(a,b),reopen_after=compare(b,d),
                reopen_first=compare(a,c),measurement_after=compare(c,d),
                total=compare(a,d))


def check_record(r,rule,label):
    guarded = label in src.seller.PLAN['arms']
    check_hashes(r,src.FILES)
    s = r['summary']
    require((r['arm'],r['rule'],r['id'])==(label,rule,612 if guarded else 608) and
            set(r['status'])==set(DAYS) and s['attempts']==176, 'Correct score packet')
    keys = ('accepted','exception','numerical','residual_audit','inequality')
    values = [v for d in DAYS for v in r['status'][d]]
    complete = {d for d in DAYS if r['status'][d]==['accepted']*8}
    n = values.count('accepted')
    require(set(values)<=set(keys) and all(len(r['status'][d])==8 for d in DAYS)
            and s['classification']=={k:values.count(k) for k in keys}
            and len(complete)==s['months'] and s['verified_edges']==n*18720 and
            complete==set(r['means'])==set(r['fields']) and set(r['source_fields'])==set(DAYS)
            and set(r['survey'])==set(DAYS), 'Attempts match scored coverage')
    for d in complete:
        target = 'log_own' if label in EXCLUDED else 'log_total'
        require(abs(r['means'][d][2]-r['fields'][d][target])<=1.e-10, 'Observed boundary')
    return len(complete)==22


def load_records(root,rule,arms):
    group = [src.market.opening(d)[0] for d in DAYS]
    results,records,valid,files = {},{},{},{}
    for label in arms:
        code = 612 if label in src.seller.PLAN['arms'] else 608
        path = root/f'score{code}'/label/(rule+'.json')
        require(path.resolve()==root.resolve()/f'score{code}'/label/(rule+'.json'),
                'Dedicated private archive')
        files[label] = digest(path)
        r = read(path)
        valid[label] = check_record(r,rule,label)
        require(files[label]==digest(path),'Stable signed packet')
        records[label] = r
    exemplar = next(iter(records.values()))
    y = [exemplar['survey'][d][:3] for d in DAYS]
    pieces = lambda rows:[rows[d] for d in DAYS]
    panels = {'identity':pieces(exemplar['source_fields'])}
    for label,r in records.items():
        require(all(r[k]==exemplar[k] for k in ('survey','source_fields')) and
                r['references']['571']==exemplar['references']['571'],'Comparable control and outcomes')
        if valid[label]:
            panels[label] = pieces(r['fields'])
    for label,f in panels.items():
        results[label] = arm(y,f,label in EXCLUDED,group)
    pairs = {b:ownership(y,panels[a],panels[b]) for a,b in [('identity','title'),('both','joint_title')]
             if a in panels and b in panels}
    return records,dict(balance=results,ownership=pairs),files
