"""#613. Reconcile signed depths on a common private calendar."""
import argparse
from pathlib import Path
import numpy as np
from . import dispatch_depth as d5
from .record import ROOT, digest, read, require, fingerprints, write_json

P,market = d5.P,d5.market
FILES = [*d5.FILES,Path(__file__).resolve()]


def shifts(a,b):
    require(a.shape==b.shape==(7,4) and np.isfinite([a,b]).all(),'Two complete seven-date means')
    sign = market.market.seq.signs
    return dict(sign_switches=(sign(a)!=sign(b)).sum(0).tolist(),
                draw_four=int((sign(a[:,2])<0).sum()),draw_five=int((sign(b[:,2])<0).sum()),
                # Ratios at different horizons are model output; retain only aggregated deviations.
                maximum_log_gap=np.max(abs(b-a),axis=0).tolist(),
                mean_absolute_log_gap=np.mean(abs(b-a),axis=0).tolist())


def evaluate(base,root):
    rule = P['rule']
    _,inputs,origin = d5.solver.prepare(base,rule,'B')
    cover = {d:inputs(d,0)[0]['cover'] for d in market.DATES}
    days = d5.selected(cover,market.timing.private_flags(base.parent))
    require(len(days)==P['targets']==7,'Fixed #613 dates')
    start = root/'runs607'
    history = {}
    for i in range(4):
        history.update(market.receipts.lane(start,'both',rule,i,origin))
    stamps = fingerprints(d5.FILES)
    score = read(root/'score608'/'both'/(rule+'.json'))
    market.check_hashes(score,market.FILES)
    report,receipts = {},{}
    for arm in P['arms']:
        rows,errors,passed,peaks,slacks = {},0,0,[],[]
        for pair in range(8):
            folder = root/'runs613full'/arm/f'pair{pair}'
            header = dict(id=613,arm=arm,pair=pair,origin=origin,sha256_lf=stamps)
            require(read(folder/'registration.json')==header,'Frozen depth-five registration')
            entries = []
            for d in days:
                key,_,_,sha = inputs(d,pair)
                tag = folder/d/'audit.json'
                raw = read(tag)
                source = history[d,pair] if arm=='both' else sha
                require((raw['day'],raw['layer'],raw['sign'],raw['source'])==
                        (d,key['layer'],key['sign'],source),'Ordered parent state')
                if 'error' in raw:
                    require(raw['passed'] is False and 'sha' not in raw,'No accepted exception')
                    errors+=1
                else:
                    require(digest(tag.parent/'candidate.npz')==raw['sha'],'Signed array payload')
                    checks = raw['checks']
                    require([a['sign'] for a in checks]==[2*pair+1,2*pair] and
                            all(a['branches']==74896 for a in checks) and
                            all(a['passed'] for a in checks)==raw['passed'],'Depth and sign coverage')
                    if raw['passed']:
                        passed+=1
                        rows[d,pair]=raw
                        peaks.extend(c['limit'] for c in checks)
                        slacks.append(raw['delayed']['min_shadow_slack'])
                entries.append(dict(day=d,passed=raw['passed'],sha=digest(tag)))
            review = d5.solver.certify(folder,header,entries)
            require(read(folder/'review.json')==review,'Signed out-of-process archive-B review')
            receipts[arm+str(pair)]=digest(folder/'review.json')
        case = dict(attempts=len(days)*8,passed=passed,exceptions=errors,accepted_edges=passed*149792,
                    peak=max(peaks,default=None),min_shadow_slack=min(slacks,default=None),shift=None)
        if passed==len(days)*8:
            before,after = [np.asarray([[rows[d,k][f]['mean'] for k in range(8)]
                                        for d in days]).mean(1) for f in ('warm','delayed')]
            same = score['means'] if arm=='both' else score['references']['571']
            np.testing.assert_allclose(before,[same[d] for d in days],atol=1.e-11,rtol=0.)
            case['shift'] = shifts(before,after)
        report[arm]=case
    require(stamps==fingerprints(d5.FILES),'Frozen versions')
    return report,receipts


def run(base,root,out):
    require(not out.resolve().is_relative_to(ROOT),'Private path')
    stamp = fingerprints(FILES)
    metrics,seals = evaluate(base,root)
    receipt = dict(id=613,sha256_lf=stamp,summary=metrics,receipts=seals)
    require(stamp==fingerprints(FILES),'No code drift')
    if not out.exists():
        write_json(out,receipt)
    require(read(out)==receipt,'Same signed summary')
    print(metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for p in ('base','root','out'):
        parser.add_argument('--'+p,required=True,type=Path)
    run(**vars(parser.parse_args()))
