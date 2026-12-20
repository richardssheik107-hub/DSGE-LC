"""Test toll/own equivalence with prior production, then falsify a firm-level mapping."""
import argparse
from pathlib import Path

import numpy as np

from . import batch_custody as bc
from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints, finish,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/"lc_evidence_toll_equivalence_20261220.json"
OWNER = VERIFY/"lc_evidence_production_owner_20261220.json"
BUYER = VERIFY/"lc_evidence_tolling_20261220.json"
LOT = VERIFY/"lc_evidence_toll_overlap_20261220.json"
JR = ROOT/"references"/OWNER.name
FILES = [*bc.grid.rv.FILES, Path(bc.grid.__file__), Path(bc.__file__), bc.grid.OUT, bc.OUT,
         OWNER, BUYER, LOT, JR, ROOT/"references"/BUYER.name, Path(__file__).resolve()]
PLAN = dict(ids=[15, 16], levels=[.5, .75, 1.], windows=[1, 6, 12, 18], months=69,
            # R26 is nested in custody 15. 16 changes only when the second lot is made.
            reference=26, rounding_t=.005, policy_tolerance=1e-8, identity_tolerance=1e-11)


def transform(case, target):
    t = case["processing"]
    require(0 < t <= 1 and 0 < target <= 1 and case["routing"] >= 0, "Tolling domain")
    return dict(case, processing=target, routing=case["routing"]*(t/target)**2)


def coverage(t, other, included):
    """Return the alternative captured share, or fail when equivalence is impossible."""
    require(0 < t <= 1 and 0 < other <= 1 and 0 <= included <= 1, "Observation domain")
    value = 1-t*(1-included)/other
    require(0 <= value <= 1, "Captured fraction outside the unit interval")
    return value


def endpoints(x, q, dx, dq, months):
    """Exact extremes for the ratio of two sums, with the same innovation history."""
    dx, dq = np.asarray(dx), np.asarray(dq)
    require(dx.ndim == 2 and dx.shape == dq.shape and 1 <= months <= len(dx), "Window")
    # Column j is one innovation. Lag k influences the final observation with
    # weight dx[k], the previous one with dx[k-1], down to the oldest in-window.
    def load(v):
        cumul = np.cumsum(v, axis=0)
        cumul[months:] -= cumul[:-months].copy()
        return cumul.ravel()
    x, q, dx, dq = x*months, q*months, load(dx), load(dq)
    require(x > abs(dx).sum() and q > abs(dq).sum(), "Signed volumes must be positive")
    results = []
    for sign in (-1, 1):
        lo, hi = 0., 2*(x+abs(dx).sum())/(q-abs(dq).sum())
        for _ in range(64):
            d = (lo+hi)/2
            if x-d*q+sign*abs(dx-d*dq).sum() > 0:
                lo = d
            else:
                hi = d
        witness = sign*np.where(dx-d*dq >= 0, 1, -1)
        ratio = float((x+dx@witness)/(q+dq@witness))
        close(ratio, float(d), 1e-12)
        results.append((ratio, "".join("+" if v > 0 else "-" for v in witness)))
    return results


def peak(v):
    return float(np.max(np.abs(v)))


def compare_at_same_state(m, s, n):
    """All 16 current nodes and all 256 continuations on one common policy."""
    center = m.center.copy()
    center[m.hslice] = s["holdings"][:2]
    x = np.tile(center, (16, 1))
    x[:, :4] += m.eps*np.array(m.p.shock_scales)
    keep = coverage(m.tau, n.tau, 0.)
    identity, changes, stages = [], [], []
    for count in (16, 256):
        y = m.positive_anchor*np.exp(((x-center)/m.scale)@s["policy"].T)
        h = np.tile(s["holdings"], (count, 1))
        z, other = (obj.recover(x, y, h) for obj in (m, n))

        def ledger(obj, v, captured):
            new = v["one"]+v["two"]
            held = new+v["kept"]
            price, t = v["spot"], obj.tau
            reduction = obj.share*v["U"]
            # Processor cash plus raw material paid directly by the customer.
            cash = (price*(v["delivered"]-v["toll"])-reduction*(1-t)*new
                    + v["fee"]*v["toll"]-reduction*t*new)
            net = cash+.5*v["m"]*v["toll"]+obj.charge_store*held
            identity.extend([peak(v["fresh"]*t-v["toll"]), peak(v["client"]-t*held),
                             peak(v["earmarked"]-(1-t)*held),
                             peak(v["physical"]-v["inv"]-held),
                             peak(net-price*v["delivered"]-v["charge"]*v["toll"]
                                  + reduction*new-obj.charge_store*held)])
            return np.column_stack([net, obj.theta*v["charge"], t*v["charge"],
                                    v["inv"]+v["earmarked"]+captured*v["client"],
                                    v["own"]+captured*v["toll"], v["extra"],
                                    v["physical"], v["next_bonds"], v["consumption"]])
        identity.append(peak(ledger(m, z, 0.)-ledger(n, other, keep)))
        changes.append([peak(z[k]-other[k]) for k in ("client", "toll", "fee")])
        stages.append((x, z, other))
        if count == 16:
            nxt = m.successors(x, z)
            identity.append(peak(nxt-n.successors(x, other)))
            x = nxt.reshape(256, m.ns)
    raw = []
    for i, obj in enumerate((m, n), start=1):
        f = {k:v.reshape(16, 16, *v.shape[1:]) for k,v in stages[1][i].items()}
        raw.append(obj.conditions(stages[0][0], stages[0][i], f, False))
    identity.append(peak(raw[0]-raw[1]))
    return dict(identity=max(identity), matching_coverage=keep,
                changed_client_toll_fee=np.max(changes, axis=0).tolist())


def ratio_windows(bounds, coef, paths, index):
    keys = bounds["keys"]
    def measurement(k):
        j = keys.index(k)
        return (bounds["lower"][k]+bounds["upper"][k])/2, coef[:, j]
    x, dx = measurement("new")
    q, dq = measurement("q")
    answer = {}
    for w in PLAN["windows"]:
        extrema = endpoints(x, q, dx, dq, w)
        answer[str(w)] = [r for r, _ in extrema]
        for k, (r, seq) in enumerate(extrema):
            paths.append(dict(case=index, months=w, bound=["low","high"][k], ratio=r,
                              innovations_newest_first=seq))
    return answer


def experiment(row, paths):
    case = row["case"]
    index = row["id"]
    m, s, _ = bc.solve(case)
    b, coef = bc.bounds(m, s)
    for k in ("lower", "upper"):
        for name, value in b[k].items():
            close(value, row["support"][k][name], 1e-9)
    windows = ratio_windows(b, coef, paths, index)
    data = []
    total = ["q", "physical", "free", "order", "new", "investment", "delivery", "one", "two", "kept"]
    for t in PLAN["levels"]:
        peer = transform(case, t)
        n, u, _ = bc.solve(peer) if peer != case else (m, s, None)
        c, alt = bc.bounds(n, u)
        require(n.interior and c["minimum"] > 0, "Outside common branch")
        ks = [c["keys"].index(k) for k in total]
        close(n.theta/n.tau, m.theta/m.tau, 1e-13)
        close(n.xi*n.tau**2, m.xi*m.tau**2, 1e-13)
        z = compare_at_same_state(m, s, n)
        ledger, cash = bc.audit(n, u, 1.)
        loads = np.eye(m.ns, 4)*np.array(m.p.shock_scales)/m.scale[:4]
        other = loads.copy()
        error = []
        for _ in range(PLAN["months"]):
            error.append(peak(s["policy"]@loads-u["policy"]@other))
            loads, other = s["transition"]@loads, u["transition"]@other
        diff = max(peak(s[k]-u[k]) for k in ("holdings","policy","transition"))
        data.append(dict(tau=t, routing=peer["routing"], guard=c["minimum"],
                         original_fail=int(sum(abs(cash).max(1)>1e-8)), original_peak=peak(cash),
                         ledger=ledger, policy=diff, anchor=peak(m.positive_anchor-n.positive_anchor),
                         response=max(max(error), peak(coef[:, ks]-alt[:, ks])),
                         client_per_q=n.anchor_check["customer"], **z))
    return dict(index=index, base_before=m.theta/m.tau, base_after=m.c0.commitment/m.c0.q,
                windows=windows, trials=data)


def extract(owner, buyer, reply):
    """Read two previously audited private extracts and the dated production start."""
    import pypdfium2
    j = rows(owner, read(OWNER)["local_sha256"]["periods.csv"])
    d = rows(buyer, read(BUYER)["local_sha256"]["monthly.csv"])
    require(digest(reply)==read(JR)["sources"]["jr3"]["sha256"], "Original filing")
    with pypdfium2.PdfDocument(reply) as pdf:
        page = pdf[131]
        text = page.get_textpage()
        history = "".join(text.get_text_bounded().split())
        text.close()
        page.close()
    require("2020年7月子公司力道新能一期项目碳酸锂生产线投产" in history, "Line date")
    def project(data, index, fields):
        return {r[index]:{k:float(r[k]) for k in fields} for r in data}
    return dict(line="2020-07", owner=project(j, "period", ["toll","output","fee_qty"]),
                buyer=project(d, "month", ["toll","produced","accepted","own_accepted"]))


def denominators(buyer):
    bases = {}
    for month, x in buyer.items():
        t = x["toll"]
        close(x["accepted"], x["own_accepted"]+t)
        bases[month] = dict(sales=t/x["accepted"], production=t/(x["produced"]+t))
    def total(k):
        return sum(x[k] for x in buyer.values())
    t = total("toll")
    bases["whole"] = dict(sales=t/total("accepted"), production=t/(t+total("produced")))
    close(bases["whole"]["production"], read(BUYER)["comparison"]["toll_share"])
    lot = read(LOT)["input"]["yearly"]
    bases["supplier_pair"] = lot["toll_t"]/(lot["toll_t"]+lot["direct_t"])
    return bases


def limits(owner):
    gap = read(OWNER)["gaps"]
    for k, z in owner.items():
        close(z["toll"]/z["output"], gap[k]["toll_weight"])
        close(z["fee_qty"], (z["toll"]-gap[k]["toll"])*(1-gap[k]["surplus_in_toll_sales"]))
    eps = PLAN["rounding_t"]
    early = [owner[k] for k in ["2020","2021"]]
    late = [owner[k] for k in ["2022","2023H1"]]
    old = sum(a["output"]+eps for a in early)
    tolled = sum(a["toll"]+eps for a in early)
    high = (early[1]["toll"]+eps)/(early[1]["output"]-eps)
    qty = sum(a["output"]+eps for a in late)
    fees = sum(a["fee_qty"]-eps for a in late)
    return dict(early_high=high, prior_total=old, prior_gross=tolled, late_high=qty, fees_low=fees,
                late_low=(fees-tolled)/qty, multiple_required=(fees-tolled)/qty/high)


def contradiction(data, multiple):
    """A conservative necessary test: all lagged fee recognition is permitted."""
    require(0 < data["early_high"] <= 1 and multiple >= 1, "Relative cap")
    cap = min(1., data["early_high"]*multiple)
    source = max(0., data["fees_low"]-cap*data["late_high"])
    return dict(max_ratio_change=multiple, cap=cap, past_or_outside=source,
                gap_if_all_past=max(0., source-data["prior_total"]),
                gap_if_past_toll=max(0., source-data["prior_gross"]))


def envelope(data, all_cases, active):
    multiples, maxima, minima = [], [], []
    for x in all_cases:
        support = x["support"]
        if active and support["minimum"] <= 0:
            continue
        low, high = support["lower"], support["upper"]
        l, u = low["new"]/high["q"], high["new"]/low["q"]
        require(0 < l <= u < 1, "Broad support")
        multiples.append(u/l)
        maxima.append(u)
        minima.append(l)
    return dict(count=len(maxima), low=min(minima), high=max(maxima),
                **contradiction(data, max(multiples)))


def interpret(data, windows):
    lo, hi = windows["12"]
    max18 = windows["18"][1]
    amount = read(LOT)["input"]
    y, b = amount["plant"]["annual_output_t"]+.0005, amount["yearly"]["toll_t"]-.5
    # Lower bound B/[Y+(1-r)B] for any actual toll quantity >= B.
    y_min, y_full = b/(y+b), b/y
    return dict(fixed=contradiction(data, max18/lo),
                early_tau_max=data["early_high"]/lo, late_tau_min=data["late_low"]/max18,
                # Other processors have a nonnegative share, known firm has a positive floor.
                weight_jirui_18m_tau_half=min(1., .5*max18/data["late_low"]),
                yongshan=dict(lower_tau_if_missing=y_min/hi, lower_tau_if_included=y_full/hi,
                              weight_year_tau_half=min(1., .5*hi/y_min),
                              inclusion_max={str(t):1+y/b-1/(t*hi) for t in PLAN["levels"]}))


def summarize(sample, experiments):
    require(sample["line"]=="2020-07" and list(sample["owner"])==read(OWNER)["periods"] and
            list(sample["buyer"])==["2025-10","2025-11","2025-12"], "Filing coverage")
    data = limits(sample["owner"])
    all_cases = read(bc.OUT)["cases"]
    all45 = envelope(data, all_cases, False)
    positive = envelope(data, all_cases, True)
    return dict(buyer=denominators(sample["buyer"]), firm=data, broad45=all45, positive16=positive,
                local={str(x["index"]):interpret(data, x["windows"]) for x in experiments})


def validate(record):
    check_hashes(record, FILES)
    ex = record["experiments"]
    require(record["plan"]==PLAN and [x["index"] for x in ex]==PLAN["ids"], "Protocol")
    require(summarize(record["inputs"], ex)==record["summary"], "Firm summary")
    cases = read(bc.OUT)["cases"]
    first = cases[PLAN["ids"][0]]["case"]
    ref = read(bc.grid.OUT)["cases"][PLAN["reference"]]
    require(first==dict(ref["design"], early_second=0) and ref["id"]==26, "R26")
    require(cases[16]["case"]==dict(first, early_second=.25), "Two-month variant")
    for x in ex:
        base = cases[x["index"]]
        require([v["tau"] for v in x["trials"]]==PLAN["levels"] and
                list(x["windows"])==list(map(str, PLAN["windows"])), "Grid")
        for lo, hi in x["windows"].values():
            require(0 < lo <= hi < 1, "Window order")
            require(lo >= record["summary"]["broad45"]["low"] and
                    hi <= record["summary"]["broad45"]["high"], "Outside loose chamber")
        for v in x["trials"]:
            t = v["tau"]
            close(v["routing"], transform(base["case"], t)["routing"])
            close(v["matching_coverage"], coverage(.5, t, 0.))
            close(v["client_per_q"], 2*t*base["anchor"]["customer"])
            close(v["original_peak"], base["raw"]["peak"], 1e-9)
            require(v["original_fail"]==base["raw"]["failed"]==16, "Keep nonlinear failures")
            require(v["guard"] > 0 and max(v["identity"], v["ledger"]) < PLAN["identity_tolerance"]
                    and max(v["policy"], v["response"], v["anchor"]) < PLAN["policy_tolerance"],
                    "Companion mismatch")
            require((t==.5 and max(v["changed_client_toll_fee"])==0) or
                    (t>.5 and min(v["changed_client_toll_fee"])>0), "Ownership or fee")
    return record


def run(out, sample):
    home = private_directory(out)
    paths = []
    cases = read(bc.OUT)["cases"]
    ex = [experiment(cases[index], paths) for index in PLAN["ids"]]
    audit = dict(sha256_lf=fingerprints(FILES), plan=PLAN, inputs=sample, experiments=ex,
                 summary=summarize(sample, ex))
    return finish(home, validate(audit), {"witnesses.csv":paths})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ["owner", "buyer", "reply", "out"]:
        cli.add_argument("--"+key, type=Path)
    cli.add_argument("--publish", action="store_true")
    cmd = cli.parse_args()
    files = [cmd.owner, cmd.buyer, cmd.reply]
    if cmd.out:
        require((all(files) or not any(files)) and (all(files) or not cmd.publish),
                "Specify --owner --buyer --reply together to republish")
        inputs = extract(*files) if all(files) else validate(read(OUT))["inputs"]
        result = run(cmd.out, inputs)
        if cmd.publish:
            write_json(OUT, result)
    else:
        require(not any(files) and not cmd.publish, "Specify --out")
        result = validate(read(OUT))
    print(result["summary"])
