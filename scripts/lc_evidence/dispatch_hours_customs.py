"""#903. Conditional timing bounds for finished lithium carbonate trade."""
from argparse import ArgumentParser
from datetime import date
from pathlib import Path

import numpy as np

from . import dispatch_hours_pickup as pickup
from . import dispatch_hours_use as use
from .dispatch_hours_ore import canonical
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json


REG = ROOT / "references/lc_evidence_dispatch_hours_customs_20261230.json"
PUBLIC = VERIFY / REG.name
FILES = [REG, Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_hours_customs.py",
         ROOT / "docs/903_lc_dispatch_hours_customs.md",
         pickup.REG, pickup.PUBLIC, use.REG, use.PUBLIC, pickup.table.PUBLIC,
         pickup.trade.s.INDEX, pickup.trade.s.RECEIPT,
         ROOT / "scripts/lc_evidence/dispatch_hours_ore.py"]
A, TOL = .99, 1.e-6
SCENARIOS = {
    "baseline": ("original",""),
    "within_import": ("within","i"),
    "within_export": ("within","x"),
    "within_both": ("within","ix"),
    "adjacent_import": ("adjacent","i"),
    "adjacent_export": ("adjacent","x"),
    "adjacent_both": ("adjacent","ix"),
}
UPPER_ROWS = {"x": (8,14), "i": (10,16)}
GROUPS = ("five_early","five_late","two_early","two_late")


def shift(month, offset):
    year, m = map(int, month.split("-"))
    year, m = divmod(12*year+m-1+offset,12)
    return date(year,m+1,1).strftime("%Y-%m")


def cap_scenarios(original, outside):
    """Individual month caps and a shared unweighted cap for each flow."""
    for panel in (original,outside):
        if panel is not None:
            require(set(panel) == {"i","x"} and
                    all(np.asarray(v).shape == (2,) and np.isfinite(v).all() and
                        (np.asarray(v) >= 0.).all() for v in panel.values()),
                    "Two nonnegative observed gross caps by direction")
    starting = {k:(np.asarray(v,float),sum(v)) for k,v in original.items()}
    require(outside is None or set(outside) == set(original), "Both exterior months are observed")
    out = {}
    for name,(timing,flows) in SCENARIOS.items():
        if timing == "adjacent" and outside is None:
            out[name] = None
            continue
        allowed = starting.copy()
        for k in flows:
            base = starting[k][1]
            extra = np.asarray(outside[k],float) if timing == "adjacent" else np.zeros(2)
            allowed[k] = (base+extra,base+extra.sum())
        out[name] = allowed
    return out


def pickup_halfspaces(rows, caps, baseline, anchor, unlimited=False):
    """Widen the four gross upper rows and add both shared gross constraints."""
    require(rows.ndim == 3 and rows.shape[1:] == (17,3) and anchor > 0,
            "Original retained pickup halfspaces")
    if unlimited:
        return np.delete(rows, [j for pair in UPPER_ROWS.values() for j in pair], axis=1)
    revised = rows.copy()
    blocks = [revised]
    for k,indices in UPPER_ROWS.items():
        cap,total = caps[k]
        prev,ps = baseline[k]
        if np.array_equal(cap,prev) and total == ps:
            continue
        for j,row in enumerate(indices):
            revised[:,row,0] += (cap[j]-prev[j])/anchor
        combined = rows[:,indices[0]]+rows[:,indices[1]]
        combined[:,0] += (total-ps)/anchor
        blocks.append(combined[:,None,:])
    return np.concatenate(blocks,axis=1)


def vertex_count(rows):
    """Check bounded two-share polygons by their two-edge intersections."""
    i,j = np.triu_indices(rows.shape[1],1)
    total = 0
    for start in range(0,len(rows),128):
        constant,left,right = rows[start:start+128].transpose(2,0,1)
        determinant = left[:,i]*right[:,j]-right[:,i]*left[:,j]
        valid = abs(determinant) > 1.e-15
        divisor = np.where(valid,determinant,1.)
        r = (right[:,i]*constant[:,j]-constant[:,i]*right[:,j])/divisor
        k = (constant[:,i]*left[:,j]-left[:,i]*constant[:,j])/divisor
        slacks = constant[:,None,:]+left[:,None,:]*r[:,:,None]+right[:,None,:]*k[:,:,None]
        total += int((valid & (slacks >= -1.e-10).all(axis=2)).any(axis=1).sum())
    return total


def discounted_trade(cap, total, retention=A):
    """Maximize retention*x1+x2, with 0<=xt<=cap[t] and x1+x2<=total."""
    require(0 <= retention <= 1 and len(cap) == 2 and min(cap) >= 0 and total >= 0,
            "Two monthly gross caps and one pooled cap")
    second = min(cap[1],total)
    first = min(cap[0],total-second)
    return retention*first+second


def use_bounds(x, h, caps):
    """Two single-month and one cumulative constraint, plus a common opening unit."""
    q,r,c = x[:,:3].T
    dq,dr,dc = h[:,:3].T
    lower_stock = r+c-dr-dc
    upper_stock = r+c+dr+dc
    exports,mexports = caps["x"]
    imports,mimports = caps["i"]
    lo = q[1:]-dq[1:]+A*lower_stock[:2]-upper_stock[1:]-exports
    hi = q[1:]+dq[1:]+A*upper_stock[:2]-lower_stock[1:]+imports
    whole_lo = (A*A*lower_stock[0]-upper_stock[2]+A*(q[1]-dq[1])+q[2]-dq[2]
                -discounted_trade(exports,mexports))
    whole_hi = (A*A*upper_stock[0]-lower_stock[2]+A*(q[1]+dq[1])+q[2]+dq[2]
                +discounted_trade(imports,mimports))
    return np.r_[lo,whole_lo],np.r_[hi,whole_hi],q[0]-dq[0],q[0]+dq[0]


def use_addresses(flow, bounds):
    """Keep one unit and both months on the same retained history."""
    lo,hi,q0,q1 = bounds
    require(flow.ndim == 2 and flow.shape[1] == 2 and (flow > 0).all() and
            0 < q0 <= q1 and (lo <= hi+TOL).all(),
            "Original positive two-month use and common opening scale")
    use_by_segment = np.column_stack((flow,A*flow[:,0]+flow[:,1]))
    lower = np.maximum(q0,(lo/use_by_segment).max(axis=1))
    upper = np.minimum(q1,(hi/use_by_segment).min(axis=1))
    return lower <= upper+TOL


def sources(lab):
    study = lab.parent.parent
    table_ref = read(pickup.table.REG)
    editions = pickup.table.records(study,table_ref)
    five = {row["cover"]:{d:dict(i=m["M"]+.5,x=m["X"]+.5) for d,m in table.items()}
            for row,table in zip(table_ref["reports"],editions,strict=True)}
    records = pickup.trade._load(study / "Agent" / "公开数据补采_20261227")
    two = {d:dict(i=float(q.main["import"].band.upper),x=float(q.main["export"].band.upper))
           for d,q in records.items()}
    return five,two


def external_months(caps, dates):
    if any(d not in caps for d in dates):
        return None
    return {k:[caps[d][k] for d in dates] for k in UPPER_ROWS}


def ancestry():
    p,u = read(pickup.PUBLIC),read(use.PUBLIC)
    pickup.verify(p)
    use.verify(u)
    return p,u


def custody(lab, edition, verified_pickup):
    home = lab / "结构续验_20261230"
    batch = home / "批次"
    picked = batch / edition
    pick_plan = read(pickup.REG)["private"]
    cross = batch / "crosscheck.json"
    idx = picked / "sha256.json"
    batch_receipt = read(idx)
    require(digest(batch/"事前登记.md") == pick_plan["plan"] and
            digest(cross) == pick_plan["certificates"] and
            digest(idx) == read(cross)["editions"]["AB".index(edition)] and
            digest(picked/"summary.json") == batch_receipt["summary.json"] == pick_plan["summary"] and
            digest(picked/"domain.npz") == batch_receipt["domain.npz"],
            "Original #893 two-month archive")
    consumed = home / "合计用料"
    folder = consumed / edition
    use_files = dict(plan=consumed/"事前登记.md", index=folder/"sha256.json",
                     march=folder/"march.json", cross=consumed/"cross.json")
    require({k:digest(p) for k,p in use_files.items()} == read(use.REG)["private"],
            "Original #897 registered edition and fingerprints")
    record = read(use_files["index"])
    crosscheck = read(use_files["cross"])
    require(digest(folder/"details.json") == record["summary"] == crosscheck["main"] and
            digest(folder/"witness.npz") == record["points"] and
            digest(consumed/"required.py") == record["program"] and
            record["sources"] == batch_receipt["summary.json"] and
            record["module"] == verified_pickup["code"],
            "Original consistent use and batch addresses")
    return read(picked/"summary.json")["rows"], read(folder/"details.json"), batch_receipt, record


def calculate_window(key, item, screened, geometry, archive, source):
    day,_ = key.split("_")
    info = item["source"]
    x,h = np.asarray(info["x"]),np.asarray(info["h"])
    first_month,second_month = info["dates"][1:]
    require(day == first_month and info["dates"][0] == shift(day,-1) and shift(day,1) == second_month
            and screened["early"] == info["early"] and screened["common"] == info["common"],
            "Natural adjacency, same source, same stock print flag")
    # For #837/#615 the opening trade cells are placeholders; only target
    # months affect the original caps. Exterior months are read independently.
    start = {k:x[1:,j]+h[1:,j] for k,j in (("i",3),("x",4))}
    dates = (first_month,second_month)
    require(all(start[k][j] == source[d][k] for j,d in enumerate(dates) for k in start),
            "Same signed historical trade series in both target months")
    options = cap_scenarios(start, external_months(source,(shift(day,-1),shift(second_month,1))))
    baseline = options["baseline"]
    prefix = key+"_printed_"
    chosen = archive[prefix+"chosen"]
    flows = (archive[prefix+"used"]+archive[prefix+"contract"]-archive[prefix+"shift"])/chosen[:,None]
    base = use_bounds(x,h,baseline)
    require(len(flows) == len(geometry) and
            np.max(abs(flows-(base[0][:2]-archive[prefix+"low"])/base[-1])) < 1.e-10 and
            np.array_equal(use_addresses(flows,base),archive[prefix+"orig"]), "Same #897 use addresses")
    result = dict(same_print=info["common"], pickup={}, total_use={})
    for name,value in options.items():
        if value is None:
            result["pickup"][name] = result["total_use"][name] = None
        else:
            result["pickup"][name] = vertex_count(pickup_halfspaces(geometry,value,baseline,x[0,0]))
            result["total_use"][name] = int(use_addresses(flows,use_bounds(x,h,value)).sum())
    result["pickup"]["unlimited"] = vertex_count(
        pickup_halfspaces(geometry,baseline,baseline,x[0,0],unlimited=True))
    require(result["pickup"]["baseline"] == item["print_outer"]["n"] and
            result["total_use"]["baseline"] == screened["printed"]["joint"],
            "Exactly the frozen two checks before the sensitivity")
    return result


def recheck_prior_result(output, prior_window):
    """Ensure the new implementation reproduces every previously sealed count."""
    for key, new, old in (("pickup",output["pickup"],prior_window["a893"]),
                          ("total_use",output["total_use"],prior_window["a897"])):
        for scenario,count in new.items():
            earlier = old["no_upper_bounds" if scenario == "unlimited" else scenario]
            if key == "total_use" and earlier is not None:
                earlier = earlier["count"]
            require(count == earlier, "Reproduce every previously sealed address count")


def edition(lab, name, old, sources_by_print, verified_pickup):
    records, screens, batch, use_receipt = custody(lab,name,verified_pickup)
    base = lab / "结构续验_20261230"
    require(old["pickup"] == batch and old["use"] == use_receipt and
            set(screens) == set(old["windows"]), "Same signed cases and archives")
    full = {g:[] for g in GROUPS}
    five,two = sources_by_print
    with np.load(base/"批次"/name/"domain.npz",allow_pickle=False) as geometry, \
            np.load(base/"合计用料"/name/"witness.npz",allow_pickle=False) as archive:
        for key,s in screens.items():
            day,scope = key.split("_")
            item = records[day][scope]
            stock = item["source"]
            old_window = old["windows"][key]
            require(stock["dates"] == old_window["dates"] and s["early"] == old_window["early"]
                    and scope == old_window["own_scope"], "Same published-history selection")
            result = calculate_window(key,item,s,geometry[key+"_print_outer"],archive,
                                      five[stock["tag"]] if scope == "five" else two)
            require((result["pickup"]["adjacent_both"] is not None) == old_window["external_available"],
                    "No exterior gap has been filled")
            recheck_prior_result(result,old_window)
            full[scope+("_early" if s["early"] else "_late")].append(result)
    return full


def cell(values):
    return dict(evaluated=sum(x is not None for x,m in values),
                evaluated_same_stock_print=sum(x is not None and m for x,m in values),
                passing=sum(bool(x) for x,m in values),
                passing_same_stock_print=sum(bool(x) and m for x,m in values))


def summarize(groups):
    published = {}
    for g,rows in groups.items():
        published[g] = {}
        for mode in ("pickup","total_use"):
            fields = (*SCENARIOS,"unlimited") if mode == "pickup" else tuple(SCENARIOS)
            published[g][mode] = {s:cell([(r[mode][s],r["same_print"]) for r in rows]) for s in fields}
    result = dict(groups=published)
    rows = [row for group in groups.values() for row in group]
    for mode in ("pickup","total_use"):
        failed = [r[mode]["adjacent_both"] for r in rows if not r[mode]["baseline"]]
        result[mode+"_prior_failures"] = dict(outside_missing=failed.count(None),
                                             still_failing=failed.count(0),
                                             newly_supported=sum(bool(n) for n in failed),
                                             newly_supported_addresses=sum(n or 0 for n in failed))
    return result


def plan():
    registration = read(REG)
    require(registration["id"] == 903 and tuple(registration["samples"]) == GROUPS and
            tuple(registration["scenarios"]) == tuple(SCENARIOS), "Registered samples and scenarios")
    return registration


def prior_archive(lab, registration):
    private = (lab / "结构续验_20261230" / "贸易边界").resolve()
    require(not private.is_relative_to(ROOT), "Private archive stays outside the repository")
    receipt = private / "签收.json"
    path = private / "复核核签.json"
    require(digest(receipt) == registration["private_receipt"] and
            digest(path) == registration["private_replay"] and
            digest(private/"登记.md") == registration["prior_registration"],
            "Respect the registered private release")
    signed,old = read(receipt),read(path)
    require(old["protocol"] == registration["prior_registration"] and
            signed["files"][path.name] == registration["private_replay"] and
            old["identical_editions"] == signed["editions"] == 2 and signed["windows"] == 31,
            "Original double replay attested")
    return old


def compute(lab):
    lab = lab.resolve()
    before = fingerprints(FILES)
    registration = plan()
    p,u = ancestry()
    old = prior_archive(lab,registration)
    require(old["pickup_signature"] == p["code"], "Previously released pickup code")
    lineage = dict(table741=digest(pickup.table.PUBLIC),trade615_index=digest(pickup.trade.s.INDEX),
                   trade615_receipt=digest(pickup.trade.s.RECEIPT))
    require(lineage == old["trade_source_receipts"], "Identical trade and table receipts")
    tables = sources(lab)
    a,b = (edition(lab,e,old,tables,p) for e in "AB")
    require(a == b and fingerprints(FILES) == before, "Two exact replays, stable sources")
    aggregate = summarize(a)
    return dict(id=903, sha256_lf=before, editions=2,
                provenance={k:registration[k] for k in ("prior_registration","private_receipt","private_replay")},
                ancestors=dict(pickup=p["code"],total_use=u["code"],**lineage),
                aggregate=aggregate, aggregate_sha256=canonical(aggregate))


def verify(result):
    registration = plan()
    p,u = ancestry()
    require(set(result) == {"id","sha256_lf","editions","provenance","ancestors","aggregate","aggregate_sha256"}
            and result["id"] == 903 and result["editions"] == 2 and result["sha256_lf"] == fingerprints(FILES)
            and result["provenance"] == {k:registration[k] for k in ("prior_registration","private_receipt","private_replay")}
            and result["ancestors"] == dict(pickup=p["code"],total_use=u["code"],
                    table741=digest(pickup.table.PUBLIC),trade615_index=digest(pickup.trade.s.INDEX),
                    trade615_receipt=digest(pickup.trade.s.RECEIPT)), "Portable signatures")
    a = result["aggregate"]
    require(set(a) == {"groups","pickup_prior_failures","total_use_prior_failures"} and
            set(a["groups"]) == set(GROUPS) and canonical(a) == result["aggregate_sha256"],
            "Aggregate-only public schema")
    for g,z in a["groups"].items():
        expected = registration["samples"][g]
        require(set(z) == {"pickup","total_use"}, "Both frozen ledgers")
        tag = g.replace("_late","_remaining")
        scope,label = tag.split("_")
        for mode,w in z.items():
            fields = (*SCENARIOS,"unlimited") if mode == "pickup" else tuple(SCENARIOS)
            require(set(w) == set(fields), "Complete registered sensitivities")
            for name,c in w.items():
                require(set(c) == {"evaluated","evaluated_same_stock_print","passing","passing_same_stock_print"}
                        and all(type(v) is int and v >= 0 for v in c.values()),
                        "Aggregate counts, no dates or raw quantities")
                n,m,k,l = (c[s] for s in ("evaluated","evaluated_same_stock_print",
                                          "passing","passing_same_stock_print"))
                require(m <= min(n,expected["same_stock_print"]) and n <= expected["windows"]
                        and l <= min(k,m) and k-l <= n-m, "Retain same-print subsets")
                if name.startswith("adjacent"):
                    require(n == w["adjacent_both"]["evaluated"] and
                            m == w["adjacent_both"]["evaluated_same_stock_print"] and
                            k <= w["adjacent_both"]["passing"], "Require both exterior months")
                else:
                    require(n == expected["windows"] and m == expected["same_stock_print"]
                            and k >= w["baseline"]["passing"], "No missing window in the two-month replay")
            initial = (p["samples"][scope][label]["passes"]["print_outer"] if mode == "pickup"
                       else u["samples"][tag+"_printed"]["pass_windows"])
            require(w["baseline"]["passing"] == initial, "Preserve previous verification")
    for mode in ("pickup","total_use"):
        f = a[mode+"_prior_failures"]
        require(set(f) == {"outside_missing","still_failing","newly_supported","newly_supported_addresses"}
                and all(type(v) is int and v >= 0 for v in f.values())
                and f["newly_supported_addresses"] >= f["newly_supported"] and
                bool(f["newly_supported_addresses"]) == bool(f["newly_supported"]),
                "Bookkeep the originally rejected windows")
        initial_failures = sum(z[mode]["baseline"]["evaluated"]-z[mode]["baseline"]["passing"]
                               for z in a["groups"].values())
        require(f["outside_missing"] + f["still_failing"] + f["newly_supported"] == initial_failures,
                "Partition original failures without filling missing months")
    return dict(windows=31, editions=2, adjacent_prior_failures=a["total_use_prior_failures"])


def main():
    parser = ArgumentParser()
    parser.add_argument("--lab",type=Path)
    parser.add_argument("--publish",action="store_true")
    args = parser.parse_args()
    require(args.lab is not None or not args.publish, "Publication requires both private editions")
    result = compute(args.lab) if args.lab else read(PUBLIC)
    print(verify(result))
    if args.publish:
        if PUBLIC.exists():
            require(read(PUBLIC) == result, "Keep existing public receipt intact")
        else:
            write_json(PUBLIC,result)


if __name__ == "__main__":
    main()
