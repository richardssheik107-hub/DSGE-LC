"""#931. Same-quality quotation and buyer expenditure-share boundaries."""
import argparse
from hashlib import sha256
import json
from math import exp, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
from openpyxl import load_workbook

from . import dispatch_industry_archive as archive, dispatch_recipe_identity as original
from . import dispatch_recipe_scale as scale, live_demand as prices, usage, line_contract
from .delivery_previous_survey import month_offset
from .record import ROOT, VERIFY, digest, fingerprints, read, require, write_json

REG = ROOT/"references/lc_evidence_dispatch_clock_share_20261230.json"
PUBLIC = VERIFY/REG.name
COMPANY = VERIFY/"lc_evidence_line_contract_20261220.json"
FILES = list(dict.fromkeys([*archive.FILES,*original.FILES,original.PUBLIC,*scale.FILES,scale.PUBLIC,
                            *usage.FILES,prices.OUT,COMPANY,REG,Path(__file__).resolve(),
                            ROOT/"docs/931_lc_dispatch_clock_share.md",
                            ROOT/"tests/test_lc_dispatch_clock_share.py"]))
EPS=1e-10
CUT="2024-07"


def parameters(lab):
    source=read(original.PUBLIC)
    original.verify(source)
    old=read(scale.PUBLIC)
    scale.verify(old)
    pa,pb=(next(original.book.load(lab,ed))[1]["alpha_c"] for ed in "AB")
    require(np.array_equal(pa,pb) and (pa==.1).all(),"Actual signed contract-input power")
    p=dict(source["parameters"],c=float(pa[0]))
    require((p["s"],p["c"],p["n"],p["phi"],p["epsilon"])==(.15,.10,.60,.15,1.5),"Actual D coefficients")
    require(abs(p["s"]+p["c"]+p["n"]+p["phi"]-1.)<EPS,"Returns including fixed factor")
    a=p["epsilon"]+(1.-p["epsilon"])*p["n"]
    b=a+(1.-p["epsilon"])*p["s"]
    c=(1.-p["epsilon"])*p["c"]
    require(np.allclose([a,b,c],[1.2,1.125,-.05],atol=EPS,rtol=0.),"Original identity")
    amp=old["aggregate"]["model"]["lfp"]["scale"]
    band=exp(amp/b)
    return dict(**p,a=a,b=b,L_coefficient=c,sigma=amp,flex_growth_ceiling=band-1.,
                flex_fall_ceiling=1.-1./band,conditional_flex_price_elasticity=-a/b)


def quote_ratios(study,p,var):
    rows,n=usage.firm_rows()
    rates=usage.ranges(rows)
    lo,hi=rates["LFP"]
    file=prices.SRC["smm"]["file"]
    loc=study.parent.parent/"IC-DSGE"/"data"/file
    require(digest(loc)==prices.SRC["smm"]["sha256"]==read(archive.CORE)["sources"]["smm"]["sha256"],
            "The original #367 and #821 SMM file")
    cal=list(var["month"])
    with loc.open("rb") as fd:
        work=load_workbook(fd,read_only=True,data_only=False)
        try:
            sheet=work[prices.SRC["smm"]["price_sheet"]]
            source=prices.cells(sheet,3,{1:"日期",2:"碳酸锂（99.5%电池级/国产,元/吨）",
                                             16:"磷酸铁锂（动力型,元/吨）"},
                               4,2139,1,[2,16],cal)
        finally:
            work.close()
    v={}
    for i,m in enumerate(cal):
        a,b=map(fmean,zip(*(r for _,r in source[m]),strict=True))
        require(abs(a-var["p"][i])<1e-6,"Same signed carbonate monthly mean")
        ratio=a/b
        l,h=lo*ratio,hi*ratio
        cap=min(1.,p["s"]/l)
        v[m]=dict(salt_to_LFP_price=ratio,value=[l,h], cap_flex=cap,
                  near_zero_urgency_required_theta=[p["s"]/h,p["s"]/l],
                  all_prices_equal_share_possible=bool(l<=p["s"]+p["c"]<=h),
                  conditional_demand_u_rise=cap*p["flex_growth_ceiling"],
                  conditional_demand_u_fall=cap*p["flex_fall_ceiling"],
                  conditional_u_price_elasticity_abs=cap*abs(p["conditional_flex_price_elasticity"]))
    return v,[lo,hi],digest(loc)


def quant(x):
    return [float(v) for v in np.quantile(np.asarray(x),[0.,.5,1.])]


def compare(p,observed,orig):
    pairs=orig["month"].tolist()
    require(all(month_offset(a,1)==b for a,b in pairs),"Natural adjacent calendar")
    starts=[a for a,b in pairs]
    blocks={}
    for i,t in enumerate(starts):
        u=orig["x"][orig["offset"][i]:orig["offset"][i+1]]
        # Repeated first endpoints are mechanically identical across 8 children.
        require(np.array_equal(u[::8,0],u.reshape(-1,8,2,7)[:,0,0]),"Address strides")
        np.testing.assert_allclose(np.repeat(u[::8,0],8,axis=0),u[:,0],rtol=0.,atol=EPS)
        blocks[t]=(u[::8,0],t,"first")
    for i,t in enumerate(starts):
        u=orig["x"][orig["offset"][i]:orig["offset"][i+1]]
        blocks.setdefault(month_offset(t,1),(u[:,1],t,"second"))
    retain=[k for k in observed if k> CUT and k in blocks]
    require(len(retain)==13 and "2025-04" not in retain,"Original target overlap including the preceding March window")
    result={}
    for m in retain:
        branch,t,phase=blocks[m]
        f,L,P,pi=branch[:,:4].T
        theta=f/(f+L)
        wedge=pi/P
        require(min(wedge)>=1.-EPS,"Original D nonnegative marginal service")
        v_d=p["s"]/(theta*wedge)
        lower,upper=observed[m]["value"]
        q_min=theta*lower
        both_l,both_h=q_min*wedge,theta*upper*wedge
        hits=(both_l<=p["s"]+EPS) & (both_h>=p["s"]-EPS)
        possible=(q_min<=p["s"]+EPS)
        ek=p["a"]/p["b"]
        face=f>p["star"]
        e_f=ek*P/pi/(1+ek*p["k"]*f/pi*face)
        result[m]=dict(n=len(branch),window=t,phase=phase,theta=quant(theta),wedge=quant(wedge),
                       model_valued_salt=quant(v_d),min_implied_s=float(both_l.min()),
                       min_implied_s_no_urgency=float(q_min.min()),
                       any_zero_urgency=bool(np.any(possible)),all_zero_urgency=bool(np.all(possible)),
                       any_D_wedge=bool(np.any(hits)),all_D_wedge=bool(np.all(hits)),
                       admissible_fraction_proxy=float(possible.mean()),same_ratio_fraction=float(hits.mean()),
                       conditional_U_price_elasticity_abs=quant(e_f*theta))
    return result


def cash_facts():
    cert=read(VERIFY/"lc_evidence_line_contract_20261220.json")
    def find(obj):
        if isinstance(obj,dict):
            if "gross_revenue_share" in obj:
                return [obj["gross_revenue_share"]]
            return [a for value in obj.values() for a in find(value)]
        if isinstance(obj,list):
            return [a for value in obj for a in find(value)]
        return []
    s=find(cert)
    require(len(s)==4 and min(s)>0 and max(s)<1,"Verified four Andatech gross-to-net corrections")
    factors=[1/(1.-x) for x in s]
    # Stoichiometric conversion, no contractual prices or recovery filled.
    Li2O=2*6.94+15.999
    Li2CO3=2*6.94+12.011+3*15.999
    equiv=Li2CO3/Li2O
    return dict(anda_shares=s,anda_same_numerator_net_div_gross=factors,
                Li2O_to_LCE_max=equiv,SC6_per_LCE_at_perfect_recovery=1./(.06*equiv))


def describe(observed,evaluation):
    out={}
    for label,keys in (("early",[m for m in observed if m<=CUT]),
                       ("late",[m for m in observed if m>CUT]),
                       ("overlap",list(evaluation))):
        n=len(keys)
        out[label]=dict(n=n,value_endpoints=[quant([observed[m]["value"][j] for m in keys]) for j in (0,1)],
            common_price_25_feasible=sum(observed[m]["all_prices_equal_share_possible"] for m in keys),
            all_above_25=sum(observed[m]["value"][0]>.25 for m in keys),
            cap_flex=quant([observed[m]["cap_flex"] for m in keys]),
            conditional_demand_u_rise=quant([observed[m]["conditional_demand_u_rise"] for m in keys]),
            conditional_demand_u_fall=quant([observed[m]["conditional_demand_u_fall"] for m in keys]),
            abs_U_price_elasticity=quant([observed[m]["conditional_u_price_elasticity_abs"] for m in keys]))
    out["model"]=dict(n=sum(r["n"] for r in evaluation.values()),
                    counts=[sum(r[k] for r in evaluation.values()) for k in
                            ("any_zero_urgency","all_zero_urgency","any_D_wedge","all_D_wedge")],
                    mean_fraction=[float(np.mean([r[k] for r in evaluation.values()])) for k in
                                        ("admissible_fraction_proxy","same_ratio_fraction")],
                    model_theta_month_median=quant([r["theta"][1] for r in evaluation.values()]),
                    model_theta_two_pair_bounds=[min(r["theta"][0] for r in evaluation.values()),
                                                 max(r["theta"][2] for r in evaluation.values())],
                    model_valuation=quant([r["model_valued_salt"][1] for r in evaluation.values()]))
    return out


def run(lab,edition,p):
    study=lab.parent.parent
    var,ref=archive.load(study,edition)
    observed,coef,pin=quote_ratios(study,p,var)
    data=original.load(lab,edition)
    panel=compare(p,observed,data)
    return dict(observed=observed,coef=coef,workbook=pin,panel=panel,archive=ref["sha256"],
                summary=describe(observed,panel))



def common_fraction(s, c, n, fixed, lower, upper):
    """Necessary common-share frontier under each valuation assumption."""
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    require(lower.ndim == 1 and lower.size and lower.shape == upper.shape
            and np.all(np.isfinite(upper)) and np.all((lower > 0) & (lower <= upper)),
            "Positive and compatible quoted value ranges")
    require(min(s, c, n, fixed) > 0 and abs(s + c + n + fixed - 1) < EPS,
            "Original shares exhaust revenue")
    strongest = float(lower.max())
    theta_upper = min(1.0, s / strongest)
    exact_lower = s / float(upper.min())
    contract_floor = strongest * (1 - theta_upper)
    return dict(
        strongest_quote_lower=strongest,
        common_flex_upper=theta_upper,
        exact_spot_theta=[exact_lower, theta_upper],
        exact_spot_common_possible=exact_lower <= theta_upper + EPS,
        unrestricted_c_plus_n=1 - fixed - s,
        contract_floor_if_valued_at_least_spot=contract_floor,
        labor_ceiling_if_both_valued_at_least_spot=1 - fixed - strongest,
        original_contract_shadow_over_spot_upper=(
            c / contract_floor if contract_floor > 0 else None),
        original_both_floors_favourable_quote_factor=max(1.0, strongest / (s + c)),
    )


def tolerance(s, panel, grid):
    """Minimum favourable quote rescaling for a branch in one or all months."""
    require(s > 0 and panel, "Positive share and nonempty overlap")
    joint, each = grid["joint"], grid["each"]
    require(all(x >= 1 for x in [*joint, *each]), "Favourable factors")
    modes = {
        "zero_charge": "min_implied_s_no_urgency",
        "original_charge_ratio": "min_implied_s",
    }
    output = {}
    for mode, key in modes.items():
        required = [v[key] / s for v in panel.values()]
        first, all_months = min(required), max(required)

        def count(factor):
            return sum(float(value) <= factor + EPS for value in required)

        output[mode] = dict(
            first_all_joint_required=[max(1.0, first), max(1.0, all_months)],
            first_all_each_required=[sqrt(max(1.0, first)), sqrt(max(1.0, all_months))],
            joint_counts=[count(g) for g in joint],
            each_counts=[count(g * g) for g in each],
        )
    return output


def canonical(obj):
    msg = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                     separators=(",", ":"))
    return sha256(msg.encode("utf8")).hexdigest()


def legacy(lab, reg):
    expected = reg["archives"]
    candidates = [p for p in lab.glob("*/*/*/签收.json") if digest(p) == expected["result"]]
    require(len(candidates) == 1, "One authenticated prior private screen")
    result = candidates[0]
    require(digest(result.with_name("登记.md")) == expected["plan"]
            and digest(result.with_name("check.py")) == expected["script"],
            "Prior plan and script hashes")
    value = read(result)
    require(value["plan"] == expected["plan"] and value["script"] == expected["script"]
            and value["src926"] == digest(original.PUBLIC)
            and value["src928"] == digest(scale.PUBLIC), "Prior source links")
    return value


def minmax(values):
    return [float(min(values)), float(max(values))]


def summarize(p, result, accounts, grid):
    panel = result["panel"]
    lower, upper = zip(*(result["observed"][m]["value"] for m in panel), strict=True)
    frontier = common_fraction(p["s"], p["c"], p["n"], p["phi"], lower, upper)
    zero_charge = minmax([v["min_implied_s_no_urgency"] for v in panel.values()])
    original_charge = minmax([v["min_implied_s"] for v in panel.values()])
    counts = result["summary"]
    branch_theta = counts["model"]["model_theta_two_pair_bounds"]
    return dict(
        parameters=p,
        source_counts={k: counts[k]["n"] for k in ("early", "late", "overlap", "model")},
        engineering_rate=result["coef"],
        quoted_value_endpoints=counts["overlap"]["value_endpoints"],
        monthly_flex_upper=minmax([result["observed"][m]["cap_flex"] for m in panel]),
        original_branch_flex=branch_theta,
        original_branch_months_possible=dict(zero_charge=counts["model"]["counts"][0],
                                             original_charge=counts["model"]["counts"][2]),
        minimum_original_branch_flex_power=dict(zero_charge=zero_charge,
                                                original_charge=original_charge),
        labor_ceiling_keep_contract_power_and_fit_every_month=1-p["phi"]-p["c"]-zero_charge[1],
        original_all_input_power_fits_any_branch=(1-p["phi"]-p["n"] >= zero_charge[0]-EPS),
        common=frontier,
        grid=grid,
        tolerance=tolerance(p["s"], panel, grid),
        both_equal_spot_months_possible=sum(counts[k]["common_price_25_feasible"] for k in ("early","late")),
        gross_to_net_same_numerator=dict(n=len(accounts["anda_shares"]),
                                        factor=minmax(accounts["anda_same_numerator_net_div_gross"])),
    )


def compute(lab):
    reg = read(REG)
    before = fingerprints(FILES)
    old = legacy(lab, reg)
    p = parameters(lab)
    a, b = (run(lab, ed, p) for ed in "AB")
    accounts = cash_facts()
    require(a == b == old["report"] and p == old["params"] and accounts == old["others"],
            "Independent editions match each other and the private screen")
    aggregate = summarize(p, a, accounts, reg["grid"])
    require(before == fingerprints(FILES), "Public inputs stayed fixed during replay")
    return dict(id=931, source=before, aggregate=aggregate,
                aggregate_sha256=canonical(aggregate), private_sha256=canonical(a),
                upstream_sha256=dict(workbook=a["workbook"], archive=a["archive"],
                                     prior=reg["archives"]), editions=2, model_solves=0)


def verify(value):
    reg = read(REG)
    require(set(value) == {"id","source","aggregate","aggregate_sha256","private_sha256",
                            "upstream_sha256","editions","model_solves"}
            and value["id"] == 931 and value["editions"] == 2 and value["model_solves"] == 0
            and value["source"] == fingerprints(FILES) and len(bytes.fromhex(value["private_sha256"])) == 32,
            "Portable evidence and hashed source list")
    upstream = value["upstream_sha256"]
    require(set(upstream) == {"workbook","archive","prior"}
            and upstream["workbook"] == prices.SRC["smm"]["sha256"]
            and upstream["prior"] == reg["archives"], "Signed workbooks and earlier screen")
    a = value["aggregate"]
    require(canonical(a) == value["aggregate_sha256"] and a["grid"] == reg["grid"]
            and a["source_counts"] == dict(early=55, late=14, overlap=13, model=1280),
            "Aggregate fingerprint and original coverage")
    p = a["parameters"]
    lo, hi = a["quoted_value_endpoints"]
    expected = common_fraction(p["s"], p["c"], p["n"], p["phi"],
                               [lo[0], lo[2]], [float(hi[0]), max(hi[0], lo[2])])
    require(a["common"] == expected and a["monthly_flex_upper"][0] == expected["common_flex_upper"],
            "Common bounds follow from the extremal quotation endpoints")
    for mode in a["tolerance"].values():
        for key, factors in (("joint_counts", reg["grid"]["joint"]),
                             ("each_counts", [f*f for f in reg["grid"]["each"]])):
            count = mode[key]
            first, last = mode["first_all_joint_required"]
            require(len(count) == len(factors) and count == sorted(count)
                    and all(0 <= n <= 13 and (n > 0) == (f >= first - EPS)
                            and (n == 13) == (f >= last - EPS) for f,n in zip(factors,count,strict=True)),
                    "Price grid count and reversal thresholds")
    return a["source_counts"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--lab", type=Path)
    cli.add_argument("--publish", action="store_true")
    args = cli.parse_args()
    require(not args.publish or args.lab is not None, "Authorized files required to publish")
    value = compute(args.lab) if args.lab else read(PUBLIC)
    result = verify(value)
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC, value)
    elif args.lab and PUBLIC.exists():
        require(value == read(PUBLIC), "Reproduced the frozen public evidence")
    print("Validated #931", result)


if __name__ == "__main__":
    main()
