"""#867. Ex post timing of one published notice on two unchanged contracts."""
import argparse
from math import isfinite, log
from pathlib import Path

from . import dispatch_industry_curve_move as move, dispatch_industry_finance as finance
from .record import ROOT, VERIFY, digest, fingerprints, mapped, read, require, rows

basis = finance.basis
strip = finance.strip
REG = ROOT / "references/lc_evidence_dispatch_industry_notice_20261229.json"
PUBLIC = VERIFY / REG.name
SURVEY = ROOT / "data/catalog/20261228_scheduling/sources.csv"
SPRING = ROOT / "data/catalog/20261228_spring/sources.csv"
FILES = list(dict.fromkeys([
    *finance.FILES, finance.PUBLIC, move.REG, move.PUBLIC, Path(move.__file__).resolve(),
    REG, SURVEY, SPRING, Path(__file__).resolve(), ROOT / "tests/test_lc_dispatch_industry_notice.py",
]))
DAYS = ("2025-12-12", "2025-12-31", "2026-01-05", "2026-01-16")
CODES = ("LC2602", "LC2603")
NOTICE = "2025-12-31 17:25"
SEG = dict(whole=[0,3], pre=[0,1], post=[1,3], first=[1,2], rest=[2,3])
TERMS = ("common", "shape")
TOL = 1.e-12


def signature():
    r = read(REG)
    require(r["id"] == 867 and tuple(r["days"]) == DAYS and tuple(r["contracts"]) == CODES
            and r["segments"] == SEG and r["notice"] == NOTICE and tuple(r["marks"]) == strip.MARKS,
            "Fixed notice calendar and codes")
    prior = r["frozen_private"]
    curve = read(strip.curve.OUT)
    require(curve["local_sha256"]["strip.csv"] == prior["361"]
            and read(finance.PUBLIC)["private"] == prior["825"]
            and read(move.PUBLIC)["private"] == prior["860"], "Registered private anchors")
    return basis.canonical(fingerprints(FILES))


def calendar(dates):
    require(dates == sorted(set(dates)), "Strict session order")
    dec, jan = [[d for d in dates if d[:7] == m] for m in ("2025-12", "2026-01")]
    require(min(len(dec),len(jan)) >= 10 and (dec[9],dec[-1],jan[0],jan[9]) == DAYS,
            "Two unchanged tenth sessions and consecutive sessions around the notice")
    return {k: dates.index(DAYS[j])-dates.index(DAYS[i]) for k,(i,j) in SEG.items()}


def quality(block):
    require(tuple(block) == DAYS and all(tuple(v["code"] for v in pair) == CODES
            for pair in block.values()), "Dated contracts cannot rotate")
    def flags(v):
        missing = v["vol"] == ""
        if missing:
            require(all(v[k] == "" for k in ("interest","close","settle","in_range")),
                    "Missing #361 leg")
            return ["missing"]
        require(all(isfinite(v[k]) for k in ("vol","interest","close","settle"))
                and min(v["vol"],v["interest"]) >= 0 and min(v["close"],v["settle"]) > 0
                and v["in_range"] in (0,1), "Original bar checks")
        return [k for k,bad in (("zero_volume",not v["vol"]), ("zero_interest",not v["interest"]),
                                ("outside",not v["in_range"])) if bad]
    return [[flags(v) for v in pair] for pair in block.values()]


def _usable(flags, mark, i, j):
    return all(f == "outside" and mark == "close"
               for d in (i,j) for leg in flags[d] for f in leg)


def decompose(block, mark):
    require(mark in strip.MARKS, "Two registered daily marks")
    flags = quality(block)
    values = {}
    for k,(i,j) in SEG.items():
        if not _usable(flags,mark,i,j):
            values[k] = None
            continue
        a,b = (v[mark] for v in block[DAYS[i]])
        c,d = (v[mark] for v in block[DAYS[j]])
        near,far = log(c/a),log(d/b)
        values[k] = dict(near=near, far=far, common=(near+far)/2, shape=far-near)
        require(abs(far-near-log((d/c)/(b/a))) < TOL, "Calendar spread identity")
    for u,v,w in (("pre","post","whole"), ("first","rest","post")):
        if all(values[k] is not None for k in (u,v,w)):
            require(all(abs(values[u][t]+values[v][t]-values[w][t]) < TOL for t in values[w]),
                    "Components must telescope")
    return values


def sign(x):
    return int(x > TOL)-int(x < -TOL)


def summarize(values):
    result = {}
    for term in TERMS:
        den = values["whole"]
        result[term] = {}
        for k,v in values.items():
            if v is None:
                result[term][k] = None
            else:
                fraction = v[term]/den[term] if den and sign(den[term]) else None
                result[term][k] = dict(direction=sign(v[term]), share=fraction)
    return result


def evidence(lab, edition):
    folder = lab / "夜间_20261229/盐厂事件"
    frozen = read(REG)["frozen_private"]
    for tag,name in (("review","取证说明.md"), ("review_code","复核.py")):
        require(digest(folder/name) == frozen[tag], "Signed private source review")
    source = mapped(rows(folder/"来源.csv",frozen["sources"]), "代码")
    dose = rows(folder/"剂量边界.csv",frozen["quantities"])
    study = lab.parent.parent
    def path(k):
        p = (study / source[k]["相对工作稿"]).resolve()
        require(p.is_relative_to(study) and digest(p) == source[k]["SHA256"], "Original source "+k)
        return p
    hashes = {k:digest(path(k)) for k in source}
    for catalog,keys in ((SURVEY,("lc202511","lc202512","lc202601","lc202602")),
                         (SPRING,("sinomine0105","sm26"))):
        index = mapped(rows(catalog),"id")
        for k in keys:
            row = index[k]
            require(hashes[k] == row["sha256"] and source[k]["网址"] == row["url"]
                    and source[k]["文件时间或报告日"] == row.get("published",row.get("issue")),
                    "Dated catalog source")
    plan = mapped(rows(path("首发对照")),"month")["2026-01"]
    steel = mapped(rows(path(edition+"steel_plan.csv")),"month")
    jan = steel["2026-01"]
    require(jan["plan_time"] == plan["plan_published"] == source["lc202512"]["文件时间或报告日"] == NOTICE
            and jan["release"] == plan["actual_published"] == source["lc202601"]["文件时间或报告日"]
            == "2026-01-31 21:47" and jan["prior_matches_previous"] == "1"
            and plan["plan_next_strict_session"] == DAYS[2] and plan["tenth_session"] == DAYS[3],
            "Pre-month plan versus subsequent report")
    for k,v in (("lc202512","plan"),("lc202601","actual")):
        require(hashes[k+"-同文复核"] == plan[v+"_html_sha256"] and source[k]["网址"] == plan[v+"_url"],
                "Do not count alternate captures as another survey")
    q,h,b,eq,eh,eb = [float(plan[k+"_t"]) for k in ("actual","plan","prior","actual_half",
                                                     "plan_half","prior_half")]
    require([float(jan[k]) for k in ("actual","plan","prior","half","plan_half")]
            == [q,h,b,eq,eh] and float(steel["2025-12"]["half"]) == eb,
            "Same steel survey and display resolutions")
    require(len(dose) == 6 and all(r["归于检修损失吨未知"] == "" for r in dose),
            "No single-line quantity assigned")
    intervals = []
    for r,(x,y,w) in zip(dose[:3],((h,b,eh+eb),(q,b,eq+eb),(q,h,eq+eh)),strict=True):
        lo,hi = x-y-w,x-y+w
        require([float(r[k]) for k in ("现项吨","对照吨","差吨","仅显示精度差下界吨","仅显示精度差上界吨")]
                == [x,y,x-y,lo,hi], "Rebuild aggregate display intervals")
        intervals.append(sign(lo) if sign(lo)==sign(hi) else 0)
    require([r["代码"] for r in dose[3:]] == ["F178","F189","F201"]
            and all(DAYS[3] < source[k]["文件时间或报告日"] for k in ("F178","F185","F187","F189","F201"))
            and source["sinomine0105"]["文件时间或报告日"] == DAYS[2], "Distinct report dates")
    conflict = []
    last = None
    for r in dose[3:]:
        x,y,change,printed,rebuilt = [float(r[k]) for k in ("现项吨","对照吨","差吨","原报周环比百分数",
                                                           "重算周环比百分数")]
        require((last is None or last==y) and x-y==change and round(100*change/y,1)==rebuilt,
                "Weekly series linked by tonnes only")
        last = x
        conflict.append(printed != rebuilt)
    return dict(sources=len(hashes), source_bundle=basis.canonical(hashes),
                survey_signs=intervals, weekly_rate_conflicts=conflict, linked_line_tonnes=False)


def load(lab,edition):
    dates,bars,panel = strip._sources(lab.parent.parent,edition)
    spans = calendar(dates)
    raw = {d:[strip._leg(bars,d,c) for c in CODES] for d in DAYS}
    f825 = basis.folder(lab)/f"finance{edition}.json"
    f860 = lab / f"夜间_20261229/曲线共变/私人{edition}.json"
    anchor = read(REG)["frozen_private"]
    require(digest(f825)==anchor["825"] and digest(f860)==anchor["860"], "Signed nominal archives")
    levels = read(f825)["levels"]
    for d,rank in ((DAYS[0],10),(DAYS[2],1),(DAYS[3],10)):
        prior = panel[d[:7],rank]
        level = next(z for z in levels[str(rank)] if z["month"] == d[:7])
        start = 2 if d == DAYS[0] else 1
        require(level["day"] == prior["day"] == d and level["legs"][start-1:start+1] == raw[d]
                and all(str(v[k])==prior[k+str(i)] for i,v in enumerate(raw[d],start)
                        for k in ("code","close","settle","vol","interest","in_range")),
                "Exactly matching #825 and #361 legs")
    market = read(f860)["markets"]
    segments = {}
    for mark in strip.MARKS:
        segments[mark] = decompose(raw,mark)
        whole = segments[mark]["whole"]
        target = market[mark]["2026-01"]["nominal"]
        require(len(target)==2 and whole is not None and
                all(abs(whole[t]-x)<TOL for t,x in zip(("near","far"),target,strict=True)),
                "Match both #860 nominal legs")
    return dict(sessions=spans, quotes=raw, segments=segments)

def ancestors():
    finance.verify(read(finance.PUBLIC))
    move.verify(read(move.PUBLIC))
    old = strip.curve.validate(read(strip.curve.OUT))
    return dict(curve361=old["coverage"], strip825=read(finance.PUBLIC)["coverage"])


def verify(packet):
    require(packet["id"]==867 and packet["code"]==signature()
            and packet["upstream"]==ancestors() and len(bytes.fromhex(packet["private"]))==32
            and packet["checksum"]==basis.canonical({k:v for k,v in packet.items() if k!="checksum"}),
            "Public source and receipt signature")
    e = packet["evidence"]
    require(e["sources"]==21 and len(bytes.fromhex(e["source_bundle"]))==32
            and e["survey_signs"]==[-1,-1,1] and e["weekly_rate_conflicts"]==[False,True,False]
            and e["linked_line_tonnes"] is False, "Signed qualitative review and quantity checks")
    n,flags = packet["sessions"],packet["flags"]
    require(n["whole"]==n["pre"]+n["post"] and n["post"]==n["first"]+n["rest"]==10
            and n["first"]==1 and n["pre"]>0 and len(flags)==4 and all(len(v)==2 for v in flags)
            and set(packet["marks"])==set(strip.MARKS), "Fixed trade clocks")
    for mark,data in packet["marks"].items():
        require(set(data)==set(TERMS),"Both components required")
        for v in data.values():
            require(v.keys()==SEG.keys() and v["whole"] is not None, "Preserve all segments")
            den = v["whole"]["direction"]
            for k,(i,j) in SEG.items():
                row = v[k]
                require((row is not None)==_usable(flags,mark,i,j), "Flagged endpoint eligibility")
                if row is None:
                    continue
                s,f = row["direction"],row["share"]
                require(s in (-1,0,1) and ((not den and f is None) or
                        (den and isfinite(f) and (not s or s*den*f>0))), "Signed net share")
            if den:
                require(v["whole"]["share"]==1., "Net normalization")
                for a,b,c in (("pre","post","whole"), ("first","rest","post")):
                    if all(v[k] for k in (a,b,c)):
                        require(abs(v[a]["share"]+v[b]["share"]-v[c]["share"]) < 1.e-8,
                                "Nested intervals reconcile")
    return packet["marks"]


def compute(lab,edition):
    require(edition in ("A","B") and lab.is_absolute() and not lab.resolve().is_relative_to(ROOT),
            "Private A/B workspace")
    code = signature()
    upstream = ancestors()
    evidence_checks = evidence(lab,edition)
    detail = load(lab,edition)
    folder = lab/"夜间_20261229/盐厂事件/公告对照867"
    require(folder.resolve().is_relative_to(lab.resolve()), "Private subfolder")
    p = folder/f"原表{edition}.json"
    basis.seal(p,detail)
    packet = dict(id=867,code=code,upstream=upstream,private=digest(p),evidence=evidence_checks,
                  flags=quality(detail["quotes"]),sessions=detail["sessions"],
                  marks={k:summarize(v) for k,v in detail["segments"].items()})
    packet["checksum"] = basis.canonical(packet)
    verify(packet)
    basis.seal(folder/f"核对{edition}.json",packet)
    if edition=="B":
        require(read(folder/"核对A.json")==packet and digest(folder/"原表A.json")==digest(p),
                "Both private editions agree")
    return packet


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lab",type=lambda p:Path(p).resolve())
    parser.add_argument("--edition",choices=("A","B"))
    parser.add_argument("--publish",action="store_true")
    a=parser.parse_args()
    require((a.lab is None)==(a.edition is None) and (not a.publish or a.edition=="B"),
            "Publication requires both private editions")
    packet = compute(a.lab,a.edition) if a.lab else read(PUBLIC)
    print(verify(packet))
    if a.publish:
        basis.seal(PUBLIC,packet)
