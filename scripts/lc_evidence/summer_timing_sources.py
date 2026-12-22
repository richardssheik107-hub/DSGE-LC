"""Provenance, publication dates and independent, post-period physical checks (§141)."""
from datetime import date, datetime
import re
from urllib.parse import urlparse

from .record import VERIFY, close, digest, read, require

SOURCES = VERIFY/"lc_evidence_summer_timing_sources_20261223.json"
# Earliest timed page archived for each item, or just the document date.
# Effective dates, surveys and later retrospective confirmations are separate.
EVENTS = {
    "april_report": ("smm4", "April survey", "2025-04"),
    "may_report": ("smm5", "May survey", "2025-05"),
    "retrofit": ("zknews", "proposed smelter retrofit start", "2025-06-27"),
    "june_report": ("smm6", "June survey", "2025-06"),
    "ore_review_discussed": ("july14", "discussion after close, original notice not obtained", None),
    "salt_order": ("zg", "stop notice received, stopped by disclosure", "2025-07-16"),
    "line_inspection": ("jt212", "planned start, exact dates not supplied", "2025-07-25"),
    "commission": ("risk2", "LC2509 transaction fee effective", "2025-07-25"),
    "open_limit": ("limit2", "LC2509 trade limit effective, hedge exemption", "2025-07-28"),
    "permit_deadline": ("jul24", "reported permit expiry date", "2025-08-09"),
    "pending": ("catljul", "IR meeting reported operations normal and renewal pending", "2025-07-30"),
    "conditional": ("smm7", "July survey and conditional August projection", "2025-07"),
    "salt_half": ("zgh1", "actual H1 rather than preliminary guidance", "2025-06"),
    "pre_expiry": ("augrisk", "expiry risk discussed, no confirmed shutdown", None),
    "field_report": ("catlauf", "Sunday report at the mine", "2025-08-10"),
    "confirmation": ("catl", "issuer reply relayed before trading, stoppage after expiry", None),
    "reported_instruction": ("catlsr", "retrospective report of issue date", "2025-07-07"),
    "inspection_end": ("jr", "maintenance completed, restart still prospective", None),
    "august_preliminary": ("smm8", "August industry report before month-end", "2025-08"),
    "salt_restart": ("zgoct", "confirmed after the comparison period", "2025-10-11"),
    "trial": ("zkjan", "trial start, not proof of exact prior stop", "2026-01-02"),
    "appraisal": ("yj", "retrospective filing, different mine", "2025-07-07"),
}
REUSED = ("jp", "jr")
SURVEY = [[-4, 2, 3], [11, 9, 7], [14, -8, -2], [19, -24, -12]]
# Company disclosures. Cumulative values at Q1, H1, Q3 in tonnes.
FIRMS = {
    "zangge": {"sources": ["zgq1", "zgh1", "zgq3"], "production": [2165, 5170, 6021],
               "sales": [1530, 4470, 4800], "preliminary_half": 5350, "suspension_days": 87},
    "lanke": {"sources": ["lkq1", "lkh1", "lkq3"], "production": [8500, 20000, 31600],
              "sales": [8100, 20600, 31500], "reported_end": [1500, 500, 1100]},
}
# Page 3, upper-right chart of the later bulletin. First column combines rolling
# and concentrated delivery. The second column is exchange-for-physicals.
DELIVERY = {"LC2505": [11237, 300], "LC2506": [4846, 2300], "LC2507": [15404, 3357],
            "LC2508": [10953, 2700], "LC2509": [16603, 2842]}


def catalogue():
    v = read(SOURCES)
    src = v["sources"]
    require(len(src) == 36 and all(key in src for key, _, _ in EVENTS.values()), "Source count")
    for k, item in src.items():
        u = urlparse(item["url"])
        require(u.scheme == "https" and u.hostname and not u.username and not u.password and
                item["status"] == 200 and len(item["sha256"]) == 64 and item["size"] > 1000 and
                item["file"] in (k+".pdf", k+".html"), "Source metadata")
        require(datetime.fromisoformat(item["accessed"]).date() >= date.fromisoformat(item["dated"][:10]),
                "Archive date")
        require(item["anchors"] and all(1 <= int(p) <= item["pages"] for p in item["anchors"]),
                "Page selection")
        if item["kind"] == "issuer":
            require(u.hostname in ("static.cninfo.com.cn", "disc.static.szse.cn") and
                    item["dated"] in u.path, "Issuer host or filing date")
    for k in ("yj", "lc2511"):
        require(str(src[k]["visual"]["page"]) in src[k]["anchors"], "Manual inspection")
    require({k: v["status"] for k, v in v["unavailable"].items()} ==
            {"gfex": "SSLError", "lc2508": 403, "jyl": 403, "jy14": 403}, "Access limitations")
    return src


def verify(folder):
    """Check captured bytes before text. The scanned appraisal was visually read."""
    import bs4
    import pypdfium2 as pdf
    src = catalogue()
    for k, d in src.items():
        path = (folder.parent/"厂线实量原件" if k in REUSED else folder)/d["file"]
        require(path.stat().st_size == d["size"] and digest(path) == d["sha256"], "Bytes "+k)
        if "visual" in d:
            mark = d["visual"]
            require(digest(folder/f"{k}{mark['page']}.png") == mark["sha256_png"], "Inspected image")
        if path.suffix == ".pdf":
            with pdf.PdfDocument(path) as book:
                require(len(book) == d["pages"], "Physical page count")
                for label, terms in d["anchors"].items():
                    page = book.get_page(int(label)-1)
                    text = page.get_textpage()
                    try:
                        value = re.sub(r"\s+", "", text.get_text_bounded())
                        require(all(t in value for t in terms) and (terms or k == "yj"), "Page "+k)
                    finally:
                        text.close()
                        page.close()
        else:
            html = bs4.BeautifulSoup(path.read_text(encoding="utf8"), "html.parser")
            body = re.sub(r"\s+", "", html.get_text(" ", strip=True))
            require(all(t in body for t in d["anchors"]["1"]), "HTML "+k)
    return src


def first_session(stamp, trading):
    """No evidence of an intraday release being public at the morning quote."""
    day = stamp[:10]
    before = len(stamp) == 16 and stamp[11:] < "09:00"
    require(len(stamp) in (10, 16) and datetime.fromisoformat(stamp), "Stamp")
    return next((t for t in trading if t > day or (before and t == day)), None)


def timeline(src, trading):
    out = {}
    for name, (entry, detail, refers_to) in EVENTS.items():
        stamp = src[entry]["dated"]
        session = first_session(stamp, trading)
        out[name] = dict(source=entry, release=stamp, first_full=session, refers_to=refers_to, note=detail)
    return out


def quarter(row):
    a, b, c = row
    return [b-a, c-b, c-2*b+a]


def companies():
    result = {}
    for name, a in FIRMS.items():
        p, s = [quarter(a[k]) for k in ["production", "sales"]]
        result[name] = dict(q2_q3_delta_output=p, q2_q3_delta_sales=s,
                            produced_less_sold=[x-y for x, y in zip(p[:2], s[:2])])
    j = FIRMS["zangge"]
    require(j["suspension_days"] == (date(2025, 10, 11)-date(2025, 7, 16)).days, "Reported duration")
    correction = j["preliminary_half"] - j["production"][1]
    result["preliminary_overstatement"] = correction
    result["spurious_extra_decline"] = 2*correction
    return result


def physical(panel):
    """Reach of the salt interruption. Conditional on comparable surveyed tonnes."""
    z = companies()
    g = z["zangge"]["q2_q3_delta_output"]
    blue = z["lanke"]["q2_q3_delta_output"]
    salt = [int(panel[f"2025-{m:02d}"]["salt_t"]) for m in range(4, 10)]
    aug = salt[3]-salt[4]
    quarter_loss = sum(salt[:3])-sum(salt[3:])
    require(min(aug, quarter_loss, g[1]) > 0 and g[2] < 0, "Reference quantities")
    # Each rounded Lanke cumulative disclosure may move by 50 tonnes.
    # Q3-Q2 is 1, -2, 1 in those values, so the radius is 200, not 100.
    radius = 4*50
    bound = max(0, -g[2])+max(0, -blue[2]+radius)
    return dict(july_aug_cover=g[1]/aug, july_aug_remaining=aug-g[1],
                july_aug_floor_with_rounding=aug-2*5-g[1],
                q2_q3_cover=-g[2]/quarter_loss, q2_q3_after_both=quarter_loss+g[2]+blue[2],
                q2_q3_floor_with_rounding=quarter_loss-6*5-bound,
                lanke_change_interval=[blue[2]-radius, blue[2]+radius])


def survey(panel):
    details = []
    for m, published in enumerate(SURVEY, 5):
        month, previous = f"2025-{m:02d}", f"2025-{m-1:02d}"
        for route, reported in zip(("sc", "mica", "salt"), published):
            key = route+"_t"
            current, old = [int(panel[t][key]) for t in [month, previous]]
            pct = 100*(current/old-1.)
            lo, hi = [100*((current+d)/(old-d)-1.) for d in (-5, 5)]
            details.append(dict(month=month, route=route, source="smm"+str(m), reported=reported,
                                later=pct, same_direction=pct*reported > 0,
                                overlap=lo <= reported+.5 and hi >= reported-.5))
    return dict(count=len(details), same_direction=sum(v["same_direction"] for v in details),
                outside=[v for v in details if not v["overlap"]]), details


def deliveries(warrants, sessions):
    require(DELIVERY["LC2507"] == [13884+1520, 3357], "July reconciliation")
    close(int(warrants["2025-07-14"]["total"]), 11204)
    close(int(warrants["2025-08-14"]["total"]), 21939)
    out = {}
    for k, (regular, efp) in DELIVERY.items():
        days = sessions["2025-"+k[-2:]]
        out[k] = dict(last_trade=days[9], last_delivery=days[12], regular=regular,
                      efp=efp, sum=regular+efp)
    return out
