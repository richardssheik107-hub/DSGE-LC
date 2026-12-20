"""Read four official filings. Annual balance cannot determine who owns finished salt."""
import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

from .record import (ROOT, VERIFY, check_hashes, close, digest, fingerprints,
                     private_directory, read, require, write_json)

NAME = "lc_evidence_title_filing_20261220.json"
REF = ROOT / "references" / NAME
REPORT = VERIFY / NAME
FILES = [Path(__file__).resolve(), REF]
NUM = r"([0-9,]+\.[0-9]{2})"


def pages(directory, fetch=False):
    import pypdfium2 as pdf

    text = {}
    directory.mkdir(exist_ok=True, parents=True)
    for key, source in read(REF).items():
        url = source["url"]
        path = directory / url.split("/")[-1]
        if fetch and not path.exists():
            with urlopen(url, timeout=45) as r:
                require(r.url == url, "Unexpected redirect")
                data = r.read()
            require(hashlib.sha256(data).hexdigest() == source["sha256"], "Different PDF")
            with path.open("xb") as handle:
                handle.write(data)
        require(digest(path) == source["sha256"], f"{key} PDF")
        doc = pdf.PdfDocument(path)
        try:
            for page in source["pages"]:
                p = doc[page - 1]
                t = p.get_textpage()
                text[key, page] = re.sub(r"\s+", "", t.get_text_bounded())
                if key == "RH21" and page == 90:
                    # E/F are merged by text extraction. Check the two cells in each year.
                    left = t.get_text_bounded(332, 497, 405, 548)
                    right = t.get_text_bounded(411, 497, 531, 548)
                    require(not left.strip() and right.split() == ["414.13", "3,313.03"],
                            "Buyback columns")
                t.close()
                p.close()
        finally:
            doc.close()
    return text


def values(text, label, count):
    hits = list(re.finditer(re.escape(label) + NUM * count, text))
    require(len(hits) == 1, label)
    return [float(s.replace(",", "")) for s in hits[0].groups()]


def extract(t):
    z = t["ZK24A", 34]
    k = t["KLD25", 19]
    r = t["RH21", 90]
    for page, note in [
        (z, "2023年、2024年锂盐销售量和生产量包含代加工部分"),
        (t["ZK24A", 196], "主要销售受托加工氢氧化锂"),
        (k, "锂盐产品的生产量和销售量均不包括受托加工业务"),
        (t["KLD25", 12], "客户代加工硫酸锂"),
        (t["KLD25", 108], "客户验收并与客户确认后，确认受托加工业务收入"),
        (t["RH21", 88], "无法获取单独使用洛克伍德锂精矿的实际转化系数"),
        (r, "计算过程2018年度2017年度"),
        (r, "期末不存在尚未实现销售的利用洛克伍德锂精矿生产的碳酸锂产品"),
        (t["RH21", 91], "我们可以认为当月回购均实现了当月对外的销售"),
        (t["RH21", 92], "实物并不发生流转"),
    ]:
        require(note in page, note)

    section = z.split("锂盐销售量吨", 1)[1].split("铯铷精细化工")[0]
    s = values(z, "锂盐销售量吨", 2)[0]
    q = values(section, "生产量吨", 2)[0]
    end, begin = values(section, "库存量吨", 2)
    title = "锂盐（碳酸锂当量）吨"
    k_begin = values(t["KLD24", 16], title, 3)[2]
    k_q, k_s, k_end = values(k, title, 3)
    balance = []
    for name, year, unit, scope, b, prod, sold, e in [
        ("中矿资源", 2024, "锂盐吨", "含代加工", begin, q, s, end),
        ("康隆达", 2025, "碳酸锂当量吨", "不含受托", k_begin, k_q, k_s, k_end),
    ]:
        balance.append(dict(company=name, year=year, unit=unit, flow_scope=scope,
                            opening=b, output=prod, sales=sold, ending=e,
                            gap=round(b + prod - sold - e, 2) or 0.0, inventory_title_split=None))

    columns = {
        "unfilled_ex_buyback_t": values(r, "（不包括回购量）A", 2),
        "ore_equivalent_t": values(r, "B=8*A", 2),
        # The sole entries for E/F are in the right-hand 2017 column (PDF p.90).
        "buyback_t": [None, *values(r, "（吨）E", 1)],
        "buyback_ore_t": [None, *values(r, "F=8*E", 1)],
        "ore_held_t": values(r, "锂精矿量（吨）G", 2),
        "excess_ore_t": values(r, "H=G-B-F", 2),
    }
    ore = [dict(year=y, **{k: v[i] for k, v in columns.items()}) for i, y in enumerate((2018, 2017))]
    return dict(sha256_lf=fingerprints(FILES), annual=balance, rockwood=ore,
                monthly_joint_series=False, unsold_finished_salt="issuer_inference_only")


def validate(report):
    check_hashes(report, FILES)
    require(report["monthly_joint_series"] is False and
            report["unsold_finished_salt"] == "issuer_inference_only", "Evidence scope")
    require([(x["company"], x["year"], x["flow_scope"]) for x in report["annual"]] ==
            [("中矿资源", 2024, "含代加工"), ("康隆达", 2025, "不含受托")], "Annual labels")
    for x in report["annual"]:
        require(x["inventory_title_split"] is None, "No rights breakdown")
        close(x["opening"] + x["output"] - x["sales"] - x["ending"], x["gap"])
        close(x["gap"], 0)
    require([x["year"] for x in report["rockwood"]] == [2018, 2017], "Column order")
    for x in report["rockwood"]:
        close(x["ore_equivalent_t"], 8 * x["unfilled_ex_buyback_t"], .04500001)
        implied = x["ore_held_t"] - x["ore_equivalent_t"] - x["excess_ore_t"]
        if x["year"] == 2018:
            require(x["buyback_t"] is None and x["buyback_ore_t"] is None, "Blank E/F")
            close(implied, 0)
        else:
            close(implied, x["buyback_ore_t"])
            close(x["buyback_ore_t"], 8 * x["buyback_t"], .04500001)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.pdf is None:
        require(not (args.fetch or args.publish or args.out), "Specify --pdf")
        validate(read(REPORT))
        print("Portable arithmetic only. No PDFs read.")
        return
    require(args.out is not None, "Use --out")
    require(not args.pdf.resolve().is_relative_to(ROOT), "Keep PDFs outside the repository")
    record = extract(pages(args.pdf, args.fetch))
    validate(record)
    write_json(private_directory(args.out) / "audit.json", record)
    if args.publish:
        write_json(REPORT, record)
    elif REPORT.exists():
        require(record == read(REPORT), "New extraction differs")
    print("Four PDFs verified. Two annual balances. No monthly joint series.")


if __name__ == "__main__":
    main()
