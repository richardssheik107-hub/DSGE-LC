"""Pinned public evidence. PDF anchors use one-based physical pages, HTML uses 0."""
from datetime import date
from pathlib import Path

from .record import digest, read, require

SOURCES = [
    dict(key="sx_2019prev", filed="2019-09-27", role="致远原料来源，不提供受托货权量",
         url="https://static.cninfo.com.cn/finalpage/2019-09-27/1206954590.PDF",
         sha256="1afe93bbd4230cc93fe238307f0fd6408a0a7fb9bcd40bc62dac3370ef1be042", size=3729869,
         accessed="2026-12-22T22:18:51.965343+08:00", anchors={"17":["目前，致远锂业主要向雅保","采购锂辉石"]}),
    dict(key="sx_2019", filed="2020-04-30", role="威华2019会计政策与综合锂盐，综合量不分摊",
         url="https://static.cninfo.com.cn/finalpage/2020-04-30/1207688235.PDF",
         sha256="4247da6f6e7960f1dc65c9a97fb1ed08b69728769809dddae084bc76aef0197a", size=1309423,
         accessed="2026-12-22T22:18:51.583684+08:00", anchors={"16":["锂盐销售量吨","库存量吨2,251.26"],"147":["是否已执行新收入准则□是√否","在完成劳务时确认收入"]}),
    dict(key="sx_h1", filed="2020-07-31", role="威华2020半年报，综合锂盐不分摊",
         url="https://static.cninfo.com.cn/finalpage/2020-07-31/1208104461.PDF",
         sha256="6b97add268dcaf8d5409861ee03e48c4018d061771232cd7a92154b916282bfc", size=6560425,
         accessed="2026-12-22T22:19:11.334446+08:00", anchors={"12":["公司锂盐产量7,373.58吨"]}),
    dict(key="sx_2020prev", filed="2020-10-27", role="威华首次回复分列自产与受托，和修订稿核对",
         url="https://static.cninfo.com.cn/finalpage/2020-10-27/1208616569.PDF",
         sha256="818046fc128f9f9bd82c0b9bf8f4c52c2e239f93ce779e14ff93ed94abb1e351", size=1702344,
         accessed="2026-12-22T22:17:42.543899+08:00", anchors={"1":["威华股份","二零二零年十月"],"34":["受托加工碳酸锂业务","项目2020年1-6月2019年度2018年度2017年度"]}),
    dict(key="sx_2020", filed="2020-11-10", role="威华修订回复，对照同一组吨数，不重复加总",
         url="https://static.cninfo.com.cn/finalpage/2020-11-10/1208713187.PDF",
         sha256="87232158cf6226a9719b42aa6ab145e05ec2778d5adef364fad472d52e2b1436", size=1674635,
         accessed="2026-12-22T22:17:42.403801+08:00", anchors={"1":["威华股份","修订稿"],"34":["自产自销碳酸锂业务","项目2020年1-6月2019年度2018年度2017年度","以销定产+安全库存"],"35":["受托加工业务的产量、销量分别为7,878.64吨及7,243.02吨"]}),
    dict(key="sx_a20", filed="2021-04-23", role="盛新2020年报，服务确认及2019比较列",
         url="https://static.cninfo.com.cn/finalpage/2021-04-23/1209776252.PDF",
         sha256="8e6cd7232f8573850a11868d01b7c307febfb28496e8f81ec06d9c22f3acc128", size=4084921,
         accessed="2026-12-22T22:19:11.182720+08:00", anchors={"22":["锂盐销售量吨20,153.2912,129.7"],"23":["库存量吨3,247.622,251.26"],"141":["本公司通常以生产服务完成及加工商品交付客户时确认收入"]}),
    dict(key="sx_bond", filed="2026-09-11", role="盛新近三年仅综合锂盐表，未接入早期碳酸锂分项",
         url="https://static.cninfo.com.cn/finalpage/2026-09-11/1225558020.PDF",
         sha256="7a85fb62d42a0937be192ed79a3f1f9c83d946cbc4f832468e7742a10ab747ca", size=1111727,
         accessed="2026-12-22T22:17:15.569203+08:00", anchors={"29":["受托加工业务"],"32":["包括碳酸锂、氢氧化锂和氯化锂等","2025年度2024年度2023年度"]}),
    dict(key="gx_2015", filed="2015-02-17", role="银河锂业江苏，经营模式切换、两种供料、订单决定数量",
         url="https://disc.static.szse.cn/download/disc/disk01/finalpage/2015-02-17/da00a42b-7395-4acd-994f-2bf3dd9e4f6c.PDF",
         sha256="47c397edbf46c9d635094403c946ffee7906685a614aa74be71de20256373008", size=1855433,
         accessed="2026-12-22T22:17:43.969441+08:00", anchors={"66":["产量与销量包括受托加工量","银河锂业江苏直接生产碳酸锂对外销售"],"103":["银河锂业江苏自行向天齐锂业的子公司采购","具体数量以天齐锂业的订单为准","2014年3月13日"]}),
    dict(key="sd_qa", filed="2026-08-05", role="石大胜华2024–25兼买兼卖客户表与履约方式",
         url="https://static.cninfo.com.cn/finalpage/2026-08-05/1225458670.PDF",
         sha256="dc0f224e52b47bf7e13544719fd324b5bb63d00ef4bcb0b51c5d1e0dc3cf966c", size=817171,
         accessed="2026-12-22T22:19:32.413267+08:00", anchors={"60":["兼买兼卖情形","2024"],"61":["贸易销售数量（吨）","上述采购与销售数据相互独立"],"65":["碳酸锂贸易商"],"66":["国投新疆锂业有限公司","青海盐湖蓝科锂业股份有限公司"],"74":["撮合类代理中介服务"]}),
    dict(key="sd_audit", filed="2026-08-05", role="立信对同笔业务的披露，PDF页比页脚大一",
         url="https://static.cninfo.com.cn/finalpage/2026-08-05/1225458669.PDF",
         sha256="99a1a35842b291947edd59a2d1050754aa93eaf496dd0348844c69f4ebc3b403", size=1375332,
         accessed="2026-12-22T22:19:32.436899+08:00", anchors={"68":["贸易销售数量（吨）"],"72":["转为对外销售"],"73":["货权转移至公司","不参与货物中转仓储"],"81":["撮合类代理中介服务"]}),
    dict(key="fy_a23", filed="2024-04-18", role="芳源2023报表年报批准日，实物表无碳酸锂独立行",
         url="https://www.fangyuan-group.com/upfile/file/4647fb1565630d7f9a6d3ccc5d30f97e.pdf",
         sha256="85d718c93a11c79ac4c1570e384a364698e0d49b221d31e0563897c9d1d1be70", size=4365819,
         accessed="2026-12-22T22:21:09.569453+08:00", anchors={"30":["产销量情况分析表","硫酸镍吨11,422.27"],"247":["董事会批准报送日期：2024年4月18日"]}),
    dict(key="fy_a24", filed="2025-04-18", role="芳源2024首次比较表，未对碳酸锂另注加工边界",
         url="https://static.cninfo.com.cn/finalpage/2025-04-18/1223124726.PDF",
         sha256="77c03ab0bba77cfd28654738d90ce273e4767938c2b2e6b5e83c1d28ca236d33", size=4045293,
         accessed="2026-12-22T22:20:31.111719+08:00", anchors={"33":["主要产品单位生产量销售量库存量"],"148":["产品交付给客户且客户已接受该商品"]}),
    dict(key="fy_qa24", filed="2025-05-24", role="芳源上年度销量复核，不以年度框架作到货",
         url="https://static.cninfo.com.cn/finalpage/2025-05-24/1223645276.PDF",
         sha256="cb4329adb4a7c29772c8c4df13cfaa545c6f0bf37f04f8fe326f67e86d642403", size=728669,
         accessed="2026-12-22T22:20:31.084492+08:00", anchors={"5":["碳酸锂7.34","4,960.43"],"9":["24,000.004,654.36"]}),
    dict(key="fy_h1", filed="2025-08-28", role="芳源2025半年报出货叙述含加工，不能替换全年产销表",
         url="https://static.cninfo.com.cn/finalpage/2025-08-28/1224593812.PDF",
         sha256="8f0a92bf3b17ab0c8945b3664263506429e0f9c62eb57b25e95f744839ff359d", size=1087091,
         accessed="2026-12-22T22:20:49.627645+08:00", anchors={"12":["碳酸锂自产量未能达到预期","2025年上半年碳酸锂出货量（含加工）较上年同期实现翻番"]}),
    dict(key="fy_a25", filed="2026-04-17", role="芳源2025不含加工表和含加工生产量",
         url="https://static.cninfo.com.cn/finalpage/2026-04-17/1225111227.PDF",
         sha256="61115b88b62d116cee1e4beceeb84f12ce91dc817b5d9b24c2c6c1804a11ce75", size=1441694,
         accessed="2026-12-22T22:20:30.963313+08:00", anchors={"35":["上述产销量情况不包含加工部分的产品","碳酸锂（含加工）的产量为5,359.88吨"],"138":["产品交付给客户且客户已接受该商品"]}),
]


def confirm(text, key, page, phrases):
    compact = "".join(text.split())
    missing = [p for p in phrases if p not in compact]
    require(not missing, f"{key} p{page}: absent tokens {missing}")


def verify_one(root, item, pages):
    key = item["key"]
    require(item["url"].lower().endswith(".pdf"), "Expected disclosure PDF")
    path = Path(root) / (key + ".pdf")
    receipt = read(path.with_suffix(".json"))
    require(receipt["request"] == item["url"] and receipt["status"] == 200 and
            receipt["access"] == item["accessed"] and
            item["sha256"] == receipt["sha256"] == digest(path) and
            item["size"] == receipt["n"] == path.stat().st_size, key)
    require(date.fromisoformat(item["filed"]) <= date.fromisoformat(receipt["access"][:10]), key)
    import pypdfium2 as pdf
    with pdf.PdfDocument(path) as doc:
        for number, phrases in item["anchors"].items():
            page = doc[int(number) - 1]
            tx = page.get_textpage()
            try:
                text = "".join(tx.get_text_bounded().split())
                confirm(text, key, number, phrases)
                pages[(key, int(number))] = text
            finally:
                tx.close()
                page.close()
    return dict(key=key, filed=item["filed"], role=item["role"], source=item["url"],
                final=receipt["final_url"], sha256=item["sha256"], size=item["size"],
                accessed=item["accessed"], pages="|".join(item["anchors"]))

# Values are extracted from the printed rows, not inferred from turnover or unit prices.
def parse(pages):
    import re

    def number(x):
        # A printed dash is not a reported numerical zero.
        return None if x == "-" else float(x.replace(",", ""))

    fy = {}
    for year, page in [(2024, 33), (2025, 35)]:
        text = pages[("fy_a" + str(year)[-2:], page)]
        row = re.search(r"碳酸锂吨" + r"([,\d]+\.\d{2})" * 3 +
                        r"(-?\d+\.\d{2})" * 3, text)
        require(row, "Fangyuan physical quantities and YoYs")
        fy[str(year)] = [number(s) for s in row.groups()]
    text = pages[("fy_a23", 30)].split("产销量情况分析表", 1)[1].split("产销量情况说明", 1)[0]
    require("碳酸锂吨" not in text and "硫酸镍吨" in text, "Earlier table has no separate LC")
    fy["including"] = number(re.search(r"碳酸锂（含加工）的产量为([\d,.]+)吨",
                                        pages["fy_a25", 35]).group(1))

    def wh_table(text):
        start = text.index("一、自产自销碳酸锂业务")
        section = text[start:text.index("2018年3月", start)]
        labels = re.findall(r"([产销])量（吨）" + r"(-|[\d,]+\.\d{2})" * 4, section)
        require([row[0] for row in labels] == list("产销产销产销"), "Weihua modes")
        return {k: [number(row[j]) for row in labels] for j, k in
                enumerate(["2020H1", "2019", "2018", "2017"], 1)}

    wh = wh_table(pages["sx_2020", 34])
    require(wh == wh_table(pages["sx_2020prev", 34]), "Weihua amended columns")
    trade = []
    for key, offset in [("sd_qa", 0), ("sd_audit", 7)]:
        physical = pages[key, 61 + offset]
        cells = re.findall(r"客户(七十.)碳酸锂([\d,]+\.\d{2})", physical)
        require([x for x, _ in cells] == ["七十一", "七十六", "七十七", "七十八", "七十一"],
                "Two years of trade by customer")
        before = pages[key, 66 if not offset else 72]
        after = pages[key, 66 if not offset else 73]
        confirm(before, key, "2024", ["其中160吨按照总额法", "原为公司生产装置备货", "入库存储"])
        confirm(after, key, "2025", ["其中60吨按照总额法", "剩余的510.00吨公司未取得控制权",
                "由下游客户自行前往上游供应商处提货", "客户七十七、客户七十八、客户七十一未控制存货"])
        trade.append([number(v) for _, v in cells])
    require(trade[0] == trade[1], "Trade counterparties and audit response")

    text = pages["gx_2015", 66]
    galaxy = []
    for label in ["产量", "销量", "库存量"]:
        row = re.search(label + r"([\d,]+\.\d{2})" * 3, text)
        require(row, "Galaxy physical table")
        galaxy.append([number(x) for x in row.groups()])
    gx = {k: [row[j] for row in galaxy] for j, k in enumerate(["2014M10", "2013", "2012"])}
    return {"wh": wh, "fy": fy, "sd": trade[0], "gx": gx}
