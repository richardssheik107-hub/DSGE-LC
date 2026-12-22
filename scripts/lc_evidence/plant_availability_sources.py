"""Pinned public evidence. PDF anchors use one-based physical pages, HTML uses 0."""
from datetime import date
from pathlib import Path

from .record import digest, read, require

SOURCES = [
    dict(key="jh_plan", filed="2024-06-26", role="计划，6月25日晚集团消息转述，两家分段检修",
         url="https://news.smm.cn/news/102820862",
         sha256="56c256ad1d9a31fe0d0a8b94b69c17957d8489192322c6f0332aa909836e211f", size=100862,
         accessed="2026-12-22T21:58:53.962974+08:00", anchors={"0":["来源：SMM2024-06-26","江西金辉锂业有限公司和天卓新材料有限公司","2024年7月1日起，分阶段"]}),
    dict(key="jh_order", filed="2025-01-25", role="诉方陈述，三家共担，未披露9月实收吨数",
         url="https://static.cninfo.com.cn/finalpage/2025-01-25/1222431936.PDF",
         sha256="651e67389e698c4f88558d1def08736d3da31f5deaf52d47255fe64fff9239d7", size=218659,
         accessed="2026-12-22T22:02:10.287831+08:00", anchors={"2":["被告一、二、三共同承担供货义务","被告2024年1-8月按时按量","9月交付1,500吨"]}),
    dict(key="jh_annual", filed="2025-04-19", role="2024年报，应收款核验",
         url="https://static.cninfo.com.cn/finalpage/2025-04-19/1223144711.PDF",
         sha256="bacc62717d06ef9ad08d884fe801f45f308fcd1acaf9e28e5df73cbbbca04964", size=4126695,
         accessed="2026-12-22T22:03:23.278665+08:00", anchors={"167":["175,530,568.26","121,528,959.73"]}),
    dict(key="jh_super", filed="2025-06-21", role="监管函回复，回顾停工及跨厂委外，入库确日缺失",
         url="https://static.cninfo.com.cn/finalpage/2025-06-21/1223952498.PDF",
         sha256="732c5d30dfd7b2c2d57d00b83608149c005c04a78520ac2313a7e09ffd2cf164", size=713655,
         accessed="2026-12-22T22:03:23.418841+08:00", anchors={"17":["9,000万预付款","2024年11月","长远新能源提供锂辉石精矿，委托新疆志存加工成电池级碳酸锂","全部加工完成并收到入库","18,642.11","6,489.21","1,089.05","5,400.16"],"18":["17,553.06","已停工停产"],"20":["12,152.90"]}),
    dict(key="jh_account", filed="2025-06-21", role="同函会计师复核，非另一批货",
         url="https://static.cninfo.com.cn/finalpage/2025-06-21/1223952502.PDF",
         sha256="d15f54d2cfa334d8ce741608ccae163da5ad5c26a24513b15d0d56ca0312eb8c", size=1648836,
         accessed="2026-12-22T22:03:23.228995+08:00", anchors={"17":["委托新疆志存加工成电池级碳酸锂","6,489.21"],"18":["17,553.06"]}),
    dict(key="jh_follow", filed="2025-06-21", role="上证报同一事项，不重复加总",
         url="https://paper.cnstock.com/html/2025-06/21/content_2083726.htm",
         sha256="ba26a7a42673e4261138b54f62e1d501a8769348ffcd48a73cefa02c7ee4dc2a", size=82202,
         accessed="2026-12-22T22:02:23.989415+08:00", anchors={"0":["金辉锂业","新疆志存"]}),
    dict(key="jh_trial", filed="2025-07-12", role="一审判返本金，非收款",
         url="https://static.cninfo.com.cn/finalpage/2025-07-12/1224146885.PDF",
         sha256="7400ac397d0175c6be1e9799d89ea6978c801dfd1253016252cde20af4e51bcb", size=82828,
         accessed="2026-12-22T22:03:23.597370+08:00", anchors={"2":["118,559,008.93","2,969,710.8"]}),
    dict(key="jh_cross", filed="2026-03-31", role="债券材料，集团口径无单线日历",
         url="https://static.sse.com.cn/bond/bridge2/disclosure/announcement/c/202603/3dc361_20260331_Q0DR.pdf",
         sha256="f52ef39264b35e5fde39e251ff14f8550b3cf1a0574e29fe347060d580ffda81", size=39068425,
         accessed="2026-12-22T22:02:29.647076+08:00", anchors={"132":["志存锂业集团自有矿产资源不足","部分生产基地也处于半停产状态"]}),
    dict(key="jh_repair", filed="2026-05-06", role="管理人招募，二厂窑炉状况，不回推2024可用产能",
         url="https://pccz.court.gov.cn/pcajxxw/pcgg/ggxq?id=D16CA07AE6CDA0FE0D0768ED768C80C2",
         sha256="945248d3cfa306955c5a3a5546cbdeb1afcc8338621e942809b959839993b49f", size=46211,
         accessed="2026-12-22T21:58:54.154793+08:00", anchors={"0":["2026-05-06","二厂一期窑炉（2条焙烧生产线）","尚需约300万元资金完成建设"]}),
    dict(key="jh_case", filed="2026-05-28", role="测绘招标，非开工信息",
         url="https://pccz.court.gov.cn/pcgg/ggxq?id=D68D9696B5D4E185E7CADD1924A94FF3",
         sha256="a8b9fc8f15ef1af59be2049cf2ec1e12437e98fd98609caf909fd7c9a28071a9", size=37692,
         accessed="2026-12-22T21:58:54.113306+08:00", anchors={"0":["2026-05-28","公开选定测绘机构"]}),
    dict(key="jh_verdict", filed="2026-07-01", role="后续裁判核对原判金额，不计为回款",
         url="https://static.cninfo.com.cn/finalpage/2026-07-01/1225398351.PDF",
         sha256="010872330576836da4155f519f5303d3c47255a3815293092b82fe16c12cff41", size=77870,
         accessed="2026-12-22T22:02:23.598462+08:00", anchors={"2":["118,559,008.93","2,969,710.8"]}),
    dict(key="jh_court", filed="2026-08-06", role="管理人正文经营情况，2024全面停产仅到月，2026恢复不入样本，页面标题与正文不同",
         url="https://pccz.court.gov.cn/pcajxxw/pcgg/ggxq?id=9A759C6FAC7E4062A87E931C47F6453C",
         sha256="f976d9b99fc2c6242c99621a0a06d54942727de41f457d92a13a79c890a694a3", size=155274,
         accessed="2026-12-22T21:58:00.195389+08:00", anchors={"0":["2026-08-06","重整投资人招募公告","于2024年7月全面停产","金辉一厂已整体对外出租","金辉二厂具有2万吨/年碳酸锂产能","锂云母提锂","2026年5月底","2026年6月上旬"]}),
    dict(key="dea_plan", filed="2022-06-14", role="产品分设方案，非已投产",
         url="https://static.cninfo.com.cn/finalpage/2022-06-14/1213688861.PDF",
         sha256="96705a07c36ba7344202d8dc91797e94e505641e2d5fa14b526ac40d300a6416", size=449741,
         accessed="2026-12-22T21:57:57.722892+08:00", anchors={"5":["年产1.5万吨电池级碳酸锂","氢氧化锂"]}),
    dict(key="dea_city0", filed="2024-10-29", role="机械竣工目标",
         url="https://www.mztoday.gov.cn/show/78193.html",
         sha256="d6ae4d114ca18b1c51dcdf452805d7a4273ed73d07438626ee906d9622817868", size=12890,
         accessed="2026-12-22T22:00:52.713392+08:00", anchors={"0":["2024-10-29","2024年12月底实现机械竣工"]}),
    dict(key="dea_ignition", filed="2024-12-15", role="12月12日点火仪式，尚无产品确认",
         url="https://www.cndl155.com/news/company-news/925.html",
         sha256="c330a7655d7618c4f1e7259cdf4dcb080d518b2e9447a755bd8c476ac474b3d8", size=23210,
         accessed="2026-12-22T22:00:51.996167+08:00", anchors={"0":["152024-12","12月12日","硫酸锂车间回转窑点火仪式"]}),
    dict(key="dea_city1", filed="2025-01-21", role="5月试生产目标",
         url="https://www.mztoday.gov.cn/show/80258.html",
         sha256="9e8a01fad5572669f4a4c43a891c8fdb42cf4588f4bce744dae966d94d796140", size=12960,
         accessed="2026-12-22T21:57:58.742789+08:00", anchors={"0":["2025-01-21","力争在2025年5月份实现投料试生产"]}),
    dict(key="dea_trial", filed="2025-03-26", role="公司更新，3月末投料为预计，碳酸锂独立设计值1.5万吨/年",
         url="https://www.cndl155.com/news/company-news/970.html",
         sha256="824c0a549dad24f86849e2c99848a282b773c2b4f69336e8fdd5c8a85fc635cf", size=21544,
         accessed="2026-12-22T22:00:52.540799+08:00", anchors={"0":["262025-03","预计3月底实现回转窑点火投料","1条年产1.5万吨碳酸锂生产线和1条年产1.5万吨氢氧化锂生产线，可柔性调配产能"]}),
    dict(key="dea_rating", filed="2025-06-26", role="李家沟锂辉石，计划供给及投产月份",
         url="https://static.cninfo.com.cn/finalpage/2025-06-26/1223997750.PDF",
         sha256="5befa6de6317570bf2dee1442ff54f44b1e95fe8c72dca125cd07790df74a542", size=2152281,
         accessed="2026-12-22T21:59:17.884126+08:00", anchors={"8":["其投产后所需原料锂精矿将由李家沟锂矿负责保障","李家沟锂辉石矿"],"10":["2025.6"]}),
    dict(key="dea_city2", filed="2025-07-31", role="当地同日报出合格锂盐，未单列品种",
         url="https://www.mztoday.gov.cn/show/85053.html",
         sha256="9d7f6936dbdfdb7b475ac884708e81c542fd5e273111081ab5f2b00f91fcaaf4", size=10297,
         accessed="2026-12-22T21:57:59.883521+08:00", anchors={"0":["2025-07-31","产出合格电池级锂盐产品","李家沟锂矿资源"]}),
    dict(key="dea_h1", filed="2025-08-29", role="半年报，H1矿石和综合锂盐，7月事件在期后",
         url="https://static.cninfo.com.cn/finalpage/2025-08-29/1224609618.PDF",
         sha256="ac366710a69a753aa5ca2d5485a4ee28eecc2cedc585c33eb7bd8816f501783d", size=1148430,
         accessed="2026-12-22T21:59:17.145428+08:00", anchors={"16":["2025年上半年公司生产锂盐产品3,199吨","2025年7月31日","开采原矿34.66万吨","销售原矿7.66万吨，销售锂精矿4.86万吨"]}),
    dict(key="dea_2025qa", filed="2025-09-15", role="投资者问答，自用优先兼有外售",
         url="https://static.cninfo.com.cn/finalpage/2025-09-15/1224659219.PDF",
         sha256="5bff1cb7f610a5a40d9a46d226a3b65a7f37383abb8121192109ec6c2b07b247", size=265066,
         accessed="2026-12-22T21:57:57.820395+08:00", anchors={"3":["2024年底完成基建和设备安装"],"4":["李家沟锂精矿优先保障公司锂盐产能自用，部分灵活对外销售"]}),
    dict(key="dea_q3", filed="2025-10-28", role="三季报，矿端处理设计、累计量与销售，首销未列确日",
         url="https://static.cninfo.com.cn/finalpage/2025-10-28/1224745141.PDF",
         sha256="121f065f4bdd2691c3cd01a6da6498ea9d0d3ecf8bb2a69807babb73770eb463", size=224539,
         accessed="2026-12-22T21:59:17.082825+08:00", anchors={"7":["每天采选4,200吨原矿","开采原矿63.55万吨，销售原矿9.82万吨，销售锂精矿8.37万吨","首批锂盐产品销售","8月末基本达到设计产能"]}),
    dict(key="dea_annual", filed="2026-04-10", role="年报，回顾达产具体日与全年综合锂盐",
         url="https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-04-10/0b85e5a8-fab9-44e9-89ce-b4c5ff94c4a3.PDF",
         sha256="486d8c7c460d75a8da6a12fb36eb5b457f51deb101b6221ebcce42ece8151cdf", size=1483973,
         accessed="2026-12-22T21:58:54.657020+08:00", anchors={"13":["2025年7月31日","2025年10月26日碳酸锂生产线达标达产","锂盐产量0.97万吨","2025年9月顺利实现采、选、尾系统全面满负荷运行"],"24":["代加工结算数量","代加工未结算数量","2025年2024年同比增减","精矿(自产+委托加工）"],"25":["2025年10月预转固","2025年11-12月生产锂盐产品相关的制造费用同比增加"]}),
    dict(key="dea_2025sum", filed="2026-04-10", role="同年报摘要，非新增事件",
         url="https://static.cninfo.com.cn/finalpage/2026-04-10/1225089875.PDF",
         sha256="c697e8418c4dca507429b99fac59e4a19486923501ccb9422ba8a19bae561e0b", size=268671,
         accessed="2026-12-22T21:57:57.677020+08:00", anchors={"3":["2025年10月26日","0.97万吨"]}),
    dict(key="dea_bond", filed="2026-04-24", role="债券年报，同一里程碑",
         url="https://static.cninfo.com.cn/finalpage/2026-04-24/1225158325.PDF",
         sha256="a9825556cc9facd6a784e3f91fb6bb8f88a8e58103f317eca0d92b6cd734cece", size=928681,
         accessed="2026-12-22T21:57:59.378091+08:00", anchors={"30":["2025年10月26日","0.97万吨"]}),
    dict(key="dea_qa26", filed="2026-05-11", role="合并碳酸锂产量与原料定价，样本后不回填",
         url="https://static.cninfo.com.cn/finalpage/2026-05-11/1225292993.PDF",
         sha256="0d986dcb81ca10caf70ae5126c4270b5df57ce6f88872bff94491ea33597c2e1", size=357027,
         accessed="2026-12-22T22:00:52.004882+08:00", anchors={"2":["2026年一季度实现碳酸锂产量3,582.59吨"],"20":["部分锂精矿以碳酸锂期货合约价为基础确定采购价格"]}),
    dict(key="dea_rate", filed="2026-06-09", role="评级将3万吨列作碳酸锂，与公司分产品表述有别，保留代加工提示",
         url="https://static.cninfo.com.cn/finalpage/2026-06-09/1225359600.PDF",
         sha256="97bdb2004fd8e48a198d1af50dda4f8de8f77ca0e1859c74291f3fbbe248ee0f", size=1868450,
         accessed="2026-12-22T22:02:10.377629+08:00", anchors={"8":["德阿锂业3万吨/年碳酸锂生产线"],"9":["锂盐产销量含自产及代加工部分","销量数据均为对外销售口径","主要系上年末有锂精矿及锂盐库存所致"]}),
    dict(key="dea_rating26", filed="2026-06-09", role="同份评级转载，非新增产能",
         url="https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?CompanyCode=10000665&gather=1&id=12382061",
         sha256="bb8b3480e0dcaf22c48cb4d6e39bcbd0c31219ed627673763a1b3fac68bbad41", size=105074,
         accessed="2026-12-22T22:00:52.109539+08:00", anchors={"0":["德阿锂业","2026年度跟踪评级报告"]}),
    dict(key="dea_2023", filed="2024-04-27", role="原始年报，德阿在建；当年锂电表仅金额，用下年报的上年列物量",
         url="https://static.cninfo.com.cn/finalpage/2024-04-27/1219869758.PDF",
         sha256="696be3f1b24b0aea5221a8ae6b2efb4b376928f0ef78f26d4a9973e6a559f12c", size=1555635,
         accessed="2026-12-22T22:09:56.111400+08:00", anchors={"16":["公司所属德阿锂业在建锂盐设计产能3万吨/年","采矿系统已进入试生产阶段"],"20":["锂电业务销售量万元"]}),
    dict(key="dea_prev", filed="2025-04-28", role="年度报告，矿端自制与委外，实物表2023/24两列",
         url="https://static.cninfo.com.cn/finalpage/2025-04-28/1223329921.PDF",
         sha256="802a49ce86e60e71e43da85a4b7ff706ec191387e5dbf80ffe5e91e00f47e91f", size=1581082,
         accessed="2026-12-22T22:09:31.848388+08:00", anchors={"20":["已实现机械竣工","2024年11月底开展联动试生产","自产锂精矿1.4万吨,委托加工3.45万吨"],"25":["代加工未结算数量","2023年度无自产精矿","精矿(自产+委托加工）"]}),
]

UNAVAILABLE = [
    ("https://old.scnyw.com/news/group-news/16463.html", "TLS failure, see company account"),
    ("https://www.xlgl.gov.cn/xlgl/zx/qxdt/2025073111452915930/index.html",
     "HTTP 403, not established as covered product/process"),
]


def confirm(text, key, page, phrases):
    compact = "".join(text.split())
    missing = [p for p in phrases if p not in compact]
    require(not missing, f"{key} p{page}: absent tokens {missing}")


def verify_one(root, item):
    key = item["key"]
    suffix = ".pdf" if item["url"].lower().endswith(".pdf") else ".html"
    path = Path(root) / (key + suffix)
    receipt = read(path.with_suffix(".json"))
    require(receipt["request"] == item["url"] and receipt["status"] == 200 and
            receipt["access"] == item["accessed"] and
            item["sha256"] == receipt["sha256"] == digest(path) and
            item["size"] == receipt["n"] == path.stat().st_size, key)
    require(date.fromisoformat(item["filed"]) <= date.fromisoformat(receipt["access"][:10]), key)
    if suffix == ".html":
        from bs4 import BeautifulSoup
        confirm(BeautifulSoup(path.read_bytes(), "html.parser").get_text(),
                key, 0, item["anchors"]["0"])
    else:
        import pypdfium2 as pdf
        with pdf.PdfDocument(path) as doc:
            for number, phrases in item["anchors"].items():
                page = doc[int(number) - 1]
                tx = page.get_textpage()
                try:
                    confirm(tx.get_text_bounded(), key, number, phrases)
                finally:
                    tx.close()
                    page.close()
    return dict(key=key, filed=item["filed"], role=item["role"], source=item["url"],
                final=receipt["final_url"], sha256=item["sha256"], size=item["size"],
                accessed=item["accessed"], pages="|".join(item["anchors"]))


# Calendar-year salt and concentrate quantities, each ordered as sales, production,
# year-end inventory (tonnes). A blank in the 2025 PDF is not a zero balance.
LEDGER = {
    2023: (10700, 11200, 1200, 7100, 15600, 8600),
    2024: (10300, 11300, 2000, 12700, 48500, 33600),
    2025: (11200, 9700, 500, 144600, 126800, None),
}


def verify_ledger(root):
    """Read both years on each page. Repeated prior period serves as a column check."""
    from decimal import Decimal
    import pypdfium2 as pdf

    for key, page_no, year, centers in [
        ("dea_prev", 25, 2024, [735, 699, 662, 636, 620, 604]),
        ("dea_annual", 24, 2025, [245, 209, 172, 146, 130, 113]),
    ]:
        with pdf.PdfDocument(root / (key + ".pdf")) as doc:
            page = doc[page_no - 1]
            tx = page.get_textpage()
            try:
                for x, y in [(310, year), (390, year - 1)]:
                    cells = ["".join(tx.get_text_bounded(
                        left=x, right=x + 65, top=b + 6, bottom=b - 6).split()) for b in centers]
                    as_tonnes = tuple(Decimal(t) * 10000 if t else None for t in cells)
                    require(LEDGER[y] == as_tonnes, f"Annual physical ledger {key} {y}: {cells}")
            finally:
                tx.close()
                page.close()
