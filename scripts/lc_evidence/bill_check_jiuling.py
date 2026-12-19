"""Jiuling, public filing evidence only. Costs, hedge income and deliveries are separate."""
import re
from statistics import mean

from .record import close, require


def compatible(qty, price, amount, unit=1.):
    """Positive printed quantities, rates and amounts, to two decimals each."""
    d = .005
    return ((qty-d)*(price-d) <= (amount+d)*unit
            and (amount-d)*unit <= (qty+d)*(price+d))


def review(text, daily, peak):
    def j(n):
        page = "".join(text["jl_ipo", n].split())
        require(f"1-1-{n}" in page, f"Printed page {n}")
        return page

    for page, token in [(144, "按仪表计量的实际用量"), (145, "各月供货计划"), (145, "只锁定定价公式"),
                        (146, "交割前，公司在现货市场与客户达成现货买卖协议"), (147, "继续用于贸易"),
                        (148, "提货客户注销仓单"), (226, "3.5万吨锂辉石产线"), (227, "提前备货"),
                        (228, "供应商下调能源供应价格"), (370, "四季度平仓并完成销售13,729吨"),
                        (370, "期货合约实物交割2,131吨"), (423, "新增锂辉石产线投产的备货")]:
        require(token in j(page), (page, token))
    require("关于终止" in text["jl_end", 1].replace(" ", "") and "撤回" in text["jl_end", 1]
            and "二〇二六年四月八日" in text["jl_end", 2], "Exchange status")
    # Physical use multiplied by the annual unit price. Supplier purchase
    # amounts and energy costs inside COGS belong to separate tables.
    energy = []
    early = "".join(text["jl_23", 201].split())
    table = j(227)+j(228)
    for tag, block, total in (
        ("gas", early.split("天然气（万立方米）")[1].split("蒸汽")[0], 4),
        ("gas", table.split("天然气（万立方米）")[1].split("蒸汽")[0], 3),
        ("power", table.split("电力（万度）")[1].split("水（万吨）")[0], 3),
        ("water", table.split("水（万吨）")[1].split("天然气")[0], 3),
        ("steam", table.split("蒸汽（万吨）")[1], 3),
    ):
        token = r"(20\d{2})(年度|年1-6月)([\d,]+\.\d\d)([\d,]+\.\d\d)([\d,]+\.\d\d)"
        found = re.findall(token, block)
        require(len(found) == total, (tag, "Energy"))
        for yr, freq, q, amount, rate in found:
            q, amount, rate = [float(x.replace(",", "")) for x in (q, amount, rate)]
            require(compatible(q, rate, amount), ("Price times quantity", tag, yr))
            energy.append(dict(period=yr if freq == "年度" else yr+"H1", item=tag,
                               unit={"gas": "m3", "power": "kWh", "water": "t", "steam": "t"}[tag],
                               quantity_10k=q, amount_10k_cny=amount, cny_per_unit=rate,
                               recomputed_rate=amount/q, source="jl_23" if total == 4 else "jl_ipo"))
    values = {(v["period"], v["item"]): v for v in energy}
    require(len(values) == 16, "Energy dates")
    supplier_two = (12864.59+7869.36)-values["2023", "gas"]["amount_10k_cny"]
    require("奉新县大华燃气有限公司12,864.59" in j(229) and "宜丰港华燃气有限公司7,869.36" in j(229)
            and supplier_two > 3*.005, "Supplier scope check")
    a, b = (values[y, "gas"] for y in ("2022", "2022H1"))
    implied_h2 = ((a["amount_10k_cny"]-b["amount_10k_cny"]) /
                  (a["quantity_10k"]-b["quantity_10k"]))
    # Annual cost of sales is not the energy amount for the year's production.
    amounts = [sum(values[str(y), item]["amount_10k_cny"] for item in ("gas", "power", "water", "steam"))
               for y in (2022, 2023, 2024)]
    expense = [25888.96, 35547.38, 57586.65]
    require("动力费用57,586.6522.28%35,547.3821.80%25,888.9617.15%" in j(372), "Income statement")
    # Raw material purchases. The 2024 increase was explicitly linked to building up supplies.
    inputs = []
    for tag, name, page, data in [
        ("sc", "锂辉石精矿", 225, [(2024, 46875.31, 5448.75, 25541.21), (2023, 4286.42, 8602.98, 3687.60)]),
        ("ash", "纯碱", 226, [(2024, 77882.80, 1697.86, 13223.42), (2023, 55791.43, 2277.27, 12705.19),
                           (2022, 42019.10, 2418.13, 10160.79)]),
    ]:
        require(name+"".join(f"{q:,.2f}{p:,.2f}" for _, q, p, _ in data) in j(227), "Price table")
        block = j(page).split(name)[-1] if page == 225 else j(page).split(name)[1]
        for y, q, p, value in data:
            require(f"{value:,.2f}" in block and compatible(q, p, value, 10000), (tag, y))
            inputs.append(dict(item=tag, year=y, tonnes=q, cny_t=p, amount_10k_cny=value,
                               difference_10k_cny=q*p/10000-value))
    require("29,637.87" in j(422) and "4,289.12" in j(422) and "4,289.12万元和29,637.87万元" in j(423),
            "Inventory bridge")
    stock_change = 29637.87-4289.12
    annual = []
    for row in inputs[:2]:
        q = [float(d["sc6_cny"]) for d in daily if d["month"].startswith(str(row["year"]))]
        require(len(q) == 242, "Annual quotes")
        annual.append((row["cny_t"], q))
    # Revenue classifications include hedge results. Subtracting that line at
    # fixed volume and cost is a denominator check, never an unhedged equilibrium.
    codes = (("traditional", "传统现货销售模式", 64632.32, 15.52),
             ("delivery", "期货合约实物交割方式", 60480.92, 14.53),
             ("futures_spot", "期货合约与现货销售相结合方式", 222861.34, 53.52),
             ("warrant", "仓单销售", 14263.53, 3.43),
             ("hedge", "期货套保收益", 54149.17, 13.00))
    revenue = sum(m for _, _, m, _ in codes)
    sold, cogs = 45980., 249059.19
    for _, label, value, pct in codes:
        require(f"{label}{value:,.2f}{pct:.2f}%" in j(369), label)
        close(100*value/revenue, pct, .0051)
    close(revenue, 416387.28, .025)
    require("锂盐产品416,387.28" in j(209) and "销售量45,980.00" in j(210)
            and "电池级碳酸锂249,059.19" in j(371) and "小计167,328.0940.19%" in j(374), "Hedge bridge")
    gross = 100*(1-cogs/revenue)
    close(gross, 40.19, .0051)
    return dict(annual_gas_dates=[r["period"] for r in energy if r["item"] == "gas"],
                gas_2022_2024=[values[str(y), "gas"]["cny_per_unit"] for y in (2022, 2023, 2024)],
                implied_2022h2_rate_if_comparable=implied_h2, gas_supplier_gap_2023_10k=round(supplier_two, 2),
                energy_components_minus_cogs_power_10k=[round(x-y, 2) for x, y in zip(amounts, expense, strict=True)],
                materials_checked=len(inputs), group_raw_stock_change_2024_10k=round(stock_change, 2),
                purchase_volume_ratio_2024=inputs[0]["tonnes"]/inputs[1]["tonnes"],
                purchase_quote_means_ratio=[v/mean(q) for v, q in annual[::-1]],
                outside_daily_range=[not min(q) <= v <= max(q) for v, q in annual[::-1]],
                daily_peak_multiple=peak(annual, target_half=.005, reference_half=0.),
                hedging=dict(sales_10k_cny=round(revenue, 2), hedge_line_10k_cny=codes[-1][2],
                             price_difference_cny_t=codes[-1][2]*10000/sold,
                             reported_gross_pct=gross, gross_ex_line_pct=100*(1-cogs/(revenue-codes[-1][2])),
                             q4_closed_and_sold_t=13729, q4_delivered_t=2131),
                scope="Jiuling IPO drafts. Multiple sites, grades and production routes. Purchases are not issues, "
                      "delivery is not processing, and hedge results are already in the disclosed revenue."), energy, inputs
