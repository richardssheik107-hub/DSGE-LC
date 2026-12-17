"""No private files required. Use synthetic rows for PDF parser edge cases."""
from decimal import Decimal as D
import unittest

from scripts.lc_evidence import buildout_cross as cross


def bond_page(source):
    first = 2022 if source == "TQ2025" else 2023
    head = ("表5-33 " if first == 2022 else "") + "产品 类型 " + " ".join(
        f"{y}年" for y in range(first, first+3))
    body = " 产能 500 500 500 产量 100 110 120 产能利用率 20% 22% 24% 销量 80 88 96 产销率 80.00% 80.00% 80.00% "
    note = "注：" + cross.NOTES[source]
    if first == 2022:
        return {(source, 103): head + "".join(p + body for p in cross.PRODUCTS) + note}
    return {(source, 85): head + "碳酸锂" + body, (source, 86): "氢氧化 锂" + body + note}


class ScopeTests(unittest.TestCase):
    def test_display_half_steps(self):
        four = [D(1)] * 4
        a = cross.difference(four, [D("6.00")])
        self.assertEqual(a["差额吨"], "-2.00")
        self.assertEqual(a["半步界吨"], "2.005")
        self.assertTrue(a["显示精度可容零"])
        self.assertFalse(cross.difference(four, [D("6.01")])["显示精度可容零"])
        self.assertTrue(cross.difference([D(1)], [D(2)])["显示精度可容零"])
        self.assertEqual(D(cross.difference([D("1.00")], [D("0.98")])["差额下界吨"]), D(".010"))
        with self.assertRaises(ValueError):
            cross.difference([], four)

    def test_unchanged_ratio_and_changed_sales(self):
        self.assertTrue(cross.ratio_ok(D(7874), D(10883), D("138.21")))
        self.assertFalse(cross.ratio_ok(D(7874), D(10911), D("138.21")))

    def test_common_years_only(self):
        old = cross._bond(bond_page("TQ2025"), "TQ2025")
        newer = cross._bond(bond_page("TQ2026"), "TQ2026")
        self.assertEqual(len(old), 12)
        self.assertEqual(set(newer), {(y, p) for y in (2023, 2024) for p in cross.PRODUCTS[:2]})
        self.assertEqual(newer[2024, "氢氧化锂"]["销量"], D(88))

    def test_table_notes_required(self):
        for source, page in (("TQ2025", 103), ("TQ2026", 86)):
            data = bond_page(source)
            data[source, page] = data[source, page].replace("委外加工", "其他")
            with self.assertRaises(ValueError):
                cross._bond(data, source)


if __name__ == "__main__":
    unittest.main()
