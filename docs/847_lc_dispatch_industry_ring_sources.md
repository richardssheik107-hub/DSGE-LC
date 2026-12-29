# 847　更换调查范围会不会推翻两环判断

复用 [741](741_lc_dispatch_transfer.md) 的五矿 2026 年 2 月 23 日和 5 月 23 日印次。只取非 E 列，每份报告内连续取端点。RC 为冶炼加正极，RCO 再含其他。正极范围与原来的下游不完全相同，部分非 E 列还与周表相同，保留各自边界。第一份仅覆盖首段。

沿用 [844](844_lc_dispatch_industry_rings_path.md) 的原 D 净流量和自由正尺度。固定留存率 0.99 或 1，各表每段都没有可行历史。允许留存率逐月在二者间变动时，按 [845](845_lc_dispatch_industry_retention.md) 算得

|窗口|RC 最小月度误差上限占期初合计|RCO 同指标|RCO 零误差且正尺度|
|---|---:|---:|---:|
|2025 年 8–10 月|3.8165%|2.2489%|0/4096|
|2026 年 2–4 月|2.8531%|0|32/4096|

2025 年 9 月两项期末值与原表相同，但 8 月基数不同，RC 合计从原表的增加变为下降。扣除 1% 损耗后，两表当月需补入量均为正。即使 RC 无损耗时三个月方向都能匹配，水平仍不相容。

第二段 32 条是有意义的反例。它们同时改变了覆盖范围和损耗限制，只说明不能把原两环表的排除外推到所有口径。未用这些历史替换原市场得分。

```powershell
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_ring_sources --lab "$lab"
```

[登记](../references/lc_evidence_dispatch_industry_ring_sources_20261229.json) · [双档签收](validation/lc_evidence_dispatch_industry_ring_sources_20261229.json)
