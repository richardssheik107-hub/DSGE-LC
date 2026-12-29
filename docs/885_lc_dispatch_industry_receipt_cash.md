# 885　按原来的消费比例，下游还有没有钱接货

在 [884](884_lc_dispatch_industry_joint_debt.md) 的同一实物点上，重建下游 E33 预算。首月可支配资源包括继承面额、上期头寸结算与产出，扣除工资、机动货、点价货、预付批次、调整和保管等费用。实际提取前期已付的货不再开票。原 D 的预算重构误差低于 2×10⁻¹⁶。

保留原下游贴现核，固定的是前后消费比。若工人要求的债价严格高于下游贴现质量总和，E35 要求下游借到面额下界。此时借款增加当期消费。即便把扣除工人后所有可用资源都划给下游，也可能不足以容纳这笔消费。各后继再独立给出同样宽松的资源上界。

|条件依次叠加|全部点|首月累库组|2025 年 12 月开端|878 收盘|878 结算|
|---|---:|---:|---:|---:|---:|
|884 厂商放宽且工人保留继承面额|2,294|373|182|462|428|
|保留原下游贴现核，债价方向相容|1,011|292|146|167|167|
|首月消费不超过可用上界|466|91|91|0|0|
|同时满足八个后继上界|188|0|0|0|0|

各列是重叠集合。收盘和结算留下的 167 点逐个配对为同一批，属于 104 个地址、2 个窗口。最低消费超过当月资源上限约 0.1660 至 0.3662 个模型单位。独立复核将加工费、原料补偿和预付分列，结果一致。无报价限制时保留的 188 个点来自 2025 年 8 月一个窗口。

## 解释范围

这个排除依赖继承的债务、旧头寸、原加工价差和下游跨期消费比例。若改变下游定价，工人和厂商留下的 2,294 点都未被宽松预算界排除，还需对原采购承诺重新验算。保留 10⁻⁸ 原始与缩放要求，数值外扩 10⁻¹¹，仅作必要条件。没有改动参数或添加需求冲击。

## 复算

以已签名的双档为输入。逐点结果只在授权目录保存，公开核验不读取原始数据。

~~~powershell
foreach ($ed in 'A','B') {
    python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_receipt_cash --lab "$lab" --edition $ed
    if ($LASTEXITCODE) { throw $ed }
}
python -B -X utf8 -W error -m scripts.lc_evidence.dispatch_industry_receipt_cash
python -B -X utf8 -W error -m unittest tests.test_lc_dispatch_industry_receipt_cash
~~~

[登记](../references/lc_evidence_dispatch_industry_receipt_cash_20261229.json) · [汇总回执](validation/lc_evidence_dispatch_industry_receipt_cash_20261229.json)
