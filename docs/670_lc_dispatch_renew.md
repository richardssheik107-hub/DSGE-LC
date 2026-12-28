# 670、692–693、696　高库存解向前滚动一期后还成立吗

[655 六期条件树](655_lc_dispatch_warm.md)在原高库存开端通过了八对创新的检查。这里固定其中原来失效、经初始化修复的第 4 对（从 0 编号），将原决策真实生成的八个实物后继逐一作为起点。两种开端抵押符号分别为 9 和 8。每棵树保留六次转移，原投影末期成为必须满足动态条件的倒数第二层。

## 同一套方程的完整重解

每棵树先在新增的 262,144 个末端位置使用 654 的局部初始化，再联立更新全部层。内部目标 1e−10，最多 18 次迭代，最多 10 次减半，原验收容差 1e−8。独立 B 进程重建初值、核对末次控制与两种抵押符号，保留失败记录。达到末端初值要求仅允许进入整树步骤。

八棵树的局部初值均通过，进入滚动后的完整六期检验只有 **4/8** 通过。每棵树分别复核两个继承抵押符号，合计 1,198,368 条动态边。

|实物后继（从 0 编号）|接受更新次数|原始与缩放残差的最大值|判断|
|---|---:|---:|---|
|0|9|3.97e−14|通过|
|1|9|4.05e−14|通过|
|2|10|3.95e−14|通过|
|3|8|3.87e−14|通过|
|4|0|0.985164|没有可接受的首步|
|5|0|0.985207|没有可接受的首步|
|6|18|0.109540|达到迭代上限|
|7|18|0.230501|达到迭代上限|

八个后继必须全部通过，才允许把八套新控制一起接回原根重新核验。当前不得筛选成功后继、重配概率或宣称长期滚动一致。这个试验也不否定原来给定末期规则下的六期条件解。

## 失败从哪里开始

把每棵树原先的末期当作新的动态节点。692 在首次整树迭代之前逐一核对每棵树的 32,768 个此类节点。金融部门的原始债券欧拉误差为

$$
R_F=p^b-\beta E[(C_F/C'_F)^{\gamma_F}].
$$

- 0–3 号后继没有 $|R_F|>0.1$ 的节点，4–7 号依次有 1,386、1,428、970、998 个，共 4,782 个。0.1 仅供定位，原验收标准不变。
- 四个困难后继的最大绝对误差均为正，约 0.975。在对应节点，当期金融部门消费仅为下一期消费负幂均值的 4.68%–5.19%。这是旧末期延展时的初值诊断。
- 大误差与旧工人借款边界重合的节点依次只有 64、58、0、0 个。工人末期投影解释不了全部问题。也不能把金融方程的起始误差直接解释为现实金融约束的因果影响。

## 局部修正为什么仍然不够

693 对每个后继只取绝对误差最大的第一处，保留该父节点和全部八个实物子节点。仅计算牛顿方向时，将金融债券这一行改用债价对数减去预期贴现值的对数。用原始目标函数决定回溯与接受，重新计算原始方程。4–7 号原方向首次接受步长为 1/64，对数方向为 1，分别用 6 步和 5 步达到内部目标。

696 对上述 4,782 个父节点及其全部子节点按后继分组联立计算。局部最大残差均小于 1.2e−12。固定更早决策并重新生成状态，最大误差退到第 4 层。四组第 4 层原始峰值依次约为 0.647、0.647、0.641、0.644，缩放后约为 0.911、0.913、0.732、0.735。单独校正续期会改变上一层所面对的未来价格和边际效用，不能把这些局部解直接当作新政策。

## 713　把上游节点和所有兄弟分支一起求解

[扩大局部范围的复核](validation/lc_evidence_dispatch_nested_20261228.json)沿用 693 的原峰值，针对 4–7 号各向根部回退一、二、三层。分别保留两次、三次和四次转移以及各自全部后代。两种方向均从原 670 初值开始，不借用较浅解。每格按“原方向步数 / 对数方向步数”排列。

|后继|两次转移|三次转移|四次转移|
|---|---:|---:|---:|
|4|9 / 8|11 / 8|18 未过 / 9|
|5|10 / 8|11 / 9|15 / 9|
|6|9 / 7|14 / 7|17 / 9|
|7|8 / 8|9 / 6|14 / 8|

原方向 11/12、对数方向 12/12 达到原方程数值门槛。第 4 号的四次转移块，原方向到第 18 步停在 1.24e−7，对数方向 9 步降到 1.34e−12。其余 11 个都通过的区块中，10 个减少了迭代步数，1 个持平。终值残差没有一致的大小顺序。

这个对照只检查保留的八个实物代表、全部局部转移、原方程和工人借款余量。求解与独立进程回放都取 B 档，回放核起点、记录的下降轨迹及最终控制，不重跑中间搜索。起点随深度而变，不能把它解释成固定起点下的期限收敛。没有把外层祖先接回，也没有以 713 替代 670 的双抵押符号全分支经济验收。下一步应把这一方向引入完整六期消元，从原失败起点重新开始。

## 记录与复算

[670 完整续期](validation/lc_evidence_dispatch_renew_20261228.json) · [692 初始诊断](validation/lc_evidence_dispatch_edge_finance_20261228.json) · [693 方向对照](validation/lc_evidence_dispatch_log_local_20261228.json) · [696 全部大误差区块](validation/lc_evidence_dispatch_spliced_20261228.json)

在仓库根目录执行，$base 和 $dest 是已授权的原始复算目录及后续试验目录，保留 655 的完整签收档案。若已具备签收档案可跳过对应求解步骤。原始数组不随仓库分发。

~~~powershell
foreach ($k in 0..7) {
    python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_renew_prepare --base "$base" --root "$dest" --child $k
    foreach ($a in 'run','verify') {
        python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_renew_solve --base "$base" --root "$dest" --child $k --workers 7 --action $a
    }
}
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_renew_release --base "$base" --private "$dest"
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_edge_release --base "$base" --private "$dest"
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_log_release --base "$base" --private "$dest"
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_spliced_release --base "$base" --private "$dest"
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_nested_release --base "$base" --private "$dest" --children 4 6
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_nested_release --base "$base" --private "$dest" --children 5 7
python -B -X utf8 -W error -u -m scripts.lc_evidence.dispatch_nested_release --base "$base" --private "$dest"
~~~

上述私有入口可能向本地写入中间结果，696 在缺少缓存时会重解。对各 release 模块省略全部参数，仅核公开证据。首次生成摘要在相应私有复算命令后加 --publish。
