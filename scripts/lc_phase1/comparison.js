const X = JSON.parse(el('comparison').textContent);
titles.push('缺口对照');
Object.assign(A, {
  gapTarget: 'z_m',
  gapDate: '15',
  gapForm: 'substitution',
  gapLag: '0',
  gapRule: 0,
  gapWeight: 0,
});
const regimes = ['连续单月', '跨月累计', '后报推算'];
const formats = { substitution: '替代部分成本信息', additive: '叠加现货报价' };
const weights = ['0', '0.25', '0.50', '0.75', '1.00'];
const getVariant = (index) => X.grid[[A.gapTarget, A.gapDate, A.gapForm, A.gapLag, index].join('|')];
function compareRows() {
  const rows = [
    [
      '目标',
      '可见时点',
      '观测关系',
      '报价滞后月数',
      '挂钩系数',
      '允许使用相对价',
      '仅价格与产量',
      '连续单月_考虑联动',
      '跨月累计_考虑联动',
      '后报推算_考虑联动',
      '连续单月_忽略联动',
      '跨月累计_忽略联动',
      '后报推算_忽略联动',
    ],
  ];
  for (const [k, v] of Object.entries(X.grid)) {
    const [target, d, form, lag, idx] = k.split('|');
    rows.push([
      targets[target],
      cutoffs[d],
      formats[form],
      lag,
      weights[idx],
      ['5', '10'].includes(d) ? '是' : '否',
      ...v,
    ]);
  }
  return rows;
}
function comparison() {
  const title = intro(
    '缺口对照　/　合成试算',
    '缺了三份旬报，能保留多少成本信息？',
    '以零预测为基准，比较三种资料处理方法能减少多少均方误差。35 个月，34 个考察期，创新幅度为 0.001。',
    controls(
      drop('gapTarget', '目标', targets) +
        drop('gapDate', '截至', Object.fromEntries(Object.entries(cutoffs).slice(0, 4))),
    ),
  );
  const data = weights.map((_, i) => getVariant(i));
  const y = data[A.gapWeight];
  const at = 1 + A.gapRule * 3;
  const selected = y.slice(at, at + 3);
  const percentage = (x) => pct(x * 100, 2, false);
  const change = (x) =>
    Math.abs(x) < 0.00005
      ? '持平'
      : (x > 0 ? '提高 ' : '降低 ') + (100 * Math.abs(x)).toFixed(2) + ' 个百分点';
  const metrics = stats([
    ['仅现价与产量', percentage(y[0]), '按产量披露精度取整'],
    [regimes[0], percentage(selected[0]), 28 - Number(A.gapLag) + ' 个单月变化', 'blue'],
    [regimes[1], percentage(selected[1]), '再加 3 个两月累计变化', 'teal'],
    [regimes[2], percentage(selected[2]), 34 - Number(A.gapLag) + ' 个单月变化（含推算）', 'amber'],
  ]);
  const mark = drop('gapForm', '形式', formats) + drop('gapLag', '报价', { 0: '当月', 1: '上月' });
  const options = seg('gapRule', ['考虑联动', '忽略联动']);
  const early = ['5', '10'].includes(A.gapDate);
  const gap = selected[2] - selected[0];
  const cap =
    A.gapRule === 0 && gap > 0.00005
      ? '跨月累计保留了后报推算增益的 <b>' +
        (((selected[1] - selected[0]) / gap) * 100).toFixed(1) +
        '%</b>。'
      : '';
  const cutoffNote = early ? '第 5 天和第 10 天可用已公布的现货与投入相对价格。' : '';
  const priceNote =
    A.gapForm === 'substitution' ? '投入代理中成本占 1 − g，报价占 g。' : '成本权重保持为 1，另加 g 倍报价。';
  const left = card(
    '价格联动如何影响得分',
    controls(mark) +
      legend([
        [regimes[0], blue],
        [regimes[1], green],
        [regimes[2], orange],
      ]) +
      '<div class="chart" id="shift"></div>' +
      spread(htm('b', '挂钩系数 g', 'small'), seg('gapWeight', weights)) +
      tip(priceNote + cutoffNote + (A.gapLag === '1' ? '使用上月报价时剔除首期投入变化。' : '')),
    options,
  );
  const fmtLink = (url, txt) => `<a target="_blank" rel="noopener noreferrer" href="${url}">${txt} ↗</a>`;
  const right = card(
    '三种方法怎样处理同一处缺口',
    htm(
      'div',
      [
        ['01　连续单月', '只比较相邻且三旬报价都齐全的两个月。少一份旬报，会同时失去前后两个单月变化。'],
        [
          '02　跨月累计',
          '保留有原表的两个端点。例如 2022 年 12 月到 2023 年 2 月，只计算一个两月总变化，1 月仍为空。',
        ],
        [
          '03　后报推算',
          '用下一旬公布的价格减去涨跌额，推算上期价格。计算剔除通胀的投入变化，还要等相应的 CPI 发布。',
        ],
      ]
        .map(([a, b]) => htm('div', htm('h3', a) + htm('p', b)))
        .join(''),
      'contrast',
    ) +
      tip(
        '现价、产量、开工率和投入同时可核对的单月变化，采用后报推算后从 ' +
          X.direct +
          ' 期增至 ' +
          X.more +
          ' 期。两种口径在次月末都只有 ' +
          X.visible +
          ' 期可见。',
      ) +
      note('合成试算采用相同的测量误差设定。负分表示均方误差超过零预测。'),
    pill('历史覆盖'),
  );
  const caseTable = table(
    ['春节停发', '推算硫酸', '推算液碱', '后续旬报', '跨月区间', '跨月投入变化可见日'],
    X.gaps.map((r) => [
      fmtLink(r.schedule, r.when),
      r.acid.toFixed(1),
      r.naoh.toFixed(1),
      fmtLink(r.page, r.published),
      r.start + ' 至 ' + r.end,
      r.ready,
    ]),
  );
  const detail = card(
    '三次停发与资料来源',
    caseTable +
      note(
        '三年发布日程均列明春节停发。国家统计局对 2024 年 2 月的' +
          fmtLink(X.advice, '正式答复') +
          '说明了推算方法。另两次沿用同一算法作敏感性检查。推算价仅作对照。',
      ),
    pill('元 / 吨辅料'),
    'top',
  );
  const statement =
    A.gapDate === '0' && A.gapTarget === 'e_m'
      ? '当月末没有当期创新的可用观测，三种方法得分均为零。'
      : `与连续单月相比，跨月累计<b>${change(selected[1] - selected[0])}</b>，后报推算<b>${change(gap)}</b>。${cap}`;
  el('app').innerHTML = title + metrics + grid(left, right) + call(statement) + detail;
  graph(
    'shift',
    [blue, green, orange].map((color, i) => [data.map((row) => row[at + i] * 100), color]),
    weights,
    '三种资料处理方法与挂钩系数',
    A.gapWeight,
    'gapWeight',
  );
}
