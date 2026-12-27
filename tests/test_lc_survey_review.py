"""Public aggregate checks and fictional examples of the screening rules."""
import unittest

from scripts.lc_evidence import survey_review as s


class SurveyReview(unittest.TestCase):
    def test_release(self):
        r = s.verify_public()
        self.assertEqual(r['matched'] + 1, r['inspected'])
        self.assertEqual(r['items_checked'], r['selection'][1] - r['selection'][0])
        self.assertEqual(r['selected_articles'][1] - r['selected_articles'][0], r['matched'])
        topics = s.rows(s.CAT / 'survey_coverage.csv')
        self.assertEqual(sum(int(x['本轮登录核对']) for x in topics), 50)
        self.assertEqual(sum(int(x['新增筛选项']) for x in topics), 88)

    def test_flags_are_retained_in_remarks(self):
        for url, code in [(s.BLOCK, 'ACCESS_LIMITED'), (s.AMBIG, 'SOURCE_AMBIGUOUS')]:
            raw = dict(来源=url, 备注='既有备注', 证据='待核')
            updated = s.annotate(raw, set())
            self.assertIn(code, updated['备注'])
            self.assertIn(raw['备注'], updated['备注'])
            self.assertEqual(raw['证据'], updated['证据'])
            self.assertNotIn(code, raw['备注'])

    def setUp(self):
        shared = dict(来源='https://example.invalid/test', 工艺='测试', 统计期='2026-01-01',
                      区间终日='', 发布时点='2026-01-02', 单位='测试单位')
        self.old = dict(shared, 序号='1', 类别='测试专题', 原始指标顺序='甲 / 乙', 原记录='1 / -2')
        self.new = dict(来源=shared['来源'], 序号='1', 核对日='2026-12-27', 页面登录='是',
                        标示发布时点=shared['发布时点'], 单位=shared['单位'], 访问结果='已读正文',
                        正文工艺=shared['工艺'], 正文统计日=shared['统计期'], 正文区间终日='',
                        正文样本家数='3', 正文数值='1.0 / -2.00')
        self.fields = [dict(shared, 指标=k, 证据=s.v.ABSTRACT, 数据表='测试专题', 样本家数='3', 数值=v)
                       for k, v in [('甲', '1'), ('乙', '-2')]]

    def test_body_requires_identity_order_scope_and_signed_values(self):
        self.assertTrue(s.confirm(self.old, self.new, self.fields))
        for change in [dict(正文数值='1 / 2'), dict(正文统计日='2026-01-02'), dict(单位='另一单位'),
                       dict(正文样本家数='4'), dict(页面登录='否'), dict(访问结果='仅摘要')]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.confirm(self.old, self.new | change, self.fields)
        for bad in [[], self.fields[::-1], [dict(self.fields[0], 证据=s.v.BODY), self.fields[1]]]:
            with self.assertRaises(ValueError):
                s.confirm(self.old, self.new, bad)

    def test_access_denial_cannot_supply_body_values(self):
        flags = dict(来源=s.BLOCK, 序号='13')
        scope = dict(工艺='锂辉石', 统计期='2026-10-22')
        queue = self.old | flags | scope
        fields = [x | scope | dict(来源=s.BLOCK) for x in self.fields]
        review = {k: '' if k.startswith('正文') else v for k, v in self.new.items()}
        review.update(flags, 访问结果='暂无新能源频道访问权限')
        self.assertFalse(s.confirm(queue, review, fields))
        with self.assertRaises(ValueError):
            s.confirm(queue, dict(review, 正文数值='1 / -2'), fields)
