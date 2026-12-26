"""Check the research catalogue and project registry, or refresh both with --write."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
INDEX = 'docs/README.md'
START = '<!-- research-index:start -->'
END = '<!-- research-index:end -->'
NUMBERED = re.compile(r'docs/((\d+)[a-z]?)_[^/]+\.md')
# Lower bounds, inclusive. A letter suffix stays with its numeric section.
TOPICS = (
    (1, '研究沿革、方程与随机求解'),
    (12, '稳态、参数依据与数据恢复'),
    (24, '产业观测、期现信息与初步检验'),
    (31, '结构检验、观测对齐与参数恢复'),
    (33, '价量方向、主动留货与跨期可行性'),
    (43, '生产排期、交货义务与库存货权'),
    (47, '排产偏差、开机决策与产能口径'),
    (55, '生产计划、公开预告与合同定价'),
    (62, '需求与原料消息、价量传导与去库'),
    (74, '留货决策、原料计价与期现升贴水'),
    (90, '分工艺供给、委外加工与订单交付'),
    (107, '需求预告、产线停复工与期现联合检验'),
    (123, '订单分期、设备冲击与工艺分化'),
    (141, '矿源供应、原料储备与期货持仓约束'),
    (154, '库存归属、履约备货与期货结算'),
    (172, '工艺选择、产线调度与高库存检验'),
    (190, '连续降载、原料替代与库存缓冲'),
    (201, '高库存过渡、长期求解与市场对照'),
    (216, '调库成本、排产预告与升贴水'),
    (228, '合同改期、生产偏差与报价时点'),
    (243, '远期误差、厂库调查与样本延长'),
    (255, '六组长期复算、排产信息与市场检验'),
    (269, '库存压力、产量去向与联合匹配'),
    (283, '库存与财富覆盖、长程验证及实验取舍'),
    (290, '锂辉石扩张、开工率与生产日历'),
    (319, '实测月表、工艺构成与同源市场对照'),
    (331, '生产约束、工艺冲击与联合识别'),
    (339, '216 价格增补、报价差异与共同冲击'),
    (348, '钢联调查、成本口径与下游排产'),
    (352, '长期路径复核、误差来源与数值精度'),
    (358, '库存货权、报价时点与实测波动'),
    (369, '实测冲击尺度、产能边界与库存选择'),
    (380, '持仓上限、订单兑现与同合约定价'),
    (390, '月度市场重放、生产计划与联合误差'),
    (397, '调查库存、生产约束与价量覆盖'),
    (406, '排产、工艺成本与期现价差'),
    (411, '逐月延续、借款限制与跨期一致性'),
    (419, '信息时点、抽样与实际排产'),
    (424, '真实供给与开工决策'),
    (430, '供需消息、库存与价格时点'),
    (436, '内生计划与联合市场检验'),
    (441, '需求兑现、库存货权与观测范围'),
    (448, '公告前报价与产量兑现'),
    (452, '同约消息、厂库与期货升贴水'),
    (458, '两份库存调查的共同约束'),
    (463, '客户货权、双合约报价与库存覆盖'),
    (470, '库存周转、生产工艺与可行边界'),
    (477, '企业交付、库存调查与生产批次'),
    (489, '首期创新与上期决策'),
    (498, '耗用、工艺成本与贸易核对'),
    (509, '工艺、库存分项与跨月价量对照'),
    (531, '上期决策与库存起点'),
    (549, '调查月和实报排产'),
    (570, '公告后的条件重解'),
    (576, '历史约束和市场联合核验'),
)


def numbered_docs(root):
    """Exclude private drafts in a checkout. Also support downloaded source archives."""
    if (root / '.git').exists():
        listing = subprocess.check_output(
            ['git', 'ls-files', '-z', '--', 'docs/'], cwd=root
        ).decode('utf-8').split('\0')
    else:
        listing = [p.relative_to(root).as_posix() for p in (root / 'docs').glob('*.md')]
    keys = [(int(m[2]), m[1], path) for path in listing if (m := NUMBERED.fullmatch(path))]
    if not keys or min(keys)[0] < 1:
        raise ValueError('Expected numbered research documents in docs/')
    return sorted(keys)


def item(label, path, text):
    heading = re.search(r'^#\s+(.+)$', text, re.M)
    if not heading:
        raise ValueError('Missing document title: ' + path)
    title = re.sub(rf'^{label}[\s｜]+', '', heading[1], flags=re.I).strip()
    title = title.replace('|', r'\|').replace('[', r'\[').replace(']', r'\]')
    links = re.findall(r'\]\(([^\s)#]+)\)', text)
    shortcuts = []
    for name, prefix, ext in (('程序', '../scripts/', '.py'),
                              ('结果', 'validation/', '.json'),
                              ('测试', '../tests/', '.py')):
        target = next((p for p in links if p.startswith(prefix) and p.endswith(ext)), None)
        if target:
            shortcuts.append(f'[{name}]({target})')
    extra = ' · '.join(shortcuts) or '—'
    return f'| {label} | [{title}]({Path(path).name}) | {extra} |'


def render(root, docs):
    sections = defaultdict(list)
    for number, label, path in docs:
        group = next(n for n, _ in reversed(TOPICS) if n <= number)
        text = (root / path).read_text(encoding='utf-8-sig')
        sections[group].append((label, item(label, path, text)))
    lines = [f'共 {len(docs)} 篇，分为 {len(sections)} 组。'
             '可在本页搜索编号或关键词，或从下表跳转。', '',
             '| 编号 | 研究主题 | 篇数 |', '| --- | --- | ---: |']
    blocks = []
    for n, title in TOPICS:
        if not (rows := sections.get(n)):
            continue
        span = f'{rows[0][0]}–{rows[-1][0]}' if len(rows) > 1 else rows[0][0]
        lines.append(f'| {span} | [{title}](#section-{n}) | {len(rows)} |')
        blocks.extend(['', f'<a name="section-{n}"></a>', '', f'### {span}　{title}', '',
                       '| 编号 | 原文 | 复核入口 |', '| --- | --- | --- |'])
        blocks.extend(row for _, row in rows)
        blocks.extend(['', '[返回分主题目录](#分主题目录)'])
    return '\n'.join(lines + blocks)


def sync(root, write=False):
    docs = numbered_docs(root)
    index = root / INDEX
    project = root / 'project.json'
    old_index = index.read_text(encoding='utf-8')
    if (old_index.count(START) != 1 or old_index.count(END) != 1
            or old_index.index(END) < old_index.index(START)):
        raise ValueError('Expected a single delimited catalogue in ' + INDEX)
    before, rest = old_index.split(START)
    after = rest.split(END)[1]
    desired = before + START + '\n\n' + render(root, docs) + '\n\n' + END + after

    status = json.loads(project.read_text(encoding='utf-8'))
    registered = status['current_documents']
    other = [p for p in registered if p != INDEX and not NUMBERED.fullmatch(p)]
    paths = [path for _, _, path in docs]
    for key in ('current_progress_document', 'latest_research_document'):
        if status[key] not in paths:
            raise ValueError('Expected a tracked numbered document for ' + key)
    names = [INDEX, *paths, *other]
    changed = []
    if old_index != desired:
        changed.append(INDEX)
        if write:
            index.write_text(desired, encoding='utf-8', newline='\n')
    if names != registered:
        changed.append('project.json')
        if write:
            status['current_documents'] = names
            project.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n',
                               encoding='utf-8', newline='\n')
    return changed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Refresh the catalogue and registered paths')
    args = parser.parse_args()
    changed = sync(ROOT, args.write)
    if changed and not args.write:
        raise SystemExit('Stale: ' + ', '.join(changed) + '. Run python scripts/research_index.py --write')
    print('Updated ' + ', '.join(changed) if changed else 'Research index and registry are in sync.')
