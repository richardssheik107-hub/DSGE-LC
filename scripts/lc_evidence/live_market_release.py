"""Verify the evidence package for the second real-market comparison (#448-472)."""
import argparse
from pathlib import Path

from .record import ROOT, VERIFY, digest, read, require, write_json

INDEX = ROOT/'references/lc_evidence_live_market_release_20261225.json'
MODULES = [
    ('inventory_clock','厂库月界'), ('prequote','公告前更新'), ('pricing_bridge','公告后发布'),
    ('execution_slope','执行斜率'), ('dated_children','消息更新'), ('output_increment','产量增量'),
    ('curve_bridge','公告前价差'), ('stock_target','库存目标'), ('basis_increment','升贴水分账'),
    ('basis_expectations','价格预期'), ('survey_mixture','调查混合'), ('month_bound','月末边界'),
    ('survey_bounds','调查细分'), ('news_channels','消息分解'), ('market_follow','市场后续'),
    ('custody_range','客户调查'), ('joint_quotes','两约联合'), ('joint_inventory','双约厂库'),
    ('custody_checks','客户口径'), ('coverage_level','库存月数'), ('custody_cone','方向条件'),
    ('dual_custody','双约货权'), ('inventory_offset','库存底量'), ('route_turnover','工艺周转'),
    ('coverage_direction','覆盖方向'),
]
REPLICAS = {449,451,453,454,462,467}


def private_projection(number,record):
    if number==450:
        from .live_pricing_bridge import public
        return public(record)
    if number in REPLICAS:
        require('replicas' not in record,'Local ledger must not claim verification of a second run')
        return dict(record,replicas=['A','B'])
    return record


def safe_path(root,key):
    path = (root/key).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(),'Missing or unsafe input: '+key)
    return path


def check_private(root,folder,number,public):
    previous = None
    for version in ('A','B'):
        path = root/(folder+version)
        report = safe_path(path,'audit.json')
        require(private_projection(number,read(report))==public,'Wrong local audit '+folder+version)
        if previous is not None:
            require(digest(report)==previous,'A and B summaries differ')
        previous = digest(report)
        for file,h in public['local_sha256'].items():
            require(digest(safe_path(path,file))==h,'Different ledger '+folder+version+'/'+file)


def catalogue(archive=None):
    """Read-only. Use LF digests for repository text and bytewise digests for private CSVs."""
    if archive is not None:
        require(not archive.resolve().is_relative_to(ROOT),'Use the original external archive')
    pinned,items = {},[]
    for number,(name,folder) in enumerate(MODULES,448):
        filename = f'lc_evidence_live_{name}_20261225.json'
        result = VERIFY/filename
        files = [ROOT/'references'/filename,ROOT/f'scripts/lc_evidence/live_{name}.py',
                 ROOT/f'tests/test_lc_live_{name}.py',ROOT/f'docs/{number}_lc_live_{name}.md',result]
        item = read(result)
        for key,h in item['sha256_lf'].items():
            if key in pinned:
                require(pinned[key]==h,'Two editions of '+key)
            else:
                require(digest(safe_path(ROOT,key),True)==h,'Source drift in '+key)
                pinned[key] = h
        table = item['local_sha256']
        require(table and all(Path(f).name==f and f.endswith('.csv') and len(bytes.fromhex(h))==32
                for f,h in table.items()),'Private files must be digest references only')
        if archive is not None:
            check_private(archive,folder,number,item)
        items.append(dict(section=number,local_prefix=folder,tables=len(table),
                     sha256_lf={f.relative_to(ROOT).as_posix():digest(f,True) for f in files}))
    return dict(inputs=len(pinned),tables_per_copy=sum(x['tables'] for x in items),sections=items)


def validate(archive=None):
    result = catalogue(archive)
    require(result==read(INDEX),'The verified package does not match its recorded index')
    return dict(sections=len(result['sections']),inputs=result['inputs'],
                tables_per_copy=result['tables_per_copy'],
                private='A and B verified' if archive is not None else 'not requested')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--create-index',action='store_true')
    args = parser.parse_args()
    if args.create_index:
        require(args.archive is not None,'Creating a new index requires both authorized copies')
        write_json(INDEX,catalogue(args.archive))
    print(validate(args.archive))
