"""Disclosure registry for section 131. Pages count the cover, text ignores whitespace.

The two September revisions are archived copies of filings, not exchange-hosted
downloads. Date is the filing/archive date, never the assumed time of a restart.
"""
from datetime import date, datetime
from urllib.parse import urlparse

from .record import digest, read, require


REUSED = {'ji22', 'jiIR', 'jiY'}
REGISTRY = {
    'ji22': {
        'title': "江特电机混线改造公告",
        'date': "2022-07-15",
        'url': "https://static.cninfo.com.cn/finalpage/2022-07-15/1214041017.PDF",
        'retrieved': "2026-12-22T23:00:22.034233+08:00",
        'size': 122781,
        'sha256': "d9d03e4ceb91b28fbeeb185a5e7871449b6fa30ea3bf6e7b25e8c29928bbb64f",
        'anchors': {
            '1': ["两条", "年产1.5万吨", "锂云母兼容改造", "供货渠道"],
        },
    },
    'jiIR': {
        'title': "江特电机投资者记录",
        'date': "2024-11-13",
        'url': "https://static.cninfo.com.cn/finalpage/2024-11-13/1221712330.PDF",
        'retrieved': "2026-12-22T23:00:25.814146+08:00",
        'size': 193320,
        'sha256': "06e811e868c26a3e1a595ecf25b0e496188a33b4d00417b6aed5d1087cdd2a6c",
        'anchors': {
            '1': ["两条锂云母", "两条锂辉石/锂云母混线", "4.5万吨/年"],
            '2': ["公司外购的锂辉石", "采购价格随碳酸锂"],
        },
    },
    'jiY': {
        'title': "江特电机2024年报",
        'date': "2025-04-29",
        'url': "https://static.cninfo.com.cn/finalpage/2025-04-29/1223377375.PDF",
        'retrieved': "2026-12-22T23:00:24.907464+08:00",
        'size': 3952904,
        'sha256': "33af4bf9b5bb9381e342ed9a08314ea886089db173bf38119fb98f8192b60ab8",
        'anchors': {
            '22': ["生产量吨15,485.239,083.21", "库存量吨522.05815.05", "销售量吨15,778.239,179.21"],
        },
    },
    'jp': {
        'title': "江特电机拟停产检修",
        'date': "2025-07-22",
        'url': "https://static.cninfo.com.cn/finalpage/2025-07-22/1224236733.PDF",
        'retrieved': "2026-12-23T00:14:36.666999+08:00",
        'size': 284027,
        'sha256': "312014fe46feeb82cc9df614bae535d4cbc772da4d0012cee2ecebf47b49525e",
        'anchors': {
            '1': ["全部锂盐生产线", "预计于2025年7月25日", "26天左右", "已有销售合同", "宜春银锂", "不会影响已有销售合同"],
        },
    },
    'jr': {
        'title': "江特电机检修完成暨复产",
        'date': "2025-08-20",
        'url': "https://static.cninfo.com.cn/finalpage/2025-08-20/1224516983.pdf",
        'retrieved': "2026-12-23T00:14:37.279677+08:00",
        'size': 80193,
        'sha256': "a99245745fa159f2c9d003947ce3737070ab14dfcc999ed7fa477eea00cd88bb",
        'anchors': {
            '1': ["于前期停产", "将于近日正式复工复产"],
        },
    },
    'jh': {
        'title': "江特电机2025半年报",
        'date': "2025-08-22",
        'url': "https://static.cninfo.com.cn/finalpage/2025-08-22/1224531239.PDF",
        'retrieved': "2026-12-23T00:17:59.359027+08:00",
        'size': 914057,
        'sha256': "b3e76c9bab3e7a05d8fc1aefb071902fd595f3e56d1475ddc44886b9c74e3274",
        'anchors': {
            '12': ["自有矿山和外购矿石、卤水"],
        },
    },
    'shz': {
        'title': "江特电机狮子岭拟注销公告",
        'date': "2025-12-17",
        'url': "https://static.cninfo.com.cn/finalpage/2025-12-17/1224880823.PDF",
        'retrieved': "2026-12-23T00:21:01.946515+08:00",
        'size': 129394,
        'sha256': "d8a87521fe337c076aaf24034630cb6485eafd1f850821abcff6396e29614830",
        'anchors': {
            '1': ["120万吨/年", "露天可采储量已采完", "异议申请", "仍保有"],
        },
    },
    'fy25': {
        'title': "江特电机2025业绩预告",
        'date': "2026-01-31",
        'url': "https://static.cninfo.com.cn/finalpage/2026-01-31/1224958824.PDF",
        'retrieved': "2026-12-23T00:20:24.225012+08:00",
        'size': 122736,
        'sha256': "385f3d8b265fd92ad68ad698b7edf1a0f027342b5e3461618223d96aa688abb0",
        'anchors': {
            '1': ["茜坑尚未开采", "主要为外购", "采购价格与锂盐"],
        },
    },
    'jy': {
        'title': "江特电机2025年报",
        'date': "2026-04-29",
        'url': "https://static.cninfo.com.cn/finalpage/2026-04-29/1225240831.PDF",
        'retrieved': "2026-12-23T00:16:29.435042+08:00",
        'size': 1423732,
        'sha256': "f3861f9ce991fdc94b327393d287dd58f67c0d5e48128dc0c2b521ee11590a74",
        'anchors': {
            '21': ["锂矿采选及锂盐制造业销售量吨13,764.0815,778.23", "生产量吨13,610.0315,485.23", "库存量吨368.00522.05"],
        },
    },
    'h26': {
        'title': "江特电机2026半年业绩预告",
        'date': "2026-07-15",
        'url': "https://static.cninfo.com.cn/finalpage/2026-07-15/1225424267.PDF",
        'retrieved': "2026-12-23T00:20:25.417619+08:00",
        'size': 94486,
        'sha256': "f702a287e00de51c971df137edce72bf2a26274b613e9bbdb145765c74118326",
        'anchors': {
            '1': ["尚未开采", "主要为外购", "产能利用率不足", "单位生产成本较高"],
        },
    },
    'mine': {
        'title': "江特电机茜坑项目进展",
        'date': "2026-11-19",
        'url': "https://static.cninfo.com.cn/finalpage/2026-11-19/1225677210.PDF",
        'retrieved': "2026-12-23T00:21:01.353841+08:00",
        'size': 117848,
        'sha256': "347af6396b63578fe7c173ce0fa27d75f47f259942b46f63ba2762b4d12a22f7",
        'anchors': {
            '1': ["生产规模300万吨/年", "2024年4月9日"],
            '2': ["开工建设准备", "2024年5月14日"],
        },
    },
    'y0': {
        'title': "永杉锂业审核问询回复原稿",
        'date': "2026-08-19",
        'url': "https://static.cninfo.com.cn/finalpage/2026-08-19/1225481002.PDF",
        'retrieved': "2026-12-23T00:17:57.756265+08:00",
        'size': 2600553,
        'sha256': "71f6b5e0e33b6dde03d8f501a8b735872bf4d7a794d174c5f1f52855c194bca5",
        'anchors': {
            '89': ["20,344.5213,814.2767.90%", "21,863.0114,463.0966.15%"],
            '90': ["2025年6月17日", "8月1日"],
        },
    },
    'ya': {
        'title': "大华对永杉问询说明原稿",
        'date': "2026-08-19",
        'url': "https://static.cninfo.com.cn/finalpage/2026-08-19/1225481005.PDF",
        'retrieved': "2026-12-23T00:17:58.617136+08:00",
        'size': 4541117,
        'sha256': "bc8b2a619ce85ed138b246443adc2e644e0b8dcd7685c0448fb29605e37ef9a0",
        'anchors': {
            '60': ["20,344.5213,814.2767.90%", "21,863.0114,463.0966.15%"],
        },
    },
    'y1': {
        'title': "永杉锂业审核问询回复修订稿",
        'date': "2026-09-09",
        'url': "https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/2026/2026-9/2026-09-09/12592385.PDF",
        'retrieved': "2026-12-23T00:17:29.974918+08:00",
        'size': 2749134,
        'sha256': "4b1b1a7b48da6b566b12e127ffa8e80d758df4c37431c0d7111589aaa38642cd",
        'anchors': {
            '1': ["锦州永杉", "2026年9月"],
            '48': ["主要原材料为锂辉石精矿"],
            '98': ["30,000吨电池级氢氧化锂", "15,000吨电池级碳酸锂", "9,805.487,948.1281.06%", "10,623.299,385.3188.35%", "20,344.5213,814.2767.90%", "21,863.0114,463.0966.15%", "15,000吨电池级氢氧化锂具备灵活转换"],
            '99': ["2025年6月17日", "8月1日", "爬坡", "2026年3月8日", "2026年4月16日", "停产期间未计算产能", "磷酸铁锂", "市场价格逐步上涨"],
        },
    },
    'y7': {
        'title': "大华对永杉问询说明修订稿",
        'date': "2026-09-09",
        'url': "https://file.finance.sina.com.cn/211.154.219.97%3A9494/MRGG/CNSESH_STOCK/2026/2026-9/2026-09-09/12592387.PDF",
        'retrieved': "2026-12-23T00:17:28.904531+08:00",
        'size': 3526637,
        'sha256': "88a9a77b8528a74b763fa509b9f7437320cd7606845a445249dc00e0408234d7",
        'anchors': {
            '65': ["0011009307号", "9,805.487,948.1281.06%", "10,623.299,385.3188.35%", "20,344.5213,814.2767.90%", "21,863.0114,463.0966.15%", "2025年6月17日", "8月1日", "2026年3月8日", "2026年4月16日"],
        },
    },
    'z1': {
        'title': "西藏矿业2025年报",
        'date': "2026-04-10",
        'url': "https://static.cninfo.com.cn/finalpage/2026-04-10/1225088270.PDF",
        'retrieved': "2026-12-23T00:14:38.687385+08:00",
        'size': 1116163,
        'sha256': "adf663465f8d897b2254588ba5c301fb6075099de5c0b7d4561ea6b5fc83c93f",
        'anchors': {
            '10': ["盐湖卤水→盐田蒸发", "膜过滤去杂", "沉锂反应"],
            '11': ["1.2万吨", "15.6万吨"],
            '13': ["2025年10月投产", "生产量吨13,346.00", "销售量吨10,934.61", "库存量吨2,602.304,283.57", "库存量吨728.80840.50", "2024年度公司无碳酸锂及氯化钾产品生产与销售"],
            '14': ["库存量吨2,411.39", "销售量吨524.80", "生产量吨656.51", "库存量吨131.71"],
            '21': ["尚处在产能爬坡阶段"],
            '151': ["7-9月进行试生产", "9月25日", "9月30日", "合格产品产量", "据实结算运营服务费", "固定结算单价"],
        },
    },
    'z2': {
        'title': "西藏矿业2026半年报",
        'date': "2026-08-11",
        'url': "https://static.cninfo.com.cn/finalpage/2026-08-11/1225466787.PDF",
        'retrieved': "2026-12-23T00:14:39.409940+08:00",
        'size': 747185,
        'sha256': "137fa3d8c3ef0adacb6aadb6b4f0dc78668cf13092e0670af9e136f7b74d2ddd",
        'anchors': {
            '9': ["盐湖卤水→盐田蒸发", "膜过滤去杂"],
            '10': ["未有锂精矿产品产出", "2,987.30吨", "2,263.70吨", "2,106.22吨", "32,665.00吨", "35,189.91吨", "上年同期尚未开展碳酸锂、氯化钾产品业务", "1.2万吨", "15.6万吨"],
            '15': ["供能方", "尚未达到预期目标", "设备与工艺"],
        },
    },
}


def index():
    by_host = {}
    hashes = set()
    for key, entry in REGISTRY.items():
        url = urlparse(entry['url'])
        host = 'file.finance.sina.com.cn' if key in {'y1', 'y7'} else 'static.cninfo.com.cn'
        stamp = datetime.fromisoformat(entry['retrieved'])
        require(url.scheme == 'https' and url.netloc == host and entry['date'] in url.path
                and date.fromisoformat(entry['date']) <= stamp.date() and stamp.tzinfo, key)
        require(entry['sha256'] not in hashes and len(bytes.fromhex(entry['sha256'])) == 32
                and entry['size'] > 0 and entry['anchors'], key)
        hashes.add(entry['sha256'])
        by_host[host] = by_host.get(host, 0) + 1
    return dict(documents=len(hashes), pages=sum(len(x['anchors']) for x in REGISTRY.values()),
                origins=by_host, sha256={k: x['sha256'] for k, x in REGISTRY.items()})


def verify(root, raw=None):
    """Private replay. A fresh all-PDF directory may replace the original two caches."""
    import pypdfium2 as pf
    checked = []
    for key, info in REGISTRY.items():
        folder = root / '停产预告外证' / '原件' if key in REUSED else root / '厂线实量原件'
        path = (folder if raw is None else raw) / (key + '.pdf')
        require(path.stat().st_size == info['size'] and digest(path) == info['sha256'], key)
        if raw is None:
            receipt = read(path.with_suffix('.json'))
            stamp = receipt.get('retrieved', receipt.get('accessed'))
            require(stamp == info['retrieved'] and all(receipt[i] == info[i]
                    for i in ('url', 'size', 'sha256')), 'Download receipt ' + key)
        with pf.PdfDocument(path) as doc:
            for p, terms in info['anchors'].items():
                page = doc[int(p) - 1]
                try:
                    text = page.get_textpage()
                    try:
                        s = ''.join(text.get_text_bounded().split())
                    finally:
                        text.close()
                finally:
                    page.close()
                require(all(term in s for term in terms), f'{key} page {p}')
                checked.append(dict(key=key, source=info['url'], page=p, terms=len(terms),
                                    date=info['date'], size=info['size'], sha256=info['sha256']))
    require(len(checked) == index()['pages'], 'Disclosure count')
    return checked
