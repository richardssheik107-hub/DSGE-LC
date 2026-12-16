"""Common, read-only inputs. No tracked files are modified."""
from pathlib import Path
import sys,os,json,hashlib,platform,subprocess
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
def locate(key,v):return Path(os.environ.get(key,str(v))).resolve()
REPO=locate('LC_REPO',HERE.parents[1])
HOME=locate('LC_PHASE1_HOME',REPO/'local/lc_phase1')
ORIG=locate('LC_ORIG',REPO/'data/licensed')
PAIRS=locate('LC_PAIRS',HOME/'逐合约对照_仅限本地.csv')
OUT=locate('LC_OUTPUT',HOME/'计算结果')
CFG=json.loads((HERE/'设计.json').read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check():
    assert sha(HERE/'设计.json')=='61f0ed11b4ca652691020d3d0c3c0458c4191056863e2083be2eca89d24e81a6'
    if not __debug__:raise RuntimeError('Validation needs Python assertions enabled')
    required=json.loads((HERE/'model_inputs.json').read_text(encoding='utf8'))
    if required['input_commit']!=CFG['git']:raise ValueError('Mismatched input revision')
    for rel,digest in required['files'].items():
        raw=(REPO/rel).read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError('Input changed: '+rel)

check()
sys.path.insert(0,str(REPO))
def write(df,name):
    OUT.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(df)
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n',float_format='%.15g')
    return df
def put(obj,name):
    OUT.mkdir(exist_ok=True,parents=True)
    def encode(o):
        if isinstance(o,np.ndarray):return o.tolist()
        if isinstance(o,np.generic):return o.item()
        if isinstance(o,Path):return o.name
        raise TypeError(type(o))
    (OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,default=encode,allow_nan=False,indent=2)+'\n',encoding='utf8')
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def get(name):return json.loads((OUT/(name+'.json')).read_text(encoding='utf8'))
