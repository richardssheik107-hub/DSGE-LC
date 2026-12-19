"""Fill a small disjoint tail of scheduled work using the unchanged checkpoint worker."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from . import region_states as state
from .record import digest,fingerprints,require,private_directory,write_json

rp=state.rp
au=state.au


def stamp():
    return datetime.now().astimezone().isoformat()


def warm(base,root,prefixes,hashes,worker):
    # On Windows only lower this auxiliary worker's scheduling priority.
    import sys
    if sys.platform=='win32':
        import ctypes
        k=ctypes.WinDLL('kernel32')
        k.GetCurrentProcess.restype=ctypes.c_void_p
        k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
        require(k.SetPriorityClass(k.GetCurrentProcess(),0x00004000)!=0,'Below normal priority')
    state.init(base,root,prefixes,hashes,worker)
    rp.model=state.model
    rp.original=[]


def run(base,root,workers):
    require(1<=workers<=4,'Small auxiliary pool')
    target=private_directory(root/'并行区块时刻')
    impact=root/rp.FB
    extra=root/state.DEST
    rp.folder_init(extra)
    m,info,index=au.header(base,root,rp.HB)
    prefixes=state.prefixes(m,root,index)
    hashes=fingerprints(state.FILES)
    schedule=list(rp.paired())
    supplemental=[(impact,*v,[],info['weights'],digest(Path(rp.__file__)))
                  for v in reversed(schedule[-20:])]
    historical=[(extra,*v) for v in reversed(list(state.jobs()))]
    begin=stamp()
    def fill(pool,stage,jobs,fn):
        for j in range(0,len(jobs),workers):
            # The primary pool consumes in increasing order. Leave at least 36 full
            # blocks between workers and stop before the second main pool exists.
            primary=[int(p.name.split('_')[1]) for p in impact.glob('impact_*')
                     if p.is_dir() and int(p.name.split('_')[1])<236]
            if (impact/'index.json').exists() or max(primary,default=0)>=199:
                return
            group=jobs[j:j+workers]
            for path,kind,g,*rest in group:
                require(not (path/f'{kind}_{g:04d}').exists(),'Refuse overlapping block')
            start=stamp()
            rec=dict(pool=stage,first=start,tags=[f'{v[1]}_{v[2]:04d}' for v in group])
            write_json(target/f'{stage}_{j:03d}_start.json',rec)
            result=dict(pool.map(fn,group))
            require(list(result)==rec['tags'],'Worker order')
            rec.update(end=stamp(),outputs={k:digest(group[0][0]/k/'audit.json') for k in result})
            write_json(target/f'{stage}_{j:03d}.json',rec)
            print(stage,j,rec['end'],flush=True)
    with ProcessPoolExecutor(max_workers=workers,initializer=warm,
            initargs=(base,root,prefixes,hashes,digest(Path(state.__file__)))) as pool:
        fill(pool,'paired',supplemental,rp.track)
        fill(pool,'history',historical,state.track)
    require(hashes==fingerprints(state.FILES),'Code drift')
    write_json(target/'index.json',dict(first=begin,end=stamp(),workers=workers,policy=info['weights'],
        completed={x.name:digest(x) for x in target.glob('*.json')},source=digest(Path(__file__))))
    print('Auxiliary checkpoint writes complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    run(args.base,args.root,args.workers)
