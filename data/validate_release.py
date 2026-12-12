"""Verify bundle integrity and exercise the production loader on the target filesystem."""
import gzip,hashlib,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
def check(root):
    root=Path(root).resolve();audit=json.loads((root/'AUDIT.json').read_bytes())
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    for name,sha in json.loads((root/'FILES.json').read_text()).items():assert digest(root/name)==sha
    assert digest(root/'episode-index.jsonl.gz')==audit['index_sha256']
    old=root.parent/'expert_reference_action_v2_20261211'/'episode-index.jsonl.gz';assert digest(old)==audit['v2_index_sha256']
    sys.path.insert(0,str(root/'method'))
    from reference_reader import episodes,read_episode
    seen=set();n=0;selected={};pair=zip(episodes(root),map(json.loads,gzip.open(old,'rt')))
    for r,b in pair:
        eid=r['episode'];assert eid not in seen and {k:v for k,v in r.items() if k not in ('action_updates','schema')}=={k:v for k,v in b.items() if k not in ('action_updates','schema')}
        assert r['schema']=='expert-reference-action-v3';seen.add(eid);n+=r['frames']
        for t,(_,a,_) in r['action_updates'].items():
            if a!=b['action_updates'].get(t,[None,None])[1]:
                selected.setdefault(eid.split('/')[0],(r,int(t),a));break
        if eid=='RxR/train/2946':selected['empty']=(r,0,[])
        if len(seen)==1:selected['stop']=(r,(r['frames']-1)*4,None)
    assert n==648572 and len(seen)==30752 and len(selected)==4
    out={}
    for k,(r,t,expected) in selected.items():
        f=next(f for f in read_episode(root,r) if f['step']==t)
        if expected is None:assert f['terminal'] and all('S' in a for _,a in f['actions'])
        else:assert f['actions']==list(map(tuple,expected))
        assert f['rgb'].shape==(480,640,3) and f['heatmap'].shape==(131,) and np.isfinite(f['heatmap']).all()
        assert f['action_loss']==bool(f['actions']) and f['heatmap_loss']
        out[k]=[r['episode'],t]
    print(json.dumps(dict(index=audit['index_sha256'],episodes=len(seen),windows=n,readback=out)))
if __name__=='__main__':check(sys.argv[1])
