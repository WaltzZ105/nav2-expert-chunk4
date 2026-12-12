"""Build a local random-access view of the signed, balanced expert release."""
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

DTYPE = np.dtype([('episode','<i4'),('step','<i4'),('shard','<i4'),('offset','<i8'),('size','<i4'),
                  ('heat','<f4',(131,)),('cells','u1',(6,)),('codes','u1',(6,4))])
ALPHABET = 'FLRS'
INDEX_SHA='e6cf1ced8bb299a451d203c0c5c37cc1d647076188f08e3a18b010485530dc7d'


def prepare(release, dest):
    dest.mkdir(parents=True,exist_ok=True)
    shards=dest/'shards'
    shards.mkdir(exist_ok=True)
    data=(release/'episode-index.jsonl.gz').read_bytes()
    assert hashlib.sha256(data).hexdigest()==INDEX_SHA
    rows=list(map(json.loads,gzip.decompress(data).splitlines()))
    checks=json.load(gzip.open(release.parent/'expert_reference_all_20261211'/'archive-sha256.json.gz'))
    by=defaultdict(list)
    offset=0
    for n,r in enumerate(rows):
        by[r['archive']].append((n,offset,r))
        offset+=r['frames']
    assert (offset,len(rows),len(by))==(648572,30752,12134)
    frames=np.lib.format.open_memmap(dest/'frames.partial.npy',mode='w+',dtype=DTYPE,shape=(offset,))
    episodes=[None]*len(rows)

    def build(item):
        sid,name=item
        local=shards/f'{sid}.tar'
        blob=local.read_bytes() if local.exists() else (release.parent/name).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==checks[name],name
        if not local.exists():
            temp=local.with_suffix('.partial')
            temp.write_bytes(blob)
            temp.replace(local)
        with tarfile.open(fileobj=io.BytesIO(blob)) as z:
            def obj(member):
                return json.loads(gzip.decompress(z.extractfile(member).read()))
            tasks={v['episode']:v['instruction'] for v in obj('index.json.gz')['tasks']}
            h=obj('E/heat.json.gz');expert=obj('E/replay.json.gz')['actions']
            grid=np.asarray([xy for xy,_,_ in h[0]['cells']],dtype=np.float32)
            heats=np.asarray([[0. if s is None else s for _,_,s in f['cells']] for f in h],np.float32)
            for ei,start,r in by[name]:
                labs=obj(r['base_labels'])
                assert len(labs)==r['frames']==len(h)
                part=frames[start:start+len(labs)]
                part['episode']=ei;part['shard']=sid;part['heat']=heats
                part['cells']=255;part['codes']=255
                for i,l in enumerate(labs):
                    step=l['step'];raw=l['actions'];update=r['action_updates'].get(str(step))
                    if update:
                        assert not l['terminal'] and update[0]==raw and update[2]=='balanced'
                    acts=update[1] if update else raw
                    im=z.getmember(l['rgb'])
                    frame=part[i]
                    frame['step']=step;frame['offset']=im.offset_data;frame['size']=im.size
                    assert step==4*i and 0<=step<len(expert) and im.size>0
                    for k,(j,code) in enumerate(acts):
                        assert 0<=j<131 and ('S' in code)==l['terminal']
                        actual=code.split('S')[0]+'S' if 'S' in code else code
                        frame['cells'][k]=j
                        frame['codes'][k,:len(actual)]=[ALPHABET.index(a) for a in actual]
                episodes[ei]=[r['episode'],tasks[r['episode']],expert]
        return grid
    first=None
    with concurrent.futures.ThreadPoolExecutor(20) as pool:
        for n,grid in enumerate(pool.map(build,enumerate(by))):
            if first is None:first=grid
            assert np.array_equal(first,grid)
            if n%1000==0:print('archives',n,len(by),flush=True)
    frames.flush()
    assert all(x is not None for x in episodes) and np.isfinite(frames['heat']).all()
    assert int((frames['cells']<255).sum())==1946591
    assert np.all(frames['size']>0) and int((frames['cells'][:,0]==255).sum())==78
    (dest/'episodes.json').write_text(json.dumps(episodes,ensure_ascii=False))
    np.save(dest/'grid.npy',first)
    (dest/'frames.partial.npy').replace(dest/'frames.npy')
    (dest/'READY.json').write_text(json.dumps(dict(frames=offset,episodes=len(rows),shards=len(by),index=INDEX_SHA)))
    print('READY',offset,flush=True)

if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
