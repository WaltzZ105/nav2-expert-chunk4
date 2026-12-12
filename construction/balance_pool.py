"""Recover per-frame options and actual landings from the signed source, independently of label popularity."""
from pathlib import Path
import os,math,gzip,json,hashlib,tarfile,io,concurrent.futures
from collections import defaultdict
from census import ROOT,mapped,obj,MANIFEST,GRID,EDGE
from ranked_policy import mid_labels
BASE=ROOT.parent/'expert_reference_action_v2_20261211'
index=(BASE/'episode-index.jsonl.gz').read_bytes()
assert hashlib.sha256(index).hexdigest()=='14d058ea67d4fc0d4658a65ce3480afe3e6936c7cf24dcc59cf468f63a8cda04'
ROWS=list(map(json.loads,gzip.decompress(index).splitlines()))
BY=defaultdict(list)
for r in ROWS:BY[r['archive']].append(r)
JOB=Path(os.environ['NAV2_BUILD']).resolve()/'balance-pool'
JOB.mkdir(exist_ok=True,parents=True)
def path(name):return JOB/(Path(name).stem+'.gz')
def one(name):
    target=path(name)
    if target.exists():return
    blob=(ROOT.parent/name).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==MANIFEST[name]
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        raw=obj(tar,'E/replay.json.gz');heat=obj(tar,'E/heat.json.gz');rs=BY[name]
        labs={r['episode']:obj(tar,r['base_labels']) for r in rs}
        first=rs[0];eid=first['episode'];result=[]
        for i,(h,f) in enumerate(zip(heat,raw['samples'])):
            t=i*4;last=i==len(heat)-1
            bank={c['a']:c for c in f['candidates']}
            s=[c[2] for c in h['cells']]
            peaks=[j for j,x in enumerate(s) if x is not None and 1-x<1e-7]
            if last:
                stops={}
                for r in rs:
                    e=r['episode'];acts=labs[e][i]['actions'];assert acts
                    for j,a in acts:
                        c=bank[a];assert mapped(*c['xy'][-1])==j and 'S' in a
                    stops[e]=acts
                result.append(dict(stops=stops));continue
            base=labs[eid][i]['actions']
            old=first['action_updates'].get(str(t),[None,base])[1]
            for r in rs:
                l=labs[r['episode']][i]
                assert l['step']==t and l['actions']==base and r['action_updates'].get(str(t),[None,base])[1]==old
            ranked=mid_labels(raw,f,h,return_ranked=True)
            opts={j:v[1] for j,v in sorted(ranked.items(),key=lambda v:v[1][0])}
            for j,a in old:opts.setdefault(j,a)
            physical=set()
            for c in bank.values():
                if any(c['collisions']) or 'F' not in c['a']:continue
                j=mapped(*c['xy'][-1])
                if j>=0 and s[j] is not None and math.hypot(*c['xy'][-1])>.001:physical.add(j)
            options=[]
            for j,a in opts.items():
                c=bank[a];assert not any(c['collisions']) and mapped(*c['xy'][-1])==j and s[j] is not None and 'S' not in a
                options.append([j,a,int('F' in a and math.hypot(*c['xy'][-1])>.001)])
            # Record actual movement independently, since a rotation can shift an off-mesh origin.
            kinds={a:int('F' in a and math.hypot(*bank[a]['xy'][-1])>.001) for j,a in old}
            result.append(dict(base=base,old=old,kinds=kinds,opts=options,physical=sorted(physical),peaks=peaks))
    data=json.dumps(result,separators=(',',':')).encode();tmp=target.with_suffix('.tmp');tmp.write_bytes(gzip.compress(data,compresslevel=1));tmp.replace(target)
if __name__=='__main__':
    names=[k for k in BY if not path(k).exists()]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get('NAV2_WORKERS','4'))) as ex:
        for i,_ in enumerate(ex.map(one,names,chunksize=4)):
            if i%1000==0:print(i,len(names),flush=True)
