"""Distribute translations over physically witnessed peak-directed endpoints, with a separate STOP stratum."""
from collections import Counter,defaultdict
import csv,gzip,hashlib,json,math,shutil,sys
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.sparse import coo_matrix
from balance_pool import BASE,ROWS,BY,GRID,EDGE,JOB,path
VERSION='expert_reference_action_balanced_20261211'
DEST=JOB.parent/(VERSION+"-upper")
def enc(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()
def opportunities(f):
    old=f['old'];kinds=f['kinds']
    stationary=[(j,a) for j,a in old if not kinds[a]]
    oldmove={j:a for j,a in old if kinds[a]}
    candidates={j:a for j,a,m in f['opts'] if m and j not in {q for q,_ in stationary}}
    candidates.update(oldmove)
    fixed=[]
    if len(oldmove)==1 and len(old)==1:fixed=list(oldmove)
    else:
        peak=[j for j in candidates if j in f['peaks']]
        if peak and oldmove:fixed=([j for j in oldmove if j in peak]+[j for j in peak if j not in oldmove])[:len(oldmove)]
    # The upper rim is separately protected even when its grid cell is not today's peak.
    top=[j for j in candidates if j in EDGE and GRID[j][1]>=.8-1e-8 and j not in fixed]
    top.sort(key=lambda j:(j not in oldmove,j==0,j))
    fixed.extend(top[:len(oldmove)-len(fixed)])
    choices=tuple(sorted(j for j in candidates if j not in fixed))
    slots=len(oldmove)-len(fixed)
    if len(choices)==slots:
        fixed+=list(choices);choices=();slots=0
    if not slots:choices=()
    assert 0<=slots<=len(choices)
    return stationary,oldmove,candidates,fixed,(slots,choices)
def files():
    for name,rs in BY.items():
        yield rs,json.loads(gzip.decompress(path(name).read_bytes()))
def alloc(patterns,fixed,goal,upper_goal):
    groups=list(sorted(patterns))
    off=len(groups);inner=off+131;edge=inner+1;upper=edge+1
    rr=[];cc=[];vv=[];cost=[];bound=[];rhs=np.zeros(upper+1)
    def variable(a,b,limit,price=0.):
        idx=len(cost);rr.extend([a,b]);cc.extend([idx,idx]);vv.extend((1,-1));cost.append(price);bound.append((0,limit));return idx
    links=[];lo=hi=0
    caps=Counter()
    for i,pat in enumerate(groups):
        slots,cells=pat;n=patterns[pat];rhs[i]=n*slots
        links.append([variable(i,off+j,n) for j in cells])
        for j in cells:caps[j]+=n
        e=sum(j in EDGE for j in cells);lo+=n*max(0,slots-(len(cells)-e));hi+=n*min(slots,e)
    forced=sum(fixed[j] for j in EDGE)
    tgt=max(lo,min(hi,goal-forced))
    upper_set={j for j in EDGE if GRID[j][1]>=.75-1e-8}
    upper_optional=upper_goal-sum(fixed[j] for j in upper_set)
    rhs[upper]=-upper_optional;rhs[edge]=-tgt+upper_optional;rhs[inner]=-sum(rhs[:off])+tgt
    # Increasing marginal cost penalizes repeated use of already frequent cells.
    for j in range(131):
        start=fixed[j];end=start+caps[j]
        limits=[1,2,3,5,8,12,20,32,50,75,100]
        x=100
        while x<end:x=math.ceil(x*1.12);limits.append(x)
        prev=start
        for lim in sorted(set([min(n,end) for n in limits if n>start]+[end])):
            if lim<=prev:continue
            variable(off+j,upper if j in upper_set else edge if j in EDGE else inner,lim-prev,math.log1p((prev+lim)/2))
            prev=lim
    A=coo_matrix((vv,(rr,cc)),shape=(len(rhs),len(cost))).tocsr()
    net=nx.MultiDiGraph()
    for i,b in enumerate(rhs):net.add_node(i,demand=-int(b))
    for k,p in enumerate(cost):
        net.add_edge(rr[2*k],rr[2*k+1],key=k,capacity=int(bound[k][1]),weight=round(p*1_000_000))
    print('network',len(groups),'patterns',len(cost),'arcs',flush=True)
    _,flow=nx.network_simplex(net)
    sol=np.array([flow[rr[2*k]][rr[2*k+1]][k] for k in range(len(cost))])
    assert np.max(abs(A@sol-rhs))<1e-7
    matrices={}
    for pat,ls in zip(groups,links):
        k,cells=pat;n=patterns[pat]
        prng=np.random.default_rng(int.from_bytes(hashlib.sha256(enc(pat)).digest()[:8],'big'))
        order=prng.permutation(len(cells))
        seq=np.repeat(np.asarray(cells,dtype=np.uint8)[order],sol[ls][order]).reshape(k,n)
        seq=seq[:,prng.permutation(n)]
        if k>1:assert np.all(np.diff(np.sort(seq.astype(int),axis=0),axis=0)>0)
        matrices[pat]=seq
    return matrices,dict(patterns=len(groups),edge_target=goal,upper_edge_target=upper_goal,edge_feasible_min=lo+forced,edge_feasible_max=hi+forced,edge_achieved=tgt+forced)
def run():
    DEST.mkdir(exist_ok=True)
    fields='before_move after_move before_stationary after_stationary stop peak physical eligible peak_and_physical peak_and_eligible peak_and_old peak_and_new'.split()
    stat={k:Counter() for k in fields}
    facts=Counter();patterns=Counter();fixed=Counter()
    for rs,frames in files():
        w=len(rs)
        for f in frames:
            if 'stops' in f:
                for acts in f['stops'].values():stat['stop'].update(j for j,_ in acts)
                continue
            st,old,can,must,pat=opportunities(f)
            if pat[0]:patterns[pat]+=w
            for j in must:fixed[j]+=w
            for name,js in [('before_move',old),('before_stationary',dict(st)),('peak',f['peaks']),('physical',f['physical']),('eligible',can),('peak_and_physical',set(f['peaks'])&set(f['physical'])),('peak_and_eligible',set(f['peaks'])&set(can)),('peak_and_old',set(f['peaks'])&set(old))]:
                for j in js:stat[name][j]+=w
            facts['mid']+=w
            if not f['old']:facts['empty']+=w
    goal=round(sum(stat['before_move'].values())*.53)
    upper_old=sum(stat['before_move'][j] for j in EDGE if GRID[j][1]>=.75-1e-8)
    matrices,meta=alloc(patterns,fixed,goal,round(upper_old*1.1));seen=Counter();changed=set();edits={}
    for rs,frames in files():
        for r in rs:
            eid=r['episode'];updates={}
            for i,f in enumerate(frames[:-1]):
                st,old,can,must,pat=opportunities(f);selected=list(must)
                if pat[0]:
                    selected+=matrices[pat][:,seen[pat]].tolist();seen[pat]+=1
                # Keep V2's sequence for retained endpoints and make a deterministic peak-first order.
                cells=set(selected);assert len(cells)==len(selected)==len(old)
                if cells==set(old):actions=f['old']
                else:
                    actions=[[j,a] for j,a in f['old'] if j in cells or (j,a) in st]
                    actions.extend([j,a] for j,a in can.items() if j in cells and j not in old)
                    actions.sort(key=lambda z:z[0] not in f['peaks'])
                assert len(actions)==len(f['old']) and len(set(j for j,a in actions))==len(actions)
                stat['after_move'].update(selected);stat['after_stationary'].update(j for j,a in st)
                stat['peak_and_new'].update(cells&set(f['peaks']))
                if actions!=f['old']:changed.add(eid);facts['changed_mid']+=1
                if actions!=f['base']:updates[str(i*4)]=[f['base'],actions,'balanced']
            edits[eid]=updates
    assert seen==patterns and facts['mid']==617820 and facts['empty']==78
    assert sum(stat['before_move'].values())==sum(stat['after_move'].values()) and stat['before_stationary']==stat['after_stationary']
    assert sum(stat['after_move'][j] for j in EDGE)==meta['edge_achieved']
    assert sum(stat['after_move'][j] for j in EDGE if GRID[j][1]>=.75-1e-8)==meta['upper_edge_target']
    assert all(stat['after_move'][j]>=stat['before_move'][j] for j in EDGE if GRID[j][1]>=.80-1e-8)
    assert stat['peak_and_new']==stat['peak_and_old']==stat['peak_and_eligible']
    with gzip.GzipFile(str(DEST/'episode-index.jsonl.gz'),'wb',mtime=0) as output:
        for r in ROWS:output.write(enc(dict(r,schema='expert-reference-action-v3',action_updates=edits[r['episode']]))+b'\n')
    with (DEST/'cell-balance.csv').open('w') as file:
        w=csv.writer(file);w.writerow(['cell','right_m','forward_m','edge']+fields)
        for i,(x,y) in enumerate(GRID):w.writerow([i,round(x,2),round(y,2),int(i in EDGE)]+[stat[k][i] for k in fields])
    stats={k:dict(total=sum(c.values()),edge=sum(c[j] for j in EDGE),nonzero=sum(c[j]>0 for j in range(131)),rare_1_99=sum(0<c[j]<100 for j in range(131))) for k,c in stat.items()}
    doc=dict(episodes=len(ROWS),windows=sum(r['frames'] for r in ROWS),changed_episodes=len(changed),facts=facts,allocation=meta,stats=stats,v2_index_sha256='14d058ea67d4fc0d4658a65ce3480afe3e6936c7cf24dcc59cf468f63a8cda04',index_sha256=hashlib.sha256((DEST/'episode-index.jsonl.gz').read_bytes()).hexdigest())
    (DEST/'AUDIT.json').write_bytes(enc(doc));print(json.dumps(doc),flush=True)
if __name__=='__main__':run()
