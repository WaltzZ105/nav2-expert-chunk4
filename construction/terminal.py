import io, itertools, json, gzip, math, tarfile
from pathlib import Path
import numpy as np
from PIL import Image
from expert_capture import local, state, setpose, image, jpg, scored
from action_policy import wrap
from trajectory import geom, reference_cost
from audit_heat import navdist
from grid_targets import GRID, nearest_cell
from terminal_targets import check
from scene_view import render
from arrival_audit import issue
from full_context import context_requirements
def write_json(tar,name,v):
    buf=gzip.compress(json.dumps(v,allow_nan=False,separators=(',',':')).encode(),compresslevel=1,mtime=0)
    add(tar,name,buf)

def add(tar,name,buf):
    m=tarfile.TarInfo(name);m.size=len(buf);tar.addfile(m,io.BytesIO(buf))

def posekey(p,yaw):return tuple(round(x,6) for x in p)+(round(yaw,3),)
def visual_quality(proof):
    return min(math.sqrt(x['pixels']/4800) for x in proof)
def stop_candidates(env,ep,r,t):
    sim=env.sim;agent=sim.get_agent(0);origin=r['expert'][t];end=r['expert'][-1]
    expert_code=r['actions'][t:].split('S')[0]
    paths={'':[origin]}
    for n in range(1,4):
        for steps in itertools.product('FLR',repeat=n):
            code=''.join(steps)
            if code[:-1] not in paths or 'LR' in code or 'RL' in code:continue
            states=paths[code[:-1]]
            setpose(sim,states[-1])
            if not agent.act('SFLR'.index(code[-1])): paths[code]=states+[state(sim)]
    paths[expert_code]=r['expert'][t:t+len(expert_code)+1]
    records=[];metrics={}
    for code,states in paths.items():
        p=states[-1];official=code==expert_code
        gap=math.dist(p['p'],end['p']);angle=abs(wrap(p['yaw']-end['yaw']))
        if not official and gap>.35001:continue
        poses=states+[p]*(5-len(states));xy=[local(a,origin) for a in poses]
        j=nearest_cell(*xy[-1]);assert not official or math.dist(xy[-1],GRID[j])<=.055001
        if math.dist(xy[-1],GRID[j])>.055001:continue
        col=list(r['meta']['collisions'][t:t+len(code)]) if official else [False]*len(code)
        records.append(dict(a=code.ljust(4,'S'),executed=None,p=p['p'],q=p['q'],world_yaw=p['yaw'],
            xy=xy,yaw=[round(wrap(a['yaw']-origin['yaw']),5) for a in poses],collisions=col+[False]*(4-len(col)),
            cell=j,is_expert=official,stop_success=None,stop_goal_m=None,expert_end_offset_m=gap,expert_end_yaw_error=angle))
    assert sum(c['is_expert'] for c in records)==1
    return dict(t=t,candidates=records,rgb=f'frames/t{t:03d}.jpg')

def support_observed_stop(raw,f,h,c,nav):
    j=c['cell']
    if h['cells'][j][2] is not None:return
    from route_heat import local_projection
    track,lengths,arc=geom(raw);p=np.array(c['p'])
    joins,progress=local_projection(track,lengths,arc,f['t'],np.array([p]))
    offset=navdist(p,joins[0],nav)
    assert offset is not None and math.dist(c['xy'][-1],GRID[j])<=.055001
    tail=raw['meta']['distance_to_goal_m'] or 0.
    cost=float(arc[-1]-progress[0])+offset+tail
    direct=navdist(p,reference_cost(raw)['goal'],nav);assert direct is not None
    h['representatives'][str(j)]=dict(code=c['a'],xy=c['xy'][-1],world=c['p'],distance_m=cost,direct_goal_m=direct,support='observed_expert_endpoint')
    h['direct_goal_m'][j]=direct;h['cells'][j]=[GRID[j],cost,1.]
    best=min(cell[1] for cell in h['cells'] if cell[1] is not None);h['best']=best
    for cell in h['cells']:
        if cell[1] is not None:cell[2]=math.exp(-(cell[1]-best)/.25)

def make_terminal(env, ep, raw, targets, requirements, objects, dest, confirm_env=None):
    """Write terminal labels and view evidence for the supplied expert replay and task texts."""
    dest = Path(dest)
    key = ep.episode_id
    r = raw
    t = ((len(r['actions']) - 1) // 4) * 4
    if confirm_env is None:
        confirm_env = env
    f=stop_candidates(env,ep,r,t);h=scored(reference_cost(r),f,env.sim.pathfinder,*geom(r))
    seq=f['candidates'];official=next(c for c in seq if c['is_expert'])
    support_observed_stop(r,f,h,official,env.sim.pathfinder)
    reqs={eid:requirements[eid]['requirements'] for eid in targets}
    contexts={eid: ([] if reqs[eid] else context_requirements(text)) for eid,text in targets.items()}
    known=any(reqs.values()) or any(contexts.values()); names={};images={};masks={};view_info={};checks={}
    def make_view(c):
        k=posekey(c['p'],c['world_yaw'])
        if k in names:return names[k]
        name=str(len(names));names[k]=name;setpose(env.sim,c);encoded=jpg(image(env.sim))
        images[name]=encoded;v=dict(p=c['p'],q=c['q'],yaw=c['world_yaw']);view_info[name]=v
        if known:
            ids,dep=render(c['p'],c['world_yaw'],1.25);dep=dep.astype(np.float16)
            v['objects']={int(i):objects[i] for i in np.unique(ids) if i in objects}
            masks[name]=(ids,dep,np.asarray(Image.open(io.BytesIO(encoded))))
        return name
    def proofs(c,req,locked):
        if not req:return []
        name=make_view(c);k=(name,json.dumps(req,sort_keys=True),tuple(v['instance'] for v in locked))
        if k not in checks:
            ids,dep,rgb=masks[name];obj=view_info[name]['objects']
            checks[k]=check(req,r['scene_id'],obj,c['p'],ids,dep.astype(float),rgb,locked or None) or []
        return checks[k]
    executed={}
    def confirm(c):
        k=posekey(c['p'],c['world_yaw'])
        if k not in executed:
            confirm_env.current_episode=ep;confirm_env.reset();setpose(confirm_env.sim,c);confirm_env.step(0)
            assert confirm_env.episode_over
            final_pose=state(confirm_env.sim)
            assert math.dist(final_pose['p'],c['p'])<.0001 and abs(wrap(final_pose['yaw']-c['world_yaw']))<.001
            m=confirm_env.get_metrics();distance=float(m['distance_to_goal'])
            executed[k]=(bool(m['success']),distance if math.isfinite(distance) else None)
        c['stop_success'],c['stop_goal_m']=executed[k]
        c['executed']=c['a'].split('S')[0]+'S'
    confirm(official)
    main=make_view(official);used={main};tasks={}
    for eid,text in targets.items():
        req=reqs[eid];mainproof=proofs(official,req,[])
        atoms=req or contexts[eid]
        partialmain=[p for q in atoms for p in proofs(official,[q],[])] if not mainproof else mainproof
        bycell={}
        for c in seq:
            j=c['cell'];is_main=c['is_expert']
            if h['cells'][j][2] is None:
                assert not is_main,(key,t,j);continue
            if not is_main and not r['meta']['success']:continue
            pf=proofs(c,req,mainproof)
            complete=bool(pf) and issue(text,req,[pf]) is None
            if not pf and atoms:
                locked={json.dumps(p['requirement'],sort_keys=True):[p] for p in partialmain}
                pf=[p for q in atoms for p in proofs(c,[q],locked.get(json.dumps(q,sort_keys=True),[]))]
            if not (is_main or complete or pf) and c['expert_end_yaw_error']>30.01:continue
            rank=(0 if complete else 1 if pf else 2,not is_main,
                  -len(pf),-min((p['pixels'] for p in pf),default=0),round(c['expert_end_offset_m'],5),
                  round(c['expert_end_yaw_error'],3),c['a'].index('S'),c['a'])
            if j not in bycell or rank<bycell[j][0]:bycell[j]=(rank,c,pf,complete)
        chosen=sorted(bycell.values(),key=lambda v:v[0])[:6];assert chosen
        if any(v[3] for v in chosen):chosen=[v for v in chosen if v[3]]
        elif not any(v[2] for v in chosen):assert any(v[1]['is_expert'] for v in chosen)
        ev=[]
        for _,c,pf,complete in chosen:
            confirm(c);name=make_view(c);used.add(name)
            ev.append(dict(cell=c['cell'],code=c['a'],view=name,proof=pf,status='verified' if complete else 'partial' if pf else 'expert_endpoint',
                           is_expert=c['is_expert'],stop_success=c['stop_success'],stop_goal_m=c['stop_goal_m']))
        status='verified' if any(v['status']=='verified' for v in ev) else 'partial' if any(v['proof'] for v in ev) or partialmain else 'expert_endpoint'
        tasks[eid]=dict(stop_evidence=ev,main_stop_evidence=partialmain,terminal_requirements=req,
                        available=len(bycell),terminal_status=status,prior_review=requirements[eid]['reason'])
    for c in seq:c['view']=names.get(posekey(c['p'],c['world_yaw']))
    with tarfile.open(dest.with_suffix('.partial'),'w') as z:
        add(z,'E/frames/stop.jpg',images[main]);write_json(z,'terminal.json.gz',dict(frame=f,heat=h,tasks=tasks))
        write_json(z,'E/stop_views.json.gz',dict(main=main,views={n:view_info[n] for n in used},width=80,height=60,hfov=79,rgb_width=640,rgb_height=480,camera_height_m=1.25))
        for name in used:
            add(z,'E/stop_views/'+name+'.jpg',images[name])
            if name in masks:
                ids,dep,_=masks[name];b=io.BytesIO();np.savez_compressed(b,ids=ids.astype(np.int32),depth=dep)
                add(z,'E/stop_views/'+name+'.npz',b.getvalue())
    dest.with_suffix('.partial').replace(dest)
