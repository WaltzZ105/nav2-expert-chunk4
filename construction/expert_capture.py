"""Replay frozen expert actions unchanged. Branches start from complete 4-step boundaries."""
from pathlib import Path
import collections,gzip,io,itertools,json,math,tempfile
import habitat
from habitat.config import read_write
import numpy as np
import quaternion
from PIL import Image

from audit_heat import navdist
from grid_targets import GRID,physical_cells
from route_heat import local_projection
from action_policy import wrap,valid_actions
import os
def jpg(rgb):
    buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='JPEG',quality=85);return buf.getvalue()
def setup(groups,meta,tmp):
    info,cfg=meta;td=Path(tmp);(td/'config.yaml').write_text(cfg)
    with gzip.open(td/'episodes.json.gz','wt') as f:json.dump(dict(info,episodes=[g['ep'] for g in groups]),f)
    cfg=habitat.get_config(str(td/'config.yaml'))
    with read_write(cfg):
        for k in list(cfg.habitat.task.measurements):
            if k not in ('distance_to_goal','success','spl'):del cfg.habitat.task.measurements[k]
        cfg.habitat.dataset.data_path=str(td/'episodes.json.gz');cfg.habitat.dataset.scenes_dir=os.environ["NAV2_SCENES"];cfg.habitat.dataset.split='train';cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
        cfg.habitat.environment.iterator_options.shuffle=False
    return habitat.Env(config=cfg)
def state(sim):
    s=sim.get_agent_state();q=s.rotation
    v=quaternion.rotate_vectors(q,[0.,0.,-1.])
    return dict(p=s.position.tolist(),q=[float(q.x),float(q.y),float(q.z),float(q.w)],yaw=math.degrees(math.atan2(v[0],-v[2])))
def setpose(sim,s):
    sim.set_agent_state(s['p'],s['q'])
def image(sim):return np.ascontiguousarray(sim.get_sensor_observations()['rgb'][:,:,:3])
def local(st,base):
    dx,_,dz=np.subtract(st['p'],base['p']);a=math.radians(base['yaw'])
    return [round(dx*math.cos(a)+dz*math.sin(a),7),round(dx*math.sin(a)-dz*math.cos(a),7)]
def official(env,ep,g):
    codes=[int(n) for n in g['ann']['actions'] if n!=-1]
    assert all(n in (1,2,3) for n in codes)
    seq=''.join('SFLR'[n] for n in codes)+'S'
    env.current_episode=ep;env.reset()
    sim=env.sim;agent=sim.get_agent(0)
    poses=[state(sim)];coll=[]
    for code in codes:
        coll.append(bool(agent.act(code)));poses.append(state(sim))
    env.step(0);poses.append(state(sim));coll.append(False)
    assert env.episode_over and math.dist(poses[0]['p'],g['ep']['start_position'])<1e-4
    assert len(seq)+1==len(poses)
    m=env.get_metrics()
    return dict(actions=seq,expert=poses,goal=g['ep']['goals'][0]['position'],gt=g['ep']['reference_path'],scene_id=g['ep']['scene_id'],meta=dict(original_actions=g['ann']['actions'],success=bool(m['success']),distance_to_goal_m=float(m['distance_to_goal']),collisions=coll,stop_source='explicit Habitat STOP appended after all frozen movement actions'))
def branches(env,ep,raw,t,terminal):
    sim=env.sim;agent=sim.get_agent(0);start=raw['expert'][t]
    paths={'':([start],[])};candidates=[]
    maxmoves=3 if terminal else 4
    for n in range(1,maxmoves+1):
        for moves in itertools.product('FLR',repeat=n):
            code=''.join(moves)
            if 'LR' in code or 'RL' in code or code[:-1] not in paths:continue
            prev,coll=paths[code[:-1]]
            setpose(sim,prev[-1]);hit=bool(agent.act('SFLR'.index(code[-1])))
            if not hit:paths[code]=(prev+[state(sim)],coll+[False])
    for code,(poses,coll) in paths.items():
        if not terminal and len(code)!=4:continue
        end=poses[-1]
        if terminal:
            dist=navdist(end['p'],raw['goal'],sim.pathfinder)
            if dist is None or dist>.35 or math.dist(end['p'],raw['goal'])>3.:continue
            env.current_episode=ep;env.reset();setpose(sim,end)
            env.step(0);metric=env.get_metrics()
            if not env.episode_over or not metric['success'] or not 0<=metric['distance_to_goal']<=.35:continue
        a=code.ljust(4,'S')
        seq=poses+[end]*(4-len(code))
        c=dict(a=a,p=end['p'],q=end['q'],xy=[local(s,start) for s in seq],yaw=[round(wrap(s['yaw']-start['yaw']),5) for s in seq],collisions=[False]*4,world_yaw=end['yaw'])
        if terminal:c.update(stop_success=True,stop_goal_m=float(metric['distance_to_goal']),executed=code+'S')
        candidates.append(c)
    return dict(t=t,candidates=candidates,rgb=f'frames/t{t:03d}.jpg')

def scored(raw,frame,nav,track,lengths,arc):
    t=frame['t'];st=raw['expert'][t];p=st['p'];yaw=math.radians(st['yaw'])
    cells=[];world=[]
    for x,y in GRID:
        v=np.array([p[0]+x*math.cos(yaw)+y*math.sin(yaw),p[1],p[2]+x*math.sin(yaw)-y*math.cos(yaw)],dtype=np.float32)
        point=nav.snap_point(v) if x or y else np.array(p)
        valid=np.isfinite(point).all() and np.linalg.norm((point-v)[[0,2]])<=.01 and abs(point[1]-v[1])<=.5
        cells.append(navdist(point,raw['goal'],nav) if valid else None);world.append(point)
    direct=dict(base=navdist(p,raw['goal'],nav),cells=cells,ends={c['a']:navdist(c['p'],raw['goal'],nav) for c in frame['candidates']})
    old,reps,_=physical_cells(frame,direct)
    ids=[i for i,c in enumerate(old) if c[1] is not None]
    positions=np.array([reps[j]['world'] if j in reps else world[j] for j in ids],float)
    join,progress=local_projection(track,lengths,arc,t,positions)
    tail=raw['meta']['distance_to_goal_m'];costs={}
    for j,pt,proj,s in zip(ids,positions,join,progress):
        off=navdist(pt,proj,nav);assert off is not None
        costs[j]=float(arc[-1]-s)+off+tail if GRID[j]!=[0.,0.] else float(arc[-1]-arc[t])+tail
    best=min(costs.values());reps={str(j):dict(v,direct_goal_m=v['distance_m'],distance_m=costs[j]) for j,v in reps.items()}
    return dict(t=t,scoring='expert-route-arc-1m',best=best,base=float(arc[-1]-arc[t])+tail,representatives=reps,route_arc_at_m=float(arc[t]),route_arc_end_m=float(arc[-1]),stop_to_goal_m=tail,direct_goal_m=[v[1] for v in old],cells=[[xy,costs[j],math.exp(-(costs[j]-best)/.25)] if j in costs else [xy,None,None] for j,xy in enumerate(GRID)])
