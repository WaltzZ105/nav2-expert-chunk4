from collections import Counter
from pathlib import Path
import math,sys,functools
import numpy as np
import cv2
from scipy.ndimage import label
import habitat_sim
import quaternion
from scene_view import ROOT,render
from landmarks import matches
from scene_review import rooms
def rgb_sim(scene):
    spec=habitat_sim.SimulatorConfiguration();spec.scene_id=str(ROOT/scene);spec.gpu_device_id=-1;spec.enable_physics=False;spec.load_semantic_mesh=False
    sensor=habitat_sim.CameraSensorSpec();sensor.uuid='rgb';sensor.sensor_type=habitat_sim.SensorType.COLOR;sensor.resolution=[480,640];sensor.position=[0,1.25,0];sensor.hfov=79
    agent=habitat_sim.agent.AgentConfiguration();agent.sensor_specifications=[sensor]
    return habitat_sim.Simulator(habitat_sim.Configuration(spec,[agent]))
def rgb_view(sim,pos,yaw):
    st=habitat_sim.AgentState();st.position=pos;st.rotation=quaternion.from_rotation_vector([0,-math.radians(yaw),0]);sim.get_agent(0).set_state(st)
    return np.ascontiguousarray(sim.get_sensor_observations()['rgb'][:,:,:3])
def color_mask(rgb,word):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv)
    if word=='white':return (s<53)&(v>165)
    if word=='black':return v<66
    if word in ('gray','grey'):return (s<43)&(v>=66)&(v<=170)
    if word=='brown':return (h<21)&(s>50)&(v>=44)&(v<168)
    if word=='beige':return (h>=8)&(h<32)&(s>=15)&(s<106)&(v>=145)
    hue={'red':(0,9),'orange':(8,21),'yellow':(20,36),'green':(36,87),'blue':(91,131),'purple':(126,157),'pink':(151,177)}[word]
    col=(h>=hue[0])&(h<=hue[1])
    if word=='red':col|=h>173
    return col&(s>57)&(v>55)
@functools.lru_cache(8)
def bounds(scene):
    result={}
    for line in (ROOT/scene).with_suffix('.house').read_text().splitlines():
        if not line.startswith('O '):continue
        v=line.split()
        a,b,r=np.array(v[7:10],float),np.array(v[10:13],float),np.array(v[13:16],float)
        extent=np.dot(abs(np.array([a[2],b[2],np.cross(a,b)[2]])),r)
        result[int(v[1])]=[float(v[6])-extent,float(v[6])+extent]
    return result
def check(reqs,scene,obj,pos,ids,depth,rgb,locked=None):
    proofs=[]
    for idx,req in enumerate(reqs):
        room=req['kind']=='room'
        membership={i for i,n in rooms(scene,pos) if n==req['target']} if room else set()
        if room and not membership:return None
        visible=[]
        for oid in np.unique(ids):
            desc=obj.get(int(oid))
            if desc is None:continue
            cat,region,center=desc
            if locked and ((room and region!=locked[idx]['region']) or (not room and int(oid)!=locked[idx]['instance'])):continue
            if room:
                if region not in membership or cat not in ('wall','floor','ceiling','door','window','stairs','door frame'):continue
            elif not matches(cat,req['target'],req['noun']):continue
            level=req.get('level')
            if level:
                lo,hi=bounds(scene)[int(oid)]
                if hi-lo<.45 or abs(pos[1]-(lo if level=='bottom' else hi))>.38:continue
            mask=ids==oid
            comp,n=label(mask,np.ones((3,3)))
            if not n:continue
            sizes=np.bincount(comp.ravel())[1:]
            ix=int(np.argmax(sizes));mask=comp==ix+1
            ys,xs=np.where(mask);pixels=len(xs)
            if pixels<(96 if room else 24) or xs.ptp()<3 or ys.ptp()<3:continue
            med=float(np.median(depth[mask]));cx=float(np.mean(xs)+.5)/ids.shape[1]
            rel=req['relation']
            near=rel in ('near','beside','in front of','infront of','next to','at','by','up to','on','to')
            if med>(3.5 if near else 7.):continue
            if rel.startswith(('facing','looking','directly in front','in front of you')) and not .23<=cx<=.77:continue
            if rel.endswith('your left') and cx>=.48:continue
            if rel.endswith('your right') and cx<=.52:continue
            small=cv2.resize(rgb,(ids.shape[1],ids.shape[0]),interpolation=cv2.INTER_AREA)
            if small[mask].mean()<15 or np.mean(np.max(small[mask],axis=1)>22)<.5:continue
            color=req.get('color')
            if color and np.mean(color_mask(small,color)[mask])<.5:continue
            visible.append(dict(instance=int(oid),category=cat,region=region,pixels=pixels,median_depth_m=round(med,3),center_x=round(cx,3),color=color))
        if not visible:return None
        if not room and not locked and len(visible)>1:
            # Only one instance may be claimed as the named singular object.
            return None
        v=max(visible,key=lambda v:v['pixels'])
        proofs.append(dict(requirement=req,**v))
    return proofs or None
