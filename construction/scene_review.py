import collections
from pathlib import Path
import functools
from scene_view import ROOT as scenes
room_names = dict(b="bedroom",a="bathroom",k="kitchen",d="dining room",l="living room",h="hallway",s="stairs",e="entry",t="toilet",p="balcony",o="office",g="garage",c="closet",r="recreation room",f="family room",w="workout room",u="utility",z="other")
@functools.lru_cache(None)
def floors(scene):
    path=scenes/Path(scene).with_suffix(".house")
    regions={};surfaces={};vertices=collections.defaultdict(list)
    for line in path.read_text(errors="replace").splitlines():
        if line[:2] not in ("R ","S ","V "):continue
        v=line.split()
        if v[0]=="R": regions[int(v[1])]=v[5]
        elif v[0]=="S" and v[4]=="F": surfaces[int(v[1])]=int(v[2])
        elif v[0]=="V" and int(v[2]) in surfaces: vertices[int(v[2])].append(tuple(map(float,v[4:7])))
    result=[]
    for surf,pts in vertices.items():
        if len(pts)<3:continue
        xs,ys,zs=zip(*pts)
        region=surfaces[surf]
        result.append((min(xs),max(xs),min(ys),max(ys),sum(zs)/len(zs),region,regions[region],pts))
    return result

def rooms(scene,point):
    x,z,ny=point;y=-ny;hits=[]
    for xmin,xmax,ymin,ymax,z0,region,code,poly in floors(scene):
        if abs(z-z0)>.55 or not(xmin<=x<=xmax and ymin<=y<=ymax):continue
        inside=False
        for a,b in zip(poly,poly[1:]+poly[:1]):
            if (a[1]>y)!=(b[1]>y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:inside=not inside
        if inside:hits.append((region,room_names.get(code,code)))
    return sorted(hits)
