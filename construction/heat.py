import math
from geometry import dist
def ideal(code):
    x=y=h=0.
    result=[[x,y]]
    for c in code:
        if c=='F':
            x+=.25*math.sin(math.radians(h));y+=.25*math.cos(math.radians(h))
        elif c=='L':h-=15
        elif c=='R':h+=15
        result.append([x,y])
    return result
def cross(a,b,p):
    return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
def hull(points):
    points=sorted(set((round(x,6),round(y,6)) for x,y in points))
    def half(pp):
        h=[]
        for i in pp:
            while len(h)>1 and cross(h[-2],h[-1],i)<=1e-9:h.pop()
            h.append(i)
        return h[:-1]
    return half(points)+half(points[::-1])
def area(v):
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(v,v[1:]+v[:1])))/2
HULL=[ideal(code)[-1] for code in ['LLLL','RRRF','RRFF','RFFF','FFFF','LFFF','LLFF','LLLF']]
def inside(p):
    return all(cross(a,b,p)>=-.001*dist(a,b) for a,b in zip(HULL,HULL[1:]+HULL[:1]))
def pointkey(p):
    return tuple(round(a*1000) for a in p)
TEMPERATURE_M = .25


def grid_points():
    return [[ix*.05, iy*.05] for iy in range(20,-1,-1) for ix in range(-5,6)
            if inside([ix*.05, iy*.05])]


def pointinfo(xy, remaining, best):
    origin = math.hypot(*xy) < .0005
    within = inside(xy)
    valid = within and remaining is not None and best is not None
    score = math.exp(-max(0., remaining-best)/TEMPERATURE_M) if valid else None
    return dict(xy=xy, score=score, positive=valid, d=remaining,
                origin=origin, inside=within, heat_valid=valid)
