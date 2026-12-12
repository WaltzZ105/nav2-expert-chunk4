import math
from itertools import accumulate

def add(a,b): return [a[0]+b[0],a[1]+b[1]]
def sub(a,b): return [a[0]-b[0],a[1]-b[1]]
def mul(a,k): return [k*a[0],k*a[1]]
def inner(a,b): return a[0]*b[0]+a[1]*b[1]
def dist(a,b): return math.dist(a,b)
def lerp(a,b,t): return add(a,mul(sub(b,a),t))
def wrap(a): return (a+180)%360-180
def bearing(v): return math.degrees(math.atan2(v[0],v[1]))

def project(p,path):
    best = None
    cur = 0.0
    for a,b in zip(path,path[1:]):
        vec=sub(b,a)
        seg=dist(a,b)
        t=max(0.,min(1.,inner(sub(p,a),vec)/seg**2)) if seg>1e-9 else 0.
        q=lerp(a,b,t)
        item=(dist(p,q),cur+t*seg,q)
        if best is None or item[0]<best[0]-1e-8:
            best=item
        cur+=seg
    return best if best is not None else (dist(p,path[0]),0.,path[0])

class Reference:
    def __init__(self,points):
        self.pts=[points[0]]
        for p in points[1:]:
            if dist(self.pts[-1],p)>1e-6: self.pts.append(p)
        self.s=list(accumulate((dist(a,b) for a,b in zip(self.pts,self.pts[1:])),initial=0.))
        self.total=self.s[-1]
    def at(self,s):
        for i in range(1,len(self.s)):
            if s<self.s[i]:
                return lerp(self.pts[i-1],self.pts[i],max(0.,(s-self.s[i-1])/(self.s[i]-self.s[i-1])))
        return self.pts[-1]
    def section(self,lo,hi):
        return [self.at(lo)]+[p for s,p in zip(self.s,self.pts) if lo+1e-8<s<hi-1e-8]+[self.at(hi)]
    def progress(self,positions):
        lo=0.
        result=[lo]
        for a,b in zip(positions,positions[1:]):
            distance=dist(a,b)
            if distance>.01:
                hi=min(self.total,lo+2*distance)
                lo+=project(b,self.section(lo,hi))[1]
            result.append(min(lo,self.total))
        return result

def local_xy(p,orig,heading):
    vec=sub(p,orig)
    a=math.radians(heading)
    return [vec[0]*math.cos(a)-vec[1]*math.sin(a),vec[0]*math.sin(a)+vec[1]*math.cos(a)]
