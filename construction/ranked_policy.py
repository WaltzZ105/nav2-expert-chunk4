import math
from grid_targets import GRID,ORIGIN,MAX_OFFSET_M,nearest_cell
from heat import inside
def wrap(x):return (x+180.)%360.-180.
def bearing(p):return math.degrees(math.atan2(p[0],p[1]))
def valid_actions(raw,frame,h,terminal):
    candidates=frame['candidates']
    result=[]
    for c in candidates:
        a=c['a'];moves=a.split('S')[0]
        if ('S'in a)!=terminal or any(c['collisions']) or 'LR' in moves or 'RL' in moves:continue
        if terminal and (not c['stop_success'] or not 0<=c['stop_goal_m']<=.35):continue
        # Reject a return to a previously occupied pose before STOP, with yaw included.
        poses=[(round(x,3),round(y,3),round(wrap(yaw),2)) for (x,y),yaw in zip(c['xy'][:len(moves)+1],c['yaw'])]
        if len(set(poses))!=len(poses):continue
        xy=c['xy'][-1]
        if not inside(xy):continue
        j=nearest_cell(*xy)
        if math.dist(xy,GRID[j])>MAX_OFFSET_M or h['cells'][j][2] is None:continue
        result.append((j,c))
    return result
def future_yaw(raw,t):
    base=raw['expert'][t];x,_,z=base['p']
    for st in raw['expert'][t+1:]:
        dx=st['p'][0]-x;dz=st['p'][2]-z
        if math.hypot(dx,dz)>.12:return wrap(math.degrees(math.atan2(dx,-dz))-base['yaw'])
    return wrap(raw['expert'][-1]['yaw']-base['yaw'])
def mid_labels(raw,frame,h,return_ranked=False):
    t=frame['t'];best=max(c[2] for c in h['cells'] if c[2] is not None)
    targets=[(j,(h['representatives'].get(str(j),{}).get('xy') or xy)) for j,(xy,d,s) in enumerate(h['cells']) if s is not None and best-s<1e-7]
    after=future_yaw(raw,t)
    valid={}
    for j,c in valid_actions(raw,frame,h,False):
        xy=c['xy'][-1];yaw=c['yaw'][-1];distance=math.hypot(*xy)
        for peak,p in targets:
            length=math.hypot(*p)
            if peak==ORIGIN:
                gain=abs(after)-abs(wrap(after-yaw))
                if distance>.001 or gain<7.5:continue
                heading=abs(wrap(after-yaw));gap=0.
                if heading>=abs(after):continue
            else:
                if distance<.001:continue
                if abs(wrap(bearing(xy)-bearing(p)))>45.:continue
                gap=math.dist(xy,p)
                if length-gap<.025:continue
                # Finishing pose must still face the peak, or follow the travel
                # direction when already within a cell of it.
                aim=bearing([p[0]-xy[0],p[1]-xy[1]]) if gap>.075 else bearing(p)
                heading=abs(wrap(yaw-aim))
                if heading>60.:continue
                suffix=len(c['a'])-len(c['a'].rstrip('LR'))
                if suffix and any(abs(wrap(c['yaw'][u]-aim))>=abs(wrap(c['yaw'][u-1]-aim))-.001 for u in range(5-suffix,5)):continue
                gain=length-gap
            rank=(round(gap,5),round(heading,3),-h['cells'][j][2],sum(x in 'LR' for x in c['a']),c['a'])
            if j not in valid or rank<valid[j][0]:valid[j]=(rank,c['a'],dict(peak=peak,progress_m=round(length-gap,5) if peak!=ORIGIN else 0.,heading_error_deg=round(heading,3)))
    ordered=sorted(valid,key=lambda j:valid[j][0])
    if return_ranked:
        return valid
    chosen=ordered[:3]
    # Preserve edge/interior coverage when the alternative is comparably aligned.
    if len(chosen)==3:
        units={(round(x/.05),round(y/.05)) for x,y in GRID}
        def outer(j):
            x,y=(round(q/.05) for q in GRID[j])
            return any((x+dx,y+dy) not in units for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        if len({outer(j) for j in chosen})==1:
            for j in ordered[3:]:
                if outer(j)!=outer(chosen[0]) and valid[j][0][0]<=valid[chosen[-1]][0][0]+.15 and valid[j][0][1]<=valid[chosen[-1]][0][1]+15:
                    chosen[-1]=j;break
    return [[j,valid[j][1]] for j in chosen],[valid[j][2] for j in chosen],len(valid)
