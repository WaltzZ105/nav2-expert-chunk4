"""Physical evidence for a four-step egg cell, including cells cut by an obstacle."""
from functools import lru_cache
import math
from heat import grid_points, inside, TEMPERATURE_M

GRID = grid_points()
ORIGIN = GRID.index([0.,0.])
MAX_OFFSET_M = .055
SCHEMA = 'goal-geodesic-evidence-v7'

@lru_cache(maxsize=65536)
def nearest_cell(x, y):
    if math.hypot(x,y)<.0005:
        return ORIGIN
    return min((j for j in range(len(GRID)) if j!=ORIGIN),
               key=lambda j:(GRID[j][0]-x)**2+(GRID[j][1]-y)**2)

def physical_cells(frame, measured):
    """Score the centre where possible. For a cut cell use its nearest verified endpoint."""
    center=list(measured['cells'])
    if len(center)!=len(GRID):
        raise ValueError('Wrong egg dimensions')
    center[ORIGIN]=measured['base']
    best_candidates=[(v) for v in center if v is not None]
    choices={}
    for c in frame['candidates']:
        xy=c['xy'][-1]
        d=measured['ends'][c['a']]
        if d is None or not inside(xy):
            continue
        if d<0 or not math.isfinite(d):
            raise ValueError('Invalid remaining goal distance')
        best_candidates.append(d)
        if any(c['collisions']):
            continue
        j=nearest_cell(*xy)
        if center[j] is not None:
            continue
        gap=math.dist(xy,GRID[j])
        key=(gap,c['a'])
        if gap<=MAX_OFFSET_M and (j not in choices or key<choices[j][0]):
            choices[j]=(key,dict(code=c['a'],xy=xy,world=c['p'],distance_m=d))
    if center[ORIGIN] is None or not best_candidates:
        raise ValueError('Missing origin geodesic')
    best=min(best_candidates)
    anchors={j:item[1] for j,item in choices.items()}
    cells=[]
    for j,(xy,d) in enumerate(zip(GRID,center)):
        if j in anchors:d=anchors[j]['distance_m']
        if d is not None and (not math.isfinite(d) or d<0):raise ValueError('Invalid egg distance')
        cells.append([xy,d,None if d is None else math.exp(-max(0.,d-best)/TEMPERATURE_M)])
    return cells,anchors,best

def validate_labels(labels, heat, replay):
    """Check training-visible scores, loss masks, real actions and the original STOP."""
    if len(labels)!=len(heat) or len(labels)!=len(replay['samples']):raise ValueError('Frame count')
    for i,(row,h,sample) in enumerate(zip(labels,heat,replay['samples'])):
        cells=h['cells'];acts=row['actions'];terminal=i+1==len(labels)
        has_heat=any(c[2] is not None for c in cells)
        if (not has_heat or not row['heatmap_loss'] or row['action_loss']!=bool(acts)
            or row['terminal']!=terminal or row['step']!=i*4 or row['heat_row']!=i or sample['t']!=i*4 or h['t']!=i*4):
            raise ValueError(f"Invalid frame supervision at {i*4}")
        if len({j for j,_ in acts})!=len(acts) or len(acts)!=(min(3,row['available']) if terminal or row['available']>=3 else 0):
            raise ValueError('Wrong sampled action count')
        if terminal:
            main=(replay['actions'][i*4:]+'SSSS')[:4]
            if main not in [a for _,a in acts]:raise ValueError('Missing verified main STOP')
        bycode={c['a']:c for c in sample['candidates']}
        for j,a in acts:
            c=bycode[a];xy=c['xy'][-1]
            if not 0<=j<len(cells) or cells[j][2] is None or any(c['collisions']):
                raise ValueError('Action lacks a scored real destination')
            err=math.dist(xy,GRID[j])
            if err>MAX_OFFSET_M or err>math.dist(xy,GRID[nearest_cell(*xy)])+.0011:
                raise ValueError('Incorrect action cell')
            if ('S' in a)!=terminal or terminal and (not c.get('stop_success') or not 0<=c['stop_goal_m']<=.35):
                raise ValueError('Incorrect terminal action')
