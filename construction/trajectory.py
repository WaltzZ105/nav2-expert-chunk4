import numpy as np

def geom(raw):
    tr=np.array([p['p'] for p in raw['expert']]);lens=np.linalg.norm(np.diff(tr,axis=0),axis=1)
    return tr,lens,np.r_[0.,np.cumsum(lens)]

def reference_cost(raw):
    if raw['meta']['distance_to_goal_m'] is not None:return raw
    return dict(raw,goal=raw['expert'][-1]['p'],meta=dict(raw['meta'],distance_to_goal_m=0.))
