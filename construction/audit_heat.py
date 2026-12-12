import math
import numpy as np
import habitat_sim

def navdist(p,q,nav):
    path=habitat_sim.ShortestPath();path.requested_start=np.array(p,dtype='f');path.requested_end=np.array(q,dtype='f')
    return float(path.geodesic_distance) if nav.find_path(path) and math.isfinite(path.geodesic_distance) else None
