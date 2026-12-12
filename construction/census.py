import functools, math, gzip, json, os
from pathlib import Path
from grid_targets import GRID, MAX_OFFSET_M, nearest_cell
from heat import inside
ROOT=Path(os.environ["NAV2_DATA"]).resolve()/"expert_reference_all_20261211"
POS={tuple(round(v/.05) for v in xy) for xy in GRID}
EDGE={i for i,(a,b) in enumerate(GRID) if any((round(a/.05)+x,round(b/.05)+y) not in POS for x,y in ((1,0),(-1,0),(0,1),(0,-1)))}
MANIFEST=json.load(gzip.open(ROOT/'archive-sha256.json.gz'))
@functools.lru_cache(131072)
def mapped(x,y):
    if not inside((x,y)):return -1
    j=nearest_cell(x,y)
    return j if math.dist((x,y),GRID[j])<=MAX_OFFSET_M else -1
def obj(tar,name):return json.loads(gzip.decompress(tar.extractfile(name).read()))
