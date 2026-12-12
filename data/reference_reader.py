"""Read one indexed expert episode. Only the egg cells participate in heatmap loss."""
import gzip
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

def episodes(release):
    release = Path(release)
    with gzip.open(release / 'episode-index.jsonl.gz', 'rt') as index:
        for line in index:
            yield json.loads(line)

def read_episode(release, row):
    """Yield real RGB, per-egg-cell scores, and sparse actions. Zero means infeasible."""
    archive = Path(release).parent / row['archive']
    with tarfile.open(archive) as tar:
        def obj(member):
            return json.loads(gzip.decompress(tar.extractfile(member).read()))
        tasks = obj('index.json.gz')['tasks']
        task = next(task for task in tasks if task['episode'] == row['episode'])
        heat = obj('E/heat.json.gz')
        labels = obj(row['base_labels']) if row.get('schema') in ('expert-reference-action-v2','expert-reference-action-v3') else obj(row['labels'])
        updates = row.get('action_updates', {})
        if row['frames'] != len(heat) or len(heat) != len(labels):
            raise ValueError(f"Frame count does not match the index for {row['episode']}")
        for frame in labels:
            field = heat[frame['heat_row']]
            cells = field['cells']
            xy = np.array([p for p, _, _ in cells], dtype=np.float32)
            score = np.array([0.0 if s is None else s for _, _, s in cells], dtype=np.float32)
            with Image.open(io.BytesIO(tar.extractfile(frame['rgb']).read())) as image:
                rgb = np.asarray(image.convert('RGB')).copy()
            actions = frame['actions']
            update = updates.get(str(frame['step']))
            if update is not None:
                before, revised, reason = update
                if frame['terminal'] or before != actions:
                    raise ValueError(f"Action amendment mismatches {row['episode']} step {frame['step']}")
                actions = revised
                if reason not in ('fill_reachable','fill_global','edge','balanced') or not revised:
                    raise ValueError('Unexpected action update')
            yield dict(episode=row['episode'], instruction=task['instruction'], step=frame['step'],
                       rgb=rgb, cell_xy_m=xy, heatmap=score, heatmap_loss=frame['heatmap_loss'],
                       actions=[(i, a) for i, a in actions], action_loss=bool(actions),
                       terminal=frame['terminal'])
