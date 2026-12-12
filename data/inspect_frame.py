"""Read one released frame and print its supervision in camera coordinates."""
import argparse
import json
from pathlib import Path

from reference_reader import episodes, read_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--episode", help="Dataset-qualified ID, e.g. R2R/train/5186")
    parser.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    row = next((r for r in episodes(args.release)
                if args.episode is None or r["episode"] == args.episode), None)
    if row is None:
        parser.error("Episode not present in this release")
    if args.step < 0 or args.step % 4 or args.step // 4 >= row["frames"]:
        parser.error(f"Valid steps are 0, 4, ... , {4 * (row['frames'] - 1)}")
    frame = next(f for f in read_episode(args.release, row) if f["step"] == args.step)
    xy, scores = frame["cell_xy_m"], frame["heatmap"]
    print(json.dumps(dict(
        episode=frame["episode"], instruction=frame["instruction"], step=frame["step"],
        rgb_shape=list(frame["rgb"].shape), terminal=frame["terminal"],
        peak_xy_m=xy[scores == scores.max()].tolist(), action_loss=frame["action_loss"],
        labels=[dict(cell=j, xy_m=xy[j].tolist(), score=float(scores[j]), actions=a)
                for j, a in frame["actions"]]), indent=2))


if __name__ == "__main__":
    main()
