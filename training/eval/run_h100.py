"""Score the frozen R2R val_unseen panel using real four-action Habitat rollouts."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
PANEL_SHA = "2b8c088ab91ebde7865e2b9a634cb5a661c79e7194b1ef318c6aae63cb734a28"


def score(out, panel, update):
    keys = {tuple(k) for k in panel}
    episodes = {}
    for folder in sorted(out.glob("rollouts_*")):
        traces = defaultdict(list)
        for line in (folder/"decisions.jsonl").read_text().splitlines():
            decision = json.loads(line)
            key = (decision["scene"],decision["episode_id"])
            traces[key].append(decision)
        for line in (folder/"results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = (row["scene"],row["episode_id"])
            if key in episodes or key not in keys:
                raise ValueError(f"Unexpected or repeated episode {key}")
            decisions = traces.pop(key)
            count, stopped = 0, False
            for tick, d in enumerate(decisions):
                chunk, actual = d["chunk"], d["executed"]
                assert tick == d["tick"] and not stopped and 0 <= d["peak"] < 131
                assert len(chunk)==4 and set(chunk)<={0,1,2,3}
                expected = chunk[:220-count]
                if 0 in expected:
                    expected = expected[:expected.index(0)+1]
                assert actual and actual==expected
                count += len(actual)
                stopped = actual[-1]==0
            assert row["execution_horizon"]==4 and len(decisions)==row["model_calls"]
            assert row["steps"]==count and stopped==row["stopped"] and (stopped or count==220)
            assert row["truncated"]== (not stopped)
            episodes[key]=row
        assert not traces
    if set(episodes)!=keys:
        raise ValueError("Rollouts do not cover exactly the requested panel")
    rows=list(episodes.values())
    return dict(update=update, episodes=len(rows), successes=sum(int(r["success"]) for r in rows),
                sr=statistics.mean(r["success"] for r in rows), spl=statistics.mean(r["spl"] for r in rows),
                oracle_success=statistics.mean(r["oracle_success"] for r in rows),
                ne_m=statistics.mean(r["distance_to_goal"] for r in rows),
                stopped=sum(r["stopped"] for r in rows), truncated=sum(r["truncated"] for r in rows),
                execution_horizon=4, primitive_action_budget=220, panel_source_sha256=PANEL_SHA,
                memory=False, trace_verified=True)


def run(args):
    env=os.environ.copy()
    panel_bytes=(HERE/"panel128.json").read_bytes()
    if hashlib.sha256(panel_bytes).hexdigest()!=PANEL_SHA:
        raise ValueError("Historical panel changed")
    panel=json.loads(panel_bytes)
    assert len(panel)==len(set(map(tuple,panel)))==128
    if args.smoke:
        panel=panel[:1]
    if args.out.exists():
        cached=score(args.out,panel,args.update)
        if json.loads((args.out/"summary.json").read_text()) != cached:
            raise ValueError("Existing evaluation summary does not match traces")
        return
    args.out.parent.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(dir=args.out.parent,prefix=args.out.name+"-work-"))
    (out/"panel.json").write_text(json.dumps(panel,indent=2)+"\n")
    gpu_ids=env["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(gpu_ids)==2
    if args.smoke:
        gpu_ids = gpu_ids[:1]
    env.update(EGL_PLATFORM="surfaceless",__GLX_VENDOR_LIBRARY_NAME="nvidia",HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
    children=[]
    with tempfile.TemporaryDirectory(prefix="egg4-eval-") as tmp:
        try:
            for i,gpu in enumerate(gpu_ids):
                sock=str(Path(tmp)/str(i))
                model=[sys.executable,"-u",str(HERE/"model_h100.py"),"--model",env["EGG_MODEL"],
                       "--checkpoint",str(args.checkpoint),"--update",str(args.update),"--socket",sock]
                if args.smoke and args.smoke_gpu:
                    model+=["--gpu-budget-gib","9"]
                elif args.smoke:
                    model+=["--device","cpu"]
                sim=[env["NAV2_SIM_PYTHON"],"-u",str(HERE/"runner_h100.py"),"--config",env["NAV2_SIM_CONFIG"],
                     "--episodes",env["NAV2_EVAL_EPISODES"],"--scenes",env["NAV2_EVAL_SCENES"],"--panel",str(out/"panel.json"),
                     "--socket",sock,"--out",str(out/f"rollouts_{i}"),"--shard",str(i),"--shards",str(len(gpu_ids))]
                for name,cmd in (("model",model),("sim",sim)):
                    gpu_env=dict(env,CUDA_VISIBLE_DEVICES=gpu.strip())
                    if name=="sim":
                        gpu_env.update(PYTHONPATH=env["NAV2_SIM_PYTHONPATH"],LD_LIBRARY_PATH=env["NAV2_SIM_LD_LIBRARY_PATH"])
                        gpu_env.update(EGL_PLATFORM="surfaceless")
                    elif args.smoke and not args.smoke_gpu:
                        gpu_env.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4")
                        gpu_env["PYTHONPATH"]=os.pathsep.join(str(HERE.parent/p) for p in ("src","vendor"))
                    with (out/f"{name}-{i}.log").open("w") as log:
                        children.append(subprocess.Popen(cmd,env=gpu_env,stdout=log,stderr=subprocess.STDOUT))
            deadline=time.monotonic()+86400
            while any(p.poll() is None for p in children):
                if any(p.poll()==0 and not (out/f"rollouts_{i}/results.jsonl").is_file()
                       for i,p in enumerate(children[1::2])):
                    raise RuntimeError(f"Simulator exited before creating rollouts. Logs at {out}")
                if any(p.returncode not in (None,0) for p in children) or time.monotonic()>deadline:
                    raise RuntimeError(f"Evaluation worker failed or timed out. Logs at {out}")
                time.sleep(2)
            if any(p.returncode for p in children):
                raise RuntimeError(f"Evaluation worker failed. Logs at {out}")
        finally:
            for p in children:
                if p.poll() is None:p.terminate()
            for p in children:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    result=score(out,panel,args.update)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    out.rename(args.out)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--update",required=True,type=int)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--smoke-gpu",action="store_true")
    run(p.parse_args())
