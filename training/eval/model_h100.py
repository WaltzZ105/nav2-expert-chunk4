"""Four-step policy served to a single Habitat worker."""
import argparse
import base64
import io
import json
import socket
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from bridge_model import Model
from egg4_prompt import prompt
from egg4_prepare import INDEX_SHA
from nav2_lora_model_20261028 import load_adapter


def serve(args):
    if args.gpu_budget_gib:
        free,total=torch.cuda.mem_get_info()
        budget=int(args.gpu_budget_gib*2**30)
        if free < budget + 3*2**30:
            raise RuntimeError("Insufficient headroom for the concurrent smoke test")
        torch.cuda.set_per_process_memory_fraction(budget/total)
    state = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=True)
    if state["index"] != INDEX_SHA or state["update"] != args.update:
        raise ValueError("Unexpected evaluation checkpoint")
    model = state["model"]
    if model["memory"] or model["alphabet"] != "FLRS" or model["action_head"] != "4x4":
        raise ValueError("Unexpected checkpoint policy")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    backbone = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True)
    net = Model(backbone, cell_xy=model["cell_xy_m"])
    net.head.load_state_dict(model["head"])
    net.input_projection.load_state_dict(model["input_projection"])
    load_adapter(net, model["adapter"])
    if args.gpu_budget_gib:
        # Embedding lookup is an exact row gather. Keep the large vocabulary
        # table on the host for the concurrent, memory-limited smoke only.
        table=backbone.get_input_embeddings()
        backbone.set_input_embeddings(torch.nn.Identity())
        net.to(args.device)
        class HostEmbedding(torch.nn.Module):
            def forward(self, token_ids):
                return table(token_ids.cpu()).to(token_ids.device)
        backbone.set_input_embeddings(HostEmbedding())
    else:
        net.to(args.device)
    net.eval()
    del model, state
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(args.socket)
        listener.settimeout(600)
        listener.listen(1)
        conn, _ = listener.accept()
        with conn, conn.makefile("rwb") as stream, torch.inference_mode():
            for line in stream:
                request = json.loads(line)
                if request.get("close"):
                    return
                if request.get("finish"):
                    continue
                rgb = Image.open(io.BytesIO(base64.b64decode(request["rgb"]))).convert("RGB")
                history = ["SFLR"[a] for a in request["history"][-16:]]
                chat = prompt(processor, request["instruction"], history)
                inputs = processor(images=[rgb], text=[chat], padding=True, return_tensors="pt")
                heat, actions = net(inputs.to(args.device))
                if heat.shape != (1,131) or actions.shape != (1,131,4,4):
                    raise ValueError("Unexpected policy output shape")
                if not (heat.isfinite().all() and actions.isfinite().all()):
                    raise ValueError("Non-finite policy output")
                peak = int(heat[0].argmax())
                # FLRS class indices -> Habitat STOP/FORWARD/LEFT/RIGHT IDs.
                chunk = [(1,2,3,0)[a] for a in actions[0,peak].argmax(-1).tolist()]
                stream.write((json.dumps(dict(chunk=chunk, peak=peak)) + "\n").encode())
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("checkpoint","model","socket"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--update", required=True, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-budget-gib",type=float)
    serve(parser.parse_args())
