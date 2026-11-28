"""Measure a local exact FP32 branch change in the original 4B BF16 downstream."""
import copy
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from research_checks.gate import sha
from research_checks.persistence import immutable

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
ADMISSION = "admission_exact32"
OUTPUT = "runs/GEMMA4_EXACT32"
DOSE = 0.05
LAYER = 22
SIZE = 8


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs():
    rows = read(SOURCE/"gpu_data_test.json")["sva"]
    reference = read(SOURCE/"exact32_4b_reference.json")
    if (len(rows) != 256 or {r["record_id"] for r in rows} != set(reference)
            or len({r["block_id"] for r in rows}) != 32):
        raise ValueError("Frozen 4B SVA TEST IDs differ from the reference")
    for row in rows:
        old = reference[row["record_id"]]
        if old["block_id"] != row["block_id"] or not all(math.isfinite(old[k]) for k in ("native","ig4","ig8","taylor","tc")):
            raise ValueError("Invalid previous TEST record")
    return rows, reference


def schedule():
    return {"operations": [dict(id=f"part{b:02}_{kind}", kind="forward") for b in range(32)
                            for kind in ("clean","donor","native","exact32")]}


def launch_identity():
    args = sys.orig_argv
    if "-m" not in args or args[args.index("-m")+1] != "research_checks._worker":
        raise RuntimeError("Use the reviewed launcher")
    snap = read(ROOT/args[args.index("--snapshot")+1])
    lock = read(ROOT/"operations/research_worker.lock")
    if snap["payload"]["contract"] != f"{ADMISSION}/contract.json" or snap["snapshot_sha256"] != lock["snapshot_sha256"]:
        raise ValueError("Wrong exact32 launch identity")
    return lock["token"], lock["snapshot_sha256"], sha(ROOT/args[args.index("--review")+1])


def batch(engine, rows, reference):
    import torch

    texts, answers, base, direction = engine.base(rows)
    patch = (base["z"] + DOSE*direction).bfloat16().float()
    native = engine.forward(texts, answers, zpatch=patch)
    local = engine.local(patch)-engine.local(base["z"])
    fp32 = engine.forward(texts, answers, ypatch=base["y"]+local)
    native_margin = native["margin"]-base["margin"]
    exact_margin = fp32["margin"]-base["margin"]
    replay = torch.tensor([reference[row["record_id"]]["native"] for row in rows], device=native_margin.device)
    torch.testing.assert_close(native_margin, replay, atol=1e-5, rtol=0)
    result=[]
    for i,row in enumerate(rows):
        old=reference[row["record_id"]]
        result.append(dict(record_id=row["record_id"],block_id=row["block_id"],native=float(native_margin[i]),
                           exact32=float(exact_margin[i]),ig4=old["ig4"],ig8=old["ig8"],taylor=old["taylor"],tc=old["tc"],
                           delta_vector_rms=float((local[i]-(native["y"][i]-base["y"][i])).square().mean().sqrt())))
    if not all(math.isfinite(r[key]) for r in result for key in ("native","exact32","delta_vector_rms")):
        raise ValueError("Nonfinite exact32 measurement")
    return result


def summary(rows):
    keys=("exact32","ig4","ig8","taylor","tc")
    target=np.array([r["native"] for r in rows])
    baseline=np.array([r["exact32"] for r in rows])
    native_rms=np.sqrt(np.mean(target**2))
    if native_rms <= 0:
        raise ValueError("No native readout signal")
    predictions=np.array([[r[k] for r in rows] for k in keys])
    rms=lambda error:np.sqrt(np.mean(error**2,axis=-1))
    errors=predictions-target
    groups={r["block_id"] for r in rows}
    indices=np.array([[i for i,r in enumerate(rows) if r["block_id"]==b] for b in sorted(groups)])
    rng=np.random.default_rng(20261128)
    samples=indices[rng.integers(len(indices),size=(4999,len(indices)))].reshape(4999,-1)
    diffs=rms(errors[:,samples])-rms(errors[0,samples])
    return dict(native_rms=float(native_rms), absolute_rms=dict(zip(keys,rms(errors).tolist(),strict=True)),
                relative_rms=dict(zip(keys,(rms(errors)/native_rms).tolist(),strict=True)),
                rms_vs_exact32=dict(zip(keys,rms(predictions-baseline).tolist(),strict=True)),
                interval_abs_rms_minus_exact32=dict(zip(keys,np.quantile(diffs,[.025,.975],axis=1).T.tolist(),strict=True)))


def main():
    if sys.argv[1:] != ["test"]:
        raise ValueError("Expected TEST stage")
    token,identity,review=launch_identity()
    rows,reference=inputs()
    if read(ROOT/ADMISSION/"schedule.json") != schedule():
        raise ValueError("Exact32 schedule changed")
    import torch
    from .gpu_campaign import Engine
    from .gpu_campaign_test import Census

    started=perf_counter()
    engine=Engine(ROOT)
    engine.layer,=[m for name,m in engine.model.named_modules()
                   if name.endswith(f"layers.{LAYER}") and hasattr(m,"pre_feedforward_layernorm")]
    engine.local=torch.nn.Sequential(copy.deepcopy(engine.layer.mlp),
                       copy.deepcopy(engine.layer.post_feedforward_layernorm)).float().eval()
    out=ROOT/OUTPUT
    census=Census(engine,out/"forward_calls.jsonl")
    outputs, hashes = [], {}
    try:
        for n,offset in enumerate(range(0,len(rows),SIZE),1):
            group=rows[offset:offset+SIZE]
            name=f"part{n-1:02}"
            path=out/"units"/f"{name}.json"
            ids=[r["record_id"] for r in group]
            if path.exists():
                from research_checks.gate import digest
                previous=read(path)
                packet=previous["payload"]
                if (previous["payload_sha256"]!=digest(packet) or packet["identity"]!=identity
                        or [r["record_id"] for r in packet["rows"]]!=ids):
                    raise ValueError("Stale or corrupt exact32 checkpoint")
            else:
                with census.phase(name,4):
                    measured=batch(engine,group,reference)
                packet=immutable(path,dict(identity=identity,rows=measured))["payload"]
            outputs.extend(packet["rows"])
            hashes[name]=sha(path)
            print(f"Gemma 4B exact32 {n}/32 {100*n/32:.1f}% ETA {(perf_counter()-started)/n*(32-n):.1f}s",flush=True)
    finally:
        census.close()
    result=out/"result.json"
    immutable(result,dict(snapshot=identity,units=hashes,summary=summary(outputs)))
    immutable(out/"completions"/f"{token}.json",dict(snapshot=identity,review=review,result_sha256=sha(result),
                  forwards=census.total,elapsed_s=perf_counter()-started,peak_gpu_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=="__main__":
    main()
