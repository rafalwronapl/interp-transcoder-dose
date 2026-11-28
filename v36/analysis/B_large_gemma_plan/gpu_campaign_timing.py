"""Time all six doses and all predictors on FIT only, before opening TEST."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from .gpu_campaign import Engine, digest, read, save
from .gpu_campaign_test import Census, batch, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    root = args.root
    receipt = root/"campaign/fit.json"
    if digest(receipt) != args.fit_sha256:
        raise ValueError("FIT receipt changed")
    fit = read(receipt)
    data = root/"gpu_data_fit.json"
    if fit["status"] != "FIT_DONE" or fit["identity"]["data"] != digest(data):
        raise ValueError("Incomplete or incompatible FIT")
    records = read(data)
    results = {}
    engine = None
    census = None
    for task, cells in fit["cells"].items():
        for cell in cells:
            if not cell["selected"]:
                continue
            if engine is None:
                engine = Engine(root)
                census = Census(engine,root/"campaign/timing_native_calls.jsonl")
            engine.configure(cell["layer"])
            begin = census.total
            models, ridge_seconds = train(engine, records[task], args.batch_size,census,task)
            ridge_count = census.total-begin
            groups = [records[task][i:i+args.batch_size] for i in range(0,len(records[task]),args.batch_size)]
            group = max(groups, key=lambda group: max(len(engine.tok.encode(row[k])) for row in group
                                                     for k in ("text","donor")))
            torch.cuda.synchronize()
            start = perf_counter()
            diagnostics = {}
            with census.phase(f"{task}/timing",50):
                pilot_rows = batch(engine, group, cell["convention"], models, diagnostics)
            diagnostics["nonzero_margin_rows"] = sum(row["doses"]["0.05"]["native"] != 0 for row in pilot_rows)
            torch.cuda.synchronize()
            seconds = perf_counter()-start
            results[task] = dict(batch_seconds=seconds, batch_size=len(group),
                actual_ridge_forwards=ridge_count, actual_measurement_forwards=census.total-begin-ridge_count,
                numerical_diagnostics_c005=diagnostics,
                ridge_seconds=ridge_seconds, projected_test_seconds=ridge_seconds + 256/len(group)*seconds)
            save(root/"campaign/test_timing_partial.json", results)
    total = sum(r["projected_test_seconds"] for r in results.values())
    if census:
        census.close()
    save(root/"campaign/test_timing.json",dict(status="TIMING_DONE", fit_sha256=args.fit_sha256,
         worker_sha256=digest(Path(__file__).with_name("gpu_campaign_test.py")), timing_sha256=digest(Path(__file__)),
         native_forwards_total=census.total if census else 0, invocation=census.run if census else None,
         cells=results, compute_seconds=total, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30
         if engine else 0))


if __name__ == "__main__":
    main()
