"""Time the full predictor comparison for the selected Gemma 12B FIT cell."""
import argparse
import copy
import math
from pathlib import Path
import resource
import statistics
from time import perf_counter

import torch
from transformers import AutoTokenizer

from . import gpu_campaign as campaign
from . import gpu_campaign_test as comparison
from .large_gpu_dev import fit12


class ComparisonEngine12(fit12.Engine12):
    def configure(self, layer):
        super().configure(layer)
        self.gain = 1 + self.layer.pre_feedforward_layernorm.weight.float()
        self.local = torch.nn.Sequential(copy.deepcopy(self.layer.mlp), copy.deepcopy(
            self.layer.post_feedforward_layernorm)).float().eval()


def load_inputs(root, fit_sha256):
    receipt = root / "fit.json"
    if campaign.digest(receipt) != fit_sha256:
        raise ValueError("FIT receipt mismatch")
    fit = campaign.read(receipt)
    bound_files = {
        "data": root / "gpu_data_fit.json",
        "code": Path(fit12.__file__),
        "core": Path(campaign.__file__),
        "model_metadata": root / "hf_metadata.json",
        "atlas_metadata": root / "atlas_12b_27b_metadata.json",
    }
    if fit["status"] != "FIT_DONE" or any(
            fit["identity"][key] != campaign.digest(path) for key, path in bound_files.items()):
        raise ValueError("FIT inputs or code changed")
    selected = [(task, cell["layer"], cell["convention"]) for task, cells in fit["cells"].items()
                for cell in cells if cell["selected"]]
    if selected != [("sva", 31, "z")] or fit["identity"]["batch_size"] != 8:
        raise ValueError(f"Unexpected Gemma 12B FIT selection: {selected}")
    return campaign.read(bound_files["data"])["sva"], fit["identity"], selected[0]


def load_engine(assets, root, fit_identity):
    metadata = campaign.read(root / "hf_metadata.json")["12"]
    atlas = {entry["layer"]: entry for entry in campaign.read(root / "atlas_12b_27b_metadata.json")
             if entry["size"] == "12"}
    if (metadata["base"] != fit_identity["model"] or metadata["base_revision"] != fit_identity["revision"]
            or metadata["scope_revision"] != fit_identity["scope_revision"]
            or torch.__version__ != fit_identity["torch"]):
        raise ValueError("Model or runtime differs from FIT")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    tok = AutoTokenizer.from_pretrained(assets / "model", local_files_only=True)
    tok.padding_side = "right"
    return ComparisonEngine12(assets, metadata, atlas, tok)


def run(root, assets, fit_sha256):
    started = perf_counter()
    rows, fit_identity, (task, layer, convention) = load_inputs(root, fit_sha256)
    size = fit_identity["batch_size"]
    engine = load_engine(assets, root, fit_identity)
    engine.configure(layer)
    torch.cuda.synchronize()
    load_seconds = perf_counter() - started

    groups = [rows[offset:offset+size] for offset in range(0, len(rows), size)]
    # Time the three longest original FIT batches, retaining manifest order at ties.
    groups.sort(key=lambda group: max(len(engine.tok.encode(row[key])) for row in group
                                      for key in ("text", "donor")), reverse=True)
    census = comparison.Census(engine, root / "pilot_native_calls.jsonl")
    try:
        models, ridge_seconds = comparison.train(engine, rows, size, census, task)
        ridge_calls = census.total
        print(f"FIT ridge done, {ridge_calls} native forwards in {ridge_seconds:.2f}s", flush=True)
        measurements = []
        batch_calls = 2 + len(campaign.DOSES) * 8
        for number, group in enumerate(groups[:3], start=1):
            diagnostics = {}
            torch.cuda.synchronize()
            before = perf_counter()
            with census.phase(f"{task}/timing/{number}", batch_calls):
                values = comparison.batch(engine, group, convention, models, diagnostics)
            torch.cuda.synchronize()
            elapsed = perf_counter() - before
            campaign.save(root / f"pilot_batch_{number}.json", dict(rows=values, diagnostics=diagnostics,
                          seconds=elapsed, invocation=census.run))
            measurements.append((elapsed, values, diagnostics))
            print(f"Pilot batch {number}/3, {elapsed:.2f}s", flush=True)
    finally:
        census.close()

    small = [abs(row["doses"]["0.05"]["native"]) for _, values, _ in measurements for row in values]
    test_batches = math.ceil(256 / size)
    batch_seconds = [elapsed for elapsed, _, _ in measurements]
    projected_seconds = load_seconds + ridge_seconds + test_batches * max(batch_seconds)
    status = "PILOT_PASS"
    if not any(small):
        status = "PILOT_NO_SMALL_DOSE_SIGNAL"
    elif projected_seconds > 4.5 * 3600:
        status = "PILOT_OVER"
    campaign.save(root / "pilot.json", dict(status=status, fit_sha256=fit_sha256, fit_identity=fit_identity,
        task=task, layer=layer, convention=convention, batch_size=size, ridge_records=len(rows),
        ridge_forwards=ridge_calls, measurement_forwards=census.total-ridge_calls, invocation=census.run,
        load_seconds=load_seconds, ridge_seconds=ridge_seconds, batch_seconds=batch_seconds,
        model_seconds=perf_counter()-started, remaining_test_batches=test_batches,
        estimated_cold_test_forwards=ridge_calls+test_batches*batch_calls, estimated_test_seconds=projected_seconds,
        small_dose=dict(records=len(small), nonzero=sum(value>0 for value in small),
                        median_abs_logit=statistics.median(small), max_abs_logit=max(small)),
        device=torch.cuda.get_device_name(), peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        worker_sha256=campaign.digest(Path(comparison.__file__)), pilot_sha256=campaign.digest(Path(__file__))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--fit-sha256", required=True)
    args = parser.parse_args()
    run(args.root, args.assets, args.fit_sha256)


if __name__ == "__main__":
    main()
