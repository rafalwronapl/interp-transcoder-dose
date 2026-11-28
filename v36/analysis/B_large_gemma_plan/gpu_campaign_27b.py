"""B Gemma 27B FIT, full-method FIT pilot, and canonically admitted TEST."""
import argparse
from collections import Counter
from pathlib import Path
import resource
import statistics
from time import perf_counter

import torch
from transformers import AutoTokenizer

from . import gpu_campaign as campaign
from . import gpu_campaign_test as comparison
from . import gpu_pilot_12b as predecessor
from .large_gpu_dev import fit12, prepare


LAYERS = {"capital": (40, 31), "pronoun": (53, 40), "sva": (31, 40), "ioi": (53, 31)}
BATCH_SIZE = 8
FIT_BATCH_CALLS = 2 + len(campaign.DOSES)
TEST_BATCH_CALLS = 2 + len(campaign.DOSES) * 8
ETA_LIMIT_SECONDS = 6 * 3600
SOURCE = Path(__file__).resolve().parent


def inputs():
    metadata = campaign.read(SOURCE / "hf_metadata.json")["27"]
    atlas = {entry["layer"]: entry for entry in campaign.read(SOURCE / "atlas_12b_27b_metadata.json")
             if entry["size"] == "27"}
    if set(atlas) != {layer for pair in LAYERS.values() for layer in pair} or any(
            entry["config"]["model_name"] != metadata["base"] for entry in atlas.values()):
        raise ValueError("Gemma 27B Atlas does not match the planned layers and base")
    files = ["hf_metadata.json", "atlas_12b_27b_metadata.json", "gpu_data_fit.json", "gpu_campaign.py",
             "gpu_campaign_test.py", "gpu_pilot_12b.py", "large_gpu_dev/fit12.py", "large_gpu_dev/prepare.py",
             Path(__file__).name]
    identity = dict(base=metadata["base"], revision=metadata["base_revision"], scope_revision=metadata["scope_revision"],
                    files={name: campaign.digest(SOURCE / name) for name in files},
                    batch_size=BATCH_SIZE, torch=torch.__version__)
    return campaign.read(SOURCE / "gpu_data_fit.json"), metadata, atlas, identity


def engine(root, metadata, atlas, full=False):
    prepare.verify_host("27", root, staging=False)
    tok = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    tok.padding_side = "right"
    adapter = predecessor.ComparisonEngine12 if full else fit12.Engine12
    return adapter(root, metadata, atlas, tok)


def fit(root):
    rows, metadata, atlas, identity = inputs()
    start = perf_counter()
    model = engine(root, metadata, atlas)
    campaign.save(root / "campaign/tokenizer_preflight.json", dict(identity=identity, tasks=fit12.check_tokens(model.tok, rows)))
    campaign.LAYERS = LAYERS
    campaign.fit(model, root, rows, identity, BATCH_SIZE)
    campaign.save(root / "campaign/fit_resources.json", dict(seconds=perf_counter()-start,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, gpu=torch.cuda.get_device_name()))


def selection(root, identity, expected_sha=None):
    path = root / "campaign/fit.json"
    actual_sha = campaign.digest(path)
    if expected_sha is not None and expected_sha != actual_sha:
        raise ValueError("Frozen FIT receipt changed")
    receipt = campaign.read(path)
    if receipt["identity"] != identity or receipt["status"] != "FIT_DONE" or set(receipt["cells"]) != set(LAYERS):
        raise ValueError("Incompatible or incomplete Gemma 27B FIT")
    selected = {}
    for task, candidates in LAYERS.items():
        cells = receipt["cells"][task]
        if len(cells) not in (1, 2) or tuple(cell["layer"] for cell in cells) != candidates[:len(cells)]:
            raise ValueError(f"FIT changed planned layers for {task}")
        for cell in cells:
            passed = cell.get("gate", {}).get("pass", False)
            if (cell["selected"] is not passed or cell["convention"] not in ("z", "u")
                    or (passed and cell["fvu"][cell["convention"]] > .5)):
                raise ValueError(f"Invalid qualification in {task}")
        if any(cell["selected"] for cell in cells[:-1]) or (len(cells) == 1 and not cells[0]["selected"]):
            raise ValueError(f"Invalid primary/reserve selection in {task}")
        if cells[-1]["selected"]:
            selected[task] = cells[-1]
    return selected, actual_sha


def pilot(root):
    rows, metadata, atlas, identity = inputs()
    selected, fit_sha = selection(root, identity)
    output = root / "campaign"
    start = perf_counter()
    timings = {}
    if not selected:
        campaign.save(output / "pilot.json", dict(status="NO_ELIGIBLE_FIT_CELLS", fit_sha256=fit_sha, cells={}))
        return
    model = engine(root, metadata, atlas, full=True)
    torch.cuda.synchronize()
    load_seconds = perf_counter()-start
    census = comparison.Census(model, output / "pilot_native_calls.jsonl")
    try:
        for task, cell in selected.items():
            before = perf_counter()
            model.local = None
            model.configure(cell["layer"])
            torch.cuda.synchronize()
            configure_seconds = perf_counter()-before
            first = census.total
            models, ridge_seconds = comparison.train(model, rows[task], BATCH_SIZE, census, task)
            ridge_forwards = census.total-first
            groups = [rows[task][offset:offset+BATCH_SIZE] for offset in range(0, len(rows[task]), BATCH_SIZE)]
            groups.sort(key=lambda group: max(len(model.tok.encode(row[key])) for row in group
                                               for key in ("text", "donor")), reverse=True)
            batch_seconds, shifts = [], []
            for number, group in enumerate(groups[:3], start=1):
                diagnostics = {}
                before = perf_counter()
                with census.phase(f"{task}/timing/{number}", TEST_BATCH_CALLS):
                    records = comparison.batch(model, group, cell["convention"], models, diagnostics)
                torch.cuda.synchronize()
                elapsed = perf_counter()-before
                campaign.save(output / f"pilot_{task}_{number}.json", dict(rows=records, diagnostics=diagnostics,
                              seconds=elapsed, invocation=census.run))
                batch_seconds.append(elapsed)
                shifts.extend(abs(row["doses"]["0.05"]["native"]) for row in records)
                print(f"Pilot {task} batch {number}/3, {elapsed:.2f}s", flush=True)
            timings[task] = dict(layer=cell["layer"], convention=cell["convention"], ridge_forwards=ridge_forwards,
                                 measure_forwards=census.total-first-ridge_forwards, batch_seconds=batch_seconds,
                                 small_dose_nonzero=sum(value>0 for value in shifts), small_dose_rows=len(shifts),
                                 small_dose_median_abs=statistics.median(shifts), configure_seconds=configure_seconds,
                                 ridge_seconds=ridge_seconds)
    finally:
        census.close()

    test_batches = 256//BATCH_SIZE
    eta = load_seconds + sum(row["configure_seconds"] + row["ridge_seconds"] + test_batches*max(row["batch_seconds"])
                             for row in timings.values())
    status = "PILOT_PASS"
    if any(not item["small_dose_nonzero"] for item in timings.values()):
        status = "PILOT_NO_SMALL_DOSE_SIGNAL"
    elif eta > ETA_LIMIT_SECONDS:
        status = "PILOT_OVER"
    campaign.save(output / "pilot.json", dict(status=status, fit_sha256=fit_sha, identity=identity, cells=timings,
        estimated_test_seconds=eta, estimated_cold_test_forwards=sum(row["ridge_forwards"] + test_batches*TEST_BATCH_CALLS
                                                                  for row in timings.values()),
        native_forwards=census.total, invocation=census.run, load_seconds=load_seconds,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, gpu=torch.cuda.get_device_name()))


def pilot_receipt(root, identity, selected, fit_sha, expected_sha=None):
    path = root / "campaign/pilot.json"
    actual_sha = campaign.digest(path)
    if expected_sha is not None and expected_sha != actual_sha:
        raise ValueError("Frozen pilot receipt changed")
    receipt = campaign.read(path)
    if (receipt["status"] != "PILOT_PASS" or receipt["fit_sha256"] != fit_sha or receipt["identity"] != identity
            or set(receipt["cells"]) != set(selected) or not 0 < receipt["estimated_test_seconds"] <= ETA_LIMIT_SECONDS):
        raise ValueError("Pilot has not qualified for this FIT selection")
    for task, timing in receipt["cells"].items():
        cell = selected[task]
        if (timing["layer"] != cell["layer"] or timing["convention"] != cell["convention"]
                or timing["ridge_forwards"] != 16*FIT_BATCH_CALLS or timing["measure_forwards"] != 3*TEST_BATCH_CALLS
                or timing["small_dose_nonzero"] < 1 or timing["small_dose_rows"] != 3*BATCH_SIZE):
            raise ValueError(f"Invalid pilot evidence for {task}")
    if receipt["native_forwards"] != len(selected)*(16*FIT_BATCH_CALLS + 3*TEST_BATCH_CALLS):
        raise ValueError("Pilot census mismatch")
    return receipt, actual_sha


def validate_test(task, rows, training, tokenizer):
    blocks = Counter(row["block_id"] for row in rows)
    per_block = 4 if task in ("capital", "pronoun") else 8
    if (len(rows) != 256 or len({row["record_id"] for row in rows}) != 256
            or len(blocks) != 256//per_block or set(blocks.values()) != {per_block}
            or set(blocks).intersection(row["block_id"] for row in training)):
        raise ValueError(f"TEST size or FIT separation mismatch in {task}")
    for row in rows:
        if not row["record_id"].startswith(f"{task}/TEST/"):
            raise ValueError(f"Invalid TEST record {row['record_id']}")
        for key in ("text", "donor"):
            prompt = tokenizer.encode(row[key])
            answers = [tokenizer.encode(row[key] + row[label]) for label in ("pos", "neg")]
            if (prompt[0] != tokenizer.bos_token_id or any(seq[:-1] != prompt for seq in answers)
                    or answers[0][-1] == answers[1][-1]):
                raise ValueError(f"Non-single-token answer in {row['record_id']} ({key})")


def test(root, fit_sha, pilot_sha):
    training, metadata, atlas, fit_identity = inputs()
    selected, _ = selection(root, fit_identity, fit_sha)
    measured, _ = pilot_receipt(root, fit_identity, selected, fit_sha, pilot_sha)
    data = SOURCE / "gpu_data_test.json"
    test_rows = campaign.read(data)
    identity = dict(fit=fit_sha, pilot=pilot_sha, test=campaign.digest(data), batch_size=BATCH_SIZE)
    model = engine(root, metadata, atlas, full=True)
    for task in selected:
        validate_test(task, test_rows[task], training[task], model.tok)
    output = root / "campaign"
    census = comparison.Census(model, output / "test_native_calls.jsonl")
    results, cold_total = {}, 0
    try:
        for task, cell in selected.items():
            model.local = None
            model.configure(cell["layer"])
            work = output / f"test_{task}_{cell['layer']}"
            cell_identity = dict(**identity, task=task, layer=cell["layer"], convention=cell["convention"])
            first = census.total
            models, ridge_seconds, reused = comparison.cached_train(model, training[task], BATCH_SIZE, census,
                                                                     task, work, cell_identity)
            ridge_count = census.total-first
            executed = []

            def measure(group):
                record_id = group[0]["record_id"]
                with census.phase(f"{task}/test/{record_id}", TEST_BATCH_CALLS):
                    values = comparison.batch(model, group, cell["convention"], models)
                executed.append(record_id)
                return values

            values = campaign.units(work, cell_identity, test_rows[task], BATCH_SIZE, measure)
            expected_ridge = len(training[task])//BATCH_SIZE * FIT_BATCH_CALLS
            expected_test = len(executed)*TEST_BATCH_CALLS
            cold = expected_ridge + len(values)//BATCH_SIZE * TEST_BATCH_CALLS
            if ridge_count != (0 if reused else expected_ridge) or census.total-first-ridge_count != expected_test:
                raise RuntimeError(f"Native forward count mismatch for {task}")
            cold_total += cold
            results[task] = dict(layer=cell["layer"], ridge_cache_reused=reused, ridge_fit_seconds=ridge_seconds,
                                 actual_ridge_forwards=ridge_count, actual_test_forwards=expected_test,
                                 cold_native_forwards=cold, executed_test_batches=executed, **comparison.summarize(values))
    finally:
        census.close()
    if cold_total != measured["estimated_cold_test_forwards"]:
        raise RuntimeError("TEST schedule differs from the pilot projection")
    campaign.save(output / "test.json", dict(identity=identity, status="TEST_DONE", cells=results,
        directions=comparison.directions(results), native_census=dict(cold=cold_total, actual_this_invocation=census.total,
        invocation=census.run, journal="test_native_calls.jsonl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("fit", "pilot", "test"))
    parser.add_argument("--fit-sha256")
    parser.add_argument("--pilot-sha256")
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.root)
    elif args.stage == "pilot":
        pilot(args.root)
    else:
        if not args.fit_sha256 or not args.pilot_sha256:
            parser.error("TEST requires the reviewed FIT and pilot receipts")
        test(args.root, args.fit_sha256, args.pilot_sha256)


if __name__ == "__main__":
    main()
