"""Build canonical Gemma 27B TEST admission against this host's FIT and pilot."""
import hashlib
from pathlib import Path

from research_checks.gate import create, sha
from . import gpu_campaign as core
from . import gpu_campaign_27b as worker
from .gpu_admit import restart_check


def verify_hf_metadata(model, config_files, revision):
    receipts = []
    for file in config_files:
        path = model / ".cache/huggingface/download" / f"{file.name}.metadata"
        commit, etag, *_ = path.read_text(encoding="utf8").splitlines()
        data = file.read_bytes()
        if len(etag) == 40:
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            actual = hashlib.sha256(data).hexdigest()
        if commit != revision or actual != etag:
            raise ValueError(f"Pinned HF config or tokenizer changed: {file.name}")
        receipts.append(path)
    return receipts


def verify_test_shape(root, source, training, selected, pilot):
    tok = worker.AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
    test_data = core.read(source / "gpu_data_test.json")
    estimate = pilot["load_seconds"]
    sizes = {}
    for task in selected:
        rows = test_data[task]
        worker.validate_test(task, rows, training[task], tok)
        fit_max = max(len(tok.encode(row[key])) for row in training[task] for key in ("text", "donor"))
        test_max = max(len(tok.encode(row[key])) for row in rows for key in ("text", "donor"))
        multiplier = max(1., (test_max / fit_max)**2)
        timing = pilot["cells"][task]
        estimate += timing["configure_seconds"] + timing["ridge_seconds"]
        estimate += len(rows)//worker.BATCH_SIZE * max(timing["batch_seconds"]) * multiplier
        sizes[task] = dict(max_fit_tokens=fit_max, max_test_tokens=test_max, timing_multiplier=multiplier)
    if not 0 < estimate <= worker.ETA_LIMIT_SECONDS:
        raise ValueError(f"Token-length-adjusted TEST ETA exceeds the limit: {estimate:.1f}s")
    return estimate, sizes


def build(root):
    source = worker.SOURCE
    output = root / "campaign"
    folder = root / "admission_27b"
    training, metadata, atlas, identity = worker.inputs()
    selected, fit_sha = worker.selection(root, identity)
    if not selected:
        raise ValueError("FIT did not qualify any Gemma 27B cell")
    pilot, pilot_sha = worker.pilot_receipt(root, identity, selected, fit_sha)
    schedule = []
    for task in selected:
        stages = (("ridge_fit", len(training[task])//worker.BATCH_SIZE, ["native"]),
                  ("test", 256//worker.BATCH_SIZE, ["native", "replay", "taylor", "ig4", "ig8", "hvp2", "tc", "ridge"]))
        for stage, count, phases in stages:
            for offset in range(count):
                kinds = ["base", "donor"] + [f"dose_{dose}/{phase}" for dose in core.DOSES for phase in phases]
                schedule.extend(dict(id=f"{task}/{stage}/{offset:02}/{kind}", kind="forward") for kind in kinds)
    if len(schedule) != pilot["estimated_cold_test_forwards"]:
        raise ValueError("Schedule disagrees with pilot")

    def rel(path):
        return path.relative_to(root).as_posix()

    estimate, sequence_shapes = verify_test_shape(root, source, training, selected, pilot)
    model_path = root / "model"
    asset_files = sorted(path for path in model_path.iterdir() if path.is_file())
    config_receipts = verify_hf_metadata(model_path, [path for path in asset_files if path.suffix != ".safetensors"],
                                         metadata["base_revision"])
    for layer in {cell["layer"] for cell in selected.values()}:
        params = root / "atlas" / atlas[layer]["params_path"]
        asset_files.extend((params, params.with_name("config.json")))
    asset_hashes = {rel(path): sha(path) for path in asset_files}
    for name, row in metadata["base_shards"].items():
        if asset_hashes[f"model/{name}"] != row["sha256"]:
            raise ValueError(f"Unexpected pinned Gemma shard {name}")
    for layer in {cell["layer"] for cell in selected.values()}:
        path = Path("atlas") / atlas[layer]["params_path"]
        if (asset_hashes[path.as_posix()] != atlas[layer]["params_lfs_sha256"]
                or asset_hashes[path.with_name("config.json").as_posix()] != atlas[layer]["config_sha256"]):
            raise ValueError(f"Selected transcoders changed on layer {layer}")

    evidence_path = folder / "evidence.json"
    schedule_path = folder / "schedule.json"
    asset_manifest = folder / "inputs.json"
    layers = {task: cell["layer"] for task, cell in selected.items()}
    min_nonzero = min(row["small_dose_nonzero"] for row in pilot["cells"].values())
    create(evidence_path, dict(selected=layers, min_nonzero=min_nonzero, estimate_s=estimate,
                              sequence_shapes=sequence_shapes, forwards=len(schedule), restart_passed=restart_check()))
    create(schedule_path, {"operations": schedule})
    create(asset_manifest, {"files": asset_hashes})
    documents = ["gpu_admit.py", "gpu_admit_27b.py", "gpu_data_audit.json", "gpu_data_test.json", "PLAN_27B.md",
                 "PREREG_DRAFT.md", "RUNPOD_27B.md"]
    tracked = [source / name for name in [*documents, *identity["files"]]]
    tracked.extend(output / name for name in ("fit.json", "pilot.json", "tokenizer_preflight.json", "pilot_native_calls.jsonl"))
    tracked.extend(sorted(output.glob("pilot_*_*.json")))
    tracked.extend(sorted(output.glob("fit_*/*.json")))
    tracked.extend(config_receipts)
    gates = [
        ("data", "selected", "eq", layers, "Locked FIT model/task/layer selection with separate frozen TEST"),
        ("hooks", "min_nonzero", "ge", 1, "Measured nonzero c=.05 readouts and exact replay in each selected cell"),
        ("pilot", "estimate_s", "le", worker.ETA_LIMIT_SECONDS, "All methods timed on FIT with the planned 6h ETA cap"),
        ("accounting", "forwards", "eq", len(schedule), "Exact combined cold forward budget for ridge FIT and TEST"),
        ("restart", "restart_passed", "eq", True, "Interrupt, preserve completed unit, reject changed identity"),
    ]
    create(folder / "contract.json", dict(schema_version=1, id="B_GEMMA27B_GPU_TEST", kind="experiment",
        primary_agent="/root", purpose="Full predictor comparison in the FIT-selected Gemma 27B cells",
        tracked_files=[rel(path) for path in tracked], tracked_trees=[], input_manifests=[rel(asset_manifest)],
        gates=[dict(id=category, category=category, evidence=rel(evidence_path), pointer="/"+field,
                    op=op, expected=expected, reason=reason) for category, field, op, expected, reason in gates],
        circuits=[], structural_scope="Native edit and replay at the last token with a full text-model forward.",
        entrypoint=dict(module="analysis.B_large_gemma_plan.gpu_campaign_27b",
                        args=[".", "test", "--fit-sha256", fit_sha, "--pilot-sha256", pilot_sha]),
        schedule=rel(schedule_path), budget={"forward": len(schedule), "backward": 0}))


if __name__ == "__main__":
    build(Path.cwd())
