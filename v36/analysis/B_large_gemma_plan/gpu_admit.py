"""Build canonical TEST admission on the recorded RunPod Python environment."""
from pathlib import Path
from tempfile import TemporaryDirectory

from research_checks.gate import create, sha
from .gpu_campaign import DOSES, digest, read, units


def restart_check():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        rows = [{"record_id": "a"}, {"record_id": "b"}]
        def interrupt(batch):
            if batch[0]["record_id"] == "b":
                raise RuntimeError("synthetic interruption")
            return batch
        try:
            units(directory, {"fixture": "same"}, rows, 1, interrupt)
        except RuntimeError as error:
            if str(error) != "synthetic interruption":
                raise
        else:
            raise ValueError("Failed to exercise interrupted restart")
        first = directory / "0000.json"
        content = first.read_bytes()
        finished = units(directory, {"fixture": "same"}, rows, 1, lambda group: group)
        if finished != rows or content != first.read_bytes():
            raise ValueError("Resume changed a completed unit or lost data")
        try:
            units(directory, {"fixture": "different"}, rows, 1, lambda group: group)
        except ValueError:
            return True
        raise ValueError("Resume accepted an incompatible identity")


def build(base):
    base = base.resolve()
    folder = base / "admission_v2"
    rel = lambda path: path.relative_to(base).as_posix()
    fit = base / "campaign/fit.json"
    timing = base / "campaign/test_timing.json"
    fit_hash = digest(fit)
    selected = {key: next(cell["layer"] for cell in cells if cell["selected"])
                for key, cells in read(fit)["cells"].items() if any(c["selected"] for c in cells)}
    measured = read(timing)
    module = base / "analysis/B_large_gemma_plan"
    if (not selected or measured["status"] != "TIMING_DONE" or measured["fit_sha256"] != fit_hash
            or set(measured["cells"]) != set(selected) or not 0 < measured["compute_seconds"] <= 10800):
        raise ValueError("Missing or over-budget matched FIT timing")
    if (measured["worker_sha256"] != digest(module / "gpu_campaign_test.py")
            or measured["timing_sha256"] != digest(module / "gpu_campaign_timing.py")
            or measured["native_forwards_total"] != len(selected) * 178
            or any(row["numerical_diagnostics_c005"]["nonzero_margin_rows"] < 1
                   or row["actual_ridge_forwards"] != 128 or row["actual_measurement_forwards"] != 50
                   for row in measured["cells"].values())):
        raise ValueError("Timing does not match the frozen worker, census or small-dose sensitivity")
    operations = []
    for task in selected:
        for stage, count in (("ridge_fit", 16), ("test", 32)):
            for offset in range(count):
                kinds = ["base", "donor"]
                phases = ["native"] if stage == "ridge_fit" else [
                    "native", "replay", "taylor", "ig4", "ig8", "hvp2", "tc", "ridge",
                ]
                kinds += [f"dose_{dose}/{phase}" for dose in DOSES for phase in phases]
                operations.extend(dict(id=f"{task}/{stage}/{offset:02}/{kind}", kind="forward") for kind in kinds)
    evidence = folder / "evidence.json"
    schedule = folder / "schedule.json"
    files = folder / "inputs.json"
    create(evidence, dict(selected=selected, estimate_s=measured["compute_seconds"],
                          forwards=len(operations), restart_passed=restart_check()))
    create(schedule, {"operations": operations})
    tracked = [module / name for name in ("gpu_campaign.py", "gpu_campaign_test.py", "gpu_campaign_timing.py",
                                          "gpu_admit.py", "PREREG_DRAFT.md", "PLAN.md", "GPU_BF16_ANEKS_20261128.md")]
    tracked += [base / name for name in ("gpu_data_audit.json", "gpu_data_fit.json", "gpu_data_test.json",
                                         "hf_metadata.json")]
    tracked += [fit, timing, *sorted((base / "campaign").glob("fit_*/*.json"))]
    model_files = sorted(path for path in (base / "model").iterdir() if path.is_file())
    model_files += [base / "tc" / ("" if layer == 17 else f"layer_{layer}") / "params.safetensors"
                    for layer in sorted(set(selected.values()))]
    create(files, {"files": {rel(path): sha(path) for path in model_files}})
    gates = [
        ("data", "selected", selected, "Frozen FIT-selected layer per task"),
        ("hooks", "selected", selected, "Same-value sham and exact replay in successful FIT; measured again on TEST"),
        ("pilot", "estimate_s", 10800, "Observed time pilot with every method on FIT"),
        ("accounting", "forwards", len(operations), "Exact full model forward schedule across ridge FIT and TEST"),
        ("restart", "restart_passed", True, "Interruption, byte-identical resume and reject incompatible identity"),
    ]
    create(folder / "contract.json", dict(
        schema_version=1, id="B_GEMMA4B_GPU_TEST", kind="experiment", primary_agent="/root",
        purpose="Full Gemma 4B TEST on the FIT-selected tasks",
        tracked_files=[rel(path) for path in tracked], tracked_trees=[], input_manifests=[rel(files)],
        gates=[dict(id=category, category=category, evidence=rel(evidence), pointer="/" + field,
                    op="le" if category == "pilot" else "eq", expected=value, reason=reason)
               for category, field, value, reason in gates], circuits=[],
        structural_scope="Native last-position MLP interventions with full model forward.",
        entrypoint={"module": "analysis.B_large_gemma_plan.gpu_campaign_test",
                    "args": [".", "--fit-sha256", fit_hash, "--batch-size", "8"]},
        schedule=rel(schedule), budget={"forward": len(operations), "backward": 0},
    ))


if __name__ == "__main__":
    build(Path("."))
