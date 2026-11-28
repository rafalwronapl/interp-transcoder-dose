"""Build the pre-run contract for the selected 12B cell on the RunPod host."""
from pathlib import Path

from research_checks.gate import create, sha
from . import gpu_campaign as campaign
from . import gpu_pilot_12b as pilot
from .gpu_admit import restart_check


def build(root):
    code = root / "analysis/B_large_gemma_plan"
    admission = root / "admission_12b"
    fit_hash = campaign.digest(root / "fit.json")
    pilot_receipt = root / "pilot.json"
    pilot_hash = campaign.digest(pilot_receipt)
    fit_rows, fit_identity, (task, layer, convention) = pilot.load_inputs(root, fit_hash)
    measured = campaign.read(pilot_receipt)
    if (measured["status"] != "PILOT_PASS" or measured["fit_sha256"] != fit_hash
            or measured["fit_identity"] != fit_identity or measured["layer"] != layer
            or measured["task"] != task or measured["convention"] != convention
            or not 0 < measured["estimated_test_seconds"] <= 16200
            or measured["small_dose"]["nonzero"] < 1
            or measured["pilot_sha256"] != campaign.digest(code / "gpu_pilot_12b.py")
            or measured["worker_sha256"] != campaign.digest(code / "gpu_campaign_test.py")):
        raise ValueError("Pilot and selected TEST cell disagree")

    operations = []
    size = fit_identity["batch_size"]
    for stage, count, phases in (("ridge_fit", len(fit_rows)//size, ["native"]),
                                  ("test", 256//size, ["native", "replay", "taylor", "ig4", "ig8", "hvp2", "tc", "ridge"])):
        for offset in range(count):
            kinds = ["base", "donor"] + [f"dose_{dose}/{phase}" for dose in campaign.DOSES for phase in phases]
            operations.extend(dict(id=f"{task}/{stage}/{offset:02}/{kind}", kind="forward") for kind in kinds)
    if (measured["estimated_cold_test_forwards"] != len(operations) or measured["ridge_forwards"] != 128
            or measured["measurement_forwards"] != 150):
        raise ValueError("Schedule and pilot census disagree")

    def rel(path):
        return path.relative_to(root).as_posix()

    evidence = admission / "evidence.json"
    schedule = admission / "schedule.json"
    inputs = admission / "inputs.json"
    create(evidence, dict(selected={task: layer}, estimate_seconds=measured["estimated_test_seconds"],
                          forward_count=len(operations), restart_passed=restart_check()))
    create(schedule, {"operations": operations})
    model_files = sorted(path for path in (root / "model").iterdir() if path.is_file())
    tc = root / "atlas" / "transcoder" / f"layer_{layer}_width_16k_l0_medium"
    model_files.extend([tc / "params.safetensors", tc / "config.json"])
    create(inputs, {"files": {rel(path): sha(path) for path in model_files}})
    tracked = [code / name for name in ("gpu_admit.py", "gpu_admit_12b.py", "gpu_campaign.py", "gpu_campaign_test.py",
               "gpu_pilot_12b.py", "gpu_test_12b.py", "large_gpu_dev/fit12.py", "PREREG_DRAFT.md", "PLAN_12B.md",
               "GPU_BF16_ANEKS_20261128.md")]
    tracked.extend(root / name for name in ("fit.json", "gpu_data_fit.json", "gpu_data_test.json", "gpu_data_audit.json",
                   "hf_metadata.json", "atlas_12b_27b_metadata.json", "pilot.json", "pilot_native_calls.jsonl",
                   "pilot_batch_1.json", "pilot_batch_2.json", "pilot_batch_3.json", "tokenizer_preflight.json"))
    create(admission / "contract.json", dict(schema_version=1, id="B_GEMMA12B_GPU_TEST", kind="experiment",
        primary_agent="/root", purpose="Gemma 12B TEST on FIT-selected SVA L31",
        tracked_files=[rel(path) for path in tracked], tracked_trees=[], input_manifests=[rel(inputs)],
        gates=[
            dict(id="data", category="data", evidence=rel(evidence), pointer="/selected", op="eq",
                 expected={task: layer}, reason="Bind the FIT selection and separate test manifest"),
            dict(id="hooks", category="hooks", evidence=rel(pilot_receipt), pointer="/small_dose/nonzero", op="ge",
                 expected=1, reason="Nonzero c=.05 readout and successful exact replay in the predictor pilot"),
            dict(id="pilot", category="pilot", evidence=rel(evidence), pointer="/estimate_seconds", op="le",
                 expected=16200, reason="Matched full-method FIT timing with planned 4.5h ETA gate"),
            dict(id="accounting", category="accounting", evidence=rel(evidence), pointer="/forward_count", op="eq",
                 expected=len(operations), reason="Exact cold budget across ridge FIT and heldout TEST"),
            dict(id="restart", category="restart", evidence=rel(evidence), pointer="/restart_passed", op="eq",
                 expected=True, reason="Interrupt a unit, resume byte-identically and reject incompatible cache"),
        ], circuits=[], structural_scope="Last-token MLP edits and replays with a full native text forward.",
        entrypoint={"module": "analysis.B_large_gemma_plan.gpu_test_12b",
                    "args": [".", ".", "--fit-sha256", fit_hash, "--pilot-sha256", pilot_hash]},
        schedule=rel(schedule), budget={"forward": len(operations), "backward": 0}))


if __name__ == "__main__":
    build(Path.cwd())
