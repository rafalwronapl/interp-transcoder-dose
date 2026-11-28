"""Gemma 12B TEST worker. Launch through research_checks after pre-run approval."""
import argparse
from collections import Counter
from pathlib import Path

from . import gpu_campaign as campaign
from . import gpu_campaign_test as comparison
from . import gpu_pilot_12b as pilot


def validate_test(rows, fit_rows, tok):
    blocks = Counter(row["block_id"] for row in rows)
    if (len(rows) != 256 or len({row["record_id"] for row in rows}) != 256
            or len(blocks) != 32 or set(blocks.values()) != {8}
            or set(blocks).intersection(row["block_id"] for row in fit_rows)):
        raise ValueError("SVA TEST size or FIT separation mismatch")
    for row in rows:
        if not row["record_id"].startswith("sva/TEST/"):
            raise ValueError(f"Unexpected SVA TEST record: {row['record_id']}")
        for key in ("text", "donor"):
            prompt = tok.encode(row[key])
            answers = [tok.encode(row[key] + row[label]) for label in ("pos", "neg")]
            if (prompt[0] != tok.bos_token_id or any(seq[:-1] != prompt for seq in answers)
                    or answers[0][-1] == answers[1][-1]):
                raise ValueError(f"Non-single-token answer in {row['record_id']} ({key})")


def run(root, assets, fit_hash, pilot_hash):
    pilot_path = root / "pilot.json"
    if campaign.digest(pilot_path) != pilot_hash:
        raise ValueError("Frozen pilot receipt mismatch")
    measured = campaign.read(pilot_path)
    training, fit_identity, (task, layer, convention) = pilot.load_inputs(root, fit_hash)
    if (measured["status"] != "PILOT_PASS" or measured["fit_sha256"] != fit_hash
            or measured["fit_identity"] != fit_identity or measured["task"] != task
            or measured["layer"] != layer or measured["convention"] != convention
            or measured["batch_size"] != fit_identity["batch_size"]
            or measured["worker_sha256"] != campaign.digest(Path(comparison.__file__))
            or measured["pilot_sha256"] != campaign.digest(Path(pilot.__file__))):
        raise ValueError("Pilot and TEST worker disagree")
    data = root / "gpu_data_test.json"
    rows = campaign.read(data)[task]
    size = measured["batch_size"]
    identity = dict(fit=fit_hash, pilot=pilot_hash, worker=campaign.digest(Path(__file__)),
                    test=campaign.digest(data), task=task, layer=layer, convention=convention, batch_size=size)
    engine = pilot.load_engine(assets, root, fit_identity)
    validate_test(rows, training, engine.tok)
    engine.configure(layer)

    output = root / "campaign"
    directory = output / f"test_{task}_{layer}"
    census = comparison.Census(engine, output / "test_native_calls.jsonl")
    try:
        models, ridge_seconds, reused = comparison.cached_train(engine, training, size, census, task,
                                                                 directory, identity)
        ridge_count = census.total
        executed = []
        batch_budget = 2 + len(campaign.DOSES) * 8

        def measure(group):
            record_id = group[0]["record_id"]
            with census.phase(f"{task}/test/{record_id}", batch_budget):
                result = comparison.batch(engine, group, convention, models)
            executed.append(record_id)
            return result

        values = campaign.units(directory, identity, rows, size, measure)
        ridge_budget = len(training) // size * (2 + len(campaign.DOSES))
        cold = ridge_budget + len(rows) // size * batch_budget
        expected_ridge = 0 if reused else ridge_budget
        expected_test = len(executed) * batch_budget
        if (cold != measured["estimated_cold_test_forwards"] or ridge_count != expected_ridge
                or census.total-ridge_count != expected_test):
            raise RuntimeError("TEST native forward count mismatch")
    finally:
        census.close()

    cells = {task: dict(layer=layer, ridge_fit_seconds=ridge_seconds, ridge_cache_reused=reused,
                       actual_ridge_forwards=ridge_count, actual_test_forwards=expected_test,
                       executed_test_batches=executed, cold_native_forwards=cold, **comparison.summarize(values))}
    campaign.save(output / "test.json", dict(identity=identity, status="TEST_DONE", cells=cells,
                  native_census=dict(cold=cold, actual_this_invocation=census.total, invocation=census.run,
                                     journal="test_native_calls.jsonl"), directions=comparison.directions(cells)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--pilot-sha256", required=True)
    args = parser.parse_args()
    run(args.root, args.assets, args.fit_sha256, args.pilot_sha256)


if __name__ == "__main__":
    main()
