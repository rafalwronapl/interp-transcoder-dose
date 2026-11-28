"""Check the v36 larger Gemma, precision and path tables from record-level data."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def read(path):
    data = json.loads(path.read_bytes())
    return data.get("payload", data)


def contrasts(rows, blocks, methods, seed, relative=True):
    """Paired block bootstrap using block sums and multinomial multiplicities."""
    actual = np.array([r["native"] for r in rows])
    labels, inverse = np.unique(blocks, return_inverse=True)
    n = len(labels)
    draws = np.random.default_rng(seed).integers(n, size=(4999, n))
    counts = np.array([np.bincount(x, minlength=n) for x in draws])
    weights = np.vstack((np.ones(n), counts))
    base = actual**2 if relative else np.ones(len(rows))
    denom = weights @ np.bincount(inverse, weights=base)
    errors = {}
    for method in methods:
        residual = np.array([r[method] for r in rows]) - actual
        errors[method] = np.sqrt((weights @ np.bincount(inverse, weights=residual**2)) / denom)
    return errors


def summary(values):
    return np.r_[values[0], np.quantile(values[1:], [.025, .975])]


def check(label, actual, expected, decimals):
    print(label, np.round(actual, decimals))
    np.testing.assert_allclose(actual, expected, atol=0.5001 * 10**-decimals, rtol=0)


def main():
    historical = {}
    campaigns = [
        ("test_capital_22", [.4122, -.2472, -.3950, -.1153, -.6409, -.7698, -.4869, -.2600, -.3205, -.2070], 256),
        ("test_sva_22", [.7223, -.6647, -.7565, -.5906, .0817, .0389, .1229, -.3405, -.3691, -.3114], 249),
        ("test_sva_31", [.7395, -1.0595, -1.4099, -.7292, -.3806, -.4422, -.3169, -.3690, -.4131, -.3241], 252),
        ("test_capital_40", [.5303, -.2454, -.3368, -.1583, -.8199, -.9063, -.7591, -.1664, -.2199, -.1283], 256),
    ]
    for cell, expected, correct in campaigns:
        files = sorted(f for f in RUNS.glob(f"GEMMA*B_RUNPOD*/**/{cell}/[0-9]*.json") if "extracted" not in f.parts)
        rows = [r for f in files for r in read(f)["rows"]]
        assert len(rows) == len({r["record_id"] for r in rows}) == 256
        assert sum(r["correct"] for r in rows) == correct
        blocks = [r["block_id"] for r in rows]
        out = []
        for dose, pairs in [(0.05, [("taylor", "tc")]), (1, [("tc", "taylor"), ("ig4", "tc")])]:
            items = [next(v for k, v in r["doses"].items() if float(k) == dose) for r in rows]
            errors = contrasts(items, blocks, {m for pair in pairs for m in pair}, 20261127)
            out.extend(x for a, b in pairs for x in summary(errors[a] - errors[b]))
            if dose == .05:
                historical[cell] = {r["record_id"]: i["native"] for r, i in zip(rows, items)}
        signal = np.median(np.abs([i["native"] for i in items]))
        check(cell, [signal, *out], expected, 4)

    precision = [
        ("4", "test_sva_22", .06406, [.274, .285, .278, .949], [.00071, -.00124, .00278]),
        ("12", "test_sva_31", .02875, [.626, .621, .592, 1.680], [-.00015, -.00202, .00183]),
        ("27", "test_capital_40", .04800, [.935, .830, .938, 1.076], [-.00502, -.00986, -.00029]),
    ]
    for model, cell, target_rms, relative, expected_gap in precision:
        files = sorted(RUNS.glob(f"GEMMA{model}_EXACT32*/**/units/part*.json"))
        rows = [r for f in files for r in read(f)["rows"]]
        assert len(rows) == 256
        assert {r["record_id"]: r["native"] for r in rows} == historical[cell]
        methods = ["exact32", "taylor", "ig4", "tc"]
        errors = contrasts(rows, [r["block_id"] for r in rows], methods, 20261128, relative=False)
        native_rms = np.sqrt(np.mean([r["native"]**2 for r in rows]))
        check(model + "B native RMS", native_rms, target_rms, 5)
        check(model + "B relative RMS", [errors[m][0] / native_rms for m in methods], relative, 3)
        check(model + "B Taylor minus exact FP32", summary(errors["taylor"] - errors["exact32"]), expected_gap, 5)

    paths = defaultdict(list)
    ids = []
    for f in sorted((RUNS / "GEMMA270M_PATH_MAIN/units").glob("unit_*.json")):
        data = read(f)
        ids.extend(data["ids"])
        for result in data["outcome"]:
            values = result["values"]
            paths[result["dose"], result["arm"]].extend(dict(zip(values, row)) for row in zip(*values.values()))
    assert len(ids) == len(set(ids)) == 1024
    blocks = [i.split("_")[2] for i in ids]
    assert len(set(blocks)) == 256
    for dose, expected, expected_gap in [
        (.05, [.1210, 1.1746, .1216, 1.1582], [.01698, .00890, .02550]),
        (.5, [1.2427, .3673, 1.2480, .3721], [.00060, -.00386, .00558]),
        (1, [1.2996, .1011, 1.3032, .1011], [.00353, .00296, .00404]),
    ]:
        gaps, points = [], []
        for arm in ["chord", "prenorm"]:
            errors = contrasts(paths[dose, arm], blocks, ["taylor", "tc"], 20261129)
            gaps.append(errors["taylor"] - errors["tc"])
            points.extend([errors["taylor"][0], errors["tc"][0]])
        check(f"path dose {dose}", points, expected, 4)
        check(f"path gap difference {dose}", summary(gaps[1] - gaps[0]), expected_gap, 5)
    for method in ["native", "tc"]:
        assert [r[method] for r in paths[1, "chord"]] == [r[method] for r in paths[1, "prenorm"]]


if __name__ == "__main__":
    main()
