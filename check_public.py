"""Recompute the dose table from saved responses in a checkout of this repository."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def errors(unit):
    predictions = unit["y"]
    native = predictions["native"]
    assert len(native) == len(unit["blocks"]) == 256
    denom = sum(v * v for v in native)
    result = []
    for method in ("taylor", "tc"):
        predicted = predictions[method]
        assert len(predicted) == len(native)
        result.append(sqrt(sum((a - b) ** 2 for a, b in zip(predicted, native)) / denom))
    return result


def main(checkout):
    primary = checkout / "v36/analysis/B_wide_20261121"
    nearby = checkout / "v36/analysis/B_wide2_20261125"
    panels = []
    for name, summary in (("primary", primary / "result_T123.json"),
                          ("replication", nearby / "result_cells.json")):
        panel = []
        for cell in load_json(summary)["cells"]:
            if not cell["testable"]:
                continue
            key = f"{cell['model']}__L{cell['L']}__{cell['readout']}"
            if name == "replication":
                directory = nearby / "units"
            elif cell["model"].startswith("Llama"):
                directory = nearby / "units_close"
            else:
                candidates = list(primary.glob(f"units_T*/{key}__0.05.json"))
                assert len(candidates) == 1, (key, candidates)
                directory = candidates[0].parent
            panel.append((directory, key))
        panels.append(panel)
    assert [len(panel) for panel in panels] == [12, 17]
    expected = [0, 0, 4, 13, 25, 27]
    print("dose   TC lower (primary, replication)   pooled Taylor   pooled TC")
    for dose, count in zip(("0.05", "0.1", "0.25", "0.5", "1.0", "2.0"), expected):
        wins, combined = [], []
        for panel in panels:
            sample = [errors(load_json(folder / f"{key}__{dose}.json")) for folder, key in panel]
            wins.append(sum(tc < taylor for taylor, tc in sample))
            combined.extend(sample)
        assert sum(wins) == count
        medians = [median(column) for column in zip(*combined)]
        print(f"{dose:>4}   {str(wins):>15}   {medians[0]:16.3f}   {medians[1]:9.3f}")
    topic = "B_sec4_multi_20261129"
    early = late = checkout / "v36" / "analysis" / topic
    assert (nearby / "bwide2.py").is_file()
    first = load_json(early / "results_sec4_multi.json")["cells"]
    for script, result in (("run_b_review_controls.py", "results_b_review_controls.json"),
                           ("run_b_gentext_hbar.py", "results_b_gentext_and_vecangle.json")):
        assert (late / script).is_file()
        assert set(load_json(late / result)["cells"]) == set(first)
    assert len(first) == 5
    print("174 unit files and five-cell public control paths checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, nargs="?", default=Path(__file__).parent)
    main(parser.parse_args().checkout.resolve())
