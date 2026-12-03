"""Rebuild the transcoder-reconstruction (FVU) table of manuscript v54 (Appendix A) from stored FIT records.

No model runs. Usage: python verification_v54/fvu_table.py [checkout]   (default: repository root)
Prints one row per model and layer: convention used, plain-text FVU in that convention and in the
rejected one, and the range of FIT task-state FVU (centered / uncentered) over the qualified cells.
"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
A = root / "v36" / "analysis"
load = lambda p: json.load(open(p, encoding="utf-8"))


def fit_file(model, L, task, primary):
    stem = f"{model}__L{L}__{task}__fit.json"
    if not primary:
        return A / "B_wide2_20261125/units/fit" / stem
    if model.startswith("Llama"):
        return A / "B_wide2_20261125/units_close/fit" / stem
    tier = "units_T3" if model.startswith("Qwen") else ("units_T2" if model.startswith("gemma-2") else "units_T1")
    return A / "B_wide_20261121" / tier / "fit" / stem


def values(rec):
    g = rec["gate"]; conv = g["conv"]
    txt = g["gate_text"]; other = [k for k in txt if k != conv][0]
    d = g["B_last_token_descr"]; d = d.get(conv, d)
    return conv, txt[conv], txt[other], d["centered"], d["uncentered"]


def rng(xs, nd=2):
    lo, hi = min(xs), max(xs)
    return f"{lo:.{nd}f}" if round(lo, nd) == round(hi, nd) else f"{lo:.{nd}f}--{hi:.{nd}f}"


def table(cells, primary):
    rows = {}
    for c in cells:
        rows.setdefault((c["model"], c["L"]), []).append(values(load(fit_file(c["model"], c["L"], c["readout"], primary))))
    for (m, L), v in sorted(rows.items()):
        conv, used, other = v[0][0], v[0][1], v[0][2]
        assert all(x[:3] == v[0][:3] for x in v), (m, L)
        print(f"{m:22s} L{L:<3d} {conv:10s} used {used:.3f}  other {other:.3g}  "
              f"centered {rng([x[3] for x in v])}  uncentered {rng([x[4] for x in v])}")


primary = [c for c in load(A / "B_wide_20261121/result_T123.json")["cells"] if c["testable"]]
repl = [c for c in load(A / "B_wide2_20261125/result_cells.json")["cells"] if c["testable"]]
print("Primary grid"); table(primary, True)
print("Replication"); table(repl, False)
aff = load(A / "ext_B_affine_20261120/result.json")["gate"]["tc_aff"]["gate_text"]
print(f"Affine-skip Gemma-3-270M L15: used {aff['with_gain|W']:.3f}  transposed {aff['with_gain|WT']:.3f}  "
      f"gain removed {aff['no_gain|W']:.2f} / {aff['no_gain|WT']:.2f}")
