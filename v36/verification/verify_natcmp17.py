"""Recalculate the native-comparator extension from the per-dose readouts, without model calls."""
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell_id(unit):
    return unit["model"], unit["L"], unit["readout"]


def wilson(k, n):
    p = k / n
    z = 1.96
    denom = 1 + z*z/n
    mid = (p + z*z/(2*n)) / denom
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return max(0., mid-half), min(1., mid+half)


def recompute(root):
    h = root / "analysis/B_natcmp17_20261126"
    previous = root / "analysis/B_wide2_20261125"
    result = read(h / "result.json")
    expected = {cell_id(c) for c in read(previous/"result_cells.json")["cells"] if c["testable"]}
    cells = {cell_id(c): c for c in result["cells"]}
    assert set(cells) == expected and len(cells) == len(result["cells"]) == 17
    assert not result["niekompletne"] and not result["nietestowalne"]
    units = {}
    costs = {}
    ratios = {}
    intervals = {}
    max_equiv = 0.
    for path in (h/"units").glob("*.json"):
        u = read(path)
        old = read(previous/"units"/path.name)
        cid, dose = cell_id(u), u["dose"]
        assert cid in expected and (cid,dose) not in units
        assert path.name == f"{cid[0]}__L{cid[1]}__{cid[2]}__{dose}.json"
        assert u["blocks"] == old["blocks"] and len(u["blocks"]) == u["n"] == 256
        assert all(u["y"][k] == old["y"][k] for k in old["y"])
        assert u["native_acc"] == old["native_acc"] and u["native_acc"] >= .80
        assert u["equiv"] <= .002 and u["gate"] == old["gate"]
        assert u["gate"]["gate_text"][u["gate"]["conv"]] <= .50
        max_equiv = max(max_equiv,u["equiv"])
        units[cid,dose] = u
        if dose == .05 and cid[0].startswith("Llama"):
            assert u["vec_rel"]["ig8"] <= u["vec_rel"]["taylor"]
        y = {k:np.asarray(v,dtype=float) for k,v in u["y"].items()}
        assert all(v.shape == (256,) and np.isfinite(v).all() for v in y.values())
        native = y["native"]
        if dose == 1:
            assert np.median(np.abs(native)) >= .5
        errors = {k: (v-native)**2 for k,v in y.items()}
        rms = {k:np.sqrt(e.sum()/(native*native).sum()) for k,e in errors.items()}
        for k, value in cells[cid]["rel_rms"][str(dose)].items():
            np.testing.assert_allclose(value,rms[k],rtol=1e-12)
        if dose == 1:
            ratios[cid] = rms["tc"]/rms["ig4"]
        assert min(u["sec"],key=u["sec"].get) == "native"
        for k,v in u["sec"].items():
            costs.setdefault(k,[]).append(v)
        # Sampling lexical blocks with replacement is equivalent to summing
        # each drawn block's squared residuals and squared native signals.
        _, block = np.unique(u["blocks"],return_inverse=True)
        count = block.max()+1
        draws = np.random.default_rng(0).integers(0,count,size=(4999,count))
        def sampled(values):
            return np.bincount(block,weights=values)[draws].sum(axis=1)
        denominator = sampled(native*native)
        boot = {}
        for contrast,saved in cells[cid]["ci"].items():
            methods,at = contrast.split("@")
            if float(at) != dose:
                continue
            a,b = methods.split("-")
            for k in (a,b):
                if k not in boot:
                    boot[k] = np.sqrt(sampled(errors[k])/denominator)
            ci = np.percentile(boot[a]-boot[b],[2.5,97.5])
            np.testing.assert_allclose(ci,[saved["lo"],saved["hi"]],atol=1e-10,rtol=1e-10)
            assert saved["n"] == 4999
            intervals[cid,contrast] = ci
    assert len(units) == 102 and len(intervals) == 17*9
    assert {d for _,d in units} == {.05,.1,.25,.5,1.,2.}
    medians = {k:float(np.median(v)) for k,v in costs.items()}
    assert medians == result["koszt_zmierzony_s_mediana"]
    summary = {}
    for row in result["glowne"] + result["opisowe"]:
        key = row["kontrast"]
        hits = np.array([intervals[cid,key][1] < 0 for cid in cells])
        k, n = int(hits.sum()),len(hits)
        lost = sum(intervals[cid,key][0] > 0 for cid in cells)
        assert (k,n,lost) == (row["k"],row["n"],row["przegrane"])
        lo,hi = wilson(k,n)
        np.testing.assert_allclose([100*lo,100*hi],row["wilson95"],atol=1e-12)
        verdict = "WSPARTE" if lo >= .5 else "OBALONE" if hi < .5 else "NIEROZSTRZYGNI"
        assert row["klasa"].startswith(verdict)
        if key in result["brier"]:
            forecast = read(h/"PROGNOZY.json")["p_cell"][key]
            np.testing.assert_allclose(np.mean((forecast-hits)**2),result["brier"][key])
        summary[key] = (k,n,lo,hi)
    return summary,ratios,medians,intervals,max_equiv
