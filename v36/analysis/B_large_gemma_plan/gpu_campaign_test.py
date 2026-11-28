"""Measure a frozen set of B Gemma cells after canonical TEST admission."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from .gpu_campaign import DOSES, Engine, digest, gate, read, save, units


class Census:
    """Count entry into the native model, including calls in interrupted work."""
    def __init__(self, engine, path):
        self.run = uuid4().hex
        self.total = 0
        self.active = None
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf8", buffering=1)
        self.handle = engine.model.register_forward_pre_hook(self.hook)

    def hook(self, module, inputs):
        if self.active is None:
            raise RuntimeError("Unscheduled native forward")
        unit, expected, start = self.active
        if self.total-start >= expected:
            raise RuntimeError(f"Native forward budget exceeded for {unit}")
        self.total += 1
        self.file.write(json.dumps([self.run,unit,self.total-start,self.total])+"\n")

    @contextmanager
    def phase(self, label, expected):
        if self.active is not None:
            raise RuntimeError("Overlapping native phases")
        start = self.total
        self.active = (label, expected, start)
        try:
            yield
            if self.total-start != expected:
                raise RuntimeError(f"Wrong native forward count for {label}: {self.total-start}/{expected}")
        finally:
            self.active = None

    def close(self):
        self.handle.remove()
        self.file.close()


def train(engine, rows, batch_size, census, label):
    """Template/dose-specific dual form of B-WIDE centered ridge (lambda=.01)."""
    started = perf_counter()
    templates = np.array([r["tpl"] for r in rows])
    inputs = {c: [] for c in DOSES}
    targets = {c: [] for c in DOSES}
    for offset in range(0, len(rows), batch_size):
        with census.phase(f"{label}/ridge/{offset}", 2+len(DOSES)):
            texts, _, base, delta = engine.base(rows[offset:offset+batch_size])
            for c in DOSES:
                z = (base["z"] + c * delta).bfloat16().float()
                y = engine.forward(texts, zpatch=z)["y"]
                inputs[c].append(z-base["z"])
                targets[c].append(y-base["y"])
    result = {}
    for c in DOSES:
        x = torch.cat(inputs[c]).float()
        y = torch.cat(targets[c]).float()
        scale = x.square().mean().sqrt()
        for template in set(templates):
            i = np.where(templates == template)[0].tolist()
            xx, yy = x[i] / scale, y[i]
            mx, my = xx.mean(0), yy.mean(0)
            centered = xx - mx
            gram = centered @ centered.T
            gram.diagonal().add_(.01)
            result[(template, c)] = (scale, mx, my, centered, torch.linalg.solve(gram, yy-my))
    torch.cuda.synchronize()
    return result, perf_counter()-started


def cached_train(engine, rows, size, census, task, directory, identity):
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/"ridge.pt"
    receipt = directory/"ridge.json"
    if receipt.exists():
        info = read(receipt)
        if info["identity"] != identity or digest(path) != info["sha256"]:
            raise ValueError(f"Invalid ridge cache {receipt}")
        # Convert template ids to native Python values before writing the cache.
        models = torch.load(path,map_location="cuda:0",weights_only=True)
        return models,info["seconds"],True
    models,seconds = train(engine, rows,size,census,task)
    serialized = {(tpl.item() if isinstance(tpl,np.generic) else tpl,c):weights
                  for (tpl,c),weights in models.items()}
    tmp = path.with_suffix(".tmp")
    torch.save(serialized,tmp)
    tmp.replace(path)
    save(receipt,dict(identity=identity,sha256=digest(path),seconds=seconds))
    return models,seconds,False


def ridge(models, dose, rows, delta):
    pred = torch.empty_like(delta)
    templates = [r["tpl"] for r in rows]
    for tpl in set(templates):
        idx = [i for i, t in enumerate(templates) if t == tpl]
        scale, mx, my, centered, dual = models[(tpl, dose)]
        pred[idx] = ((delta[idx]/scale-mx) @ centered.T) @ dual+my
    return pred


def batch(engine, rows, convention, models, diagnostics=None):
    texts, ans, base, direction = engine.base(rows)
    z, y = base["z"], base["y"]
    result = [dict(record_id=r["record_id"], block_id=r["block_id"], tpl=r["tpl"], direction=r["dir"],
                   correct=float(m)*r["exp"] > 0, doses={}) for r, m in zip(rows, base["margin"])]
    for dose in DOSES:
        patch = (z+dose*direction).bfloat16().float()
        delta = patch-z
        native = engine.forward(texts, ans, zpatch=patch)
        exact = engine.forward(texts, ans, ypatch=native["y"])
        torch.testing.assert_close(exact["margin"], native["margin"], atol=1e-5, rtol=0)
        target = native["y"]-y
        if dose == .05 and diagnostics is not None:
            intended = dose*direction
            local_exact = engine.local(patch)-engine.local(z)
            def compare(actual, reference):
                diff = actual-reference
                den = float(reference.square().sum())
                return dict(relative_l2=float(diff.norm())/math.sqrt(den) if den else None,
                            rms=float(diff.square().mean().sqrt()), max_abs=float(diff.abs().max()),
                            reference_rms=float(reference.square().mean().sqrt()))
            diagnostics.update(record_ids=[r["record_id"] for r in rows],
                rounded_step_vs_intended=compare(delta,intended), local_fp32_vs_native_bf16=compare(local_exact,target),
                rounded_zero_elements=int((delta==0).sum()), intended_nonzero_rounded_to_zero=int(((delta==0)&(intended!=0)).sum()),
                elements=delta.numel())
        def deriv(point):
            return torch.func.jvp(engine.local, (point,), (delta,))[1]
        def ig(points):
            return sum(deriv(z+(k+.5)/points*delta) for k in range(points))/points
        def tc():
            if convention == "z":
                return engine.tc(patch)-engine.tc(z)
            if torch.any(engine.gain == 0):
                raise ValueError("noninvertible RMSNorm gain")
            return engine.tc(patch/engine.gain)-engine.tc(z/engine.gain)
        def hvp():
            first, second = torch.func.jvp(deriv, (z,), (delta,))
            return first+.5*second
        methods = {"taylor": lambda: deriv(z), "ig4": lambda: ig(4), "ig8": lambda: ig(8),
                   "hvp2": hvp, "tc": tc, "ridge": lambda: ridge(models, dose, rows, delta)}
        shift = native["margin"]-base["margin"]
        for i, r in enumerate(result):
            if dose == 1:
                r["shift"] = float(shift[i])
            r["doses"][str(dose)] = dict(native=float(shift[i]), zero=0., local_energy=float(target[i].square().sum()),
                                          vector_sse={"zero":float(target[i].square().sum())}, seconds={})
        for name, predict in methods.items():
            torch.cuda.synchronize()
            start = perf_counter()
            pred = predict()
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            margin = engine.forward(texts, ans, ypatch=y+pred)["margin"]-base["margin"]
            errors = (pred-target).square().sum(-1)
            for i, r in enumerate(result):
                entry = r["doses"][str(dose)]
                entry[name] = float(margin[i])
                entry["vector_sse"][name] = float(errors[i])
                entry["seconds"][name] = elapsed/len(rows)
    return result


def summarize(rows):
    blocks, idx = np.unique([r["block_id"] for r in rows], return_inverse=True)
    sampled = np.random.default_rng(20261127).integers(len(blocks), size=(4999,len(blocks)))
    report = {"gate":gate(rows), "rms":{}, "contrasts":{}}
    for dose in DOSES:
        entries = [r["doses"][str(dose)] for r in rows]
        native = np.array([e["native"] for e in entries])
        den = np.bincount(idx, native**2)
        errors = {}
        for name in ("zero", "tc", "taylor", "ig4", "ig8", "hvp2", "ridge"):
            errors[name] = np.bincount(idx, (np.array([e[name] for e in entries])-native)**2)
        report["rms"][str(dose)] = {k:float(np.sqrt(v.sum()/den.sum())) if den.sum() else None
                                     for k, v in errors.items()}
        for key, at, a, b in [("H1", .05, "taylor", "tc"),("H2", 1, "tc", "taylor"),("H3", 1,"ig4","tc")]:
            if at != dose:
                continue
            denom = den[sampled].sum(1)
            good = denom > 0
            av = errors[a][sampled].sum(1)[good]
            bv = errors[b][sampled].sum(1)[good]
            distribution = np.sqrt(av/denom[good])-np.sqrt(bv/denom[good])
            report["contrasts"][key] = dict(a=a,b=b, undefined_bootstrap=int((~good).sum()),
                difference=(float(np.sqrt(errors[a].sum()/den.sum())-np.sqrt(errors[b].sum()/den.sum()))
                            if den.sum() else None),
                ci95=np.quantile(distribution,[.025,.975]).tolist() if good.any() else None)
    return report


def directions(cells):
    out = {}
    for hypothesis in ("H1", "H2", "H3"):
        differences = [cell["contrasts"][hypothesis]["difference"] for cell in cells.values()
                       if cell["gate"]["pass"] and cell["contrasts"][hypothesis]["difference"] is not None]
        n = len(differences)
        k = sum(d < 0 for d in differences)
        reverse = sum(d > 0 for d in differences)
        interval = None
        if n:
            z = 1.959963984540054
            p = k / n
            scale = 1 + z*z/n
            center = (p + z*z/(2*n)) / scale
            half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
            interval = [max(0.,center-half), min(1.,center+half)]
        out[hypothesis] = dict(eligible=n, predicted=k, reverse=reverse, tied=n-k-reverse,
                               fraction=k/n if n else None, descriptive_wilson95=interval)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    root = args.root
    fitfile = root/"campaign/fit.json"
    if digest(fitfile) != args.fit_sha256:
        raise ValueError("Frozen FIT receipt mismatch")
    fit = read(fitfile)
    fitdata = root/"gpu_data_fit.json"
    source = Path(__file__).with_name("gpu_campaign.py")
    if (fit["status"] != "FIT_DONE" or fit["identity"]["code"] != digest(source)
            or fit["identity"]["data"] != digest(fitdata)
            or fit["identity"]["metadata"] != digest(root/"hf_metadata.json")):
        raise ValueError("FIT worker, data, metadata or status mismatch")
    selected = {task:cell for task, candidates in fit["cells"].items() for cell in candidates if cell["selected"]}
    testdata = root/"gpu_data_test.json"
    records, training = read(testdata), read(fitdata)
    identity = dict(fit=args.fit_sha256, code=digest(Path(__file__)), test=digest(testdata),
                    batch_size=args.batch_size, torch=torch.__version__)
    engine = Engine(root) if selected else None
    census = Census(engine,root/"campaign/test_native_calls.jsonl") if selected else None
    report = {}
    cold_total = actual_expected = 0
    for task, cell in selected.items():
        rows = records[task]
        if len(rows) != 256 or len(training[task]) != 128:
            raise ValueError(task)
        engine.configure(cell["layer"])
        work = root/"campaign"/f"test_{task}_{cell['layer']}"
        ridge_id = dict(**identity,task=task,layer=cell["layer"], convention=cell["convention"])
        start = census.total
        models, seconds, reused = cached_train(engine,training[task],args.batch_size,census,task,work,ridge_id)
        ridge_count = census.total-start
        ridge_budget = math.ceil(len(training[task])/args.batch_size)*(2+len(DOSES))
        batch_budget = 2+len(DOSES)*8
        executed = []
        def measure(group):
            label = f"{task}/test/{group[0]['record_id']}"
            with census.phase(label,batch_budget):
                result = batch(engine,group,cell["convention"],models)
            executed.append(group[0]["record_id"])
            return result
        values = units(work, identity, rows, args.batch_size,measure)
        cold = ridge_budget+math.ceil(len(rows)/args.batch_size)*batch_budget
        expected = (0 if reused else ridge_budget)+len(executed)*batch_budget
        if census.total-start != expected:
            raise RuntimeError("Campaign execution count mismatch")
        cold_total += cold
        actual_expected += expected
        report[task] = dict(layer=cell["layer"], ridge_fit_seconds=seconds,
            ridge_cache_reused=reused, actual_ridge_forwards=ridge_count, actual_test_forwards=census.total-start-ridge_count,
            executed_test_batches=executed, cold_native_forwards=cold, **summarize(values))
    actual = census.total if census else 0
    if actual != actual_expected:
        raise RuntimeError("TEST native forward census mismatch")
    if census:
        census.close()
    save(root/"campaign/test.json", dict(identity=identity, status="TEST_DONE", cells=report,
        native_census=dict(cold=cold_total,actual_this_invocation=actual,expected_this_invocation=actual_expected,
                           invocation=census.run if census else None,journal="test_native_calls.jsonl"),
        directions=directions(report)))


if __name__ == "__main__":
    main()
