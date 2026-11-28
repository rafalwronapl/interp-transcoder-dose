"""Local timing pilot on one eight-row SVA development block."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import psutil
import torch
from transformers import AutoConfig, AutoTokenizer

from local_dev import apply_tc, elapsed, hvp2, ig, jvp
from local_stream import PREFIX, IndexedWeights, LocalStream, answer_token

HERE = Path(__file__).resolve().parent
LAYER = 17
TEXTS = (
    "After a short walk past the harbor, we stopped for coffee and talked about the weather.",
    "The library closes early on Fridays, so she returned the books before lunch.",
    "To make a simple soup, chop the vegetables and simmer them until they are soft.",
)


def pinned(model_dir, tc_path):
    metadata = json.loads((HERE / "hf_metadata.json").read_text(encoding="utf8"))["4"]
    name = "transcoder/layer_17_width_16k_l0_medium"
    files = [(model_dir / key, value) for key, value in metadata["base_shards"].items()]
    files.append((tc_path, metadata["selected_atlas_lfs"][name]))
    for file, expected in files:
        with file.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if file.stat().st_size != expected["size"] or sha != expected["sha256"]:
            raise ValueError(f"Pinned weight mismatch: {file.name}")


def without_gain(module, x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.eps)


def check_fvu(stream, tokenizer, tc):
    site = stream.model.layers[LAYER]
    norm = type(site.pre_feedforward_layernorm)(stream.config.hidden_size, eps=stream.config.rms_norm_eps)
    stream.weights.materialize(norm, f"{PREFIX}layers.{LAYER}.pre_feedforward_layernorm.")
    gain = 1 + norm.weight.detach()
    captured = {"z": [], "y": [], "u": []}
    handles = [module.register_forward_hook(
        lambda _m, _i, value, field=field: captured[field].append(value[0, 1:].clone()))
        for field, module in (("z", site.pre_feedforward_layernorm), ("y", site.post_feedforward_layernorm))]
    def capture_unscaled(module, args):
        captured["u"].append(without_gain(module, args[0])[0, 1:])

    handles.append(site.pre_feedforward_layernorm.register_forward_pre_hook(capture_unscaled))
    try:
        for text in TEXTS:
            ids = torch.tensor([tokenizer.encode(text, add_special_tokens=True)])
            stream.read(ids, torch.ones_like(ids), torch.tensor([[0, 1]]), layer=LAYER)
    finally:
        for handle in handles:
            handle.remove()
    x, y, u = (torch.cat(captured[key]) for key in ("z", "y", "u"))
    torch.testing.assert_close(u * gain, x, rtol=1e-6, atol=1e-6)
    denominator = (y - y.mean(0)).square().sum()
    fvu = {key: float((tc(inputs) - y).square().sum() / denominator)
           for key, inputs in (("with_gain", x), ("no_gain", u))}
    return fvu, gain, len(x)


def measure(model_dir, tc_path, out):
    start, times = perf_counter(), {}
    elapsed(times, "verification", lambda: pinned(model_dir, tc_path))
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).text_config
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    stream = elapsed(times, "setup", lambda: LocalStream(config, IndexedWeights(model_dir)))
    function = elapsed(times, "local_weight_load", lambda: stream.local_function(LAYER))
    tc = elapsed(times, "tc_load", lambda: apply_tc(tc_path, config.hidden_size))
    fvu, gain, tokens = elapsed(times, "fvu_gate", lambda: check_fvu(stream, tokenizer, tc))
    convention = min(fvu, key=fvu.get)
    report = {"scope": "DEV SVA, one block of 8 rows, L17, CPU FP32, two threads",
              "fvu": fvu, "fvu_tokens": tokens, "convention": convention,
              "timings_seconds": times, "doses": {}}

    def publish(status):
        report.update(status=status, wall_seconds=perf_counter() - start,
                      stream_timings_seconds=dict(stream.seconds),
                      peak_working_set_bytes=psutil.Process().memory_info().peak_wset)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(out)

    if fvu[convention] > 0.50:
        publish("FVU_OVER")
        return
    prompts = []
    for (noun, plural), template in itertools.product(
            (("lantern", "lanterns"), ("statue", "statues")),
            ("The gardener that the {a} can see", "The gardener near the {a}")):
        prompts += [template.format(a=plural), template.replace("gardener", "gardeners").format(a=noun)]
    pairs = torch.tensor([[answer_token(tokenizer, text, " is"), answer_token(tokenizer, text, " are")]
                          for text in prompts])
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    report["padded_tokens"] = int(batch["input_ids"].shape[1])

    def read(**kwargs):
        return stream.read(batch["input_ids"], batch["attention_mask"], pairs, layer=LAYER, **kwargs)

    started, done = perf_counter(), 0
    total = 36

    def timed(phase, op):
        nonlocal done
        value = elapsed(times, phase, op)
        done += 1
        publish("IN_PROGRESS")
        eta = (perf_counter() - started) / done * (total - done)
        print(f"{done}/{total} {done/total:.1%} ETA {eta/60:.1f} min | {phase}", flush=True)
        return value

    captured = []

    def capture_base(module, args):
        captured.append(without_gain(module, args[0])[:, -1])

    hook = stream.model.layers[LAYER].pre_feedforward_layernorm.register_forward_pre_hook(capture_base)
    try:
        base = timed("capture", read)
    finally:
        hook.remove()
    z = base["z"]
    partner = torch.arange(len(z)) ^ 1
    direction = z[partner] - z
    u, = captured
    torch.testing.assert_close(u * gain, z, rtol=1e-6, atol=1e-6)
    tc_base = z if convention == "with_gain" else u
    tc_direction = tc_base[partner] - tc_base
    sham = timed("sham", lambda: read(z_patch=z))
    torch.testing.assert_close(sham["margin"], base["margin"], atol=1e-5, rtol=0)
    for dose in (0.05, 1.0):
        phase, v = str(dose), dose * direction
        native = timed(phase + "/natural_delta", lambda: function(z + v) - function(z))
        direct = timed(phase + "/direct_readout", lambda: read(z_patch=z + v))
        exact = timed(phase + "/exact_readout", lambda: read(y_delta=native))
        torch.testing.assert_close(exact["margin"], direct["margin"], atol=5e-4, rtol=0)
        shift = float((direct["margin"] - base["margin"]).abs().max())
        if shift <= 0:
            raise ValueError("No numerical readout sensitivity")
        predictions = {
            "zero": torch.zeros_like(z),
            "Taylor": timed(phase + "/Taylor", lambda: jvp(function, z, v)),
            "IG4": timed(phase + "/IG4", lambda: ig(function, z, v, 4)),
            "IG8": timed(phase + "/IG8", lambda: ig(function, z, v, 8)),
            "HVP2": timed(phase + "/HVP2", lambda: hvp2(function, z, v)),
            "TC": timed(phase + "/TC", lambda: tc(tc_base + dose * tc_direction) - tc(tc_base)),
        }
        # Shape benchmark only. These repeated DEV vectors are not a campaign fit.
        X, Y = v.repeat(16, 1), native.detach().repeat(16, 1)
        X, Y = X - X.mean(0), Y - Y.mean(0)
        coefficients = timed(phase + "/ridge_fit_128_dual",
                               lambda: torch.linalg.solve(X @ X.T + torch.eye(len(X)), Y))
        predictions["ridge"] = timed(phase + "/ridge_predict",
                                       lambda: (v - v.mean(0)) @ X.T @ coefficients + native.mean(0))
        for key, delta in predictions.items():
            timed(f"{phase}/{key}_readout", lambda: read(y_delta=delta))
        report["doses"][phase] = {"max_native_margin_shift": shift}
        publish("IN_PROGRESS")
        print(f"Completed dose {dose}", flush=True)
    publish("DEV_BATCH_COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or psutil.virtual_memory().available < 5 * 2**30:
        parser.error("Pilot requires a new output path and 5 GiB available RAM")
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(2)
    measure(args.model_dir, args.tc, args.out)
