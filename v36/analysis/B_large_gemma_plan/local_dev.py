"""Synthetic acceptance or a local FP32 Gemma 4B SVA DEV unit. No downloads."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer, Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel

from local_stream import IndexedWeights, LocalStream, PREFIX, answer_token


def elapsed(timings, phase, fn):
    start = perf_counter()
    result = fn()
    timings[phase] = perf_counter() - start
    return result


def jvp(fn, z, v):
    return torch.func.jvp(fn, (z,), (v,))[1].detach()


def ig(fn, z, v, points):
    return sum(jvp(fn, z + (i + 0.5) / points * v, v) for i in range(points)) / points


def hvp2(fn, z, v):
    def directional(u):
        return torch.func.jvp(fn, (u,), (v,))[1]

    first, second = torch.func.jvp(directional, (z,), (v,))
    return (first + 0.5 * second).detach()


def apply_tc(path, input_width):
    state = {k: v.float() for k, v in load_file(path).items()}
    we, be, threshold, wd, bd = [state[k] for k in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec")]
    if (we.shape, be.shape, threshold.shape, wd.shape, bd.shape) != (
        (input_width, 16384), (16384,), (16384,), (16384, input_width), (input_width,),
    ):
        raise ValueError("Unexpected shape for a plain Scope 2 16k transcoder")
    if any("skip" in key for key in state):
        raise ValueError("Expected plain transcoder")

    def fn(z):
        pre = z @ we + be
        return (pre * (pre > threshold)) @ wd + bd

    return fn


def synthetic():
    torch.manual_seed(121)
    config = Gemma3TextConfig(vocab_size=29, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                              num_attention_heads=4, num_key_value_heads=2, head_dim=4, sliding_window=2,
                              layer_types=["sliding_attention", "full_attention", "sliding_attention"])
    config._attn_implementation = "eager"
    reference = Gemma3TextModel(config).eval()
    weights = {PREFIX + k: v for k, v in reference.state_dict().items()}
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        parts = (dict(list(weights.items())[::2]), dict(list(weights.items())[1::2]))
        index = {}
        for i, part in enumerate(parts):
            name = f"synthetic-{i}.safetensors"
            save_file(part, directory / name)
            index.update({k: name for k in part})
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}), encoding="utf-8")
        stream = LocalStream(config, IndexedWeights(directory))
        ids = torch.tensor([[2, 3, 4, 5], [0, 2, 6, 7], [2, 8, 9, 0]])
        mask = ids.ne(0).long()
        answers = torch.tensor([[1, 9], [1, 3], [7, 4]])
        base = stream.read(ids, mask, answers, layer=1)
        with torch.no_grad():
            positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
            hidden = reference(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
            logits = hidden @ reference.embed_tokens.weight.T
            ref = logits[torch.arange(3), torch.tensor([3, 3, 2])].gather(1, answers)
        torch.testing.assert_close(base["margin"], ref[:, 0] - ref[:, 1], atol=1e-6, rtol=1e-5)
        sham = stream.read(ids, mask, answers, layer=1, z_patch=base["z"])
        torch.testing.assert_close(sham["margin"], base["margin"], atol=1e-6, rtol=0)
        v = torch.randn_like(base["z"]) * 0.25
        fn = stream.local_function(1)
        exact = (fn(base["z"] + v) - fn(base["z"])).detach()
        direct = stream.read(ids, mask, answers, layer=1, z_patch=base["z"] + v)
        injected = stream.read(ids, mask, answers, layer=1, y_delta=exact)
        torch.testing.assert_close(direct["margin"], injected["margin"], atol=1e-6, rtol=1e-5)
        assert (direct["margin"] - base["margin"]).abs().max() > 1e-5
        tangent = jvp(fn, base["z"], v)
        assert torch.isfinite(tangent).all() and tangent.abs().max() > 0
        quad = lambda x: x.square()
        torch.testing.assert_close(ig(quad, base["z"], v, 8), quad(base["z"] + v) - quad(base["z"]))
        torch.testing.assert_close(hvp2(quad, base["z"], v), quad(base["z"] + v) - quad(base["z"]))
        assert torch.isfinite(hvp2(fn, base["z"], v)).all()
        try:
            stream.read(ids, mask, answers, layer=1, z_patch=torch.zeros(1, 16))
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed patch accepted")
        assert stream.active_layer is None
        assert all(parameter.is_meta for layer in stream.model.layers for parameter in layer.parameters())
        assert stream.peak_layer_bytes == max(sum(p.numel() * p.element_size() for p in layer.parameters())
                                               for layer in reference.layers)
        retry = stream.read(ids, mask, answers, layer=1)
        torch.testing.assert_close(retry["margin"], base["margin"], atol=1e-6, rtol=0)

    class ToyTokenizer:
        def encode(self, text, add_special_tokens):
            return [2, 5, 7] if text == "prompt yes" else [2, 5]

    assert answer_token(ToyTokenizer(), "prompt", " yes") == 7
    try:
        answer_token(ToyTokenizer(), "prompt", " bad")
    except ValueError:
        pass
    else:
        raise AssertionError("Non-suffix answer accepted")
    return {"synthetic": "PASS", "layers_loaded": stream.layers_loaded,
            "peak_decoder_layer_parameter_bytes": stream.peak_layer_bytes,
            "timings_seconds": dict(stream.seconds)}


def dev(directory, tc_path):
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True)
    config = cfg.text_config
    if (config.hidden_size, config.intermediate_size, config.num_hidden_layers) != (2560, 10240, 34):
        raise ValueError("Expected the pinned Gemma 3 4B text architecture")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    tokenizer.padding_side = "left"
    prompts = ["The sailor that the actors can see", "The sailors that the actor can see"]
    answers = torch.tensor([[answer_token(tokenizer, text, " is"), answer_token(tokenizer, text, " are")]
                            for text in prompts])
    if (answers[:, 0] == answers[:, 1]).any():
        raise ValueError("Contrast requires distinct answer IDs")
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True)
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    if not all(ids[i][mask[i].bool()].tolist() == tokenizer.encode(text, add_special_tokens=True)
               for i, text in enumerate(prompts)):
        raise RuntimeError("Batched tokenizer output differs from individual tokenization")
    timings = {}
    stream = elapsed(timings, "setup", lambda: LocalStream(config, IndexedWeights(directory)))
    baseline = elapsed(timings, "capture", lambda: stream.read(ids, mask, answers, layer=17))
    sham = elapsed(timings, "sham", lambda: stream.read(ids, mask, answers, layer=17, z_patch=baseline["z"]))
    torch.testing.assert_close(baseline["margin"], sham["margin"], atol=1e-5, rtol=0)
    direction = baseline["z"].flip(0) - baseline["z"]
    fn = elapsed(timings, "local_weight_load", lambda: stream.local_function(17))
    tc = elapsed(timings, "tc_load", lambda: apply_tc(tc_path, config.hidden_size)) if tc_path else None
    report = {"status": "DEV_ONLY", "baseline": baseline["margin"].tolist(), "doses": {}}
    for dose in (0.05, 1.0):
        z = baseline["z"]
        v = dose * direction
        predicted = elapsed(timings, f"{dose}/native_local", lambda: (fn(z + v) - fn(z)).detach())
        direct = elapsed(timings, f"{dose}/native_full", lambda: stream.read(ids, mask, answers, layer=17, z_patch=z+v))
        exact = elapsed(timings, f"{dose}/exact_readout", lambda: stream.read(ids, mask, answers, layer=17, y_delta=predicted))
        torch.testing.assert_close(direct["margin"], exact["margin"], atol=5e-4, rtol=0)
        taylor = elapsed(timings, f"{dose}/taylor_local", lambda: jvp(fn, z, v))
        ig4 = elapsed(timings, f"{dose}/ig4_local", lambda: ig(fn, z, v, 4))
        elapsed(timings, f"{dose}/ig8_local", lambda: ig(fn, z, v, 8))
        elapsed(timings, f"{dose}/hvp2_local", lambda: hvp2(fn, z, v))
        estimates = {"taylor": taylor, "ig4": ig4}
        if tc is not None:
            estimates["tc_unvalidated"] = elapsed(timings, f"{dose}/tc_local", lambda: tc(z + v) - tc(z))
        native_delta = direct["margin"] - baseline["margin"]
        if (predicted.abs().max() == 0) or (native_delta.abs().max() == 0):
            raise RuntimeError(f"No numerical sensitivity at dose {dose}")
        report["doses"][str(dose)] = {"native": native_delta.tolist()}
        for name, delta in estimates.items():
            output = elapsed(timings, f"{dose}/{name}_readout",
                             lambda: stream.read(ids, mask, answers, layer=17, y_delta=delta))
            report["doses"][str(dose)][name] = (output["margin"] - baseline["margin"]).tolist()
    report["timings_seconds"] = timings
    report["stream_timings_seconds"] = dict(stream.seconds)
    report["peak_decoder_layer_parameter_bytes"] = stream.peak_layer_bytes
    report["layers_loaded"] = stream.layers_loaded
    report["runtime"] = {"device": "cpu", "dtype": "float32", "threads": torch.get_num_threads(),
                         "transformers": version("transformers"), "torch": version("torch")}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--selftest", action="store_true")
    modes.add_argument("--model-dir", type=Path)
    parser.add_argument("--tc", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.selftest:
        report = synthetic()
    else:
        if args.out is None:
            parser.error("--model-dir needs --out")
        if args.out.exists():
            parser.error("--out already exists")
        import psutil
        process = psutil.Process()
        if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        start = perf_counter()
        report = dev(args.model_dir, args.tc)
        memory = process.memory_info()
        report["wall_seconds"] = perf_counter() - start
        report["end_rss_bytes"] = memory.rss
        report["peak_working_set_bytes"] = getattr(memory, "peak_wset", None)
    payload = json.dumps(report, indent=2)
    if args.out:
        tmp = args.out.with_name(args.out.name + ".tmp")
        tmp.write_text(payload + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
    print(payload, flush=True)


if __name__ == "__main__":
    main()
