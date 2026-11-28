"""Gemma 12B/27B BF16 CUDA DEV, one real batch and one frozen Scope 2 transcoder."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

from prepare import spec, verify_host


def verify(path, expected):
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if path.stat().st_size != expected["size"] or checksum != expected["sha256"]:
        raise ValueError(f"Checkpoint mismatch: {path.name}")


def main(root, size):
    metadata, atlas = spec(size)
    LAYER = atlas["layer"]
    verify_host(size, root, staging=False)
    model_path = root / "model"
    tc_path = root / "atlas" / atlas["params_path"]
    for name, entry in metadata["base_shards"].items():
        verify(model_path / name, entry)
    verify(tc_path, {"size": atlas["params_bytes"], "sha256": atlas["params_lfs_sha256"]})
    config_digest = hashlib.sha256(tc_path.with_name("config.json").read_bytes()).hexdigest()
    if config_digest != atlas["config_sha256"]:
        raise ValueError("Transcoder config mismatch")
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "right"
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        attn_implementation="eager",
    ).eval()
    torch.cuda.synchronize()
    report = dict(status="RUNNING", model_revision=metadata["base_revision"], tc_revision=metadata["scope_revision"], model_load_s=perf_counter() - started, layer=LAYER,
                  gpu=torch.cuda.get_device_name(), dtype="bfloat16", timings_s={}, dose={})

    def save():
        report["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        report["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        temp = root / "gpu_smoke.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(root / "gpu_smoke_result.json")

    def timed(name, call):
        torch.cuda.synchronize()
        start = perf_counter()
        result = call()
        torch.cuda.synchronize()
        report["timings_s"][name] = perf_counter() - start
        save()
        print(name, report["timings_s"][name], flush=True)
        return result

    layers = [m for n, m in model.named_modules() if n.endswith(f"layers.{LAYER}")
              and hasattr(m, "pre_feedforward_layernorm")]
    layer, = layers
    state = load_file(tc_path, device="cuda:0")
    we, be, threshold, wd, bd = (state[k].float() for k in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec"))
    del state

    def tc(z):
        pre = z @ we + be
        return (pre * (pre > threshold)) @ wd + bd

    prompts = []
    for (noun, plural), template in product(
        (("lantern", "lanterns"), ("statue", "statues")),
        ("The gardener that the {a} can see", "The gardener near the {a}"),
    ):
        prompts += [template.format(a=plural), template.replace("gardener", "gardeners").format(a=noun)]
    pair_ids = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt)
        ids_with_answers = [tokenizer.encode(prompt + answer) for answer in (" is", " are")]
        if any(seq[:-1] != ids or len(seq) != len(ids) + 1 for seq in ids_with_answers):
            raise ValueError("Answer is not one appended token")
        pair_ids.append([seq[-1] for seq in ids_with_answers])
    pair_ids = torch.tensor(pair_ids, device="cuda")
    head = model.get_output_embeddings()
    readout_weights = head.weight.detach()[pair_ids].float()
    softcap = getattr(model.config.text_config, "final_logit_softcapping", None)
    report["readout"] = dict(dtype="float32", final_logit_softcapping=softcap,
                             prompts=prompts, answer_ids=pair_ids.tolist())

    @torch.inference_mode()
    def forward(texts, z_patch=None, y_patch=None, all_tokens=False):
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        row = torch.arange(len(texts), device="cuda")
        final = inputs.attention_mask.sum(dim=1) - 1
        captured = {}

        def capture_u(module, args):
            x = args[0].float()
            captured["u"] = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.eps)

        def capture_readout(_module, args):
            hidden = args[0][row, final].float()
            scores = (hidden[:, None, :] * readout_weights).sum(dim=-1)
            if head.bias is not None:
                scores += head.bias[pair_ids].float()
            if softcap:
                scores = (scores / softcap).tanh() * softcap
            captured["margin"] = scores[:, 0] - scores[:, 1]

        def hook(name, patch):
            def apply(_module, _args, output):
                if patch is not None:
                    output = output.clone()
                    output[row, final] = patch.to(output.dtype)
                captured[name] = output.clone()
                return output
            return apply

        handles = [layer.pre_feedforward_layernorm.register_forward_pre_hook(capture_u),
                   layer.pre_feedforward_layernorm.register_forward_hook(hook("z", z_patch)),
                   layer.post_feedforward_layernorm.register_forward_hook(hook("y", y_patch))]
        if not all_tokens:
            handles.append(head.register_forward_pre_hook(capture_readout))
        try:
            model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if all_tokens:
            mask = inputs.attention_mask.bool() & (inputs.attention_mask.cumsum(dim=1) > 1)
            return [captured[k][mask].float() for k in ("z", "u", "y")]
        return captured["margin"], captured["z"][row, final], captured["y"][row, final]

    fvu_texts = [
        "After a short walk past the harbor, we stopped for coffee and talked about the weather.",
        "The library closes early on Fridays, so she returned the books before lunch.",
        "To make a simple soup, chop the vegetables and simmer them until they are soft.",
    ]
    with torch.inference_mode():
        z_fvu, u_fvu, y_fvu = timed("fvu_capture", lambda: forward(fvu_texts, all_tokens=True))
        denominator = (y_fvu - y_fvu.mean(0)).square().sum()
        report["fvu"] = {name: float((tc(x) - y_fvu).square().sum() / denominator)
                         for name, x in (("with_gain", z_fvu), ("no_gain", u_fvu))}
        report["fvu_tokens"] = len(y_fvu)
        if report["fvu"]["with_gain"] > 0.5:
            report["status"] = "FVU_OVER"
            save()
            return
        base, z, y = timed("capture", lambda: forward(prompts))
        sham, _, _ = timed("sham", lambda: forward(prompts, z_patch=z))
        torch.testing.assert_close(sham, base, atol=1e-5, rtol=0)
        report["natural_accuracy"] = float(((base > 0) == (torch.arange(8, device="cuda") % 2 == 0)).float().mean())
        direction = z.float()[torch.arange(8, device="cuda") ^ 1] - z.float()
        for dose in (0.05, 1.0):
            patch = (z.float() + dose * direction).to(z.dtype)
            direct, _, target_y = timed(f"{dose}/direct", lambda: forward(prompts, z_patch=patch))
            exact, _, _ = timed(f"{dose}/exact", lambda: forward(prompts, y_patch=target_y))
            torch.testing.assert_close(exact, direct, atol=1e-5, rtol=0)
            prediction = timed(f"{dose}/tc", lambda: tc(patch.float()) - tc(z.float()))
            approx, _, _ = timed(f"{dose}/tc_readout", lambda: forward(prompts, y_patch=y.float() + prediction))
            report["dose"][str(dose)] = dict(
                baseline_margin=base.tolist(), direct_margin=direct.tolist(),
                replay_margin=exact.tolist(), tc_margin=approx.tolist(),
                native_shift=(direct-base).tolist(),
                n_nonzero_native_shift=int((direct != base).sum()),
                median_abs_native_shift=float((direct - base).abs().median()),
                median_abs_tc_margin_error=float((approx - direct).abs().median()),
                max_direct_exact_error=float((exact - direct).abs().max()),
            )
            save()
        report["status"] = "DEV_DONE" if (report["natural_accuracy"] >= .8 and report["dose"]["1.0"]["median_abs_native_shift"] >= .5 and report["dose"]["0.05"]["n_nonzero_native_shift"] > 0) else "DEV_SIGNAL_GATE_FAILED"
        report["sham_max_abs"] = float((sham - base).abs().max())
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("size", choices=["12", "27"])
    args = parser.parse_args()
    main(args.root, args.size)
