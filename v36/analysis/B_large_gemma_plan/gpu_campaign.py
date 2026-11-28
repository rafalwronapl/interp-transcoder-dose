"""Staged B Gemma 4B measurement, executed inside the canonical research launcher."""
import argparse
import copy
import hashlib
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration


LAYERS = {"capital": (22, 17), "pronoun": (29, 22), "sva": (17, 22), "ioi": (29, 17)}
DOSES = (.05, .1, .25, .5, 1., 2.)
TEXTS = ["After a short walk past the harbor, we stopped for coffee and talked about the weather.",
         "The library closes early on Fridays, so she returned the books before lunch.",
         "To make a simple soup, chop the vegetables and simmer them until they are soft."]


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Engine:
    def __init__(self, root):
        self.root = root
        self.metadata = read(root / "hf_metadata.json")["4"]
        for name, spec in self.metadata["base_shards"].items():
            if digest(root / "model" / name) != spec["sha256"]:
                raise ValueError(name)
        self.tok = AutoTokenizer.from_pretrained(root / "model", local_files_only=True)
        self.tok.padding_side = "right"
        self.model = Gemma3ForConditionalGeneration.from_pretrained(root / "model", local_files_only=True,
            torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="eager").eval()
        self.model.requires_grad_(False)
        self.head = self.model.get_output_embeddings()

    def configure(self, n):
        self.layer, = [m for k, m in self.model.named_modules()
                       if k.endswith(f"layers.{n}") and hasattr(m, "pre_feedforward_layernorm")]
        path = self.root / "tc" / ("" if n == 17 else f"layer_{n}") / "params.safetensors"
        spec = self.metadata["selected_atlas_lfs"][f"transcoder/layer_{n}_width_16k_l0_medium"]
        if digest(path) != spec["sha256"]:
            raise ValueError(path)
        state = load_file(str(path), device="cuda:0")
        self.weights = [state[k].float() for k in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec")]
        if any("skip" in k for k in state):
            raise ValueError("Expected plain transcoder")
        self.gain = 1 + self.layer.pre_feedforward_layernorm.weight.float()
        self.local = torch.nn.Sequential(copy.deepcopy(self.layer.mlp), copy.deepcopy(
            self.layer.post_feedforward_layernorm)).float().eval()

    def tc(self, x):
        we, be, threshold, wd, bd = self.weights
        pre = x @ we + be
        return (pre * (pre > threshold)) @ wd + bd

    def answers(self, rows):
        result = []
        for row in rows:
            prompt = self.tok.encode(row["text"])
            if prompt[0] != self.tok.bos_token_id:
                raise ValueError("missing BOS")
            seqs = [self.tok.encode(row["text"] + row[key]) for key in ("pos", "neg")]
            if any(seq[:-1] != prompt for seq in seqs) or seqs[0][-1] == seqs[1][-1]:
                raise ValueError(row["record_id"])
            result.append([seq[-1] for seq in seqs])
        return torch.tensor(result, device="cuda")

    @torch.no_grad()
    def forward(self, texts, answers=None, zpatch=None, ypatch=None, calibration=False):
        inp = self.tok(texts, return_tensors="pt", padding=True).to("cuda")
        idx = torch.arange(len(texts), device="cuda")
        pos = inp.attention_mask.sum(1) - 1
        mask = inp.attention_mask.bool() & (inp.attention_mask.cumsum(1) > 1)
        out = {}
        def hook(key, patch):
            def capture(module, args, value):
                if patch is not None:
                    value = value.clone()
                    value[idx, pos] = patch.to(value.dtype)
                out[key] = (value[mask] if calibration else value[idx, pos]).float()
                return value
            return capture
        def nogain(module, args):
            x = args[0][mask].float()
            out["u"] = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.eps)
        def margin(module, args):
            x = args[0][idx, pos].float()
            scores = (x[:, None] * module.weight[answers].float()).sum(-1)
            if module.bias is not None:
                scores += module.bias[answers].float()
            cap = self.model.config.text_config.final_logit_softcapping
            if cap:
                scores = (scores / cap).tanh() * cap
            out["margin"] = scores[:, 0] - scores[:, 1]
        handles = [self.layer.pre_feedforward_layernorm.register_forward_hook(hook("z", zpatch)),
                   self.layer.post_feedforward_layernorm.register_forward_hook(hook("y", ypatch))]
        if calibration:
            handles.append(self.layer.pre_feedforward_layernorm.register_forward_pre_hook(nogain))
        if answers is not None:
            handles.append(self.head.register_forward_pre_hook(margin))
        try:
            self.model(**inp, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return out

    def calibrate(self):
        r = self.forward(TEXTS, calibration=True)
        den = (r["y"] - r["y"].mean(0)).square().sum()
        fvu = {k: float((self.tc(r[k]) - r["y"]).square().sum() / den) for k in ("z", "u")}
        return fvu, min(fvu, key=fvu.get)

    def base(self, rows):
        texts = [r["text"] for r in rows]
        ans = self.answers(rows)
        base = self.forward(texts, ans)
        donor = self.forward([r["donor"] for r in rows])
        return texts, ans, base, donor["z"] - base["z"]


def gate(rows):
    acc = statistics.mean(r["correct"] for r in rows)
    shift = statistics.median(abs(r["shift"]) for r in rows)
    return {"accuracy": acc, "median_abs_shift": shift, "pass": acc >= .8 and shift >= .5}


def fit_batch(engine, rows):
    texts, ans, base, delta = engine.base(rows)
    sham = engine.forward(texts, ans, zpatch=base["z"])["margin"]
    torch.testing.assert_close(sham, base["margin"], atol=1e-5, rtol=0)
    target = engine.forward(texts, ans, zpatch=base["z"] + delta)
    replay = engine.forward(texts, ans, ypatch=target["y"])["margin"]
    torch.testing.assert_close(target["margin"], replay, atol=1e-5, rtol=0)
    return [{"record_id": r["record_id"], "correct": bool(float(m) * r["exp"] > 0),
             "shift": float(t - m)} for r, m, t in zip(rows, base["margin"], target["margin"])]


def units(work, identity, rows, size, calculate):
    all_rows = []
    for begin in range(0, len(rows), size):
        group = rows[begin:begin+size]
        path = work / f"{begin:04}.json"
        if not path.exists():
            start = perf_counter()
            results = calculate(group)
            save(path, dict(identity=identity, rows=results, seconds=perf_counter()-start))
        record = read(path)
        if record["identity"] != identity or [r["record_id"] for r in record["rows"]] != [
                r["record_id"] for r in group]:
            raise ValueError(f"Incompatible checkpoint {path}")
        all_rows.extend(record["rows"])
        print(work.name, begin + len(group), "/", len(rows), flush=True)
    return all_rows


def fit(engine, root, rows, identity, size):
    cells = {}
    for task, candidates in LAYERS.items():
        if task not in rows:
            continue
        if len(rows[task]) != 128:
            raise ValueError(task)
        cells[task] = []
        for layer in candidates:
            engine.configure(layer)
            fvu, convention = engine.calibrate()
            cell = dict(layer=layer, fvu=fvu, convention=convention, selected=False)
            if fvu[convention] <= .5:
                values = units(root / "campaign" / f"fit_{task}_{layer}", identity, rows[task], size,
                               lambda batch: fit_batch(engine, batch))
                cell["gate"] = gate(values)
                cell["selected"] = cell["gate"]["pass"]
            cells[task].append(cell)
            if cell["selected"]:
                break
    save(root / "campaign/fit.json", dict(identity=identity, cells=cells, status="FIT_DONE"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fit-sha256")
    args = parser.parse_args()
    root = args.root
    data = root / f"gpu_data_{args.stage}.json"
    identity = dict(data=digest(data), code=digest(Path(__file__)), metadata=digest(root/"hf_metadata.json"),
                    batch_size=args.batch_size, torch=torch.__version__)
    records = read(data)
    if args.stage == "fit":
        fit(Engine(root), root, records, identity, args.batch_size)
    else:
        raise RuntimeError("TEST requires frozen selection and reviewed TEST implementation")


if __name__ == "__main__":
    main()
