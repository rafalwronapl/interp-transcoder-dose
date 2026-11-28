"""Local FP32 Gemma 3 text adapter. Decoder parameters occupy CPU one layer at a time."""

from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from transformers.models.gemma3.modeling_gemma3 import Gemma3TextModel


PREFIX = "language_model.model."


def answer_token(tokenizer, prompt, answer):
    source = tokenizer.encode(prompt, add_special_tokens=True)
    complete = tokenizer.encode(prompt + answer, add_special_tokens=True)
    if complete[:-1] != source or len(complete) != len(source) + 1:
        raise ValueError(f"Answer is not one suffix token: {prompt!r} + {answer!r}")
    return complete[-1]


class IndexedWeights:
    def __init__(self, directory):
        directory = Path(directory)
        index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.files = {key: directory / file for key, file in index["weight_map"].items()}

    def materialize(self, module, prefix):
        state = {}
        by_file = defaultdict(list)
        for key in module.state_dict():
            by_file[self.files[prefix + key]].append(key)
        for file, keys in by_file.items():
            with safe_open(file, framework="pt", device="cpu") as handle:
                for key in keys:
                    state[key] = handle.get_tensor(prefix + key).to(torch.float32)
        module.load_state_dict(state, strict=True, assign=True)
        return sum(t.numel() * t.element_size() for t in state.values())

    def embedding_rows(self, ids):
        key = PREFIX + "embed_tokens.weight"
        with safe_open(self.files[key], framework="pt", device="cpu") as handle:
            weights = handle.get_slice(key)
            return torch.stack([weights[int(i):int(i) + 1][0] for i in ids]).to(torch.float32)


class LocalStream:
    def __init__(self, config, weights):
        self.weights = weights
        self.config = config
        config._attn_implementation = "eager"
        with torch.device("meta"):
            self.model = Gemma3TextModel(config).eval()
        self.model.rotary_emb = type(self.model.rotary_emb)(config)
        self.weights.materialize(self.model.norm, PREFIX + "norm.")
        self.active_layer = None
        self.peak_layer_bytes = 0
        self.layers_loaded = 0
        self.seconds = defaultdict(float)
        for index, layer in enumerate(self.model.layers):
            layer.register_forward_pre_hook(self._loader(index))
            layer.register_forward_hook(self._release, always_call=True)

    def _loader(self, index):
        def load(layer, _args):
            if self.active_layer is not None:
                raise RuntimeError("Another decoder layer is already materialized")
            self.active_layer = layer
            start = perf_counter()
            size = self.weights.materialize(layer, f"{PREFIX}layers.{index}.")
            self.peak_layer_bytes = max(self.peak_layer_bytes, size)
            self.layers_loaded += 1
            self.seconds["decoder_weights"] += perf_counter() - start
        return load

    def _release(self, layer, _args, _output):
        if self.active_layer is layer:
            layer.to("meta")
            self.active_layer = None

    def local_function(self, index):
        layer = self.model.layers[index]
        import copy
        mlp = copy.deepcopy(layer.mlp)
        norm = copy.deepcopy(layer.post_feedforward_layernorm)
        self.weights.materialize(mlp, f"{PREFIX}layers.{index}.mlp.")
        self.weights.materialize(norm, f"{PREFIX}layers.{index}.post_feedforward_layernorm.")
        return lambda z: norm(mlp(z))

    @torch.no_grad()
    def read(self, ids, mask, answers, *, layer, z_patch=None, y_delta=None):
        """Return per-row first-token logit contrast and target-site activations."""
        if (z_patch is not None) and (y_delta is not None):
            raise ValueError("Choose one patch location per call")
        if ids.shape != mask.shape or not torch.all(mask.sum(dim=1) > 0):
            raise ValueError("Every row must have a valid last token")
        if answers.shape != (ids.shape[0], 2):
            raise ValueError("Two answer IDs per row are required")
        row = torch.arange(ids.shape[0])
        positions = torch.arange(ids.shape[1]).expand_as(ids)
        last = torch.where(mask.bool(), positions, -1).amax(dim=1)
        result = {}

        def capture(name, patch, additive):
            def hook(_module, _args, output):
                if patch is not None:
                    if patch.shape != (ids.shape[0], self.config.hidden_size):
                        raise ValueError("Patch shape differs from captured rows")
                    output = output.clone()
                    output[row, last] = output[row, last] + patch if additive else patch
                result[name] = output[row, last].clone()
                return output
            return hook

        site = self.model.layers[layer]
        hooks = [
            site.pre_feedforward_layernorm.register_forward_hook(capture("z", z_patch, False)),
            site.post_feedforward_layernorm.register_forward_hook(capture("y", y_delta, True)),
        ]
        try:
            start = perf_counter()
            vocab, inverse = ids.unique(return_inverse=True)
            embeddings = self.weights.embedding_rows(vocab)[inverse] * self.model.embed_tokens.scalar_embed_scale
            self.seconds["embedding"] += perf_counter() - start
            positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
            start = perf_counter()
            before = self.seconds["decoder_weights"]
            hidden = self.model(inputs_embeds=embeddings, attention_mask=mask, position_ids=positions,
                                use_cache=False).last_hidden_state[row, last]
            self.seconds["decoder_compute"] += perf_counter() - start - (self.seconds["decoder_weights"] - before)
            start = perf_counter()
            vocab, inverse = answers.unique(return_inverse=True)
            head = self.weights.embedding_rows(vocab)[inverse]
            logits = torch.einsum("bh,bkh->bk", hidden, head)
            softcap = self.config.final_logit_softcapping
            if softcap:
                logits = (logits / softcap).tanh() * softcap
            result["margin"] = logits[:, 0] - logits[:, 1]
            self.seconds["readout"] += perf_counter() - start
            return result
        finally:
            for hook in hooks:
                hook.remove()
            if self.active_layer is not None:
                self.active_layer.to("meta")
                self.active_layer = None
