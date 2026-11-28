"""Run only B Gemma 12B FIT, with the same readout gates as the 4B campaign."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

import gpu_campaign as campaign


LAYERS = {"capital": (31, 24), "pronoun": (41, 31), "sva": (24, 31), "ioi": (41, 24)}


def check_tokens(tok, records):
    if set(records) != set(LAYERS):
        raise ValueError("Incomplete FIT tasks")
    checks = {}
    for task, rows in records.items():
        ids = {row["record_id"] for row in rows}
        blocks = {row["block_id"] for row in rows}
        if len(rows) != 128 or len(ids) != 128 or len(blocks) != (32 if task in ("capital", "pronoun") else 16):
            raise ValueError(f"Unexpected FIT size for {task}")
        max_tokens = 0
        seen_blocks = set()
        for row in rows:
            if not row["record_id"].startswith(f"{task}/FIT/"):
                raise ValueError(f"Non-FIT record: {row['record_id']}")
            if row["historically_seen_block"]:
                seen_blocks.add(row["block_id"])
            for key in ("text", "donor"):
                prompt = tok.encode(row[key])
                answers = [tok.encode(row[key] + row[label]) for label in ("pos", "neg")]
                if (prompt[0] != tok.bos_token_id or any(seq[:-1] != prompt for seq in answers)
                        or answers[0][-1] == answers[1][-1]):
                    raise ValueError(f"Non-single-token answers for {row['record_id']} ({key})")
                max_tokens = max(max_tokens, len(prompt))
        checks[task] = dict(rows=len(rows), blocks=len(blocks), prompts_checked=2 * len(rows),
                            max_tokens=max_tokens, historically_seen_blocks=sorted(seen_blocks))
    return checks


class Engine12(campaign.Engine):
    def __init__(self, assets, metadata, atlas, tok):
        self.assets = assets
        self.atlas = atlas
        self.tok = tok
        self.weights = None
        for name, shard in metadata["base_shards"].items():
            path = assets / "model" / name
            if path.stat().st_size != shard["size"] or campaign.digest(path) != shard["sha256"]:
                raise ValueError(f"Model shard mismatch: {path}")
        print("Model shard hashes verified", flush=True)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            assets / "model", local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="eager",
        ).eval().requires_grad_(False)
        self.head = self.model.get_output_embeddings()

    def configure(self, layer):
        self.layer, = [module for name, module in self.model.named_modules()
                       if name.endswith(f"layers.{layer}") and hasattr(module, "pre_feedforward_layernorm")]
        spec = self.atlas[layer]
        path = self.assets / "atlas" / spec["params_path"]
        config = path.with_name("config.json")
        if (campaign.digest(config) != spec["config_sha256"] or path.stat().st_size != spec["params_bytes"]
                or campaign.digest(path) != spec["params_lfs_sha256"]):
            raise ValueError(f"Transcoder asset mismatch on L{layer}")
        self.weights = None
        state = load_file(str(path), device="cuda:0")
        if any("skip" in key for key in state):
            raise ValueError("Expected plain transcoder")
        self.weights = [state[key].float() for key in ("w_enc", "b_enc", "threshold", "w_dec", "b_dec")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    model_path = args.metadata / "hf_metadata.json"
    atlas_path = args.metadata / "atlas_12b_27b_metadata.json"
    data = args.out / "gpu_data_fit.json"
    metadata = campaign.read(model_path)["12"]
    atlas = {entry["layer"]: entry for entry in campaign.read(atlas_path) if entry["size"] == "12"}
    if any(atlas[layer]["config"]["model_name"] != metadata["base"] for pair in LAYERS.values() for layer in pair):
        raise ValueError("Transcoder and base model disagree")
    tok = AutoTokenizer.from_pretrained(args.assets / "model", local_files_only=True)
    tok.padding_side = "right"
    records = campaign.read(data)
    identity = dict(model=metadata["base"], revision=metadata["base_revision"], scope_revision=metadata["scope_revision"],
                    data=campaign.digest(data), code=campaign.digest(Path(__file__)),
                    core=campaign.digest(Path(campaign.__file__)), model_metadata=campaign.digest(model_path),
                    atlas_metadata=campaign.digest(atlas_path), batch_size=8, torch=torch.__version__)
    campaign.save(args.out / "tokenizer_preflight.json", dict(identity=identity, tasks=check_tokens(tok, records)))
    print("Tokenizer checks passed on all 512 records", flush=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    engine = Engine12(args.assets, metadata, atlas, tok)

    # Reuse the 4B selection logic with only the layers replaced in this FIT process.
    campaign.LAYERS = LAYERS
    campaign.fit(engine, args.out, records, identity, identity["batch_size"])
    campaign.save(args.out / "execution.json", dict(seconds=perf_counter() - start,
                  device=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    main()
