"""Build Gemma-4B data without loading weights or inspecting model outcomes."""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "analysis/B_wide_20261121/run.py"
spec = importlib.util.spec_from_file_location("bwide_gemma_data", SOURCE)
bw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bw)
TASKS = tuple(bw.NBLK)
SPLITS = ("FIT", "TEST")
SEED = 20261127


def tokenizer(model):
    return Tokenizer.from_file(str(ROOT / "models" / model / "tokenizer.json"))


def write(name, data):
    (HERE / name).write_bytes((json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode())


def generate(model, seed):
    tok = tokenizer(model)
    bw.SEED = seed
    def single(text):
        return len(tok.encode(text, add_special_tokens=False).ids) == 1
    return {split: {task: bw.task_records(task, split, single) for task in TASKS}
            for split in SPLITS}


def block_key(row):
    return "|".join(sorted(row["block"].split("|")))


def lexical(rows):
    return {unit for row in rows for item in row["lex"] for unit in item.split("|")}


def main():
    old = {task: set() for task in TASKS}
    for model in ("gemma-3-270m", "gemma-3-1b-pt", "gemma-2-2b",
                  "Qwen3-0.6B-Instruct", "Llama-3.2-1B"):
        for split in generate(model, 20261121).values():
            for task, rows in split.items():
                old[task].update(block_key(row) for row in rows)
    bw.XB.SEED = 20261119
    for split in bw.XB.name_blocks():
        old["pronoun"].update(block_key(row) for row in split)
    model = "gemma-3-4b-pt"
    data = generate(model, SEED)
    tok = tokenizer(model)
    audit = {"seed": SEED, "tokenizer_sha256": hashlib.sha256(
        (ROOT/"models"/model/"tokenizer.json").read_bytes()).hexdigest(), "tasks": {}}
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids
    for task in TASKS:
        status = {}
        audit["tasks"][task] = status
        assert not lexical(data["FIT"][task]) & lexical(data["TEST"][task])
        for i, split in enumerate(SPLITS):
            rows = data[split][task]
            counts = Counter(block_key(r) for r in rows)
            assert len(counts) == bw.NBLK[task][i] and len(rows) == (128, 256)[i]
            assert len(set(counts.values())) == 1
            for r in rows:
                r["block_id"] = block_key(r)
                r["record_id"] = f"{task}/{split}/{r['block']}/{r['tpl']}/{r['dir']}/{len(r['text'])}/" + hashlib.sha256(r["text"].encode()).hexdigest()[:12]
                r["historically_seen_block"] = r["block_id"] in old[task]
                for text in (r["text"], r["donor"]):
                    base = encode(text)
                    for answer in (r["pos"], r["neg"]):
                        assert encode(text + answer) == base + encode(answer) and len(encode(answer)) == 1, (task,text,answer)
            assert len({r["record_id"] for r in rows}) == len(rows)
            status[split] = {"blocks": len(counts), "records": len(rows), "historically_seen_blocks": sorted(set(counts) & old[task])}
    for split in SPLITS:
        write(f"gpu_data_{split.lower()}.json", data[split])
    write("gpu_data_audit.json", audit)


if __name__ == "__main__":
    main()
