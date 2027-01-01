"""Run in a fresh evaluation directory with a reviewed PMetal executable."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import shutil
import types


def load_receipts():
    source = Path("scripts/perf_receipt.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != "84f43c07c371e2adfb9f8a01275d37f0d7fb55366d68775cb2599e54a9d79d47":
        raise ValueError("Unexpected PMetal receipt script. Check the pinned checkout.")
    module = types.ModuleType("perf_receipt")
    exec(compile(source, "scripts/perf_receipt.py", "exec"), module.__dict__)
    return module


perf = load_receipts()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evaluate():
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        candidate = int(sys.argv[2])
    elif sys.argv[1:] in ([], ["--ci"]):
        candidate = json.loads(Path("challenges/tokenize/threads.json").read_text())
    else:
        raise ValueError("Expected --ci or --replay THREADS")
    if type(candidate) is not int or not 1 <= candidate <= 16:
        raise ValueError("Expected an integer thread count from 1 to 16")
    binary = Path(os.environ.get("PMETAL_BIN") or shutil.which("pmetal") or "pmetal").resolve(strict=True)
    runtime = digest(binary.read_bytes())
    hardware = perf.detect_hardware_info()
    version = subprocess.check_output([str(binary), "--version"], text=True).strip()
    if sys.argv[1:] != ["--ci"] and version != "pmetal 0.9.2 (4cd86040)":
        raise ValueError(f"Expected pmetal 0.9.2 (4cd86040), found {version}")
    print(f"{version} sha256={runtime} hardware={hardware}", file=sys.stderr)
    vocab = ["apple", "silicon", "metal", "training", "inference", "model", "token", "data"]
    tokenizer = {"version": "1.0", "pre_tokenizer": {"type": "Whitespace"},
                 "model": {"type": "WordLevel", "unk_token": "[UNK]",
                           "vocab": {"[UNK]": 0, **{v: i+1 for i, v in enumerate(vocab)}}}}
    truth = hashlib.sha256()
    schedule = perf.abba_schedule(2)
    samples = {"A": [], "B": []}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        tok = path / "tokenizer.json"
        tok.write_text(json.dumps(tokenizer))
        corpus = path / "corpus.jsonl"
        with corpus.open("w") as out:
            for row in range(4096):
                ids = [(row + i) % len(vocab) for i in range(32 + row % 32)]
                truth.update(struct.pack("<I" + "I"*len(ids), len(ids), *(i+1 for i in ids)))
                print(json.dumps({"text": " ".join(vocab[i] for i in ids)}), file=out)
        for index, side in enumerate(schedule):
            dest = path / str(index)
            threads = 1 if side == "A" else candidate
            start = time.perf_counter_ns()
            subprocess.run([binary, "tokenize", "--input", corpus, "--output", dest,
                            "--tokenizer", tok, "--docs-per-shard", "4096"],
                           check=True, stdout=subprocess.DEVNULL, timeout=12,
                           env={**os.environ, "RAYON_NUM_THREADS": str(threads),
                                "TOKENIZERS_PARALLELISM": "true"})
            elapsed = (time.perf_counter_ns() - start) / 1e6
            files = list(dest.glob("*.bin"))
            if len(files) != 1 or digest(files[0].read_bytes()) != truth.hexdigest():
                raise ValueError("Output mismatch against expected document lengths and token IDs")
            samples[side].append(elapsed)
    receipt = perf.build_receipt(
        "pmetal-tokenize", samples["A"], samples["B"], schedule,
        truth.hexdigest(), truth.hexdigest(), hardware=hardware, git_sha="unknown",
        metadata={"binary": runtime, "baseline_threads": 1, "threads": candidate,
                  "workload": digest(Path(__file__).read_bytes()), "documents": 4096})
    if not perf.verify_receipt(receipt):
        raise ValueError("Invalid PMetal receipt")
    metrics = {"speedup": 1 if candidate == 1 else receipt["comparison"]["speedup_ratio"],
               "medianMs": receipt["candidate"]["summary"]["median_ms"],
               "iqrMs": receipt["candidate"]["summary"]["iqr_ms"]}
    return {"metrics": metrics, "receipt": json.dumps(receipt, sort_keys=True)}


if __name__ == "__main__":
    result = evaluate()
    if sys.argv[1:] == ["--ci"]:
        print("Correctness passed for all eight runs. Shared timing is diagnostic only.")
        print(json.dumps(result["metrics"]))
    elif sys.argv[1:2] == ["--replay"]:
        print(result["receipt"])
    else:
        print(json.dumps({"score": result["metrics"]["speedup"]}))
